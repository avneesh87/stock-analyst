from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import re
from zoneinfo import ZoneInfo

import requests

from analytics import StockDataError


NSE_CORPORATE_ACTIONS_URL = (
    "https://www.nseindia.in/api/corporates-corporateActions"
)
NSE_CORPORATE_ACTIONS_PAGE = (
    "https://www.nseindia.com/companies-listing/corporate-filings-actions"
)
INDIA_TIME = ZoneInfo("Asia/Kolkata")
LOOKBACK_DAYS = 7
LOOKAHEAD_DAYS = 90


@dataclass
class CorporateAction:
    company: str
    symbol: str
    action_type: str
    details: str
    ex_date: date
    closing_date: date | None


@dataclass
class CorporateActionReport:
    actions: list[CorporateAction]
    checked_at: datetime


def _split_ratio(subject: str) -> str | None:
    ratio = re.search(
        r"\bratio(?:\s+of)?\s*([\d,.]+)\s*:\s*([\d,.]+)",
        subject,
        re.IGNORECASE,
    )
    if ratio is None:
        ratio = re.search(
            r"\bfrom\s+(?:rs\.?|re\.?|inr|₹)\s*([\d,.]+)\s*(?:/-)?"
            r"(?:\s+per\s+share)?\s+to\s+(?:rs\.?|re\.?|inr|₹)\s*([\d,.]+)",
            subject,
            re.IGNORECASE,
        )
    if ratio is None:
        return None

    parts = [
        value.replace(",", "").rstrip("0").rstrip(".")
        if "." in value else value.replace(",", "")
        for value in ratio.groups()
    ]
    return f"{parts[0]}:{parts[1]}"


def _action_date(value: object, field: str) -> date | None:
    text = str(value or "").strip()
    if not text or text == "-":
        return None
    for pattern in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise StockDataError(f"NSE returned an unrecognized {field}: {text!r}.")


def parse_corporate_actions(
    payload: object,
    today: date,
    *,
    checked_at: datetime | None = None,
) -> CorporateActionReport:
    if not isinstance(payload, list):
        raise StockDataError("NSE returned an unexpected corporate-actions response.")

    start_date = today - timedelta(days=LOOKBACK_DAYS)
    end_date = today + timedelta(days=LOOKAHEAD_DAYS)
    actions: list[CorporateAction] = []
    seen: set[tuple[str, str, date]] = set()
    for row in payload:
        if not isinstance(row, dict):
            raise StockDataError("NSE returned an invalid corporate-action record.")

        subject = str(row.get("subject") or "").strip()
        subject_lower = subject.casefold()
        if "bonus" in subject_lower:
            action_type = "Bonus"
        elif "split" in subject_lower or "sub-division" in subject_lower:
            action_type = "Stock split"
        else:
            continue
        if str(row.get("series") or "").strip().upper() != "EQ":
            continue

        ex_date = _action_date(row.get("exDate"), "ex-date")
        if ex_date is None:
            raise StockDataError(
                f"NSE did not provide an ex-date for {row.get('symbol', 'an action')}."
            )
        if not start_date <= ex_date <= end_date:
            continue

        symbol = str(row.get("symbol") or "").strip()
        company = str(row.get("comp") or "").strip()
        if not symbol or not company:
            raise StockDataError("NSE returned a corporate action without stock details.")
        closing_date = (
            _action_date(row.get("bcEndDate"), "book-closure end date")
            or _action_date(row.get("recDate"), "record date")
        )
        identity = (symbol, subject, ex_date)
        if identity in seen:
            continue
        seen.add(identity)
        actions.append(
            CorporateAction(
                company=company,
                symbol=symbol,
                action_type=action_type,
                details=(
                    f"Ratio: {_split_ratio(subject) or 'Unavailable'}"
                    if action_type == "Stock split" else subject
                ),
                ex_date=ex_date,
                closing_date=closing_date,
            )
        )

    actions.sort(key=lambda item: (item.ex_date, item.symbol))
    return CorporateActionReport(
        actions=actions,
        checked_at=checked_at or datetime.now(INDIA_TIME),
    )


def fetch_corporate_actions(today: date | None = None) -> CorporateActionReport:
    checked_at = datetime.now(INDIA_TIME)
    current_date = today or checked_at.date()
    start_date = current_date - timedelta(days=LOOKBACK_DAYS)
    end_date = current_date + timedelta(days=LOOKAHEAD_DAYS)
    try:
        response = requests.get(
            NSE_CORPORATE_ACTIONS_URL,
            params={
                "index": "equities",
                "from_date": start_date.strftime("%d-%m-%Y"),
                "to_date": end_date.strftime("%d-%m-%Y"),
            },
            headers={
                "User-Agent": "StockResearchDashboard/1.0",
                "Accept": "application/json,text/plain",
                "Referer": NSE_CORPORATE_ACTIONS_PAGE,
            },
            timeout=20,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise StockDataError(f"NSE corporate-actions request failed: {exc}") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise StockDataError("NSE returned invalid corporate-actions JSON.") from exc
    return parse_corporate_actions(payload, current_date, checked_at=checked_at)
