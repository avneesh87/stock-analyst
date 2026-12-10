from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import math
import re
from typing import Literal
from urllib.parse import parse_qs, urljoin, urlparse
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import pandas as pd
import requests

from analytics import StockDataError, get_price_history


SCREENER_FILINGS_URL = "https://www.screener.in/filings/"
SCREENER_LOGIN_URL = "https://www.screener.in/login/"
SCREENER_DEAL_URLS = {
    "bulk": "https://www.screener.in/trades/bulk/?o=-2",
    "block": "https://www.screener.in/trades/block/?o=-2",
}
SCREENER_DEAL_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": SCREENER_FILINGS_URL,
}
DEAL_COLUMNS = [
    "Rank", "Company", "Buy Value (₹ Cr)", "Sell Value (₹ Cr)",
    "Total Value (₹ Cr)", "Buy Deals", "Sell Deals",
]


@dataclass
class ScreenerDealReport:
    stocks: pd.DataFrame
    deal_type: str
    source: str
    checked_at: datetime
    warnings: list[str] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    market_dates: list[date] = field(default_factory=list)


def _market_open_dates(history: pd.DataFrame, today: date) -> list[date]:
    if not isinstance(history.index, pd.DatetimeIndex) or "Close" not in history:
        raise StockDataError("Nifty 50 session history has an unrecognized format.")
    closes = history["Close"]
    if not isinstance(closes, pd.Series):
        raise StockDataError("Nifty 50 session history has an unrecognized format.")
    closes = pd.to_numeric(closes, errors="coerce")
    index = history.index
    if index.tz is not None:
        index = index.tz_convert(ZoneInfo("Asia/Kolkata"))
    valid = closes.notna() & (closes > 0) & (closes < float("inf"))
    dates = sorted({
        timestamp.date() for timestamp, is_valid in zip(index, valid)
        if is_valid and not pd.isna(timestamp) and timestamp.date() < today
    }, reverse=True)
    if len(dates) < 7 or (today - dates[0]).days > 10:
        raise StockDataError("Recent Nifty 50 session history is incomplete or unavailable.")
    return dates[:7]


def _normalized_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _numeric_value(value: str) -> float | None:
    cleaned = value.replace(",", "").replace("₹", "").strip()
    cleaned = re.sub(r"^(?:rs\.?|inr)\s*", "", cleaned, flags=re.IGNORECASE)
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    try:
        number = float(match.group())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _column_index(headers: list[str], aliases: set[str]) -> int | None:
    for index, header in enumerate(headers):
        if _normalized_header(header) in aliases:
            return index
    return None


def _deal_value(value: str) -> float | None:
    unscaled = re.fullmatch(
        r"\s*(?:₹\s*|Rs\.?\s*)?([\d,]+(?:\.\d+)?)\s+"
        r"[\d,]+(?:\.\d+)?\s*@\s*[\d,]+(?:\.\d+)?\s*",
        value, re.IGNORECASE,
    )
    if unscaled:
        return _numeric_value(unscaled.group(1))
    match = re.match(
        r"^\s*(?:₹|Rs\.?\s*)?([\d,]+(?:\.\d+)?)\s*"
        r"(crores?|cr|lacs?|lakhs?|thousands?)\b",
        value, re.IGNORECASE,
    )
    if not match:
        return None
    amount = _numeric_value(match.group(1))
    if amount is None:
        return None
    unit = match.group(2).lower()
    multiplier = 10_000_000 if unit.startswith(("crore", "cr")) else (
        100_000 if unit.startswith(("lac", "lakh")) else 1_000
    )
    return amount * multiplier


def _table_records(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    records: list[dict] = []
    found_table = False
    for table in soup.select("table"):
        header_row = table.select_one("thead tr")
        if header_row is None:
            header_row = table.select_one("tr")
        if header_row is None:
            continue
        headers = [cell.get_text(" ", strip=True) for cell in header_row.select("th, td")]
        company_col = _column_index(headers, {"company", "stock", "scrip"})
        side_col = _column_index(
            headers,
            {"type", "deal type", "transaction type", "buy sell", "buy or sell", "side"},
        )
        quantity_col = _column_index(headers, {"quantity", "qty", "shares"})
        price_col = _column_index(headers, {"price", "deal price"})
        date_col = _column_index(headers, {"date", "deal date", "trade date"})
        value_col = _column_index(headers, {"value", "deal value", "trade value"})
        if (company_col is None or side_col is None or date_col is None
                or (value_col is None and (quantity_col is None or price_col is None))):
            continue
        found_table = True
        rows = table.select("tbody tr")
        if not rows:
            rows = table.select("tr")[1:]
        for row in rows:
            cells = row.find_all(["th", "td"], recursive=False)
            required = [company_col, side_col, date_col]
            if value_col is not None:
                required.append(value_col)
            else:
                required.extend([quantity_col, price_col])
            if len(cells) <= max(required):
                raise StockDataError("Screener returned a deal row with missing columns.")
            company_cell = cells[company_col]
            company_links = company_cell.select('a[href*="/company/"]')
            company = next(
                (link.get_text(" ", strip=True) for link in company_links
                 if link.get_text(" ", strip=True)),
                company_cell.get_text(" ", strip=True),
            )
            company = re.sub(r"[\ue000-\uf8ff]", "", company).strip()
            side = _normalized_header(cells[side_col].get_text(" ", strip=True))
            side = {"b": "buy", "s": "sell"}.get(side, side)
            date_text = cells[date_col].get_text(" ", strip=True)
            try:
                deal_date = datetime.strptime(date_text, "%d %b %Y").date()
            except ValueError as exc:
                raise StockDataError("Screener returned an unrecognized deal date.") from exc
            if value_col is not None:
                value_text = cells[value_col].get_text(" ", strip=True)
                value = _deal_value(value_text)
            else:
                quantity = _numeric_value(cells[quantity_col].get_text(" ", strip=True))
                price = _numeric_value(cells[price_col].get_text(" ", strip=True))
                value = quantity * price if quantity is not None and price is not None else None
                value_text = (
                    f"quantity={cells[quantity_col].get_text(' ', strip=True)}, "
                    f"price={cells[price_col].get_text(' ', strip=True)}"
                )
            if not company:
                raise StockDataError("Screener returned a deal row without a company name.")
            if side not in {"buy", "sell"}:
                raise StockDataError(
                    f"Screener returned an unrecognized deal type: {side[:80]!r}."
                )
            if value is None or not math.isfinite(value) or value <= 0:
                raise StockDataError(
                    f"Screener returned an unrecognized deal value: {value_text[:100]!r}."
                )
            records.append({
                "Company": company,
                "Side": side,
                "Date": deal_date,
                "Value": value,
            })
    if not found_table:
        raise StockDataError(
            "Screener returned an unrecognized deal table. The page format may have changed."
        )
    return records


def _next_page(html: str, current_url: str, deal_type: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    current = urlparse(current_url)
    if current.scheme != "https" or current.netloc != "www.screener.in":
        raise StockDataError("Screener returned an unexpected deal-page address.")
    current_query = parse_qs(current.query)
    candidates = []
    for link in soup.select("a[href]"):
        href = urljoin(current_url, link["href"])
        target = urlparse(href)
        if (target.scheme != "https" or target.netloc != "www.screener.in"
                or target.path != urlparse(SCREENER_DEAL_URLS[deal_type]).path):
            continue
        query = parse_qs(target.query)
        for key in ("p", "page"):
            if key not in query or len(query[key]) != 1 or not query[key][0].isdigit():
                continue
            if any(query.get(name) != values for name, values in current_query.items()
                   if name not in ("p", "page")):
                continue
            number = int(query[key][0])
            current_number = int(current_query.get(key, ["1"])[0])
            if number > current_number:
                candidates.append((number, href))
    if candidates:
        return min(candidates)[1]
    return None


def rank_screener_deals(
    records: list[dict], limit: int = 40, *,
    rank_by: Literal["total", "buy", "sell"] = "total",
) -> pd.DataFrame:
    columns = {
        "total": "Total Value (₹ Cr)",
        "buy": "Buy Value (₹ Cr)",
        "sell": "Sell Value (₹ Cr)",
    }
    if rank_by not in columns:
        raise ValueError(f"Unsupported Screener deal ranking: {rank_by}")
    totals = {}
    for record in records:
        company = str(record["Company"]).strip()
        side = str(record["Side"]).strip().lower()
        value = record["Value"]
        if not company or side not in {"buy", "sell"}:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value < 0:
            continue
        row = totals.setdefault(company, {"Buy": 0.0, "Sell": 0.0, "Buy Deals": 0, "Sell Deals": 0})
        row[side.title()] += value
        row[f"{side.title()} Deals"] += 1

    ranked = [
        {
            "Company": company,
            "Buy Value (₹ Cr)": values["Buy"] / 10_000_000,
            "Sell Value (₹ Cr)": values["Sell"] / 10_000_000,
            "Total Value (₹ Cr)": (values["Buy"] + values["Sell"]) / 10_000_000,
            "Buy Deals": values["Buy Deals"],
            "Sell Deals": values["Sell Deals"],
        }
        for company, values in totals.items()
    ]
    metric = columns[rank_by]
    if rank_by != "total":
        ranked = [row for row in ranked if row[metric] > 0]
    ranked.sort(key=lambda row: (-row[metric], row["Company"]))
    result = pd.DataFrame(ranked[:limit])
    if result.empty:
        return pd.DataFrame(columns=DEAL_COLUMNS)
    result.insert(0, "Rank", range(1, len(result) + 1))
    return result[DEAL_COLUMNS]


def fetch_screener_deals(
    deal_type: str, email: str, password: str,
) -> ScreenerDealReport:
    if deal_type not in SCREENER_DEAL_URLS:
        raise ValueError(f"Unsupported Screener deal type: {deal_type}")
    if not email.strip() or not password:
        raise StockDataError("Enter your Screener email and password to load deals.")
    url = SCREENER_DEAL_URLS[deal_type]
    checked_at = datetime.now(ZoneInfo("Asia/Kolkata"))
    market_dates = _market_open_dates(
        get_price_history("^NSEI", period="1mo"), checked_at.date(),
    )
    start_date = market_dates[-1]
    end_date = checked_at.date() - timedelta(days=1)
    records = []
    warnings = []
    try:
        with requests.Session() as session:
            login_page = session.get(
                SCREENER_LOGIN_URL, headers=SCREENER_DEAL_HEADERS,
                timeout=20, allow_redirects=False,
            )
            login_page.raise_for_status()
            if login_page.status_code != 200:
                raise StockDataError("Screener login page redirected unexpectedly.")
            token = BeautifulSoup(login_page.text, "html.parser").select_one(
                'form[action="/login/"] input[name="csrfmiddlewaretoken"]'
            )
            if token is None or not token.get("value"):
                raise StockDataError("Screener login form is unavailable or has changed.")
            login_response = session.post(
                SCREENER_LOGIN_URL,
                data={
                    "username": email.strip(), "password": password,
                    "csrfmiddlewaretoken": token["value"],
                    "next": urlparse(url).path,
                },
                headers={**SCREENER_DEAL_HEADERS, "Referer": SCREENER_LOGIN_URL},
                timeout=20,
                allow_redirects=False,
            )
            login_response.raise_for_status()
            if login_response.status_code not in (302, 303):
                raise StockDataError(
                    "Screener sign-in failed. Check your email and password, or sign in "
                    "on Screener to check for additional verification."
                )
            page_url = url
            visited = set()
            previous_date = None
            while page_url:
                if page_url in visited or len(visited) >= 200:
                    raise StockDataError("Screener pagination did not finish safely.")
                visited.add(page_url)
                response = session.get(
                    page_url, headers=SCREENER_DEAL_HEADERS, timeout=20,
                )
                response.raise_for_status()
                final_path = urlparse(response.url).path.lower()
                if final_path.startswith(("/login/", "/register/")):
                    raise StockDataError(
                        "Screener did not grant access to deal details. Check your account and "
                        "any additional sign-in or access requirements on Screener."
                    )
                page_records = _table_records(response.text)
                for record in page_records:
                    if previous_date is not None and record["Date"] > previous_date:
                        raise StockDataError("Screener deals are not ordered by date.")
                    previous_date = record["Date"]
                    if start_date <= record["Date"] <= end_date:
                        records.append(record)
                if page_records and page_records[-1]["Date"] < start_date:
                    break
                page_url = _next_page(response.text, response.url, deal_type)
                if page_url is None and page_records:
                    warnings.append(
                        "Screener provided no further recognizable page before the start "
                        "of the requested period. Results may not include every deal."
                    )
    except requests.RequestException as exc:
        raise StockDataError(
            f"Could not sign in to Screener or load {deal_type} deals. Please try again."
        ) from exc

    stocks = rank_screener_deals(records)
    return ScreenerDealReport(
        stocks=stocks,
        deal_type=deal_type,
        source=url,
        checked_at=checked_at,
        warnings=warnings,
        records=records,
        market_dates=market_dates,
    )
