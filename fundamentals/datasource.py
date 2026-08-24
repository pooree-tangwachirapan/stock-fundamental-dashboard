"""
Data layer - every network call lives here.

Sources
    yfinance    financial statements, profile, holders, analyst estimates
    SEC EDGAR   CIK lookup, 10-K / DEF 14A filing links, SIC description

Every fetcher takes plain strings and returns picklable objects so that
``@st.cache_data`` can memoise them (a yfinance ``Ticker`` is not hashable).
Nothing here raises: on failure the caller gets ``None`` / an empty frame plus
a message in the returned payload, so the UI can degrade instead of crashing.
"""

from __future__ import annotations

import io
import re
import time
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

warnings.filterwarnings("ignore")

# Statements change quarterly, so a short TTL buys nothing and spends requests
# against Yahoo's per-IP limit. Prices are kept short.
TTL = 21600         # 6 hours - fundamentals only change quarterly
PRICE_TTL = 900     # 15 min  - prices move

DEFAULT_SEC_UA = "stock-fundamental-dashboard/1.0 (contact@example.com)"


def _sec_headers() -> dict:
    """SEC returns 403 unless the User-Agent carries a contact email.

    Override with ``SEC_USER_AGENT`` in ``.streamlit/secrets.toml`` to identify
    yourself properly - SEC rate-limits anonymous-looking traffic.
    """
    ua = DEFAULT_SEC_UA
    try:
        ua = st.secrets.get("SEC_USER_AGENT", DEFAULT_SEC_UA) or DEFAULT_SEC_UA
    except Exception:
        pass
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


def _neg_date(value: str):
    """Sort key that puts the newest date first within a group."""
    try:
        return tuple(-int(part) for part in str(value).split("-"))
    except (TypeError, ValueError):
        return (0,)


def sec_user_agent_status() -> dict:
    """Whether a custom SEC contact is configured - never the value itself.

    ``_sec_headers`` falls back to the built-in User-Agent whenever the secret
    is missing or the secrets file fails to parse, and that fallback is silent:
    a typo in the key name looks identical to a working deployment. This makes
    the difference visible. The value stays hidden because it holds an email
    address and this app is meant to be deployed publicly.
    """
    configured = False
    detail = "ยังไม่ได้ตั้งค่า — ใช้ค่าเริ่มต้นของโปรเจกต์"
    try:
        value = st.secrets.get("SEC_USER_AGENT", "")
        if value and str(value).strip() and str(value) != DEFAULT_SEC_UA:
            configured = True
            detail = "กำหนดเองจาก Secrets แล้ว"
            if "@" not in str(value):
                detail = "กำหนดเองแล้ว แต่ไม่มีอีเมลติดต่อ — SEC อาจตอบ 403"
    except Exception as exc:
        detail = f"อ่าน Secrets ไม่ได้ ({type(exc).__name__}) — ใช้ค่าเริ่มต้น"
    return {"custom": configured, "detail": detail}


def is_rate_limited(exc: BaseException) -> bool:
    """Yahoo's 429, however it surfaces."""
    if isinstance(exc, YFRateLimitError):
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return "ratelimit" in text or "too many requests" in text or "429" in text


def retry_on_rate_limit(fn, attempts: int = 3, base_delay: float = 1.5):
    """Back off and retry instead of failing the page on a transient 429.

    Yahoo rate-limits per IP, and a shared host like Streamlit Cloud reaches the
    limit far sooner than a home connection because every app on that IP counts
    against the same budget. The limit is usually a short burst, so a couple of
    backed-off retries clears it.
    """
    delay = base_delay
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if not is_rate_limited(exc) or attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2


def _df(obj) -> pd.DataFrame:
    """Coerce whatever yfinance handed back into a DataFrame."""
    if isinstance(obj, pd.DataFrame):
        return obj
    if obj is None:
        return pd.DataFrame()
    try:
        return pd.DataFrame(obj)
    except Exception:
        return pd.DataFrame()


# --------------------------------------------------------------
# yfinance
# --------------------------------------------------------------

@st.cache_data(ttl=TTL, show_spinner=False, persist="disk")
def get_info(ticker: str) -> dict:
    """Company profile + snapshot ratios. Empty dict means the ticker is bad.

    Failures deliberately propagate instead of being returned as a value:
    ``st.cache_data`` memoises return values but not exceptions, so swallowing a
    rate-limit error here would cache the failure for the full TTL and make the
    user's retry return the same error without touching the network again.
    """
    info = retry_on_rate_limit(lambda: yf.Ticker(ticker).info) or {}
    # yfinance returns a near-empty stub for unknown symbols
    if not info.get("longName") and not info.get("shortName"):
        return {}
    return info


@st.cache_data(ttl=TTL, show_spinner=False, persist="disk")
def get_statements(ticker: str) -> dict:
    """Annual + quarterly statements, newest period always in column 0."""
    out = {}
    try:
        t = yf.Ticker(ticker)
        pairs = {
            "income": "income_stmt",
            "balance": "balance_sheet",
            "cashflow": "cash_flow",
            "q_income": "quarterly_income_stmt",
            "q_balance": "quarterly_balance_sheet",
            "q_cashflow": "quarterly_cashflow",
        }
        for key, attr in pairs.items():
            df = _df(getattr(t, attr, None))
            if not df.empty:
                df = df.reindex(sorted(df.columns, reverse=True), axis=1)
            out[key] = df
    except Exception:
        pass
    for key in ("income", "balance", "cashflow", "q_income", "q_balance", "q_cashflow"):
        out.setdefault(key, pd.DataFrame())
    return out


@st.cache_data(ttl=PRICE_TTL, show_spinner=False)
def get_price_history(ticker: str, period: str = "5y") -> pd.DataFrame:
    try:
        df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=TTL, show_spinner=False, persist="disk")
def get_holders(ticker: str) -> dict:
    """Ownership tables. Any of these can legitimately come back empty."""
    out = {}
    t = yf.Ticker(ticker)
    # insider_roster_holders is deliberately absent: nothing renders it, and every
    # extra attribute is another request against a shared rate limit.
    for key in ("major_holders", "institutional_holders", "mutualfund_holders",
                "insider_transactions", "insider_purchases"):
        try:
            out[key] = _df(getattr(t, key, None))
        except Exception:
            out[key] = pd.DataFrame()
    return out


@st.cache_data(ttl=TTL, show_spinner=False, persist="disk")
def get_analyst(ticker: str) -> dict:
    """Price targets and forward estimates."""
    out = {"targets": {}, "earnings_estimate": pd.DataFrame(),
           "revenue_estimate": pd.DataFrame()}
    t = yf.Ticker(ticker)
    try:
        tgt = t.analyst_price_targets
        if isinstance(tgt, dict):
            out["targets"] = tgt
    except Exception:
        pass
    for key in ("earnings_estimate", "revenue_estimate"):
        try:
            out[key] = _df(getattr(t, key, None))
        except Exception:
            pass
    return out


@st.cache_data(ttl=TTL, show_spinner=False)
def get_news(ticker: str, limit: int = 8) -> list:
    """Recent headlines, flattened out of the nested yfinance content payload."""
    rows = []
    try:
        for item in (yf.Ticker(ticker).news or [])[:limit]:
            content = item.get("content", item) if isinstance(item, dict) else {}
            title = content.get("title") or item.get("title")
            if not title:
                continue
            url = ""
            for node_key in ("canonicalUrl", "clickThroughUrl"):
                node = content.get(node_key)
                if isinstance(node, dict) and node.get("url"):
                    url = node["url"]
                    break
            provider = content.get("provider")
            rows.append({
                "title": title,
                "publisher": provider.get("displayName", "") if isinstance(provider, dict) else "",
                "url": url,
                "date": str(content.get("pubDate", ""))[:10],
            })
    except Exception:
        pass
    return rows


@st.cache_data(ttl=PRICE_TTL, show_spinner=False)
def get_risk_free_rate() -> float:
    """US 10-year yield (^TNX quotes in percent). Falls back to a sane default."""
    try:
        px = yf.Ticker("^TNX").fast_info.get("lastPrice")
        if px and 0 < float(px) < 25:
            return round(float(px) / 100.0, 5)
    except Exception:
        pass
    return 0.042


# --------------------------------------------------------------
# SEC EDGAR
# --------------------------------------------------------------

@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def get_sec_ticker_map() -> dict:
    """{TICKER: {cik, title}} for every SEC registrant - powers autocomplete."""
    try:
        r = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers=_sec_headers(), timeout=20)
        r.raise_for_status()
        return {
            row["ticker"].upper(): {"cik": str(row["cik_str"]).zfill(10), "title": row["title"]}
            for row in r.json().values()
        }
    except Exception:
        return {}


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def get_sec_profile(ticker: str) -> dict:
    """SIC description, exchange listing and links to the filings that matter."""
    blank = {"available": False, "filings": [], "sic": "", "name": "", "cik": ""}
    entry = get_sec_ticker_map().get(ticker.upper())
    if not entry:
        return blank
    cik = entry["cik"]
    try:
        r = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json",
                         headers=_sec_headers(), timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return blank

    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    descriptions = recent.get("primaryDocDescription", [""] * len(forms))
    caps = {"10-K": 3, "DEF 14A": 3, "10-Q": 2, "8-K": 2}
    seen = {}
    filings = []
    for i, form in enumerate(forms):
        if form not in caps or seen.get(form, 0) >= caps[form]:
            continue
        seen[form] = seen.get(form, 0) + 1
        acc = recent["accessionNumber"][i].replace("-", "")
        filings.append({
            "form": form,
            "date": recent["filingDate"][i],
            "description": descriptions[i] if i < len(descriptions) else "",
            "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{recent['primaryDocument'][i]}",
        })
        if len(filings) >= 10:
            break
    priority = {"10-K": 0, "DEF 14A": 1, "10-Q": 2, "8-K": 3}
    filings.sort(key=lambda f: (priority.get(f["form"], 9), _neg_date(f["date"])))

    return {
        "available": True,
        "cik": cik,
        "name": data.get("name", ""),
        "sic": data.get("sicDescription", ""),
        "exchanges": data.get("exchanges", []),
        "state": data.get("stateOfIncorporation", ""),
        "fiscal_year_end": data.get("fiscalYearEnd", ""),
        "filings": filings,
        "edgar_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=10-K&dateb=&owner=include&count=40",
    }


# --------------------------------------------------------------
# Bundle
# --------------------------------------------------------------

def load_all(ticker: str) -> dict:
    """One call for the UI; each piece degrades independently of the others."""
    ticker = ticker.upper().strip()
    try:
        info = get_info(ticker)
    except Exception as exc:
        return {"ok": False, "ticker": ticker, "info": {},
                "error": f"{type(exc).__name__}: {exc}",
                "rate_limited": is_rate_limited(exc)}
    if not info:
        return {"ok": False, "ticker": ticker, "info": {},
                "error": "ไม่พบข้อมูลของ ticker นี้", "rate_limited": False}
    return {
        "ok": True,
        "ticker": ticker,
        "info": info,
        "statements": get_statements(ticker),
        "prices": get_price_history(ticker, "5y"),
        "holders": get_holders(ticker),
        "analyst": get_analyst(ticker),
        "earnings": get_earnings(ticker),
        "sec": get_sec_profile(ticker),
        "news": get_news(ticker),
        "risk_free": get_risk_free_rate(),
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


# --------------------------------------------------------------
# Earnings calendar and estimate revisions
# --------------------------------------------------------------

@st.cache_data(ttl=TTL, show_spinner=False, persist="disk")
def get_earnings(ticker: str) -> dict:
    """Next report date, consensus for that quarter, and estimate revisions.

    ``Ticker.earnings_dates`` is deliberately not used - it needs lxml, which is
    not a dependency here, and ``calendar`` carries the same next-report data.
    """
    out = {"calendar": {}, "history": pd.DataFrame(), "eps_trend": pd.DataFrame(),
           "eps_revisions": pd.DataFrame()}
    t = yf.Ticker(ticker)
    try:
        cal = t.calendar
        if isinstance(cal, dict):
            out["calendar"] = {k: v for k, v in cal.items()}
    except Exception:
        pass
    for key in ("earnings_history", "eps_trend", "eps_revisions"):
        try:
            out["history" if key == "earnings_history" else key] = _df(getattr(t, key, None))
        except Exception:
            pass
    return out


# --------------------------------------------------------------
# Macro backdrop
# --------------------------------------------------------------

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


@st.cache_data(ttl=3600, show_spinner=False)
def _fred_series(series_id: str) -> pd.Series:
    """FRED's CSV endpoint needs no API key. Missing days are marked '.'."""
    try:
        r = requests.get(FRED_CSV.format(series_id), timeout=25)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        date_col, value_col = df.columns[0], df.columns[1]
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        df = df.dropna(subset=[value_col])
        return pd.Series(df[value_col].values,
                         index=pd.to_datetime(df[date_col]), name=series_id)
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(ttl=900, show_spinner=False)
def _yahoo_quote(symbol: str) -> dict:
    """Last close plus the previous one, for a day-over-day change."""
    try:
        hist = yf.Ticker(symbol).history(period="10d")
        closes = hist["Close"].dropna()
        if closes.empty:
            return {}
        last = float(closes.iloc[-1])
        prev = float(closes.iloc[-2]) if len(closes) >= 2 else None
        return {"value": last, "prev": prev,
                "change": (last - prev) if prev is not None else None,
                "pct_change": ((last / prev - 1) if prev else None)}
    except Exception:
        return {}


@st.cache_data(ttl=900, show_spinner=False)
def get_macro() -> dict:
    """The backdrop every valuation sits on: inflation, rates, oil, the dollar."""
    rows = []

    cpi = _fred_series("CPIAUCSL")
    if len(cpi) > 13:
        yoy = float(cpi.iloc[-1] / cpi.iloc[-13] - 1)
        prev_yoy = float(cpi.iloc[-2] / cpi.iloc[-14] - 1)
        rows.append({"key": "cpi", "label": "เงินเฟ้อ CPI (YoY)", "value": yoy * 100,
                     "unit": "%", "change": (yoy - prev_yoy) * 100,
                     "asof": cpi.index[-1].strftime("%b %Y"), "source": "FRED",
                     "hint": "เงินเฟ้อสูง = เฟดมีเหตุคงดอกเบี้ยสูง = คิดลดหนักขึ้น มูลค่าหุ้นลด"})

    breakeven = _fred_series("T10YIE")
    if not breakeven.empty:
        last = float(breakeven.iloc[-1])
        prev = float(breakeven.iloc[-2]) if len(breakeven) > 1 else None
        rows.append({"key": "breakeven", "label": "เงินเฟ้อคาดการณ์ 10 ปี", "value": last,
                     "unit": "%", "change": (last - prev) if prev is not None else None,
                     "asof": breakeven.index[-1].strftime("%d %b %Y"), "source": "FRED",
                     "hint": "ตลาดพันธบัตรคาดเงินเฟ้อเฉลี่ยอีก 10 ปีข้างหน้าเท่านี้"})

    for series_id, label, hint in (
        ("DGS3", "Bond Yield 3 ปี", "สะท้อนดอกเบี้ยนโยบายที่ตลาดคาดในระยะ 2–3 ปี"),
        ("DGS30", "Bond Yield 30 ปี", "ต้นทุนเงินระยะยาว — ฐานของ WACC และตัวคูณมูลค่าหุ้น"),
    ):
        series = _fred_series(series_id)
        if series.empty:
            continue
        last = float(series.iloc[-1])
        prev = float(series.iloc[-2]) if len(series) > 1 else None
        rows.append({"key": series_id.lower(), "label": label, "value": last, "unit": "%",
                     "change": (last - prev) if prev is not None else None,
                     "asof": series.index[-1].strftime("%d %b %Y"), "source": "FRED", "hint": hint})

    for symbol, label, unit, hint in (
        ("^TNX", "Bond Yield 10 ปี", "%", "อัตราปลอดความเสี่ยงที่ใช้ใน DCF ของแดชบอร์ดนี้"),
        ("CL=F", "น้ำมัน WTI", "USD", "ต้นทุนพลังงาน — กระทบเงินเฟ้อและมาร์จิ้นภาคการผลิต"),
        ("DX-Y.NYB", "ดัชนีดอลลาร์ (DXY)", "", "ดอลลาร์แข็ง = รายได้ต่างประเทศของบริษัทสหรัฐแปลงกลับได้น้อยลง"),
    ):
        quote = _yahoo_quote(symbol)
        if not quote:
            continue
        rows.append({"key": symbol, "label": label, "value": quote["value"], "unit": unit,
                     "change": quote.get("change"), "pct_change": quote.get("pct_change"),
                     "asof": "ล่าสุด", "source": "Yahoo", "hint": hint})

    order = ["cpi", "breakeven", "dgs3", "^TNX", "dgs30", "CL=F", "DX-Y.NYB"]
    rows.sort(key=lambda r: order.index(r["key"]) if r["key"] in order else 99)
    return {"rows": rows, "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M")}


# --------------------------------------------------------------
# Form 4 - the only place real institutional transaction prices exist
# --------------------------------------------------------------

FTS_URL = "https://efts.sec.gov/LATEST/search-index"
CORP_SUFFIXES = re.compile(
    r"\b(INC|INCORPORATED|LLC|L\.?L\.?C|LP|L\.?P|CORP|CORPORATION|CO|COMPANY|THE|LTD|"
    r"PLC|TRUST|GROUP|HOLDINGS?|MANAGEMENT|CAPITAL|ADVISORS?|PARTNERS?|NA|N\.?A)\b")

TEN_PERCENT_THRESHOLD = 0.10


def form4_query_name(holder: str) -> str:
    """'Berkshire Hathaway, Inc' -> 'BERKSHIRE HATHAWAY' for full-text search."""
    cleaned = CORP_SUFFIXES.sub(" ", re.sub(r"[.,&/]", " ", holder.upper()))
    words = [w for w in cleaned.split() if len(w) > 1]
    return " ".join(words[:3])


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def _fts_form4(issuer_cik: str, holder_query: str, limit: int = 40) -> list:
    """Form 4 filings for ONE issuer that mention this holder.

    Scoping the search to the issuer's CIK avoids resolving a holder name to a
    CIK by guessing - matching the wrong BlackRock entity would attach real
    prices to the wrong institution.
    """
    if not holder_query:
        return []
    try:
        r = requests.get(FTS_URL, headers={**_sec_headers(), "Accept": "application/json"},
                         params={"q": f'"{holder_query}"', "forms": "4", "ciks": issuer_cik},
                         timeout=30)
        r.raise_for_status()
        hits = r.json().get("hits", {}).get("hits", [])
    except Exception:
        return []

    rows = []
    for hit in hits[:limit]:
        source = hit.get("_source", {})
        ident = hit.get("_id", "")
        if ":" not in ident:
            continue
        accession, document = ident.split(":", 1)
        rows.append({
            "accession": accession,
            "document": document,
            "date": source.get("file_date"),
            "display_names": source.get("display_names", []),
        })
    rows.sort(key=lambda r: r["date"] or "", reverse=True)
    return rows


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def _parse_form4(issuer_cik: str, accession: str, document: str) -> dict:
    """Owners, their relationship flags, and every non-derivative transaction."""
    url = (f"https://www.sec.gov/Archives/edgar/data/{int(issuer_cik)}/"
           f"{accession.replace('-', '')}/{document}")
    try:
        text = requests.get(url, headers=_sec_headers(), timeout=25).text
        root = ET.fromstring(text)
    except Exception:
        return {"owners": [], "transactions": [], "url": url}

    owners = []
    for owner in root.findall(".//reportingOwner"):
        relationship = owner.find("./reportingOwnerRelationship")
        flags = {c.tag: (c.text or "").strip() for c in relationship} if relationship is not None else {}
        owners.append({
            "name": (owner.findtext("./reportingOwnerId/rptOwnerName") or "").strip(),
            "cik": (owner.findtext("./reportingOwnerId/rptOwnerCik") or "").strip(),
            "ten_percent": flags.get("isTenPercentOwner") in ("1", "true"),
            "officer": flags.get("isOfficer") in ("1", "true"),
            "director": flags.get("isDirector") in ("1", "true"),
        })

    transactions = []
    for tx in root.findall(".//nonDerivativeTransaction"):
        def val(path):
            return tx.findtext(path)
        try:
            shares = float(val("./transactionAmounts/transactionShares/value") or "nan")
            price = float(val("./transactionAmounts/transactionPricePerShare/value") or "nan")
        except (TypeError, ValueError):
            continue
        transactions.append({
            "date": val("./transactionDate/value"),
            "code": (val("./transactionCoding/transactionCode") or "").strip(),
            "acquired_disposed": (val("./transactionAmounts/transactionAcquiredDisposedCode/value") or "").strip(),
            "shares": shares,
            "price": price,
            "security": (root.findtext(".//securityTitle/value") or "").strip(),
        })
    return {"owners": owners, "transactions": transactions, "url": url}


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def get_institutional_form4(ticker: str, holders: tuple, max_filings: int = 30) -> dict:
    """Real transaction prices for institutions that crossed 10% ownership.

    Only holders above 10% file Form 4, and only Form 4 carries a per-share
    price - 13F reports quarter-end share counts and market values and nothing
    else. So this returns actual prices where they exist and says plainly when
    they do not, rather than estimating and presenting the estimate as fact.

    ``holders`` is a tuple of names so the result stays cacheable.
    """
    profile = get_sec_profile(ticker)
    if not profile.get("available"):
        return {"available": False, "reason": "ไม่พบบริษัทนี้ใน SEC EDGAR", "holders": []}
    if not holders:
        return {"available": False, "holders": [],
                "reason": "ไม่มีสถาบันใดถือเกิน 10% — กฎ SEC บังคับให้ยื่น Form 4 "
                          "(ซึ่งเป็นที่เดียวที่มีราคาซื้อขายจริง) เฉพาะผู้ถือเกิน 10% เท่านั้น"}

    issuer_cik = profile["cik"]
    results, filings_read = [], 0
    for holder in holders:
        query = form4_query_name(holder)
        hits = _fts_form4(issuer_cik, query, max_filings)
        transactions, matched_owner = [], None
        seen = set()
        for hit in hits:
            if filings_read >= max_filings:
                break
            parsed = _parse_form4(issuer_cik, hit["accession"], hit["document"])
            filings_read += 1
            entity = next((o for o in parsed["owners"]
                           if o["ten_percent"] and not (o["officer"] or o["director"])
                           and query.split()[0] in o["name"].upper()), None)
            if entity is None:
                continue
            matched_owner = matched_owner or entity
            for tx in parsed["transactions"]:
                # Amendments restate earlier rows; drop exact repeats.
                key = (tx["date"], tx["shares"], tx["price"], tx["code"])
                if key in seen:
                    continue
                seen.add(key)
                transactions.append({**tx, "filing_date": hit["date"], "url": parsed["url"]})
        if matched_owner and transactions:
            transactions.sort(key=lambda t: t["date"] or "", reverse=True)
            results.append({"holder": holder, "owner": matched_owner, "transactions": transactions})

    if not results:
        return {"available": False, "holders": [], "filings_read": filings_read,
                "reason": "มีผู้ถือเกิน 10% แต่ไม่พบรายการซื้อขายใน Form 4 "
                          "(อาจถือมานานโดยไม่ได้ซื้อขายเพิ่ม หรือรายการเก่ากว่าที่ระบบค้นหาครอบคลุม)"}
    return {"available": True, "holders": results, "filings_read": filings_read,
            "issuer_cik": issuer_cik}
