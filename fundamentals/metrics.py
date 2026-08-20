"""
Ratio and growth maths.

Every reader goes through :func:`pick`, which returns ``None`` when a line item
is absent rather than raising or silently producing ``NaN``. That matters: banks
report no ``Current Assets`` / ``EBIT`` at all, and a ratio built on a missing
denominator looks perfectly plausible on screen while being nonsense.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Line-item aliases. yfinance normalises most names but not all issuers agree.
REVENUE = ["Total Revenue", "Operating Revenue"]
COGS = ["Cost Of Revenue", "Reconciled Cost Of Revenue"]
GROSS = ["Gross Profit"]
OP_INCOME = ["Operating Income", "Total Operating Income As Reported"]
EBIT_ROWS = ["EBIT", "Operating Income"]
EBITDA_ROWS = ["EBITDA", "Normalized EBITDA"]
NET_INCOME = ["Net Income", "Net Income Common Stockholders",
              "Net Income Including Noncontrolling Interests"]
PRETAX = ["Pretax Income"]
TAX = ["Tax Provision"]
INTEREST = ["Interest Expense", "Interest Expense Non Operating"]
DA = ["Depreciation And Amortization", "Depreciation Amortization Depletion",
      "Reconciled Depreciation"]
SGA = ["Selling General And Administration"]
RND = ["Research And Development"]
DILUTED_SHARES = ["Diluted Average Shares", "Basic Average Shares"]
DILUTED_EPS = ["Diluted EPS", "Basic EPS"]

TOTAL_ASSETS = ["Total Assets"]
CURRENT_ASSETS = ["Current Assets"]
CURRENT_LIAB = ["Current Liabilities"]
INVENTORY = ["Inventory"]
RECEIVABLES = ["Accounts Receivable", "Receivables"]
CASH = ["Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
        "Cash And Cash Equivalents And Short Term Investments"]
TOTAL_DEBT = ["Total Debt"]
NET_DEBT = ["Net Debt"]
LONG_DEBT = ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"]
SHORT_DEBT = ["Current Debt", "Current Debt And Capital Lease Obligation"]
EQUITY = ["Stockholders Equity", "Common Stock Equity",
          "Total Equity Gross Minority Interest"]
TOTAL_LIAB = ["Total Liabilities Net Minority Interest"]
RETAINED = ["Retained Earnings"]
WORKING_CAP = ["Working Capital"]
INVESTED_CAP = ["Invested Capital"]
NET_PPE = ["Net PPE"]
SHARES_ISSUED = ["Ordinary Shares Number", "Share Issued"]
SECURITIES = ["Available For Sale Securities", "Other Short Term Investments"]

OCF = ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]
CAPEX = ["Capital Expenditure", "Purchase Of PPE"]
FCF = ["Free Cash Flow"]
DIVIDENDS_PAID = ["Cash Dividends Paid", "Common Stock Dividend Paid"]
BUYBACKS = ["Repurchase Of Capital Stock", "Common Stock Payments"]


# --------------------------------------------------------------
# Safe readers
# --------------------------------------------------------------

def pick(df: pd.DataFrame, rows, col: int = 0):
    """First present alias at period ``col``. ``None`` when nothing is there."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    if col >= len(df.columns):
        return None
    if isinstance(rows, str):
        rows = [rows]
    for row in rows:
        if row in df.index:
            try:
                val = df.loc[row].iloc[col]
            except Exception:
                continue
            if val is None:
                continue
            try:
                val = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isnan(val):
                return val
    return None


def row_series(df: pd.DataFrame, rows) -> pd.Series:
    """Full history for a line item, oldest to newest. Empty Series if absent."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype=float)
    if isinstance(rows, str):
        rows = [rows]
    for row in rows:
        if row in df.index:
            s = pd.to_numeric(df.loc[row], errors="coerce").dropna()
            if not s.empty:
                return s.iloc[::-1]  # statements arrive newest-first
    return pd.Series(dtype=float)


def ttm(df_q: pd.DataFrame, rows):
    """Trailing twelve months = sum of the last four quarters (flow items only)."""
    s = row_series(df_q, rows)
    if len(s) < 4:
        return None
    return float(s.iloc[-4:].sum())


def div(a, b):
    """Guarded division - ``None`` in, ``None`` out; zero denominator, ``None``."""
    if a is None or b is None:
        return None
    try:
        if b == 0:
            return None
        return float(a) / float(b)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def cagr(series: pd.Series):
    """Compound annual growth. ``None`` if the start value is <= 0 (undefined)."""
    s = series.dropna()
    if len(s) < 2:
        return None
    begin, end = float(s.iloc[0]), float(s.iloc[-1])
    years = len(s) - 1
    if begin <= 0 or end <= 0 or years <= 0:
        return None
    return (end / begin) ** (1.0 / years) - 1.0


def yoy(series: pd.Series) -> pd.Series:
    s = series.dropna()
    if len(s) < 2:
        return pd.Series(dtype=float)
    return s.pct_change().dropna()


# --------------------------------------------------------------
# Derived line items
# --------------------------------------------------------------

def get_ebit(inc: pd.DataFrame, col: int = 0):
    val = pick(inc, EBIT_ROWS, col)
    if val is not None:
        return val
    pretax, interest = pick(inc, PRETAX, col), pick(inc, INTEREST, col)
    if pretax is not None and interest is not None:
        return pretax + interest
    return None


def get_ebitda(inc: pd.DataFrame, cf: pd.DataFrame, col: int = 0):
    val = pick(inc, EBITDA_ROWS, col)
    if val is not None:
        return val
    ebit = get_ebit(inc, col)
    da = pick(inc, DA, col) or pick(cf, DA, col)
    if ebit is not None and da is not None:
        return ebit + da
    return None


def get_cash(bs: pd.DataFrame, col: int = 0):
    return pick(bs, CASH, col)


def get_net_debt(bs: pd.DataFrame, col: int = 0):
    val = pick(bs, NET_DEBT, col)
    if val is not None:
        return val
    debt, cash = pick(bs, TOTAL_DEBT, col), get_cash(bs, col)
    if debt is not None:
        return debt - (cash or 0.0)
    return None


def get_fcf(cf: pd.DataFrame, col: int = 0):
    val = pick(cf, FCF, col)
    if val is not None:
        return val
    ocf, capex = pick(cf, OCF, col), pick(cf, CAPEX, col)
    if ocf is not None and capex is not None:
        return ocf + capex  # capex is already negative in yfinance
    return None


def tax_rate(inc: pd.DataFrame, col: int = 0, default: float = 0.21) -> float:
    """Effective rate, clamped - loss-makers produce absurd or negative rates."""
    tax, pretax = pick(inc, TAX, col), pick(inc, PRETAX, col)
    rate = div(tax, pretax)
    if rate is None or not (0.0 <= rate <= 0.45):
        return default
    return rate


# --------------------------------------------------------------
# Applicability - which models make sense for this business
# --------------------------------------------------------------

FINANCIAL_SECTORS = {"Financial Services", "Financials"}
FINANCIAL_WORDS = ("bank", "insurance", "capital markets", "asset management",
                   "mortgage", "credit services", "financial")


def is_financial(info: dict, stmts: dict) -> bool:
    """Banks/insurers: no working capital, no meaningful FCF, EBIT undefined.

    Detected by sector AND by structure, because the sector label alone misses
    conglomerates that report like a bank.
    """
    sector = (info.get("sector") or "").strip()
    industry = (info.get("industry") or "").lower()
    if sector in FINANCIAL_SECTORS:
        return True
    if any(word in industry for word in FINANCIAL_WORDS):
        return True
    bs = stmts.get("balance", pd.DataFrame())
    if not bs.empty and pick(bs, CURRENT_ASSETS) is None and pick(bs, TOTAL_ASSETS) is not None:
        return True
    return False


FUND_TYPES = {"ETF", "MUTUALFUND", "INDEX", "CURRENCY", "CRYPTOCURRENCY", "FUTURE"}
REIT_WORDS = ("reit", "real estate investment trust")


def is_fund(info: dict) -> bool:
    """ETFs and funds file no financial statements - none of this applies."""
    return (info.get("quoteType") or "").upper() in FUND_TYPES


def is_reit(info: dict) -> bool:
    """REITs buy property through investing activities, so reported free cash
    flow ignores their real capital spending and overstates distributable cash.
    """
    sector = (info.get("sector") or "").strip()
    industry = (info.get("industry") or "").lower()
    long_name = (info.get("longName") or "").lower()
    if sector == "Real Estate" and any(w in industry for w in REIT_WORDS):
        return True
    return any(w in long_name for w in REIT_WORDS) or "reit" in industry


def applicability(info: dict, stmts: dict) -> dict:
    """Flags the UI uses to hide models instead of printing garbage."""
    inc = stmts.get("income", pd.DataFrame())
    bs = stmts.get("balance", pd.DataFrame())
    cf = stmts.get("cashflow", pd.DataFrame())
    fund = is_fund(info)
    financial = (not fund) and is_financial(info, stmts)
    reit = (not fund) and is_reit(info)
    fcf = Basis(stmts).fcf()
    if fcf is None:
        fcf = get_fcf(cf)
    return {
        "is_fund": fund,
        "is_reit": reit,
        "is_financial": financial,
        "has_working_capital": pick(bs, CURRENT_ASSETS) is not None and pick(bs, CURRENT_LIAB) is not None,
        "has_ebit": get_ebit(inc) is not None,
        "fcf": fcf,
        "fcf_positive": fcf is not None and fcf > 0,
        # A DCF on bank cash flow, or on a negative base FCF, is meaningless.
        "dcf_standard": (not financial) and (not fund) and fcf is not None and fcf > 0,
        "altman": not (financial or fund),
        "years_of_data": len(inc.columns) if not inc.empty else 0,
    }


# --------------------------------------------------------------
# Ratio blocks
# --------------------------------------------------------------

def liquidity(stmts: dict, basis: "Basis | None" = None) -> dict:
    b = basis or Basis(stmts)
    ca, cl = b.bal(CURRENT_ASSETS), b.bal(CURRENT_LIAB)
    inv = b.bal(INVENTORY) or 0.0
    cash = b.bal(CASH)
    return {
        "current_ratio": div(ca, cl),
        "quick_ratio": div((ca - inv) if ca is not None else None, cl),
        "cash_ratio": div(cash, cl),
        "working_capital": b.bal(WORKING_CAP) or (ca - cl if None not in (ca, cl) else None),
        "basis": b.balance_label,
    }


def leverage(info: dict, stmts: dict, basis: "Basis | None" = None) -> dict:
    b = basis or Basis(stmts)
    debt = b.bal(TOTAL_DEBT)
    equity = b.bal(EQUITY)
    assets = b.bal(TOTAL_ASSETS)
    ebitda = b.ebitda()
    ebit = b.ebit()
    interest = b.flow(INTEREST)
    fcf = b.fcf()
    net_debt = b.net_debt()
    return {
        "total_debt": debt,
        "net_debt": net_debt,
        "cash": b.bal(CASH),
        "short_term_debt": b.bal(SHORT_DEBT),
        "long_term_debt": b.bal(LONG_DEBT),
        "debt_to_equity": div(debt, equity),
        "debt_to_assets": div(debt, assets),
        "net_debt_to_ebitda": div(net_debt, ebitda),
        "interest_coverage": div(ebit, interest),
        "debt_to_fcf": div(debt, fcf) if (fcf or 0) > 0 else None,
        "equity_to_assets": div(equity, assets),
        "basis": b.balance_label,
    }


def profitability(info: dict, stmts: dict, basis: "Basis | None" = None) -> dict:
    b = basis or Basis(stmts)
    rev = b.flow(REVENUE)
    ni = b.flow(NET_INCOME)
    ebit = b.ebit()
    # Average balances: profit is earned across the period, so the denominator
    # should span it too. Using only the closing balance overstates returns for
    # a company that grew its equity during the year.
    equity = b.bal_avg(EQUITY)
    assets = b.bal_avg(TOTAL_ASSETS)
    invested = b.bal_avg(INVESTED_CAP)
    if invested is None:
        debt, eq = b.bal_avg(TOTAL_DEBT), b.bal_avg(EQUITY)
        invested = (debt or 0) + eq if eq is not None else None
    nopat = ebit * (1 - b.tax_rate()) if ebit is not None else None
    fcf = b.fcf()
    return {
        "revenue": rev,
        "gross_margin": div(b.flow(GROSS), rev),
        "operating_margin": div(b.flow(OP_INCOME), rev),
        "net_margin": div(ni, rev),
        "fcf_margin": div(fcf, rev),
        "roe": div(ni, equity),
        "roa": div(ni, assets),
        "roic": div(nopat, invested),
        "nopat": nopat,
        "net_income": ni,
        "fcf": fcf,
        "ocf": b.flow(OCF, "cashflow"),
        # >1 means reported profit is backed by cash; <1 means it is accruals.
        "fcf_to_net_income": div(fcf, ni) if (ni or 0) > 0 else None,
        "eps_diluted": pick(b.inc, DILUTED_EPS),
        "eps_ttm": info.get("trailingEps"),
        "basis": b.flow_label,
    }


def dupont(stmts: dict, basis: "Basis | None" = None) -> dict:
    """ROE = net margin x asset turnover x equity multiplier."""
    b = basis or Basis(stmts)
    rev, ni = b.flow(REVENUE), b.flow(NET_INCOME)
    assets, equity = b.bal_avg(TOTAL_ASSETS), b.bal_avg(EQUITY)
    net_margin = div(ni, rev)
    turnover = div(rev, assets)
    multiplier = div(assets, equity)
    roe = None
    if None not in (net_margin, turnover, multiplier):
        roe = net_margin * turnover * multiplier
    return {"net_margin": net_margin, "asset_turnover": turnover,
            "equity_multiplier": multiplier, "roe": roe, "basis": b.flow_label}


def growth(stmts: dict) -> dict:
    """Multi-year CAGRs plus the latest year-over-year move."""
    inc = stmts.get("income", pd.DataFrame())
    cf = stmts.get("cashflow", pd.DataFrame())
    rev_s = row_series(inc, REVENUE)
    ni_s = row_series(inc, NET_INCOME)
    eps_s = row_series(inc, DILUTED_EPS)
    fcf_s = row_series(cf, FCF)
    ocf_s = row_series(cf, OCF)
    out = {
        "revenue_cagr": cagr(rev_s),
        "net_income_cagr": cagr(ni_s),
        "eps_cagr": cagr(eps_s),
        "fcf_cagr": cagr(fcf_s if not fcf_s.empty else ocf_s),
        "years": max(len(rev_s) - 1, 0),
        "revenue_series": rev_s,
        "net_income_series": ni_s,
        "fcf_series": fcf_s,
    }
    rev_yoy = yoy(rev_s)
    out["revenue_yoy"] = float(rev_yoy.iloc[-1]) if not rev_yoy.empty else None
    ni_yoy = yoy(ni_s)
    out["net_income_yoy"] = float(ni_yoy.iloc[-1]) if not ni_yoy.empty else None
    return out


def dividend_yield(info: dict, price) -> float | None:
    """yfinance has shipped this as both a fraction and a percent - normalise."""
    rate = info.get("trailingAnnualDividendRate") or info.get("dividendRate")
    if rate and price:
        return float(rate) / float(price)
    dy = info.get("dividendYield")
    if dy is None:
        return None
    dy = float(dy)
    return dy / 100.0 if dy > 1.0 else dy


def shareholder_yield(info: dict, stmts: dict, market_cap, basis: "Basis | None" = None) -> dict:
    """Dividends + net buybacks as a share of market cap - total cash returned."""
    b = basis or Basis(stmts)
    divs = b.flow(DIVIDENDS_PAID, "cashflow")
    buybacks = b.flow(BUYBACKS, "cashflow")
    div_amt = abs(divs) if divs is not None else None
    bb_amt = abs(buybacks) if buybacks is not None else None
    total = (div_amt or 0) + (bb_amt or 0) if (div_amt is not None or bb_amt is not None) else None
    return {
        "dividends_paid": div_amt,
        "buybacks": bb_amt,
        "dividend_yield": div(div_amt, market_cap),
        "buyback_yield": div(bb_amt, market_cap),
        "shareholder_yield": div(total, market_cap),
        "payout_ratio": info.get("payoutRatio"),
    }


def valuation_snapshot(info: dict, stmts: dict, basis: "Basis | None" = None) -> dict:
    b = basis or Basis(stmts)
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    mcap = info.get("marketCap")
    ev = info.get("enterpriseValue")
    if ev is None and mcap is not None:
        nd = b.net_debt()
        ev = mcap + nd if nd is not None else None
    ebitda = b.ebitda()
    fcf = b.fcf()
    ni = b.flow(NET_INCOME)
    rev = b.flow(REVENUE)
    return {
        "price": price,
        "market_cap": mcap,
        "enterprise_value": ev,
        "pe_trailing": info.get("trailingPE"),
        "pe_forward": info.get("forwardPE"),
        "pb": info.get("priceToBook"),
        "ps": div(mcap, rev),
        "peg": info.get("trailingPegRatio"),
        "ev_ebitda": div(ev, ebitda),
        "ev_sales": div(ev, rev),
        "ev_fcf": div(ev, fcf) if (fcf or 0) > 0 else None,
        "fcf_yield": div(fcf, mcap) if (fcf or 0) > 0 else None,
        "earnings_yield": div(ni, mcap) if (ni or 0) > 0 else None,
        "dividend_yield": dividend_yield(info, price),
        "beta": info.get("beta"),
        "shares_out": info.get("sharesOutstanding"),
        "book_value_ps": info.get("bookValue"),
        "basis": b.flow_label,
    }


# --------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------

def history_table(stmts: dict) -> pd.DataFrame:
    """Key P&L / cash-flow lines by fiscal year, oldest column first."""
    inc = stmts.get("income", pd.DataFrame())
    cf = stmts.get("cashflow", pd.DataFrame())
    bs = stmts.get("balance", pd.DataFrame())
    if inc.empty:
        return pd.DataFrame()
    years = [c.strftime("%Y") if hasattr(c, "strftime") else str(c) for c in inc.columns][::-1]
    rows = {
        "Revenue": row_series(inc, REVENUE),
        "Gross Profit": row_series(inc, GROSS),
        "Operating Income": row_series(inc, OP_INCOME),
        "Net Income": row_series(inc, NET_INCOME),
        "Diluted EPS": row_series(inc, DILUTED_EPS),
        "Operating Cash Flow": row_series(cf, OCF),
        "Capital Expenditure": row_series(cf, CAPEX),
        "Free Cash Flow": row_series(cf, FCF),
        "Total Assets": row_series(bs, TOTAL_ASSETS),
        "Total Debt": row_series(bs, TOTAL_DEBT),
        "Stockholders Equity": row_series(bs, EQUITY),
    }
    data = {}
    for label, series in rows.items():
        if series.empty:
            continue
        vals = list(series.values)
        # pad on the left when a line has fewer periods than the income statement
        vals = [None] * (len(years) - len(vals)) + vals[-len(years):]
        data[label] = vals
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data, index=years).T


def margin_history(stmts: dict) -> pd.DataFrame:
    """Margin percentages per year - the shape of the trend is what matters."""
    inc = stmts.get("income", pd.DataFrame())
    cf = stmts.get("cashflow", pd.DataFrame())
    if inc.empty:
        return pd.DataFrame()
    rev = row_series(inc, REVENUE)
    if rev.empty:
        return pd.DataFrame()
    idx = [c.strftime("%Y") if hasattr(c, "strftime") else str(c) for c in rev.index]
    out = pd.DataFrame(index=idx)

    def _align(series):
        if series.empty:
            return None
        s = series.reindex(rev.index)
        return (s / rev * 100).values

    for label, rows in (("Gross %", GROSS), ("Operating %", OP_INCOME),
                        ("Net %", NET_INCOME)):
        vals = _align(row_series(inc, rows))
        if vals is not None:
            out[label] = vals
    fcf_vals = _align(row_series(cf, FCF))
    if fcf_vals is not None:
        out["FCF %"] = fcf_vals
    return out.dropna(how="all")


def share_count_history(stmts: dict) -> pd.Series:
    """Diluted share count over time - dilution vs buybacks, in one line."""
    inc = stmts.get("income", pd.DataFrame())
    bs = stmts.get("balance", pd.DataFrame())
    s = row_series(inc, DILUTED_SHARES)
    if s.empty:
        s = row_series(bs, SHARES_ISSUED)
    if s.empty:
        return s
    s.index = [i.strftime("%Y") if hasattr(i, "strftime") else str(i) for i in s.index]
    return s


# --------------------------------------------------------------
# Earnings calendar
# --------------------------------------------------------------

def next_report(earnings: dict) -> dict:
    """The next quarterly release and the consensus it will be judged against."""
    cal = earnings.get("calendar", {}) or {}
    dates = cal.get("Earnings Date") or []
    if not isinstance(dates, (list, tuple)):
        dates = [dates]
    dates = [d for d in dates if d is not None]
    next_date = dates[0] if dates else None
    days_away = None
    if next_date is not None:
        try:
            days_away = (pd.Timestamp(next_date).normalize() - pd.Timestamp.now().normalize()).days
        except Exception:
            days_away = None
    return {
        "date": next_date,
        "date_range": dates,
        "days_away": days_away,
        "eps_avg": cal.get("Earnings Average"),
        "eps_low": cal.get("Earnings Low"),
        "eps_high": cal.get("Earnings High"),
        "revenue_avg": cal.get("Revenue Average"),
        "revenue_low": cal.get("Revenue Low"),
        "revenue_high": cal.get("Revenue High"),
        "ex_dividend": cal.get("Ex-Dividend Date"),
        "dividend_date": cal.get("Dividend Date"),
    }


def earnings_track_record(earnings: dict) -> dict:
    """Beat/miss history - how reliably the company clears its own consensus."""
    hist = earnings.get("history", pd.DataFrame())
    if hist is None or hist.empty or "surprisePercent" not in hist.columns:
        return {"available": False, "table": pd.DataFrame()}
    df = hist.copy()
    surprises = pd.to_numeric(df["surprisePercent"], errors="coerce").dropna()
    beats = int((surprises > 0).sum())
    return {
        "available": True,
        "table": df,
        "quarters": int(len(surprises)),
        "beats": beats,
        "misses": int(len(surprises)) - beats,
        "avg_surprise": float(surprises.mean()) if not surprises.empty else None,
        "last_surprise": float(surprises.iloc[-1]) if not surprises.empty else None,
    }


def estimate_revisions(earnings: dict) -> dict:
    """Which way analysts have been moving estimates over the last 90 days."""
    trend = earnings.get("eps_trend", pd.DataFrame())
    revs = earnings.get("eps_revisions", pd.DataFrame())
    out = {"available": False, "trend": trend, "revisions": revs, "direction": None}
    if trend is None or trend.empty or "current" not in trend.columns:
        return out
    row = "+1y" if "+1y" in trend.index else trend.index[-1]
    try:
        now = float(trend.loc[row, "current"])
        then = float(trend.loc[row, "90daysAgo"])
    except Exception:
        return out
    if pd.isna(now) or pd.isna(then) or then == 0:
        return out
    drift = now / then - 1
    if drift > 0.02:
        direction, color = "นักวิเคราะห์ปรับประมาณการขึ้นใน 90 วัน", "good"
    elif drift < -0.02:
        direction, color = "นักวิเคราะห์ปรับประมาณการลงใน 90 วัน", "bad"
    else:
        direction, color = "ประมาณการทรงตัวใน 90 วัน", "warn"
    up = down = None
    if revs is not None and not revs.empty and row in revs.index:
        try:
            up = int(revs.loc[row, "upLast30days"])
            down = int(revs.loc[row, "downLast30days"])
        except Exception:
            pass
    return {"available": True, "trend": trend, "revisions": revs, "period": row,
            "current": now, "ninety_days_ago": then, "drift": drift,
            "direction": direction, "color": color, "up_30d": up, "down_30d": down}


# --------------------------------------------------------------
# Reporting basis
# --------------------------------------------------------------

class Basis:
    """Which numbers a ratio should be built from.

    Every finance site quotes ratios on a trailing-twelve-month basis with the
    most recent quarter's balance sheet, so an annual-only dashboard reports a
    materially different ROE from Yahoo for the same company and looks broken.
    This picks TTM + MRQ when the quarterly statements are there and falls back
    to the annual report when they are not, and says which it used.
    """

    def __init__(self, stmts: dict):
        self.inc = stmts.get("income", pd.DataFrame())
        self.bs = stmts.get("balance", pd.DataFrame())
        self.cf = stmts.get("cashflow", pd.DataFrame())
        self.q_inc = stmts.get("q_income", pd.DataFrame())
        self.q_bs = stmts.get("q_balance", pd.DataFrame())
        self.q_cf = stmts.get("q_cashflow", pd.DataFrame())

        self.ttm = (not self.q_inc.empty and len(self.q_inc.columns) >= 4)
        self.mrq = not self.q_bs.empty
        self.flow_label = "TTM (4 ไตรมาสล่าสุด)" if self.ttm else "ปีบัญชีล่าสุด"
        self.balance_label = "งบดุลไตรมาสล่าสุด" if self.mrq else "งบดุลปีล่าสุด"
        # Averaging window: 4 quarters back, or the prior fiscal year
        self._bs_df = self.q_bs if self.mrq else self.bs
        self._prior_col = 4 if self.mrq else 1

    def flow(self, rows, statement: str = "income"):
        """A flow item (revenue, profit, cash flow) over the trailing period."""
        quarterly = {"income": self.q_inc, "cashflow": self.q_cf}[statement]
        annual = {"income": self.inc, "cashflow": self.cf}[statement]
        if self.ttm:
            value = ttm(quarterly, rows)
            if value is not None:
                return value
        return pick(annual, rows)

    def bal(self, rows):
        """A balance-sheet item as of the most recent statement."""
        value = pick(self._bs_df, rows)
        return value if value is not None else pick(self.bs, rows)

    def bal_avg(self, rows):
        """Average of the current and year-ago balance - the textbook denominator."""
        current = self.bal(rows)
        prior = pick(self._bs_df, rows, self._prior_col)
        if current is None:
            return None
        if prior is None:
            return current
        return (current + prior) / 2.0

    def ebit(self):
        value = self.flow(EBIT_ROWS)
        if value is not None:
            return value
        pretax, interest = self.flow(PRETAX), self.flow(INTEREST)
        if pretax is not None and interest is not None:
            return pretax + interest
        return None

    def ebitda(self):
        value = self.flow(EBITDA_ROWS)
        if value is not None:
            return value
        ebit = self.ebit()
        da = self.flow(DA) or self.flow(DA, "cashflow")
        if ebit is not None and da is not None:
            return ebit + da
        return None

    def fcf(self):
        value = self.flow(FCF, "cashflow")
        if value is not None:
            return value
        ocf, capex = self.flow(OCF, "cashflow"), self.flow(CAPEX, "cashflow")
        if ocf is not None and capex is not None:
            return ocf + capex
        return None

    def tax_rate(self, default: float = 0.21) -> float:
        rate = div(self.flow(TAX), self.flow(PRETAX))
        if rate is None or not (0.0 <= rate <= 0.45):
            return default
        return rate

    def net_debt(self):
        value = self.bal(NET_DEBT)
        if value is not None:
            return value
        debt = self.bal(TOTAL_DEBT)
        if debt is None:
            return None
        return debt - (self.bal(CASH) or 0.0)
