"""
Discounted cash flow, reverse DCF, historical multiples and price targets.

The DCF is a two-stage FCFF model: an explicit high-growth stage, a linear fade
to the terminal rate, then Gordon growth. Discounting can stop at any year,
which is what turns the same engine into a 3-year and 5-year price target.

Guard rails that matter:
  * ``wacc`` is always forced above ``g_term`` - otherwise the terminal value
    goes negative and prints a confident, wrong number.
  * A non-positive base FCF disables the standard model entirely; the caller is
    expected to switch to :func:`dcf_from_revenue_path`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import metrics as m

DEFAULT_ERP = 0.050      # US equity risk premium, Damodaran long-run range
DEFAULT_TERMINAL = 0.025 # roughly long-run nominal GDP
MIN_SPREAD = 0.01        # wacc must exceed terminal growth by at least this
PE_CEILING = 45.0        # ceiling on a company's own historical P/E in targets


# --------------------------------------------------------------
# Cost of capital
# --------------------------------------------------------------

def estimate_wacc(info: dict, stmts: dict, risk_free: float,
                  erp: float = DEFAULT_ERP, override: float | None = None) -> dict:
    """CAPM cost of equity blended with after-tax cost of debt at market weights."""
    inc = stmts.get("income", pd.DataFrame())
    bs = stmts.get("balance", pd.DataFrame())

    beta = info.get("beta")
    beta_source = "yfinance"
    if beta is None or not (0.1 <= float(beta) <= 4.0):
        beta, beta_source = 1.0, "ค่าเริ่มต้น (ไม่มี beta ที่ใช้ได้)"
    beta = float(beta)

    cost_equity = risk_free + beta * erp

    debt = m.pick(bs, m.TOTAL_DEBT) or 0.0
    interest = m.pick(inc, m.INTEREST)
    tax = m.tax_rate(inc)
    cost_debt = m.div(interest, debt) if debt else None
    if cost_debt is None or not (0.005 <= cost_debt <= 0.25):
        cost_debt = risk_free + 0.015  # investment-grade-ish spread
    cost_debt_at = cost_debt * (1 - tax)

    equity_mv = info.get("marketCap") or 0.0
    total_cap = equity_mv + debt
    w_e = equity_mv / total_cap if total_cap else 1.0
    w_d = 1.0 - w_e

    wacc = w_e * cost_equity + w_d * cost_debt_at
    wacc = float(np.clip(wacc, 0.04, 0.20))

    return {
        "wacc": override if override else wacc,
        "computed_wacc": wacc,
        "overridden": override is not None,
        "cost_equity": cost_equity,
        "cost_debt": cost_debt,
        "cost_debt_after_tax": cost_debt_at,
        "beta": beta,
        "beta_source": beta_source,
        "tax_rate": tax,
        "risk_free": risk_free,
        "erp": erp,
        "weight_equity": w_e,
        "weight_debt": w_d,
        "equity_mv": equity_mv,
        "debt": debt,
    }


# --------------------------------------------------------------
# Two-stage DCF
# --------------------------------------------------------------

def project_fcf(base_fcf: float, g1: float, g_term: float,
                years: int = 10, high_years: int = 5) -> list:
    """Explicit growth for ``high_years``, then a straight-line fade to ``g_term``."""
    rows, fcf = [], float(base_fcf)
    fade_len = max(years - high_years, 1)
    for year in range(1, years + 1):
        if year <= high_years:
            g = g1
        else:
            step = (year - high_years) / fade_len
            g = g1 + (g_term - g1) * step
        fcf *= (1 + g)
        rows.append({"year": year, "growth": g, "fcf": fcf})
    return rows


def dcf(base_fcf: float, wacc: float, g1: float, g_term: float, net_debt: float,
        shares: float, years: int = 10, high_years: int = 5,
        discount_to_year: int = 0) -> dict:
    """Intrinsic equity value per share, optionally as of a future year.

    ``discount_to_year=0`` gives today's fair value; ``5`` gives the value an
    investor would rationally pay in five years, which is the long-term target.
    """
    if not shares or shares <= 0 or base_fcf is None:
        return {"ok": False, "reason": "ไม่มีจำนวนหุ้นหรือ FCF ตั้งต้น"}
    g_term = min(g_term, wacc - MIN_SPREAD)
    rows = project_fcf(base_fcf, g1, g_term, years, high_years)

    pv_sum = 0.0
    for row in rows:
        if row["year"] <= discount_to_year:
            continue
        t = row["year"] - discount_to_year
        row["pv"] = row["fcf"] / (1 + wacc) ** t
        pv_sum += row["pv"]

    terminal_fcf = rows[-1]["fcf"] * (1 + g_term)
    terminal_value = terminal_fcf / (wacc - g_term)
    pv_terminal = terminal_value / (1 + wacc) ** (years - discount_to_year)

    enterprise = pv_sum + pv_terminal
    equity = enterprise - (net_debt or 0.0)
    per_share = equity / shares
    return {
        "ok": True,
        "rows": rows,
        "pv_explicit": pv_sum,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "terminal_share": pv_terminal / enterprise if enterprise else None,
        "enterprise_value": enterprise,
        "equity_value": equity,
        "per_share": per_share,
        "assumptions": {"wacc": wacc, "g1": g1, "g_term": g_term, "years": years,
                        "high_years": high_years, "base_fcf": base_fcf,
                        "net_debt": net_debt, "shares": shares,
                        "discount_to_year": discount_to_year},
    }


def dcf_from_revenue_path(revenue: float, rev_growth: float, target_margin: float,
                          wacc: float, g_term: float, net_debt: float, shares: float,
                          years: int = 10, ramp_years: int = 5,
                          current_margin: float = 0.0,
                          discount_to_year: int = 0) -> dict:
    """Loss-maker mode: grow revenue, ramp the FCF margin, then discount.

    Gordon growth on a negative base FCF returns a negative "value" that looks
    like an answer but is not one, so unprofitable companies get modelled from
    the revenue line with an explicit assumption about when margins turn.
    """
    if not shares or shares <= 0 or not revenue:
        return {"ok": False, "reason": "ไม่มีรายได้หรือจำนวนหุ้น"}
    g_term = min(g_term, wacc - MIN_SPREAD)
    rows, rev = [], float(revenue)
    for year in range(1, years + 1):
        g = rev_growth if year <= ramp_years else rev_growth + (g_term - rev_growth) * ((year - ramp_years) / max(years - ramp_years, 1))
        rev *= (1 + g)
        progress = min(year / ramp_years, 1.0)
        margin = current_margin + (target_margin - current_margin) * progress
        fcf = rev * margin
        rows.append({"year": year, "growth": g, "revenue": rev, "margin": margin, "fcf": fcf})

    pv_sum = 0.0
    for r in rows:
        if r["year"] <= discount_to_year:
            continue
        r["pv"] = r["fcf"] / (1 + wacc) ** (r["year"] - discount_to_year)
        pv_sum += r["pv"]
    terminal_value = rows[-1]["fcf"] * (1 + g_term) / (wacc - g_term)
    pv_terminal = terminal_value / (1 + wacc) ** (years - discount_to_year)
    enterprise = pv_sum + pv_terminal
    equity = enterprise - (net_debt or 0.0)
    return {
        "ok": True, "mode": "revenue_path", "rows": rows,
        "pv_explicit": pv_sum, "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "terminal_share": pv_terminal / enterprise if enterprise else None,
        "enterprise_value": enterprise, "equity_value": equity,
        "per_share": equity / shares,
        "assumptions": {"wacc": wacc, "rev_growth": rev_growth, "target_margin": target_margin,
                        "g_term": g_term, "years": years, "ramp_years": ramp_years,
                        "net_debt": net_debt, "shares": shares, "revenue": revenue,
                        "current_margin": current_margin, "discount_to_year": discount_to_year},
    }


# --------------------------------------------------------------
# Reverse DCF
# --------------------------------------------------------------

def reverse_dcf(price: float, base_fcf: float, wacc: float, g_term: float,
                net_debt: float, shares: float, years: int = 10,
                high_years: int = 5) -> dict:
    """Solve for the growth rate the current price already assumes.

    Everything except stage-1 growth is held fixed, so the answer reads as
    "the market needs X% a year for a decade to justify today's price".
    """
    if base_fcf is None or base_fcf <= 0 or not shares or not price:
        return {"solved": False, "reason": "ต้องมี FCF ตั้งต้นเป็นบวกและราคาปัจจุบัน"}

    def gap(g1):
        result = dcf(base_fcf, wacc, g1, g_term, net_debt, shares, years, high_years)
        return result["per_share"] - price if result.get("ok") else float("nan")

    lo, hi = -0.40, 1.00
    try:
        f_lo, f_hi = gap(lo), gap(hi)
    except Exception as exc:
        return {"solved": False, "reason": f"คำนวณไม่สำเร็จ: {exc}"}
    if np.isnan(f_lo) or np.isnan(f_hi) or f_lo * f_hi > 0:
        direction = ("สูงเกินกว่าจะอธิบายได้ด้วยการเติบโตไม่เกิน 100%/ปี"
                     if f_hi < 0 else "ต่ำกว่ามูลค่าแม้สมมติว่าธุรกิจหดตัว 40%/ปี")
        return {"solved": False, "reason": f"ราคาปัจจุบัน{direction}",
                "bounds": (lo, hi), "gap_low": f_lo, "gap_high": f_hi}
    try:
        implied = brentq(gap, lo, hi, xtol=1e-6, maxiter=200)
    except Exception as exc:
        return {"solved": False, "reason": f"หา growth ที่สอดคล้องไม่ได้: {exc}"}
    return {"solved": True, "implied_growth": float(implied),
            "assumptions": {"wacc": wacc, "g_term": g_term, "years": years,
                            "high_years": high_years, "base_fcf": base_fcf,
                            "price": price}}


def reverse_verdict(implied: float, historical: dict, analyst_growth) -> dict:
    """Compare what the price demands with what the business has actually done,
    then sanity-check the absolute level.

    The relative test alone is misleading for hyper-growth names: a stock whose
    price implies 54% a year forever scores "cheap" against a 100% historical
    CAGR, when in fact almost no company sustains 54% for a decade. The verdict
    returned is the more conservative of the two readings.
    """
    refs = {k: v for k, v in historical.items() if v is not None}
    if analyst_growth is not None:
        refs["ประมาณการนักวิเคราะห์"] = analyst_growth

    # Absolute plausibility - how many businesses have ever done this for 10 years
    if implied > 0.25:
        abs_rank, abs_text = 0, "ต้องโตเกิน 25%/ปี ต่อเนื่อง 10 ปี — มีบริษัทน้อยมากในประวัติศาสตร์ที่ทำได้"
    elif implied > 0.15:
        abs_rank, abs_text = 1, "ต้องโต 15–25%/ปี ต่อเนื่อง — ทำได้แต่ต้องเก่งจริงและไม่มีสะดุด"
    elif implied > 0.08:
        abs_rank, abs_text = 2, "ต้องโต 8–15%/ปี — อยู่ในวิสัยที่บริษัทคุณภาพดีทำได้"
    else:
        abs_rank, abs_text = 3, f"ต้องโตเพียง {implied:.1%}/ปี — ความคาดหวังต่ำ"

    if not refs:
        rel_rank, rel_text, benchmark, gap = abs_rank, "ไม่มีตัวเปรียบเทียบย้อนหลัง", None, None
    else:
        benchmark = float(np.median(list(refs.values())))
        gap = implied - benchmark
        if gap > 0.05:
            rel_rank, rel_text = 0, "สูงกว่าผลงานที่บริษัทเคยทำได้มาก"
        elif gap > 0.02:
            rel_rank, rel_text = 1, "สูงกว่าผลงานในอดีตเล็กน้อย"
        elif gap > -0.02:
            rel_rank, rel_text = 2, "ใกล้เคียงผลงานในอดีต"
        else:
            rel_rank, rel_text = 3, "ต่ำกว่าผลงานในอดีต"

    rank = min(abs_rank, rel_rank)   # the pessimistic reading wins
    verdict, color = {
        0: ("ราคาแพง — ตลาดคาดหวังสูงมาก", "bad"),
        1: ("ต้องเติบโตต่อเนื่องจึงจะคุ้มราคา", "warn"),
        2: ("ราคาสมเหตุสมผลกับความคาดหวัง", "good"),
        3: ("ความคาดหวังต่ำ — อาจถูกกว่ามูลค่าจริง", "good"),
    }[rank]
    return {"verdict": verdict, "color": color, "gap": gap, "benchmark": benchmark,
            "refs": refs, "absolute_note": abs_text, "relative_note": rel_text}


# --------------------------------------------------------------
# Sensitivity
# --------------------------------------------------------------

def sensitivity_grid(base_fcf: float, g1: float, net_debt: float, shares: float,
                     wacc_center: float, g_term_center: float,
                     years: int = 10, high_years: int = 5) -> pd.DataFrame:
    """Fair value across a WACC x terminal-growth grid centred on the base case."""
    waccs = [round(wacc_center + d, 4) for d in (-0.02, -0.01, 0.0, 0.01, 0.02)]
    gterms = [round(g_term_center + d, 4) for d in (-0.01, -0.005, 0.0, 0.005, 0.01)]
    data = {}
    for gt in gterms:
        col = []
        for w in waccs:
            if w - gt < MIN_SPREAD:
                col.append(np.nan)
                continue
            res = dcf(base_fcf, w, g1, gt, net_debt, shares, years, high_years)
            col.append(res["per_share"] if res.get("ok") else np.nan)
        data[f"g={gt:.1%}"] = col
    return pd.DataFrame(data, index=[f"WACC {w:.1%}" for w in waccs])


# --------------------------------------------------------------
# Historical multiples
# --------------------------------------------------------------

def historical_multiples(info: dict, stmts: dict, prices: pd.DataFrame) -> dict:
    """What the market has actually paid for this company over the last 5 years."""
    inc = stmts.get("income", pd.DataFrame())
    bs = stmts.get("balance", pd.DataFrame())
    cf = stmts.get("cashflow", pd.DataFrame())
    if inc.empty or prices.empty or "Close" not in prices.columns:
        return {"available": False, "table": pd.DataFrame(), "summary": {}}

    close = prices["Close"].copy()
    try:
        close.index = close.index.tz_localize(None)
    except (TypeError, AttributeError):
        pass

    rows = []
    for col_idx, period in enumerate(inc.columns):
        stamp = pd.Timestamp(period)
        if stamp.tzinfo is not None:
            stamp = stamp.tz_localize(None)
        window = close.loc[:stamp]
        if window.empty:
            continue
        px = float(window.iloc[-1])
        eps = m.pick(inc, m.DILUTED_EPS, col_idx)
        shares = m.pick(inc, m.DILUTED_SHARES, col_idx) or m.pick(bs, m.SHARES_ISSUED, col_idx)
        rev = m.pick(inc, m.REVENUE, col_idx)
        ebitda = m.get_ebitda(inc, cf, col_idx)
        equity = m.pick(bs, m.EQUITY, col_idx)
        net_debt = m.get_net_debt(bs, col_idx)
        mcap = px * shares if shares else None
        ev = mcap + net_debt if None not in (mcap, net_debt) else None
        rows.append({
            "Year": stamp.strftime("%Y"),
            "Price": px,
            "P/E": px / eps if eps and eps > 0 else np.nan,
            "P/S": m.div(mcap, rev) or np.nan,
            "P/B": m.div(mcap, equity) or np.nan,
            "EV/EBITDA": m.div(ev, ebitda) if (ebitda or 0) > 0 else np.nan,
        })
    if not rows:
        return {"available": False, "table": pd.DataFrame(), "summary": {}}

    table = pd.DataFrame(rows).set_index("Year").iloc[::-1]
    summary = {}
    for col in ("P/E", "P/S", "P/B", "EV/EBITDA"):
        series = table[col].dropna()
        series = series[(series > 0) & (series < 500)]
        if len(series) >= 2:
            summary[col] = {
                "median": float(series.median()),
                "low": float(series.quantile(0.25)),
                "high": float(series.quantile(0.75)),
                "min": float(series.min()),
                "max": float(series.max()),
                "n": int(len(series)),
            }
    return {"available": bool(summary), "table": table, "summary": summary}


# --------------------------------------------------------------
# Price targets: short / medium / long
# --------------------------------------------------------------

def _estimate(df: pd.DataFrame, period: str, column: str):
    if df is None or df.empty or period not in df.index or column not in df.columns:
        return None
    try:
        val = float(df.loc[period, column])
        return None if pd.isna(val) else val
    except Exception:
        return None


def price_targets(info: dict, analyst: dict, stmts: dict, hist_mult: dict,
                  dcf_base: dict, wacc: float, price: float,
                  net_debt: float, shares: float, g1: float, g_term: float,
                  years: int = 10, high_years: int = 5) -> dict:
    """Three horizons, each from a different and clearly-stated method."""
    out = {"price": price, "horizons": []}
    est = analyst.get("earnings_estimate", pd.DataFrame())
    targets = analyst.get("targets", {}) or {}

    # ---- Short term (0-12 months): the sell-side consensus
    short = {"label": "ระยะสั้น (0–12 เดือน)", "method": "ราคาเป้าหมายเฉลี่ยของนักวิเคราะห์",
             "bear": targets.get("low"), "base": targets.get("mean") or targets.get("median"),
             "bull": targets.get("high"),
             "note": f"จากนักวิเคราะห์ {info.get('numberOfAnalystOpinions') or '-'} ราย"}
    if short["base"] is None:
        eps0 = _estimate(est, "0y", "avg")
        fpe = info.get("forwardPE")
        if eps0 and fpe:
            short.update({"method": "Forward P/E x EPS ประมาณการปีนี้",
                          "base": fpe * eps0, "bear": fpe * eps0 * 0.85,
                          "bull": fpe * eps0 * 1.15,
                          "note": "ไม่มีราคาเป้าหมายนักวิเคราะห์ จึงใช้ P/E ล่วงหน้าแทน"})
    out["horizons"].append(short)

    # ---- Medium term (3 years): historical multiple x projected EPS
    eps_next = _estimate(est, "+1y", "avg")
    growth = _estimate(est, "+1y", "growth")
    if growth is None or not (-0.30 < growth < 0.60):
        growth = m.growth(stmts).get("eps_cagr")
    if growth is not None:
        growth = float(np.clip(growth, -0.10, 0.30))
    pe_stats = hist_mult.get("summary", {}).get("P/E")
    mid = {"label": "ระยะกลาง (3 ปี)", "method": "P/E ในอดีตของตัวเอง x EPS ที่คาดในปีที่ 3"}
    if eps_next and growth is not None and pe_stats:
        eps_3y = eps_next * (1 + growth) ** 2
        # Cap the multiple: a stock re-rated to 90x during a boom would otherwise
        # project that multiple forward and manufacture a target nobody believes.
        capped = {k: min(pe_stats[k], PE_CEILING) for k in ("low", "median", "high")}
        was_capped = any(pe_stats[k] > PE_CEILING for k in ("low", "median", "high"))
        mid.update({
            "bear": capped["low"] * eps_3y,
            "base": capped["median"] * eps_3y,
            "bull": capped["high"] * eps_3y,
            "note": (f"EPS ปีที่ 3 ≈ {eps_3y:,.2f} (โต {growth:.1%}/ปี) x P/E "
                     f"{capped['low']:.1f}/{capped['median']:.1f}/{capped['high']:.1f} "
                     f"(จาก {pe_stats['n']} ปีย้อนหลัง"
                     + (f", จำกัดเพดานที่ {PE_CEILING:.0f}x เพราะ P/E ในอดีตสูงผิดปกติ)" if was_capped else ")")),
        })
    elif eps_next and growth is not None and info.get("trailingPE"):
        pe = float(info["trailingPE"])
        eps_3y = eps_next * (1 + growth) ** 2
        mid.update({"bear": pe * 0.75 * eps_3y, "base": pe * eps_3y, "bull": pe * 1.25 * eps_3y,
                    "method": "P/E ปัจจุบัน x EPS ที่คาดในปีที่ 3",
                    "note": "ไม่มี P/E ย้อนหลังพอ จึงใช้ P/E ปัจจุบัน +/- 25%"})
    else:
        mid.update({"bear": None, "base": None, "bull": None,
                    "note": "ไม่มีประมาณการ EPS หรือ P/E ย้อนหลังเพียงพอ"})
    out["horizons"].append(mid)

    # ---- Long term (5 years): DCF value rolled forward to year 5
    long = {"label": "ระยะยาว (5 ปี)", "method": "มูลค่า DCF ณ ปีที่ 5 (คิดลดกระแสเงินสดปีที่ 6 เป็นต้นไป)"}
    assumptions = dcf_base.get("assumptions", {}) if dcf_base.get("ok") else {}
    # Additive spread, not multiplicative: +/-50% of a 0.2% growth rate is still
    # 0.2% and collapses bear, base and bull onto the same number.
    spread = 0.03
    if assumptions.get("base_fcf"):
        scenarios = {}
        for name, delta in (("bear", -spread), ("base", 0.0), ("bull", spread)):
            res = dcf(assumptions["base_fcf"], wacc, g1 + delta, g_term, net_debt,
                      shares, years, high_years, discount_to_year=5)
            scenarios[name] = res["per_share"] if res.get("ok") else None
        long.update(scenarios)
        long["note"] = (f"สมมติ growth ปีที่ 1-5 = {g1:.1%} (bear/bull = {g1 - spread:.1%}/{g1 + spread:.1%}), "
                        f"WACC {wacc:.1%}, terminal {g_term:.1%}")
    elif assumptions.get("revenue"):
        scenarios = {}
        for name, delta in (("bear", -spread), ("base", 0.0), ("bull", spread)):
            res = dcf_from_revenue_path(
                assumptions["revenue"], assumptions["rev_growth"] + delta,
                assumptions["target_margin"], wacc, g_term, net_debt, shares,
                years, assumptions.get("ramp_years", high_years),
                current_margin=assumptions.get("current_margin", 0.0), discount_to_year=5)
            scenarios[name] = res["per_share"] if res.get("ok") else None
        long.update(scenarios)
        long["method"] = "มูลค่า ณ ปีที่ 5 จากเส้นทางรายได้และอัตรากำไรเป้าหมาย"
        long["note"] = (f"สมมติรายได้โต {assumptions['rev_growth']:.1%}/ปี "
                        f"และ FCF margin ไปถึง {assumptions['target_margin']:.1%}")
    else:
        long.update({"bear": None, "base": None, "bull": None,
                     "note": "DCF ใช้ไม่ได้กับกิจการนี้ (เช่น สถาบันการเงิน)"})
    out["horizons"].append(long)

    for horizon in out["horizons"]:
        years_ahead = {"ระยะสั้น (0–12 เดือน)": 1, "ระยะกลาง (3 ปี)": 3, "ระยะยาว (5 ปี)": 5}[horizon["label"]]
        horizon["years"] = years_ahead
        for key in ("bear", "base", "bull"):
            target = horizon.get(key)
            horizon[f"{key}_upside"] = (target / price - 1) if (target and price) else None
        base = horizon.get("base")
        horizon["annualised"] = ((base / price) ** (1 / years_ahead) - 1) if (base and price and base > 0) else None

    # The three horizons use three different methods on purpose. When they
    # disagree by more than 2x the user needs to know which assumption drives it
    # rather than quietly averaging them in their head.
    bases = [h["base"] for h in out["horizons"] if h.get("base")]
    if len(bases) >= 2 and min(bases) > 0 and max(bases) / min(bases) > 2.0:
        out["divergence"] = (
            f"เป้าหมายทั้ง 3 ช่วงต่างกันเกิน 2 เท่า ({min(bases):,.0f} – {max(bases):,.0f}) "
            "เพราะใช้คนละวิธี: ระยะสั้นสะท้อนมุมมองนักวิเคราะห์, ระยะกลางอิง P/E ที่ตลาดเคยให้, "
            "ระยะยาวอิงกระแสเงินสดล้วน ถ้าต่างกันมากแปลว่าราคาปัจจุบันขึ้นกับ 'ตลาดยอมจ่ายกี่เท่าของกำไร' "
            "มากกว่าตัวเงินสดที่ธุรกิจสร้างได้จริง"
        )
    else:
        out["divergence"] = None
    return out
