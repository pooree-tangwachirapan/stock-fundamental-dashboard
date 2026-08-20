"""
Published scoring models, implemented as specified rather than approximated.

    Piotroski F-Score   9 binary accounting signals (Piotroski, 2000)
    Altman Z / Z''      bankruptcy distance (Altman, 1968 / 1995 revision)
    Beneish M-Score     earnings-manipulation probability (Beneish, 1999)

Each returns ``available: False`` with a plain-language reason when the inputs
are missing, because a partially-computed score is worse than none.
"""

from __future__ import annotations

import pandas as pd

from . import metrics as m

# Altman's original sample was manufacturers; the 4-variable Z'' was published
# for everyone else. Picking the wrong variant shifts the score by whole points.
MANUFACTURING_SECTORS = {"Industrials", "Basic Materials", "Consumer Cyclical",
                         "Consumer Defensive", "Energy", "Technology"}


def _na(reason: str) -> dict:
    return {"available": False, "reason": reason}


# --------------------------------------------------------------
# Piotroski F-Score
# --------------------------------------------------------------

def _cmp(a, b, op="gt"):
    """Comparison that stays ``None`` when either side is missing."""
    if a is None or b is None:
        return None
    return a > b if op == "gt" else a < b


def piotroski(stmts: dict) -> dict:
    """Nine signals. Ones whose inputs are absent score ``None`` and drop out of
    the denominator - banks report no gross profit or current ratio, and marking
    those as failures would understate every financial company by three points.
    """
    inc = stmts.get("income", pd.DataFrame())
    bs = stmts.get("balance", pd.DataFrame())
    cf = stmts.get("cashflow", pd.DataFrame())
    if inc.empty or bs.empty or cf.empty or len(inc.columns) < 2 or len(bs.columns) < 2:
        return _na("ต้องใช้งบย้อนหลังอย่างน้อย 2 ปี")

    def at(col):
        return {
            "ni": m.pick(inc, m.NET_INCOME, col),
            "rev": m.pick(inc, m.REVENUE, col),
            "gross": m.pick(inc, m.GROSS, col),
            "assets": m.pick(bs, m.TOTAL_ASSETS, col),
            "ltd": m.pick(bs, m.LONG_DEBT, col),
            "ca": m.pick(bs, m.CURRENT_ASSETS, col),
            "cl": m.pick(bs, m.CURRENT_LIAB, col),
            "shares": m.pick(inc, m.DILUTED_SHARES, col) or m.pick(bs, m.SHARES_ISSUED, col),
            "ocf": m.pick(cf, m.OCF, col),
        }

    cur, prev = at(0), at(1)
    roa_cur, roa_prev = m.div(cur["ni"], cur["assets"]), m.div(prev["ni"], prev["assets"])
    lev_cur, lev_prev = m.div(cur["ltd"], cur["assets"]), m.div(prev["ltd"], prev["assets"])
    cr_cur, cr_prev = m.div(cur["ca"], cur["cl"]), m.div(prev["ca"], prev["cl"])
    gm_cur, gm_prev = m.div(cur["gross"], cur["rev"]), m.div(prev["gross"], prev["rev"])
    at_cur, at_prev = m.div(cur["rev"], cur["assets"]), m.div(prev["rev"], prev["assets"])

    def pair(a, b, fmt="{:.2%}"):
        if a is None or b is None:
            return "ไม่มีข้อมูล"
        return f"{fmt.format(b)} → {fmt.format(a)}"

    signals = [
        {"label": "ROA เป็นบวก",
         "pass": None if roa_cur is None else roa_cur > 0,
         "detail": f"ROA = {roa_cur:.2%}" if roa_cur is not None else "ไม่มีข้อมูล"},
        {"label": "กระแสเงินสดจากการดำเนินงานเป็นบวก",
         "pass": None if cur["ocf"] is None else cur["ocf"] > 0,
         "detail": f"OCF = {cur['ocf']:,.0f}" if cur["ocf"] is not None else "ไม่มีข้อมูล"},
        {"label": "ROA ดีขึ้นจากปีก่อน", "pass": _cmp(roa_cur, roa_prev),
         "detail": pair(roa_cur, roa_prev)},
        {"label": "OCF สูงกว่ากำไรสุทธิ (คุณภาพกำไร)", "pass": _cmp(cur["ocf"], cur["ni"]),
         "detail": "กำไรมีเงินสดหนุน" if _cmp(cur["ocf"], cur["ni"]) else "กำไรมาจากรายการค้างรับ"},
        {"label": "สัดส่วนหนี้ระยะยาวลดลง", "pass": _cmp(lev_cur, lev_prev, "lt"),
         "detail": pair(lev_cur, lev_prev)},
        {"label": "Current ratio ดีขึ้น", "pass": _cmp(cr_cur, cr_prev),
         "detail": pair(cr_cur, cr_prev, "{:.2f}")},
        {"label": "ไม่ออกหุ้นเพิ่ม (ไม่ dilute)",
         "pass": None if None in (cur["shares"], prev["shares"]) else cur["shares"] <= prev["shares"],
         "detail": pair(cur["shares"], prev["shares"], "{:,.0f}")},
        {"label": "อัตรากำไรขั้นต้นดีขึ้น", "pass": _cmp(gm_cur, gm_prev),
         "detail": pair(gm_cur, gm_prev)},
        {"label": "ประสิทธิภาพใช้สินทรัพย์ดีขึ้น", "pass": _cmp(at_cur, at_prev),
         "detail": pair(at_cur, at_prev, "{:.2f}")},
    ]

    computed = [s for s in signals if s["pass"] is not None]
    score = sum(1 for s in computed if s["pass"])
    max_computed = len(computed)
    if max_computed < 5:
        return _na(f"คำนวณได้เพียง {max_computed} จาก 9 สัญญาณ — ข้อมูลไม่พอ")
    ratio = score / max_computed
    if ratio >= 0.85:
        grade, verdict = "A", "งบแข็งแกร่งมาก"
    elif ratio >= 0.65:
        grade, verdict = "B", "งบแข็งแรง"
    elif ratio >= 0.45:
        grade, verdict = "C", "ปานกลาง"
    else:
        grade, verdict = "D", "งบอ่อนแอ ต้องระวัง"
    return {"available": True, "score": score, "max": max_computed, "ratio": ratio,
            "skipped": 9 - max_computed, "grade": grade, "verdict": verdict,
            "signals": signals}


# --------------------------------------------------------------
# Altman Z-Score
# --------------------------------------------------------------

def altman_z(info: dict, stmts: dict) -> dict:
    """Classic Z for manufacturers, Z'' for everyone else. Never for banks."""
    if m.is_financial(info, stmts):
        return _na("ใช้กับสถาบันการเงินไม่ได้ — โครงสร้างงบต่างจากบริษัททั่วไป")
    bs = stmts.get("balance", pd.DataFrame())
    inc = stmts.get("income", pd.DataFrame())
    if bs.empty or inc.empty:
        return _na("ไม่มีงบดุล/งบกำไรขาดทุน")

    assets = m.pick(bs, m.TOTAL_ASSETS)
    if not assets:
        return _na("ไม่มีข้อมูลสินทรัพย์รวม")
    wc = m.pick(bs, m.WORKING_CAP)
    if wc is None:
        ca, cl = m.pick(bs, m.CURRENT_ASSETS), m.pick(bs, m.CURRENT_LIAB)
        wc = ca - cl if None not in (ca, cl) else None
    retained = m.pick(bs, m.RETAINED)
    ebit = m.get_ebit(inc)
    total_liab = m.pick(bs, m.TOTAL_LIAB)
    equity = m.pick(bs, m.EQUITY)
    sales = m.pick(inc, m.REVENUE)
    mcap = info.get("marketCap")

    sector = (info.get("sector") or "").strip()
    manufacturing = sector in MANUFACTURING_SECTORS

    x1 = m.div(wc, assets)
    x2 = m.div(retained, assets)
    x3 = m.div(ebit, assets)

    if manufacturing:
        x4 = m.div(mcap, total_liab)
        x5 = m.div(sales, assets)
        parts = {"X1 เงินทุนหมุนเวียน/สินทรัพย์": (x1, 1.2),
                 "X2 กำไรสะสม/สินทรัพย์": (x2, 1.4),
                 "X3 EBIT/สินทรัพย์": (x3, 3.3),
                 "X4 มูลค่าตลาด/หนี้สินรวม": (x4, 0.6),
                 "X5 ยอดขาย/สินทรัพย์": (x5, 1.0)}
        safe, distress, variant = 2.99, 1.81, "Z-Score (ภาคการผลิต)"
    else:
        x4 = m.div(equity, total_liab)
        parts = {"X1 เงินทุนหมุนเวียน/สินทรัพย์": (x1, 6.56),
                 "X2 กำไรสะสม/สินทรัพย์": (x2, 3.26),
                 "X3 EBIT/สินทรัพย์": (x3, 6.72),
                 "X4 ส่วนของผู้ถือหุ้น/หนี้สินรวม": (x4, 1.05)}
        safe, distress, variant = 2.60, 1.10, "Z''-Score (นอกภาคการผลิต)"

    missing = [k for k, (v, _) in parts.items() if v is None]
    if missing:
        return _na("ข้อมูลไม่ครบ: " + ", ".join(missing))

    score = sum(v * w for v, w in parts.values())
    if score > safe:
        zone, color = "ปลอดภัย", "good"
    elif score > distress:
        zone, color = "เฝ้าระวัง (Grey Zone)", "warn"
    else:
        zone, color = "เสี่ยงล้มละลาย", "bad"
    return {"available": True, "score": score, "zone": zone, "color": color,
            "variant": variant, "thresholds": (distress, safe),
            "components": [{"label": k, "value": v, "weight": w, "contribution": v * w}
                           for k, (v, w) in parts.items()]}


# --------------------------------------------------------------
# Beneish M-Score
# --------------------------------------------------------------

def beneish_m(info: dict, stmts: dict) -> dict:
    """Eight ratios comparing this year to last; > -1.78 flags manipulation."""
    if m.is_financial(info, stmts):
        return _na("ไม่ใช้กับสถาบันการเงิน")
    inc = stmts.get("income", pd.DataFrame())
    bs = stmts.get("balance", pd.DataFrame())
    cf = stmts.get("cashflow", pd.DataFrame())
    if min(len(inc.columns) if not inc.empty else 0,
           len(bs.columns) if not bs.empty else 0,
           len(cf.columns) if not cf.empty else 0) < 2:
        return _na("ต้องใช้งบ 2 ปีติดกัน")

    def snap(col):
        ca = m.pick(bs, m.CURRENT_ASSETS, col)
        ppe = m.pick(bs, m.NET_PPE, col)
        sec = m.pick(bs, m.SECURITIES, col) or 0.0
        return {
            "rev": m.pick(inc, m.REVENUE, col),
            "cogs": m.pick(inc, m.COGS, col),
            "ar": m.pick(bs, m.RECEIVABLES, col),
            "ca": ca, "ppe": ppe, "sec": sec,
            "assets": m.pick(bs, m.TOTAL_ASSETS, col),
            "dep": m.pick(cf, m.DA, col) or m.pick(inc, m.DA, col),
            "sga": m.pick(inc, m.SGA, col),
            "cl": m.pick(bs, m.CURRENT_LIAB, col),
            "ltd": m.pick(bs, m.LONG_DEBT, col) or 0.0,
            "ni": m.pick(inc, m.NET_INCOME, col),
            "ocf": m.pick(cf, m.OCF, col),
        }

    t, y = snap(0), snap(1)
    required = ["rev", "cogs", "ar", "ca", "ppe", "assets", "dep", "sga", "cl"]
    missing = [k for k in required if t.get(k) is None or y.get(k) is None]
    if missing:
        return _na("ข้อมูลไม่ครบสำหรับสูตร Beneish: " + ", ".join(missing))

    def ratio(num, den):
        return m.div(num, den)

    dsri = m.div(ratio(t["ar"], t["rev"]), ratio(y["ar"], y["rev"]))
    gm_t, gm_y = m.div(t["rev"] - t["cogs"], t["rev"]), m.div(y["rev"] - y["cogs"], y["rev"])
    gmi = m.div(gm_y, gm_t)
    aqi_t = 1 - m.div(t["ca"] + t["ppe"] + t["sec"], t["assets"])
    aqi_y = 1 - m.div(y["ca"] + y["ppe"] + y["sec"], y["assets"])
    aqi = m.div(aqi_t, aqi_y)
    sgi = m.div(t["rev"], y["rev"])
    dep_rate_t = m.div(t["dep"], t["dep"] + t["ppe"])
    dep_rate_y = m.div(y["dep"], y["dep"] + y["ppe"])
    depi = m.div(dep_rate_y, dep_rate_t)
    sgai = m.div(ratio(t["sga"], t["rev"]), ratio(y["sga"], y["rev"]))
    lev_t = m.div(t["cl"] + t["ltd"], t["assets"])
    lev_y = m.div(y["cl"] + y["ltd"], y["assets"])
    lvgi = m.div(lev_t, lev_y)
    tata = m.div((t["ni"] or 0) - (t["ocf"] or 0), t["assets"])

    comps = {"DSRI": dsri, "GMI": gmi, "AQI": aqi, "SGI": sgi,
             "DEPI": depi, "SGAI": sgai, "LVGI": lvgi, "TATA": tata}
    if any(v is None for v in comps.values()):
        bad = [k for k, v in comps.items() if v is None]
        return _na("คำนวณองค์ประกอบไม่ได้: " + ", ".join(bad))

    score = (-4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi
             + 0.115 * depi - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi)
    flagged = score > -1.78
    return {"available": True, "score": score, "flagged": flagged,
            "verdict": "มีสัญญาณตกแต่งบัญชี ควรตรวจสอบเพิ่ม" if flagged else "ไม่พบสัญญาณตกแต่งบัญชี",
            "components": comps, "threshold": -1.78}


# --------------------------------------------------------------
# Composite health score
# --------------------------------------------------------------

def _band(value, thresholds, points, higher_is_better=True):
    """Award ``points`` by which band ``value`` falls into. ``None`` -> skipped.

    Returns ``(earned, available)`` so the total can be renormalised over only
    the checks that actually had data.
    """
    if value is None:
        return 0.0, 0.0
    # Best threshold must be tested first: descending when higher is better,
    # ascending when lower is better. Getting this backwards hands out full
    # marks for merely clearing the weakest bar.
    steps = sorted(thresholds, reverse=higher_is_better)
    for i, threshold in enumerate(steps):
        hit = value >= threshold if higher_is_better else value <= threshold
        if hit:
            return points * (1.0 - i / len(steps)), points
    return 0.0, points


def health_score(info: dict, stmts: dict, ratios: dict, f_score: dict, z_score: dict) -> dict:
    """0-100 composite. Weighting differs for banks, which lack FCF and WC."""
    if m.is_fund(info):
        return {"score": None, "grade": "-", "is_fund": True, "pillars": {},
                "verdict": "กองทุนและ ETF ไม่มีงบการเงินของตัวเอง จึงให้คะแนนไม่ได้",
                "is_financial": False}
    financial = m.is_financial(info, stmts)
    prof, lev, liq, grw = ratios["profitability"], ratios["leverage"], ratios["liquidity"], ratios["growth"]
    pillars = {}

    def pillar(name, checks):
        earned = sum(e for e, _ in checks)
        avail = sum(a for _, a in checks)
        pillars[name] = {"earned": earned, "available": avail,
                         "pct": (earned / avail * 100) if avail else None}

    if financial:
        pillar("ความสามารถทำกำไร", [
            _band(prof["roe"], [0.15, 0.10, 0.05], 12),
            _band(prof["roa"], [0.015, 0.010, 0.005], 10),
            _band(prof["net_margin"], [0.25, 0.15, 0.05], 8),
        ])
        pillar("ความมั่นคงงบดุล", [
            _band(lev["equity_to_assets"], [0.10, 0.07, 0.05], 15),
            _band(lev["debt_to_equity"], [1.5, 3.0, 5.0], 15, higher_is_better=False),
        ])
        pillar("การเติบโต", [
            _band(grw["revenue_cagr"], [0.10, 0.05, 0.0], 10),
            _band(grw["net_income_cagr"], [0.10, 0.05, 0.0], 10),
        ])
        pillar("คุณภาพงบ", [
            (f_score["ratio"] * 20, 20) if f_score.get("available") else (0.0, 0.0),
        ])
    else:
        pillar("ความสามารถทำกำไร", [
            _band(prof["roe"], [0.20, 0.12, 0.05], 8),
            _band(prof["roic"], [0.15, 0.10, 0.05], 9),
            _band(prof["net_margin"], [0.15, 0.08, 0.02], 8),
        ])
        pillar("ความมั่นคงงบดุล", [
            _band(lev["debt_to_equity"], [0.5, 1.0, 2.0], 8, higher_is_better=False),
            _band(lev["net_debt_to_ebitda"], [1.0, 2.5, 4.0], 9, higher_is_better=False),
            _band(lev["interest_coverage"], [8.0, 4.0, 2.0], 8),
        ])
        pillar("การสร้างเงินสด", [
            (8.0, 8.0) if (prof["fcf"] or 0) > 0 else (0.0, 8.0),
            _band(prof["fcf_to_net_income"], [1.0, 0.8, 0.5], 6),
            _band(prof["fcf_margin"], [0.15, 0.08, 0.03], 6),
        ])
        pillar("การเติบโต", [
            _band(grw["revenue_cagr"], [0.15, 0.07, 0.0], 8),
            _band(grw["net_income_cagr"] or grw["eps_cagr"], [0.15, 0.07, 0.0], 7),
        ])
        pillar("สัญญาณคุณภาพ", [
            (f_score["ratio"] * 8, 8) if f_score.get("available") else (0.0, 0.0),
            (min(z_score["score"] / z_score["thresholds"][1], 1.0) * 7, 7)
            if z_score.get("available") and z_score["score"] > 0 else (0.0, 7.0 if z_score.get("available") else 0.0),
        ])

    earned = sum(p["earned"] for p in pillars.values())
    available = sum(p["available"] for p in pillars.values())
    score = round(earned / available * 100) if available else None

    if score is None:
        grade, verdict = "-", "ข้อมูลไม่พอประเมิน"
    elif score >= 80:
        grade, verdict = "A", "งบการเงินแข็งแกร่งมาก"
    elif score >= 65:
        grade, verdict = "B", "งบการเงินแข็งแรง"
    elif score >= 50:
        grade, verdict = "C", "พอใช้ มีจุดต้องเฝ้าระวัง"
    elif score >= 35:
        grade, verdict = "D", "อ่อนแอ ความเสี่ยงสูง"
    else:
        grade, verdict = "F", "อันตราย"
    return {"score": score, "grade": grade, "verdict": verdict,
            "pillars": pillars, "is_financial": financial}


# --------------------------------------------------------------
# Risk flags
# --------------------------------------------------------------

def risk_flags(info: dict, stmts: dict, ratios: dict, z_score: dict, m_score: dict) -> list:
    """Concrete red/amber findings, each with the number that triggered it."""
    flags = []
    prof, lev, liq, grw = ratios["profitability"], ratios["leverage"], ratios["liquidity"], ratios["growth"]
    financial = m.is_financial(info, stmts)

    def add(level, text):
        flags.append({"level": level, "text": text})

    if (prof["net_income"] or 0) < 0:
        add("red", f"ขาดทุนสุทธิ {prof['net_income']:,.0f} ในปีล่าสุด")
    if not financial and prof["fcf"] is not None and prof["fcf"] < 0:
        add("red", f"กระแสเงินสดอิสระติดลบ {prof['fcf']:,.0f} — เผาเงินสด")
    if not financial and lev["net_debt_to_ebitda"] is not None and lev["net_debt_to_ebitda"] > 4:
        add("red", f"หนี้สุทธิ/EBITDA = {lev['net_debt_to_ebitda']:.1f}x (เกิน 4x ถือว่าหนี้หนัก)")
    # Interest expense is a bank's cost of goods, not a solvency signal.
    coverage = lev["interest_coverage"]
    if not financial and coverage is not None and coverage < 2:
        if coverage < 0:
            add("red", "กำไรจากการดำเนินงานติดลบ — จ่ายดอกเบี้ยจากผลประกอบการไม่ได้ "
                       "ต้องพึ่งเงินสดสำรองหรือระดมทุนใหม่")
        else:
            add("red", f"ความสามารถจ่ายดอกเบี้ย {coverage:.1f}x — ต่ำกว่า 2x ถือว่าเสี่ยง")
    if not financial and liq["current_ratio"] is not None and liq["current_ratio"] < 1:
        add("amber", f"Current ratio {liq['current_ratio']:.2f} — สินทรัพย์หมุนเวียนน้อยกว่าหนี้ระยะสั้น")
    if grw["revenue_yoy"] is not None and grw["revenue_yoy"] < 0:
        add("amber", f"รายได้ปีล่าสุดหดตัว {grw['revenue_yoy']:.1%}")
    reit = m.is_reit(info)
    if not (financial or reit) and prof["fcf_to_net_income"] is not None and prof["fcf_to_net_income"] < 0.6:
        add("amber", f"FCF เป็นแค่ {prof['fcf_to_net_income']:.0%} ของกำไรสุทธิ — กำไรอาจเป็นรายการค้างรับ")
    if z_score.get("available") and z_score.get("color") == "bad":
        add("red", f"Altman Z = {z_score['score']:.2f} — อยู่ในโซนเสี่ยงล้มละลาย")
    if m_score.get("available") and m_score.get("flagged"):
        add("amber", f"Beneish M = {m_score['score']:.2f} — สูงกว่าเกณฑ์ -1.78 มีสัญญาณตกแต่งบัญชี")

    shares = m.share_count_history(stmts)
    if len(shares) >= 2 and shares.iloc[0] > 0:
        change = shares.iloc[-1] / shares.iloc[0] - 1
        years = len(shares) - 1
        if change > 0.02 * years:
            add("amber", f"จำนวนหุ้นเพิ่มขึ้น {change:.1%} ใน {years} ปี — ผู้ถือหุ้นเดิมถูก dilute")

    if reit:
        add("amber", "REIT — Free Cash Flow ไม่สะท้อนเงินที่ใช้ซื้ออสังหาริมทรัพย์ "
                     "ควรประเมินด้วย FFO/AFFO และดูอัตราจ่ายปันผลต่อ AFFO แทน")

    if financial:
        eta = lev["equity_to_assets"]
        if eta is not None and eta < 0.06:
            add("red", f"ส่วนของผู้ถือหุ้นต่อสินทรัพย์ {eta:.1%} — บางกว่าเกณฑ์ปลอดภัยของธนาคาร")

    payout = info.get("payoutRatio")
    if payout and payout > 1.0:
        add("amber", f"จ่ายปันผล {payout:.0%} ของกำไร — เกินกำไรที่ทำได้")

    if not flags:
        add("good", "ไม่พบสัญญาณความเสี่ยงจากเกณฑ์มาตรฐานที่ตรวจ")
    return flags
