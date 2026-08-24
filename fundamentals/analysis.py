"""
Orchestrator: raw bundle + assumptions -> one analysis dict.

Both the Streamlit UI and the standalone HTML report read from the same result,
so a number can never differ between the screen and the exported file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import datasource as ds
from . import metrics as m
from . import ownership as own
from . import scores as sc
from . import valuation as val

DEFAULTS = {
    "erp": val.DEFAULT_ERP,
    "terminal_growth": val.DEFAULT_TERMINAL,
    "years": 10,
    "high_years": 5,
    "wacc_override": None,
    "growth_override": None,
    "fcf_basis": "avg3",
    "margin_of_safety": 0.30,
    "target_fcf_margin": 0.10,
    "revenue_growth_override": None,
}


def _fcf_options(stmts: dict) -> dict:
    """Every base-FCF candidate, so a negative one can be recognised as a
    cyclical artefact rather than evidence the company burns cash."""
    cf = stmts.get("cashflow", pd.DataFrame())
    series = m.row_series(cf, m.FCF)
    options = {}
    ttm = m.ttm(stmts.get("q_cashflow", pd.DataFrame()), m.FCF)
    if ttm is not None:
        options["ttm"] = (ttm, "TTM (4 ไตรมาสล่าสุด)")
    if len(series) >= 3:
        options["avg3"] = (float(series.iloc[-3:].mean()), "เฉลี่ย 3 ปี (ลดผลของวัฏจักร capex)")
    latest = m.get_fcf(cf)
    if latest is not None:
        options["latest"] = (latest, "ปีล่าสุด")
    return options


def base_fcf(stmts: dict, basis: str):
    """Chosen basis, unless it is non-positive while another one clearly is not.

    Micron's three-year average free cash flow is negative (3.1B, -6.1B, 0.1B,
    1.7B across the memory cycle) while its trailing twelve months is +26B.
    Taking the average at face value would route a cash-generating company into
    the loss-maker model and print a fair value 93% below the market price. The
    switch is made explicit rather than silent, because for a cyclical the gap
    between the two numbers is itself the finding.
    """
    options = _fcf_options(stmts)
    if not options:
        return None, "ไม่มีข้อมูล", None

    chosen = options.get(basis)
    if chosen and chosen[0] > 0:
        return chosen[0], chosen[1], None

    positive = [(k, v) for k, v in options.items() if v[0] > 0]
    if chosen and not positive:
        return chosen[0], chosen[1], None      # genuinely cash-burning
    if not positive:
        first = next(iter(options.values()))
        return first[0], first[1], None

    order = ["ttm", "latest", "avg3"]
    key = next((k for k in order if k in dict(positive)), positive[0][0])
    value, label = options[key]
    note = None
    if chosen:
        note = (f"ฐานที่เลือกไว้ ({chosen[1]}) ให้ FCF ติดลบ {chosen[0]:,.0f} "
                f"ซึ่งเกิดจากวัฏจักรการลงทุน ไม่ใช่เพราะกิจการขาดทุน "
                f"ระบบจึงเปลี่ยนไปใช้ {label} ที่ {value:,.0f} แทน "
                f"เพื่อไม่ให้เข้าโหมดบริษัทขาดทุนทั้งที่ยังสร้างเงินสดได้ "
                f"— เลือกฐานเองได้ในแถบซ้าย")
    return value, label + " (สลับอัตโนมัติ)", note


GROWTH_CAP = 0.25   # no company compounds faster than this for a decade
GROWTH_FLOOR = -0.05


def default_growth(stmts: dict, analyst: dict) -> dict:
    """Stage-1 growth: the average of the analyst view and the realised record.

    Hanging a ten-year assumption on a single next-year estimate is fragile -
    Coca-Cola's +1y revenue estimate was 0.2% while its five-year CAGR was 3.7%,
    and using either alone produces a very different valuation. Free-cash-flow
    CAGR is deliberately only a fallback: it swings from -18% to +194% across
    ordinary large caps.
    """
    inputs = {}
    rev_est = analyst.get("revenue_estimate", pd.DataFrame())
    if not rev_est.empty and "+1y" in rev_est.index and "growth" in rev_est.columns:
        try:
            g = float(rev_est.loc["+1y", "growth"])
            if not pd.isna(g) and -0.30 < g < 2.0:
                inputs["ประมาณการนักวิเคราะห์ (+1 ปี)"] = g
        except Exception:
            pass

    grw = m.growth(stmts)
    rev_cagr = grw.get("revenue_cagr")
    if rev_cagr is not None and -0.30 < rev_cagr < 2.0:
        inputs["รายได้ CAGR ย้อนหลัง"] = rev_cagr

    if not inputs:
        fcf_cagr = grw.get("fcf_cagr")
        if fcf_cagr is not None and -0.20 < fcf_cagr < 0.60:
            inputs["FCF CAGR ย้อนหลัง"] = fcf_cagr

    if inputs:
        raw = float(np.mean(list(inputs.values())))
        source = "เฉลี่ยจาก " + " + ".join(f"{k} {v:.1%}" for k, v in inputs.items())
    else:
        raw, source = 0.06, "ค่าเริ่มต้น 6% (ไม่มีฐานข้อมูลพอ)"

    clipped = float(np.clip(raw, GROWTH_FLOOR, GROWTH_CAP))
    return {"growth": clipped, "raw": raw, "source": source,
            "inputs": inputs, "capped": abs(clipped - raw) > 1e-9}


def analyse(bundle: dict, assumptions: dict | None = None) -> dict:
    cfg = {**DEFAULTS, **(assumptions or {})}
    info = bundle["info"]
    stmts = bundle["statements"]
    analyst = bundle["analyst"]
    holders = bundle["holders"]

    basis = m.Basis(stmts)
    ratios = {
        "liquidity": m.liquidity(stmts, basis),
        "leverage": m.leverage(info, stmts, basis),
        "profitability": m.profitability(info, stmts, basis),
        "growth": m.growth(stmts),
        "dupont": m.dupont(stmts, basis),
    }
    snapshot = m.valuation_snapshot(info, stmts, basis)
    applic = m.applicability(info, stmts)

    f_score = sc.piotroski(stmts)
    z_score = sc.altman_z(info, stmts)
    m_score = sc.beneish_m(info, stmts)
    health = sc.health_score(info, stmts, ratios, f_score, z_score)
    flags = sc.risk_flags(info, stmts, ratios, z_score, m_score)

    wacc_info = val.estimate_wacc(info, stmts, bundle["risk_free"],
                                  cfg["erp"], cfg["wacc_override"], basis)
    wacc = wacc_info["wacc"]

    fcf0, fcf_basis_label, fcf_note = base_fcf(stmts, cfg["fcf_basis"])
    fcf_options = _fcf_options(stmts)
    growth_info = default_growth(stmts, analyst)
    g1, g1_source = growth_info["growth"], growth_info["source"]
    if cfg["growth_override"] is not None:
        g1, g1_source = cfg["growth_override"], "ผู้ใช้กำหนดเอง"
        growth_info = {**growth_info, "growth": g1, "source": g1_source, "capped": False}
    g_term = cfg["terminal_growth"]

    bs = stmts.get("balance", pd.DataFrame())
    inc = stmts.get("income", pd.DataFrame())
    # Net debt on the same most-recent-quarter basis as the ratios; the annual
    # figure can be months stale and it comes straight off the fair value.
    net_debt = basis.net_debt()
    if net_debt is None:
        net_debt = m.get_net_debt(bs) or 0.0
    shares = info.get("sharesOutstanding") or m.pick(inc, m.DILUTED_SHARES)
    price = snapshot["price"]

    dcf_result = {"ok": False, "reason": ""}
    dcf_mode = "none"
    if applic["is_fund"]:
        dcf_result["reason"] = ("กองทุน/ETF ไม่มีงบการเงินของตัวเอง — เครื่องมือนี้วิเคราะห์หุ้นรายตัว "
                                "ถ้าต้องการดู ETF ให้ดูที่ส่วนประกอบภายในกองแทน")
    elif applic["is_financial"]:
        dcf_result["reason"] = ("DCF บนกระแสเงินสดของสถาบันการเงินไม่มีความหมาย "
                                "เพราะเงินฝากและสินเชื่อถูกนับรวมในกิจกรรมดำเนินงาน "
                                "ให้ประเมินด้วย P/B และ ROE แทน")
    elif fcf0 is not None and fcf0 > 0:
        dcf_mode = "standard"
        dcf_result = val.dcf(fcf0, wacc, g1, g_term, net_debt, shares,
                             cfg["years"], cfg["high_years"])
    else:
        dcf_mode = "revenue_path"
        revenue = m.pick(inc, m.REVENUE)
        cur_margin = m.div(fcf0, revenue) if (fcf0 is not None and revenue) else -0.10
        rev_growth = cfg["revenue_growth_override"]
        if rev_growth is None:
            rev_growth = max(g1, 0.10)
        dcf_result = val.dcf_from_revenue_path(
            revenue, rev_growth, cfg["target_fcf_margin"], wacc, g_term,
            net_debt, shares, cfg["years"], cfg["high_years"],
            current_margin=float(np.clip(cur_margin if cur_margin is not None else -0.10, -0.50, 0.0)))
        dcf_result["reason"] = ("FCF ล่าสุดติดลบ จึงประเมินจากเส้นทางรายได้และอัตรากำไรเป้าหมาย "
                                "แทนการต่อยอดจาก FCF ที่ติดลบ")

    fair_value = dcf_result.get("per_share") if dcf_result.get("ok") else None
    upside = (fair_value / price - 1) if (fair_value and price) else None
    mos_price = fair_value * (1 - cfg["margin_of_safety"]) if fair_value else None

    if applic["dcf_standard"]:
        reverse = val.reverse_dcf(price, fcf0, wacc, g_term, net_debt, shares,
                                  cfg["years"], cfg["high_years"])
    else:
        reverse = {"solved": False,
                   "reason": "ต้องมี FCF ตั้งต้นเป็นบวก และไม่ใช่สถาบันการเงิน"}

    reverse_view = None
    if reverse.get("solved"):
        analyst_growth = None
        rev_est = analyst.get("revenue_estimate", pd.DataFrame())
        if not rev_est.empty and "+1y" in rev_est.index and "growth" in rev_est.columns:
            try:
                candidate = float(rev_est.loc["+1y", "growth"])
                analyst_growth = None if pd.isna(candidate) else candidate
            except Exception:
                pass
        reverse_view = val.reverse_verdict(
            reverse["implied_growth"],
            {"รายได้ CAGR ย้อนหลัง": ratios["growth"]["revenue_cagr"],
             "FCF CAGR ย้อนหลัง": ratios["growth"]["fcf_cagr"]},
            analyst_growth)

    sensitivity = (val.sensitivity_grid(fcf0, g1, net_debt, shares, wacc, g_term,
                                        cfg["years"], cfg["high_years"])
                   if dcf_mode == "standard" else pd.DataFrame())

    # Form 4 carries real transaction prices, but only holders above 10% must
    # file one. Checking that first keeps the EDGAR calls out of the common case
    # where no institution is anywhere near the threshold.
    institutions = own.top_holders(holders, "institutional_holders")
    big_holders = own.ten_percent_holders(institutions)
    form4 = own.form4_summary(
        ds.get_institutional_form4(bundle["ticker"], big_holders) if big_holders
        else {"available": False,
              "reason": "ไม่มีสถาบันใดถือเกิน 10% — SEC บังคับให้ยื่น Form 4 "
                        "(ที่เดียวที่มีราคาซื้อขายจริง) เฉพาะผู้ถือเกิน 10% เท่านั้น"},
        snapshot["price"])

    hist_mult = val.historical_multiples(info, stmts, bundle["prices"])
    targets = val.price_targets(info, analyst, stmts, hist_mult, dcf_result, wacc,
                                price, net_debt, shares, g1, g_term,
                                cfg["years"], cfg["high_years"])

    return {
        "ticker": bundle["ticker"],
        "info": info,
        "statements": stmts,
        "analyst": analyst,
        "prices": bundle.get("prices", pd.DataFrame()),
        "sec": bundle.get("sec", {}),
        "news": bundle.get("news", []),
        "fetched_at": bundle.get("fetched_at"),
        "currency": info.get("financialCurrency") or info.get("currency") or "USD",
        "config": cfg,
        "ratios": ratios,
        "snapshot": snapshot,
        "applicability": applic,
        "history": m.history_table(stmts),
        "margin_history": m.margin_history(stmts),
        "cash_series": m.row_series(bs, m.CASH),
        "scores": {"piotroski": f_score, "altman": z_score, "beneish": m_score},
        "health": health,
        "flags": flags,
        "wacc": wacc_info,
        "dcf": {**dcf_result, "mode": dcf_mode, "base_fcf": fcf0,
                "base_fcf_label": fcf_basis_label, "base_fcf_note": fcf_note,
                "base_fcf_options": {k: v[0] for k, v in fcf_options.items()},
                "growth": g1,
                "growth_source": g1_source, "growth_info": growth_info,
                "terminal_growth": g_term,
                "fair_value": fair_value, "upside": upside,
                "margin_of_safety_price": mos_price, "net_debt": net_debt,
                "shares": shares},
        "reverse_dcf": {**reverse, "view": reverse_view},
        "sensitivity": sensitivity,
        "multiples": hist_mult,
        "targets": targets,
        "next_report": m.next_report(bundle.get("earnings", {})),
        "earnings_record": m.earnings_track_record(bundle.get("earnings", {})),
        "estimate_revisions": m.estimate_revisions(bundle.get("earnings", {})),
        "estimates": {"eps": analyst.get("earnings_estimate", pd.DataFrame()),
                      "revenue": analyst.get("revenue_estimate", pd.DataFrame())},
        "shareholder_yield": m.shareholder_yield(info, stmts, snapshot["market_cap"], basis),
        "basis": {"flow": basis.flow_label, "balance": basis.balance_label},
        "ownership": own.breakdown(info, holders),
        "institutions": institutions,
        "funds": own.top_holders(holders, "mutualfund_holders"),
        "insiders": own.insider_activity(holders),
        "accumulation": own.accumulation_prices(holders, bundle.get("prices", pd.DataFrame()),
                                                snapshot["price"]),
        "form4": form4,
        "officers": own.officers(info),
        "share_count": own.share_count(stmts),
    }
