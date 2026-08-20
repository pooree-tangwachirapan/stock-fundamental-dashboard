"""Plotly figures. One dark palette, applied everywhere by :func:`_style`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BG = "#0e1117"
GRID = "#21262d"
TEXT = "#e6edf3"
MUTED = "#8b95a5"
BLUE = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
AMBER = "#fbbf24"
PURPLE = "#a78bfa"
TEAL = "#2dd4bf"
SERIES = [BLUE, GREEN, AMBER, PURPLE, TEAL, RED]


def _style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=TEXT, size=12),
        height=height,
        margin=dict(l=50, r=25, t=45, b=45),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def empty(message: str = "ไม่มีข้อมูลเพียงพอ") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=MUTED, size=14))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, height=220, legend=False)


def _scale(values):
    """Pick a readable unit so axes read 45.2B rather than 45,200,000,000."""
    clean = [abs(v) for v in values if v is not None and not pd.isna(v)]
    peak = max(clean) if clean else 0
    if peak >= 1e12:
        return 1e12, "ล้านล้าน"
    if peak >= 1e9:
        return 1e9, "พันล้าน"
    if peak >= 1e6:
        return 1e6, "ล้าน"
    return 1.0, ""


# --------------------------------------------------------------
# Income & margins
# --------------------------------------------------------------

def revenue_profit(history: pd.DataFrame, currency: str = "USD") -> go.Figure:
    wanted = ["Revenue", "Gross Profit", "Operating Income", "Net Income"]
    rows = [r for r in wanted if r in history.index]
    if history.empty or not rows:
        return empty()
    all_vals = [v for r in rows for v in history.loc[r].tolist()]
    unit, label = _scale(all_vals)
    fig = go.Figure()
    for i, row in enumerate(rows):
        fig.add_bar(name=row, x=list(history.columns),
                    y=[(v / unit) if v is not None else None for v in history.loc[row]],
                    marker_color=SERIES[i % len(SERIES)])
    fig.update_layout(barmode="group",
                      title=f"รายได้และกำไร 5 ปี ({label} {currency})",
                      yaxis_title=f"{label} {currency}")
    return _style(fig, 400)


def margins(margin_df: pd.DataFrame) -> go.Figure:
    if margin_df is None or margin_df.empty:
        return empty()
    fig = go.Figure()
    for i, col in enumerate(margin_df.columns):
        fig.add_scatter(x=list(margin_df.index), y=margin_df[col], mode="lines+markers",
                        name=col, line=dict(color=SERIES[i % len(SERIES)], width=2.5))
    fig.update_layout(title="อัตรากำไร (%)", yaxis_title="%")
    return _style(fig, 340)


def fcf_vs_income(history: pd.DataFrame, currency: str = "USD") -> go.Figure:
    if history.empty or "Net Income" not in history.index or "Free Cash Flow" not in history.index:
        return empty("ไม่มีข้อมูล Free Cash Flow (พบบ่อยในกลุ่มธนาคาร)")
    unit, label = _scale(list(history.loc["Net Income"]) + list(history.loc["Free Cash Flow"]))
    fig = go.Figure()
    fig.add_bar(name="กำไรสุทธิ", x=list(history.columns),
                y=[v / unit if v is not None else None for v in history.loc["Net Income"]],
                marker_color=BLUE)
    fig.add_bar(name="กระแสเงินสดอิสระ (FCF)", x=list(history.columns),
                y=[v / unit if v is not None else None for v in history.loc["Free Cash Flow"]],
                marker_color=GREEN)
    fig.update_layout(barmode="group", title=f"คุณภาพกำไร: FCF เทียบกำไรสุทธิ ({label} {currency})",
                      yaxis_title=f"{label} {currency}")
    return _style(fig, 360)


def cash_vs_debt(history: pd.DataFrame, cash_series: pd.Series, currency: str = "USD") -> go.Figure:
    if history.empty or "Total Debt" not in history.index:
        return empty()
    debt = history.loc["Total Debt"]
    cash_vals = list(cash_series.values) if cash_series is not None and not cash_series.empty else []
    unit, label = _scale(list(debt) + cash_vals)
    fig = go.Figure()
    fig.add_bar(name="หนี้สินรวม", x=list(history.columns),
                y=[v / unit if v is not None else None for v in debt], marker_color=RED)
    if cash_vals:
        # Keep the series exactly as long as the x-axis: trim extra periods from
        # the left, pad missing ones, so a bar never lands under the wrong year.
        cash_vals = cash_vals[-len(history.columns):]
        pad = [None] * (len(history.columns) - len(cash_vals))
        fig.add_bar(name="เงินสด", x=list(history.columns),
                    y=pad + [v / unit for v in cash_vals], marker_color=GREEN)
    fig.update_layout(barmode="group", title=f"เงินสด เทียบ หนี้สิน ({label} {currency})",
                      yaxis_title=f"{label} {currency}")
    return _style(fig, 360)


# --------------------------------------------------------------
# Scores
# --------------------------------------------------------------

def health_gauge(score, grade: str) -> go.Figure:
    if score is None:
        return empty("ข้อมูลไม่พอคำนวณคะแนน")
    color = GREEN if score >= 65 else AMBER if score >= 45 else RED
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": f" / 100  ({grade})", "font": {"size": 30, "color": TEXT}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": MUTED},
            "bar": {"color": color, "thickness": 0.75},
            "bgcolor": BG,
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "#3d1d1d"},
                {"range": [35, 65], "color": "#3d331d"},
                {"range": [65, 100], "color": "#1d3d24"},
            ],
        },
    ))
    return _style(fig, 240, legend=False)


def pillar_bars(pillars: dict) -> go.Figure:
    rows = [(name, data["pct"]) for name, data in pillars.items() if data.get("pct") is not None]
    if not rows:
        return empty()
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [GREEN if v >= 65 else AMBER if v >= 45 else RED for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:.0f}%" for v in values], textposition="auto"))
    fig.update_layout(title="คะแนนรายด้าน (%)", xaxis=dict(range=[0, 100]))
    return _style(fig, 300, legend=False)


# --------------------------------------------------------------
# Valuation
# --------------------------------------------------------------

def dcf_projection(rows: list, currency: str = "USD") -> go.Figure:
    if not rows:
        return empty()
    unit, label = _scale([r["fcf"] for r in rows] + [r.get("pv", 0) for r in rows])
    years = [f"ปี {r['year']}" for r in rows]
    fig = go.Figure()
    fig.add_bar(name="FCF ที่คาด", x=years, y=[r["fcf"] / unit for r in rows], marker_color=BLUE)
    fig.add_bar(name="มูลค่าปัจจุบัน (PV)", x=years,
                y=[r.get("pv", 0) / unit for r in rows], marker_color=GREEN)
    fig.update_layout(barmode="group", title=f"กระแสเงินสดที่พยากรณ์และมูลค่าปัจจุบัน ({label} {currency})",
                      yaxis_title=f"{label} {currency}")
    return _style(fig, 360)


def sensitivity_heatmap(grid: pd.DataFrame, price: float | None = None) -> go.Figure:
    if grid is None or grid.empty:
        return empty()
    z = grid.values.astype(float)
    text = [[("-" if np.isnan(v) else f"{v:,.0f}") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=list(grid.columns), y=list(grid.index),
        text=text, texttemplate="%{text}",
        colorscale=[[0, "#5b2222"], [0.5, "#3a3f2a"], [1, "#1d4a2b"]],
        zmid=price if price else None,
        colorbar=dict(title="มูลค่า/หุ้น"),
    ))
    title = "ความอ่อนไหวของมูลค่า: WACC x Terminal growth"
    if price:
        title += f" (สีกลาง = ราคาปัจจุบัน {price:,.2f})"
    fig.update_layout(title=title)
    return _style(fig, 380, legend=False)


def reverse_dcf_compare(implied: float, refs: dict) -> go.Figure:
    if implied is None:
        return empty()
    labels = ["ตลาดคาดการณ์ (Implied)"] + list(refs.keys())
    values = [implied * 100] + [v * 100 for v in refs.values()]
    colors = [PURPLE] + [BLUE] * len(refs)
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors,
                           text=[f"{v:.1f}%" for v in values], textposition="outside"))
    fig.update_layout(title="การเติบโตที่ราคาปัจจุบัน 'สั่งไว้' เทียบกับผลงานจริง",
                      yaxis_title="% ต่อปี")
    return _style(fig, 340, legend=False)


def price_targets(horizons: list, price: float, currency: str = "USD") -> go.Figure:
    rows = [h for h in horizons if h.get("base")]
    if not rows or not price:
        return empty("ไม่มีเป้าหมายราคาที่คำนวณได้")
    fig = go.Figure()
    for h in rows:
        lo = h.get("bear") or h["base"]
        hi = h.get("bull") or h["base"]
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[h["label"], h["label"]], mode="lines",
            line=dict(color=MUTED, width=8), showlegend=False,
            hovertemplate="ช่วง %{x:,.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[h["base"]], y=[h["label"]], mode="markers+text",
            marker=dict(color=GREEN if h["base"] >= price else RED, size=16,
                        line=dict(color=BG, width=2)),
            text=[f"{h['base']:,.2f}"], textposition="top center",
            showlegend=False, hovertemplate="เป้าหมาย %{x:,.2f}<extra></extra>"))
    fig.add_vline(x=price, line=dict(color=AMBER, width=2, dash="dash"),
                  annotation_text=f"ราคาปัจจุบัน {price:,.2f}", annotation_position="top")
    fig.update_layout(title=f"เป้าหมายราคา Bear / Base / Bull ({currency})",
                      xaxis_title=currency)
    return _style(fig, 320, legend=False)


def multiples_history(table: pd.DataFrame, summary: dict, metric: str = "P/E") -> go.Figure:
    if table is None or table.empty or metric not in table.columns:
        return empty()
    series = table[metric].dropna()
    if series.empty:
        return empty()
    fig = go.Figure()
    fig.add_bar(x=list(series.index), y=series.values, marker_color=BLUE, name=metric)
    stats = summary.get(metric)
    if stats:
        fig.add_hline(y=stats["median"], line=dict(color=AMBER, dash="dash"),
                      annotation_text=f"มัธยฐาน {stats['median']:.1f}")
    fig.update_layout(title=f"{metric} ย้อนหลัง — ตลาดเคยให้มูลค่าเท่าไร")
    return _style(fig, 320, legend=False)


def price_history(prices: pd.DataFrame, fair_value: float | None = None,
                  currency: str = "USD") -> go.Figure:
    if prices is None or prices.empty or "Close" not in prices.columns:
        return empty()
    fig = go.Figure()
    fig.add_scatter(x=prices.index, y=prices["Close"], mode="lines",
                    name="ราคาปิด", line=dict(color=BLUE, width=2))
    if fair_value and fair_value > 0:
        fig.add_hline(y=fair_value, line=dict(color=GREEN, dash="dash"),
                      annotation_text=f"มูลค่าเหมาะสม DCF {fair_value:,.2f}")
    fig.update_layout(title=f"ราคาย้อนหลัง 5 ปี ({currency})")
    return _style(fig, 340, legend=False)


# --------------------------------------------------------------
# Ownership
# --------------------------------------------------------------

def ownership_donut(parts: list) -> go.Figure:
    if not parts:
        return empty("ไม่มีข้อมูลโครงสร้างผู้ถือหุ้น")
    labels = [p[0] for p in parts]
    values = [p[1] * 100 for p in parts]
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.55,
                           marker=dict(colors=[PURPLE, BLUE, MUTED],
                                       line=dict(color=BG, width=2)),
                           textinfo="label+percent"))
    fig.update_layout(title="โครงสร้างผู้ถือหุ้น")
    return _style(fig, 340, legend=False)


def holders_bar(table: pd.DataFrame) -> go.Figure:
    if table is None or table.empty or "ผู้ถือหุ้น" not in table.columns:
        return empty()
    col = "% ถือครอง" if "% ถือครอง" in table.columns else None
    if col is None:
        return empty()
    df = table.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=df[col] * 100, y=df["ผู้ถือหุ้น"], orientation="h",
                           marker_color=BLUE,
                           text=[f"{v * 100:.2f}%" for v in df[col]], textposition="auto"))
    fig.update_layout(title="ผู้ถือหุ้นสถาบันรายใหญ่", xaxis_title="% ของหุ้นทั้งหมด")
    return _style(fig, 380, legend=False)


def share_count(series: pd.Series) -> go.Figure:
    if series is None or series.empty:
        return empty()
    unit, label = _scale(list(series.values))
    fig = go.Figure(go.Scatter(x=list(series.index), y=series.values / unit,
                               mode="lines+markers", line=dict(color=AMBER, width=3),
                               fill="tozeroy", fillcolor="rgba(251,191,36,0.12)"))
    fig.update_layout(title=f"จำนวนหุ้น ({label}หุ้น) — ซื้อคืนหรือ dilute",
                      yaxis_title=f"{label}หุ้น")
    return _style(fig, 300, legend=False)


# --------------------------------------------------------------
# Figure set
# --------------------------------------------------------------

def build_all(analysis: dict) -> dict:
    """Every figure, keyed by name, so UI and report never drift apart."""
    cur = analysis["currency"]
    history = analysis["history"]
    dcf = analysis["dcf"]
    figs = {
        "revenue_profit": revenue_profit(history, cur),
        "margins": margins(analysis["margin_history"]),
        "fcf_vs_income": fcf_vs_income(history, cur),
        "cash_vs_debt": cash_vs_debt(history, analysis["cash_series"], cur),
        "health_gauge": health_gauge(analysis["health"]["score"], analysis["health"]["grade"]),
        "pillars": pillar_bars(analysis["health"]["pillars"]),
        "price_history": price_history(analysis.get("prices"), dcf.get("fair_value"), cur),
        "ownership": ownership_donut(analysis["ownership"]["parts"]),
        "holders": holders_bar(analysis["institutions"]),
        "share_count": share_count(analysis["share_count"].get("series")),
        "targets": price_targets(analysis["targets"]["horizons"],
                                 analysis["snapshot"]["price"], cur),
    }
    figs["dcf_projection"] = (dcf_projection(dcf.get("rows", []), cur)
                              if dcf.get("ok") else empty("DCF ใช้ไม่ได้กับกิจการนี้"))
    figs["sensitivity"] = (sensitivity_heatmap(analysis["sensitivity"], analysis["snapshot"]["price"])
                           if not analysis["sensitivity"].empty
                           else empty("ไม่มีตาราง sensitivity สำหรับโหมดนี้"))
    rv = analysis["reverse_dcf"]
    figs["reverse_dcf"] = (reverse_dcf_compare(rv["implied_growth"], rv["view"]["refs"])
                           if rv.get("solved") and rv.get("view")
                           else empty(rv.get("reason", "Reverse DCF ใช้ไม่ได้")))
    mult = analysis["multiples"]
    figs["multiples"] = (multiples_history(mult["table"], mult["summary"], "P/E")
                         if mult.get("available") else empty("ไม่มี P/E ย้อนหลังเพียงพอ"))
    return figs
