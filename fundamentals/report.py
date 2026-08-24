"""
Standalone HTML report.

Self-contained by default: the Plotly bundle is inlined once, so the file opens
correctly with no network connection years from now. That costs about 3 MB; pass
``inline_plotly=False`` for a ~60 KB file that needs the CDN.
"""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import plotly.io as pio

from . import fmt
from . import ownership as own_mod

CSS = """
:root{--bg:#0e1117;--panel:#161b26;--panel2:#1a1f2e;--line:#262d3d;--text:#e6edf3;
--muted:#8b95a5;--blue:#58a6ff;--green:#3fb950;--red:#f85149;--amber:#fbbf24;--purple:#a78bfa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font-family:"Segoe UI",-apple-system,"Noto Sans Thai",Tahoma,sans-serif;line-height:1.6}
.wrap{max-width:1180px;margin:0 auto;padding:32px 20px 64px}
header{border-bottom:1px solid var(--line);padding-bottom:20px;margin-bottom:28px}
h1{margin:0 0 6px;font-size:2rem}
h2{font-size:1.25rem;margin:36px 0 14px;padding:10px 16px;border-left:4px solid var(--blue);
background:linear-gradient(90deg,rgba(31,111,235,.14),transparent);border-radius:0 8px 8px 0}
h3{font-size:1rem;color:var(--muted);margin:22px 0 8px;font-weight:600}
.sub{color:var(--muted);font-size:.92rem}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));margin:14px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
.card .k{color:var(--muted);font-size:.78rem;margin-bottom:6px;letter-spacing:.02em}
.card .v{font-size:1.45rem;font-weight:700}
.good{color:var(--green)}.bad{color:var(--red)}.warn{color:var(--amber)}.muted{color:var(--muted)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;margin:14px 0}
.flag{padding:10px 14px;border-radius:8px;margin:8px 0;border-left:4px solid var(--muted);
background:var(--panel2);font-size:.94rem}
.flag.red{border-left-color:var(--red)}.flag.amber{border-left-color:var(--amber)}
.flag.good{border-left-color:var(--green)}
.note{background:rgba(88,166,255,.08);border:1px solid rgba(88,166,255,.25);border-radius:8px;
padding:12px 16px;margin:12px 0;font-size:.9rem;color:#c9d6e4}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
thead th{color:var(--muted);font-weight:600;background:var(--panel2)}
tbody tr:hover{background:rgba(255,255,255,.02)}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.chart{margin:10px 0 22px}
ul.links{list-style:none;padding:0;margin:8px 0}
ul.links li{padding:7px 0;border-bottom:1px solid var(--line)}
a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.badge{display:inline-block;padding:3px 11px;border-radius:20px;font-size:.75rem;
font-weight:600;margin-right:6px}
.badge.g{background:rgba(63,185,80,.18);color:var(--green);border:1px solid rgba(63,185,80,.5)}
.badge.b{background:rgba(248,81,73,.18);color:var(--red);border:1px solid rgba(248,81,73,.5)}
.badge.w{background:rgba(251,191,36,.18);color:var(--amber);border:1px solid rgba(251,191,36,.5)}
footer{margin-top:48px;padding-top:20px;border-top:1px solid var(--line);
color:var(--muted);font-size:.83rem}
@media(max-width:640px){.wrap{padding:18px 12px 40px}h1{font-size:1.5rem}.card .v{font-size:1.2rem}}
"""


def esc(text) -> str:
    return html.escape(str(text)) if text is not None else ""


def card(label: str, value: str, cls: str = "") -> str:
    return f'<div class="card"><div class="k">{esc(label)}</div><div class="v {cls}">{value}</div></div>'


def table(df: pd.DataFrame, formatters: dict | None = None, index_name: str = "") -> str:
    if df is None or df.empty:
        return '<p class="muted">ไม่มีข้อมูล</p>'
    styled = df.copy()
    if formatters:
        for col, func in formatters.items():
            if col in styled.columns:
                styled[col] = styled[col].map(func)
    # Last line of defence: a raw nan in a table reads as a real measurement.
    styled = styled.astype(object).where(pd.notna(styled), fmt.DASH)
    head = "".join(f"<th>{esc(c)}</th>" for c in styled.columns)
    body = ""
    for idx, row in styled.iterrows():
        cells = "".join(f"<td>{esc(v)}</td>" for v in row)
        body += f"<tr><th>{esc(idx)}</th>{cells}</tr>"
    return (f'<div class="scroll"><table><thead><tr><th>{esc(index_name)}</th>{head}</tr>'
            f"</thead><tbody>{body}</tbody></table></div>")


def _section_overview(a: dict, figs: dict, chart) -> str:
    info, snap, health = a["info"], a["snapshot"], a["health"]
    cur = a["currency"]
    dcf = a["dcf"]
    grade_cls = {"A": "good", "B": "good", "C": "warn", "D": "bad", "F": "bad"}.get(health["grade"], "muted")

    cards = "".join([
        card("ราคาปัจจุบัน", fmt.money(snap["price"], cur)),
        card("มูลค่าตลาด", fmt.big(snap["market_cap"], cur)),
        card("P/E (ย้อนหลัง)", fmt.ratio(snap["pe_trailing"], 1, "")),
        card("P/B", fmt.ratio(snap["pb"], 2, "")),
        card("EV/EBITDA", fmt.ratio(snap["ev_ebitda"], 1, "")),
        card("อัตราปันผล", fmt.pct(snap["dividend_yield"], 2)),
        card("คะแนนสุขภาพงบ", f'{health["score"] if health["score"] is not None else fmt.DASH} ({health["grade"]})', grade_cls),
        card("มูลค่าเหมาะสม DCF", fmt.money(dcf.get("fair_value"), cur),
             fmt.tone(dcf.get("upside"), good_above=0.0, bad_below=-0.001)),
    ])

    flags = "".join(f'<div class="flag {f["level"]}">{esc(f["text"])}</div>' for f in a["flags"])

    upside_line = ""
    if dcf.get("upside") is not None:
        word = "ต่ำกว่า" if dcf["upside"] > 0 else "สูงกว่า"
        upside_line = (f'<div class="note">DCF ประเมินมูลค่าเหมาะสมที่ '
                       f'<b>{fmt.money(dcf["fair_value"], cur)}</b> ต่อหุ้น — ราคาปัจจุบัน{word}มูลค่านี้ '
                       f'<b class="{fmt.tone(dcf["upside"], good_above=0.0, bad_below=-0.001)}">'
                       f'{fmt.signed_pct(dcf["upside"])}</b> '
                       f'(ซื้อโดยมีส่วนเผื่อความปลอดภัย {a["config"]["margin_of_safety"]:.0%} ที่ '
                       f'{fmt.money(dcf.get("margin_of_safety_price"), cur)})</div>')

    return f"""<h2>ภาพรวม</h2>
<div class="grid">{cards}</div>
{upside_line}
<div class="chart">{chart(figs["health_gauge"])}</div>
<div class="chart">{chart(figs["pillars"])}</div>
<h3>สัญญาณความเสี่ยงที่ตรวจพบ</h3>
{flags}
<div class="chart">{chart(figs["price_history"])}</div>"""


def _section_company(a: dict) -> str:
    info, sec = a["info"], a["sec"]
    summary = info.get("longBusinessSummary") or "ไม่มีคำอธิบายธุรกิจ"
    facts = "".join([
        card("กลุ่มอุตสาหกรรม", esc(info.get("sector") or fmt.DASH)),
        card("อุตสาหกรรมย่อย", esc(info.get("industry") or fmt.DASH)),
        card("การจัดประเภทของ SEC", esc(sec.get("sic") or fmt.DASH)),
        card("จำนวนพนักงาน", fmt.num(info.get("fullTimeEmployees"))),
        card("ตลาดที่จดทะเบียน", esc(", ".join(sec.get("exchanges") or []) or info.get("exchange") or fmt.DASH)),
        card("รัฐที่จดทะเบียน", esc(sec.get("state") or fmt.DASH)),
    ])
    links = ""
    if info.get("website"):
        links += f'<li>เว็บไซต์บริษัท — <a href="{esc(info["website"])}">{esc(info["website"])}</a></li>'
    if info.get("irWebsite"):
        links += f'<li>นักลงทุนสัมพันธ์ — <a href="{esc(info["irWebsite"])}">{esc(info["irWebsite"])}</a></li>'
    for f in sec.get("filings", []):
        label = {"10-K": "รายงานประจำปี 10-K (Item 1 = ธุรกิจและสินค้า, Item 1A = ความเสี่ยง)",
                 "DEF 14A": "หนังสือเชิญประชุมผู้ถือหุ้น DEF 14A (ค่าตอบแทนผู้บริหาร)",
                 "10-Q": "งบไตรมาส 10-Q", "8-K": "รายงานเหตุการณ์สำคัญ 8-K"}.get(f["form"], f["form"])
        links += f'<li>{esc(f["date"])} — <a href="{esc(f["url"])}">{esc(label)}</a></li>'
    news = "".join(
        f'<li>{esc(n.get("date"))} — <a href="{esc(n.get("url"))}">{esc(n.get("title"))}</a> '
        f'<span class="muted">{esc(n.get("publisher"))}</span></li>'
        for n in a.get("news", []) if n.get("title"))

    return f"""<h2>บริษัททำอะไร ขายอะไร</h2>
<div class="grid">{facts}</div>
<div class="panel"><p>{esc(summary)}</p></div>
<h3>เอกสารต้นทาง (อ่านวิสัยทัศน์และแผนจากปากผู้บริหารเอง)</h3>
<ul class="links">{links or '<li class="muted">ไม่พบเอกสาร</li>'}</ul>
{f'<h3>ข่าวล่าสุด</h3><ul class="links">{news}</ul>' if news else ''}"""


def _section_strength(a: dict, figs: dict, chart) -> str:
    liq, lev = a["ratios"]["liquidity"], a["ratios"]["leverage"]
    cur = a["currency"]
    financial = a["applicability"]["is_financial"]
    scores = a["scores"]

    if financial:
        cards = "".join([
            card("ส่วนของผู้ถือหุ้น/สินทรัพย์", fmt.pct(lev["equity_to_assets"]),
                 fmt.tone(lev["equity_to_assets"], 0.08, 0.05)),
            card("หนี้สินรวม", fmt.big(lev["total_debt"], cur)),
            card("หนี้/ส่วนของผู้ถือหุ้น", fmt.ratio(lev["debt_to_equity"])),
            card("เงินสด", fmt.big(lev["cash"], cur)),
        ])
        bank_note = ('<div class="note">กิจการนี้เป็นสถาบันการเงิน จึงไม่แสดง Current ratio, '
                     'Net debt/EBITDA, ความสามารถจ่ายดอกเบี้ย และ Altman Z-Score '
                     'เพราะเงินฝากและสินเชื่อทำให้ตัวเลขเหล่านี้ไม่มีความหมาย '
                     'ให้ดูความหนาของทุน (ส่วนของผู้ถือหุ้น/สินทรัพย์) และ ROE แทน</div>')
    else:
        cards = "".join([
            card("Current ratio", fmt.ratio(liq["current_ratio"]), fmt.tone(liq["current_ratio"], 1.5, 1.0)),
            card("Quick ratio", fmt.ratio(liq["quick_ratio"]), fmt.tone(liq["quick_ratio"], 1.0, 0.7)),
            card("หนี้/ส่วนของผู้ถือหุ้น", fmt.ratio(lev["debt_to_equity"])),
            card("หนี้สุทธิ/EBITDA", fmt.ratio(lev["net_debt_to_ebitda"])),
            card("ความสามารถจ่ายดอกเบี้ย", fmt.ratio(lev["interest_coverage"], 1),
                 fmt.tone(lev["interest_coverage"], 5, 2)),
            card("หนี้สุทธิ", fmt.big(lev["net_debt"], cur)),
            card("เงินสด", fmt.big(lev["cash"], cur)),
            card("เงินทุนหมุนเวียน", fmt.big(liq["working_capital"], cur)),
        ])
        bank_note = ""

    f = scores["piotroski"]
    if f.get("available"):
        rows = "".join(
            f'<tr><td style="text-align:left">{"✅" if s["pass"] else ("⚪" if s["pass"] is None else "❌")} '
            f'{esc(s["label"])}</td><td>{esc(s["detail"])}</td></tr>' for s in f["signals"])
        skipped = f' <span class="muted">(ข้ามไป {f["skipped"]} ข้อเพราะไม่มีข้อมูล)</span>' if f["skipped"] else ""
        piotroski = (f'<h3>Piotroski F-Score — {f["score"]}/{f["max"]} ({f["grade"]}) {esc(f["verdict"])}{skipped}</h3>'
                     f'<div class="scroll"><table><tbody>{rows}</tbody></table></div>')
    else:
        piotroski = f'<h3>Piotroski F-Score</h3><p class="muted">{esc(f.get("reason"))}</p>'

    z = scores["altman"]
    if z.get("available"):
        badge = {"good": "g", "warn": "w", "bad": "b"}[z["color"]]
        rows = "".join(f'<tr><td style="text-align:left">{esc(c["label"])}</td>'
                       f'<td>{fmt.num(c["value"], 3)}</td><td>x {c["weight"]}</td>'
                       f'<td>{fmt.num(c["contribution"], 3)}</td></tr>' for c in z["components"])
        altman = (f'<h3>Altman Z-Score — {z["score"]:.2f} '
                  f'<span class="badge {badge}">{esc(z["zone"])}</span></h3>'
                  f'<p class="sub">{esc(z["variant"])} · เกณฑ์: ต่ำกว่า {z["thresholds"][0]} = เสี่ยง, '
                  f'สูงกว่า {z["thresholds"][1]} = ปลอดภัย</p>'
                  f'<div class="scroll"><table><thead><tr><th>องค์ประกอบ</th><th>ค่า</th>'
                  f'<th>น้ำหนัก</th><th>ผลรวม</th></tr></thead><tbody>{rows}</tbody></table></div>')
    else:
        altman = f'<h3>Altman Z-Score</h3><p class="muted">{esc(z.get("reason"))}</p>'

    mm = scores["beneish"]
    if mm.get("available"):
        badge = "b" if mm["flagged"] else "g"
        comps = " · ".join(f"{k} {v:.2f}" for k, v in mm["components"].items())
        growth_caveat = ""
        if mm["components"].get("SGI", 0) > 1.5:
            growth_caveat = ('<p class="sub">หมายเหตุ: สูตรนี้ลงโทษบริษัทที่รายได้โตเร็วมากโดยธรรมชาติ '
                             '(SGI สูง) จึงควรอ่านคู่กับเหตุผลเชิงธุรกิจ ไม่ใช่ตัดสินจากตัวเลขอย่างเดียว</p>')
        beneish = (f'<h3>Beneish M-Score — {mm["score"]:.2f} '
                   f'<span class="badge {badge}">{esc(mm["verdict"])}</span></h3>'
                   f'<p class="sub">เกณฑ์: สูงกว่า {mm["threshold"]} = มีสัญญาณ · {esc(comps)}</p>{growth_caveat}')
    else:
        beneish = f'<h3>Beneish M-Score</h3><p class="muted">{esc(mm.get("reason"))}</p>'

    basis = a.get("basis", {})
    return f"""<h2>ความแข็งแกร่งของงบการเงินและหนี้สิน</h2>
{bank_note}
<p class="sub">อัตราส่วนสภาพคล่องและหนี้คำนวณจาก{esc(basis.get("balance", ""))} ·
ตัวเลขงบกำไรขาดทุนใช้{esc(basis.get("flow", ""))}</p>
<div class="grid">{cards}</div>
<div class="chart">{chart(figs["cash_vs_debt"])}</div>
{piotroski}
{altman}
{beneish}"""


def _section_profit(a: dict, figs: dict, chart) -> str:
    prof, dup, grw = a["ratios"]["profitability"], a["ratios"]["dupont"], a["ratios"]["growth"]
    sy = a["shareholder_yield"]
    cur = a["currency"]
    cards = "".join([
        card("รายได้ล่าสุด", fmt.big(prof["revenue"], cur)),
        card("กำไรสุทธิ", fmt.big(prof["net_income"], cur),
             fmt.tone(prof["net_income"], good_above=0, bad_below=0)),
        card("อัตรากำไรขั้นต้น", fmt.pct(prof["gross_margin"])),
        card("อัตรากำไรสุทธิ", fmt.pct(prof["net_margin"])),
        card("ROE", fmt.pct(prof["roe"]), fmt.tone(prof["roe"], 0.15, 0.05)),
        card("ROIC", fmt.pct(prof["roic"]), fmt.tone(prof["roic"], 0.12, 0.05)),
        card("FCF", fmt.big(prof["fcf"], cur), fmt.tone(prof["fcf"], good_above=0, bad_below=0)),
        card("FCF / กำไรสุทธิ", fmt.pct(prof["fcf_to_net_income"]),
             fmt.tone(prof["fcf_to_net_income"], 0.9, 0.5)),
        card("รายได้ CAGR", fmt.pct(grw["revenue_cagr"])),
        card("กำไร CAGR", fmt.pct(grw["net_income_cagr"])),
        card("ผลตอบแทนรวมสู่ผู้ถือหุ้น", fmt.pct(sy["shareholder_yield"], 2)),
        card("อัตราจ่ายปันผล", fmt.pct(sy["payout_ratio"])),
    ])
    dupont_rows = (f'<tr><td style="text-align:left">อัตรากำไรสุทธิ</td><td>{fmt.pct(dup["net_margin"])}</td></tr>'
                   f'<tr><td style="text-align:left">รอบหมุนสินทรัพย์</td><td>{fmt.ratio(dup["asset_turnover"])}</td></tr>'
                   f'<tr><td style="text-align:left">ตัวคูณส่วนทุน (ใช้หนี้)</td><td>{fmt.ratio(dup["equity_multiplier"])}</td></tr>'
                   f'<tr><th style="text-align:left">= ROE</th><th>{fmt.pct(dup["roe"])}</th></tr>')
    basis = a.get("basis", {})
    return f"""<h2>กำไร ขาดทุน และคุณภาพของกำไร</h2>
<p class="sub">คำนวณจาก{esc(basis.get("flow", ""))} และงบดุลเฉลี่ย (ต้นงวด+ปลายงวด)/2 ตามนิยามมาตรฐาน</p>
<div class="grid">{cards}</div>
<div class="chart">{chart(figs["revenue_profit"])}</div>
<div class="chart">{chart(figs["margins"])}</div>
<div class="chart">{chart(figs["fcf_vs_income"])}</div>
<h3>แยกที่มาของ ROE (DuPont)</h3>
<div class="scroll"><table><tbody>{dupont_rows}</tbody></table></div>
<h3>งบการเงินย้อนหลัง</h3>
{table(a["history"].map(lambda v: fmt.big(v, "")), index_name="รายการ")}"""


def _section_valuation(a: dict, figs: dict, chart) -> str:
    dcf, w, cur = a["dcf"], a["wacc"], a["currency"]
    if not dcf.get("ok"):
        return f'<h2>การประเมินมูลค่า (DCF)</h2><div class="note">{esc(dcf.get("reason"))}</div>'

    basis_note = ""
    if dcf.get("base_fcf_note"):
        basis_note = f'<div class="note">{esc(dcf["base_fcf_note"])}</div>'
    options = dcf.get("base_fcf_options") or {}
    if len(options) > 1:
        spread = max(options.values()) - min(options.values())
        scale = max(abs(v) for v in options.values()) or 1
        if spread / scale > 0.5:
            labels = {"ttm": "TTM", "avg3": "เฉลี่ย 3 ปี", "latest": "ปีล่าสุด"}
            listed = " · ".join(f'{labels.get(k, k)} {fmt.big(v, cur)}' for k, v in options.items())
            basis_note += (f'<div class="note">FCF ตามแต่ละฐานต่างกันมาก — {esc(listed)} · '
                           'หุ้นวัฏจักรแบบนี้มูลค่าจะขยับตามฐานที่เลือกอย่างมีนัยสำคัญ '
                           'ควรอ่านเป็นช่วงของมูลค่า ไม่ใช่ตัวเลขเดียว</div>')

    gi = dcf.get("growth_info", {})
    cap_note = ""
    if gi.get("capped"):
        cap_note = (f'<div class="note">การเติบโตที่คำนวณได้จริงคือ <b>{gi["raw"]:.1%}</b>/ปี '
                    f'แต่ถูกจำกัดไว้ที่ <b>{dcf["growth"]:.1%}</b> เพราะแทบไม่มีบริษัทใดโตเกินระดับนี้ '
                    f'ต่อเนื่อง 10 ปี — ตัวเลขมูลค่าจึงเป็นมุมมองแบบระมัดระวัง</div>')

    cards = "".join([
        card("มูลค่าเหมาะสม/หุ้น", fmt.money(dcf["fair_value"], cur),
             fmt.tone(dcf.get("upside"), good_above=0.0, bad_below=-0.001)),
        card("ส่วนต่างจากราคาปัจจุบัน", fmt.signed_pct(dcf.get("upside")),
             fmt.tone(dcf.get("upside"), good_above=0.0, bad_below=-0.001)),
        card(f'ราคาซื้อที่เผื่อความปลอดภัย {a["config"]["margin_of_safety"]:.0%}',
             fmt.money(dcf.get("margin_of_safety_price"), cur)),
        card("WACC ที่ใช้", fmt.pct(w["wacc"], 2)),
        card("FCF ตั้งต้น", fmt.big(dcf["base_fcf"], cur)),
        card("การเติบโตปีที่ 1–5", fmt.pct(dcf["growth"])),
        card("การเติบโตระยะยาว", fmt.pct(dcf["terminal_growth"])),
        card("สัดส่วนมูลค่าจาก Terminal", fmt.pct(dcf.get("terminal_share"))),
    ])

    wacc_rows = "".join([
        f'<tr><td style="text-align:left">อัตราปลอดความเสี่ยง (พันธบัตร 10 ปี)</td><td>{fmt.pct(w["risk_free"], 2)}</td></tr>',
        f'<tr><td style="text-align:left">Beta</td><td>{fmt.num(w["beta"], 2)} <span class="muted">({esc(w["beta_source"])})</span></td></tr>',
        f'<tr><td style="text-align:left">ส่วนชดเชยความเสี่ยงตลาด</td><td>{fmt.pct(w["erp"], 2)}</td></tr>',
        f'<tr><td style="text-align:left">ต้นทุนส่วนของผู้ถือหุ้น (CAPM)</td><td>{fmt.pct(w["cost_equity"], 2)}</td></tr>',
        f'<tr><td style="text-align:left">ต้นทุนหนี้หลังภาษี</td><td>{fmt.pct(w["cost_debt_after_tax"], 2)}</td></tr>',
        f'<tr><td style="text-align:left">อัตราภาษีที่ใช้จริง</td><td>{fmt.pct(w["tax_rate"], 1)}</td></tr>',
        f'<tr><td style="text-align:left">น้ำหนักทุน / หนี้</td><td>{fmt.pct(w["weight_equity"], 0)} / {fmt.pct(w["weight_debt"], 0)}</td></tr>',
        f'<tr><th style="text-align:left">= WACC</th><th>{fmt.pct(w["wacc"], 2)}</th></tr>',
    ])

    proj = pd.DataFrame(dcf.get("rows", []))
    proj_html = ""
    if not proj.empty:
        show = proj.copy()
        show["growth"] = show["growth"].map(lambda v: fmt.pct(v))
        show["fcf"] = show["fcf"].map(lambda v: fmt.big(v, ""))
        if "pv" in show.columns:
            show["pv"] = show["pv"].map(lambda v: fmt.big(v, "") if pd.notna(v) else fmt.DASH)
        if "revenue" in show.columns:
            show["revenue"] = show["revenue"].map(lambda v: fmt.big(v, ""))
        if "margin" in show.columns:
            show["margin"] = show["margin"].map(lambda v: fmt.pct(v))
        show = show.rename(columns={"year": "ปีที่", "growth": "การเติบโต", "fcf": "FCF",
                                    "pv": "มูลค่าปัจจุบัน", "revenue": "รายได้", "margin": "FCF margin"})
        proj_html = table(show.set_index("ปีที่"), index_name="ปีที่")

    mult = a["multiples"]
    mult_html = ""
    if mult.get("available"):
        rows = "".join(
            f'<tr><td style="text-align:left">{esc(k)}</td><td>{fmt.num(v["min"], 1)}</td>'
            f'<td>{fmt.num(v["low"], 1)}</td><td>{fmt.num(v["median"], 1)}</td>'
            f'<td>{fmt.num(v["high"], 1)}</td><td>{fmt.num(v["max"], 1)}</td></tr>'
            for k, v in mult["summary"].items())
        mult_html = (f'<h3>ตลาดเคยให้มูลค่าเท่าไร ({mult["table"].shape[0]} ปีย้อนหลัง)</h3>'
                     f'<div class="scroll"><table><thead><tr><th>ตัวคูณ</th><th>ต่ำสุด</th>'
                     f'<th>ควอไทล์ล่าง</th><th>มัธยฐาน</th><th>ควอไทล์บน</th><th>สูงสุด</th></tr></thead>'
                     f'<tbody>{rows}</tbody></table></div>'
                     f'<div class="chart">{chart(figs["multiples"])}</div>')

    reit_note = ""
    if a["applicability"].get("is_reit"):
        reit_note = ('<div class="note"><b>กิจการนี้เป็น REIT</b> — การซื้ออสังหาริมทรัพย์ถูกบันทึก'
                     'ในกิจกรรมลงทุน ไม่ใช่ capex ปกติ Free Cash Flow ที่คำนวณได้จึงสูงกว่าเงินสดที่'
                     'จ่ายผู้ถือหุ้นได้จริง และมูลค่า DCF ด้านล่างจะดูสูงเกินจริง '
                     'มาตรฐานของ REIT คือ FFO/AFFO และ Dividend Discount Model '
                     'ซึ่งข้อมูลชุดนี้ไม่มีให้ — ให้ถือว่าตัวเลขนี้เป็นเพดานบน ไม่ใช่เป้าหมาย</div>')
    return f"""<h2>การประเมินมูลค่า (DCF)</h2>
{reit_note}
{basis_note}
{cap_note}
<div class="grid">{cards}</div>
<p class="sub">FCF ตั้งต้นใช้ฐาน: {esc(dcf["base_fcf_label"])} · ที่มาการเติบโต: {esc(dcf["growth_source"])}</p>
<div class="chart">{chart(figs["dcf_projection"])}</div>
<h3>ประมาณการรายปี</h3>
{proj_html}
<h3>ที่มาของ WACC</h3>
<div class="scroll"><table><tbody>{wacc_rows}</tbody></table></div>
<div class="chart">{chart(figs["sensitivity"])}</div>
{mult_html}"""


def _section_reverse(a: dict, figs: dict, chart) -> str:
    rv = a["reverse_dcf"]
    if not rv.get("solved"):
        return f'<h2>Reverse DCF — ราคานี้กำลังคาดหวังอะไร</h2><div class="note">{esc(rv.get("reason"))}</div>'
    view = rv["view"]
    badge = {"good": "g", "warn": "w", "bad": "b"}[view["color"]]
    refs = "".join(f'<tr><td style="text-align:left">{esc(k)}</td><td>{fmt.pct(v)}</td></tr>'
                   for k, v in view["refs"].items())
    return f"""<h2>Reverse DCF — ราคานี้กำลังคาดหวังอะไร</h2>
<div class="panel">
<p style="font-size:1.1rem">ราคาปัจจุบันสมเหตุสมผลก็ต่อเมื่อบริษัทเติบโต
<b class="{view['color']}" style="font-size:1.6rem">{rv['implied_growth']:.1%}</b> ต่อปี ติดต่อกัน
{a['config']['years']} ปี</p>
<p><span class="badge {badge}">{esc(view['verdict'])}</span></p>
<p class="sub">{esc(view['absolute_note'])} · เทียบกับอดีต: {esc(view['relative_note'])}</p>
</div>
<div class="chart">{chart(figs["reverse_dcf"])}</div>
<h3>ตัวเปรียบเทียบที่ใช้</h3>
<div class="scroll"><table><tbody>{refs}</tbody></table></div>"""


def _section_earnings(a: dict) -> str:
    nr, rec, rev = a["next_report"], a["earnings_record"], a["estimate_revisions"]
    cur = a["currency"]
    when = fmt.DASH
    if nr.get("date"):
        when = str(nr["date"])
        if nr.get("days_away") is not None:
            when += f' <span class="sub">(อีก {nr["days_away"]} วัน)</span>' if nr["days_away"] >= 0 else \
                    f' <span class="sub">(ผ่านมาแล้ว {abs(nr["days_away"])} วัน)</span>'
    cards = "".join([
        card("ประกาศงบครั้งต่อไป", when),
        card("EPS ที่ตลาดคาด", fmt.money(nr.get("eps_avg"), cur)),
        card("ช่วง EPS ที่คาด", f'{fmt.money(nr.get("eps_low"), "")} – {fmt.money(nr.get("eps_high"), "")}'),
        card("รายได้ที่ตลาดคาด", fmt.big(nr.get("revenue_avg"), cur)),
        card("วัน XD", esc(nr.get("ex_dividend") or fmt.DASH)),
        card("วันจ่ายปันผล", esc(nr.get("dividend_date") or fmt.DASH)),
    ])

    record_html = '<p class="muted">ไม่มีประวัติผลประกอบการเทียบประมาณการ</p>'
    if rec.get("available"):
        df = rec["table"].copy()
        df.index = [str(i)[:10] for i in df.index]
        df = df.rename(columns={"epsActual": "EPS จริง", "epsEstimate": "EPS ที่คาด",
                                "epsDifference": "ส่วนต่าง", "surprisePercent": "เซอร์ไพรส์"})
        if "เซอร์ไพรส์" in df.columns:
            df["เซอร์ไพรส์"] = df["เซอร์ไพรส์"].map(lambda v: fmt.pct(v))
        for col in ("EPS จริง", "EPS ที่คาด", "ส่วนต่าง"):
            if col in df.columns:
                df[col] = df[col].map(lambda v: fmt.num(v, 2))
        record_html = (f'<p>ทำได้เหนือคาด <b class="good">{rec["beats"]}</b> จาก {rec["quarters"]} ไตรมาสล่าสุด '
                       f'· เซอร์ไพรส์เฉลี่ย <b>{fmt.pct(rec.get("avg_surprise"))}</b></p>'
                       + table(df, index_name="ไตรมาส"))

    rev_html = ""
    if rev.get("available"):
        counts = ""
        if rev.get("up_30d") is not None:
            counts = f' · 30 วันล่าสุด: ปรับขึ้น {rev["up_30d"]} ราย / ปรับลง {rev["down_30d"]} ราย'
        rev_html = (f'<h3>ทิศทางการปรับประมาณการ</h3>'
                    f'<p><span class="badge {"g" if rev["color"] == "good" else "b" if rev["color"] == "bad" else "w"}">'
                    f'{esc(rev["direction"])}</span></p>'
                    f'<p class="sub">EPS ปี {esc(rev["period"])}: {fmt.num(rev["ninety_days_ago"], 2)} '
                    f'→ {fmt.num(rev["current"], 2)} ({fmt.signed_pct(rev["drift"])}){esc(counts)}</p>')

    est_html = ""
    eps_est = a["estimates"]["eps"]
    if eps_est is not None and not eps_est.empty:
        df = eps_est.copy()
        keep = [c for c in ("avg", "low", "high", "yearAgoEps", "numberOfAnalysts", "growth") if c in df.columns]
        df = df[keep].rename(columns={"avg": "เฉลี่ย", "low": "ต่ำสุด", "high": "สูงสุด",
                                      "yearAgoEps": "ปีก่อน", "numberOfAnalysts": "จำนวนนักวิเคราะห์",
                                      "growth": "การเติบโต"})
        if "การเติบโต" in df.columns:
            df["การเติบโต"] = df["การเติบโต"].map(lambda v: fmt.pct(v))
        for col in ("เฉลี่ย", "ต่ำสุด", "สูงสุด", "ปีก่อน"):
            if col in df.columns:
                df[col] = df[col].map(lambda v: fmt.num(v, 2))
        est_html += f"<h3>ประมาณการ EPS</h3>{table(df, index_name='ช่วงเวลา')}"
    rev_est = a["estimates"]["revenue"]
    if rev_est is not None and not rev_est.empty:
        df = rev_est.copy()
        keep = [c for c in ("avg", "low", "high", "yearAgoRevenue", "numberOfAnalysts", "growth") if c in df.columns]
        df = df[keep].rename(columns={"avg": "เฉลี่ย", "low": "ต่ำสุด", "high": "สูงสุด",
                                      "yearAgoRevenue": "ปีก่อน", "numberOfAnalysts": "จำนวนนักวิเคราะห์",
                                      "growth": "การเติบโต"})
        if "การเติบโต" in df.columns:
            df["การเติบโต"] = df["การเติบโต"].map(lambda v: fmt.pct(v))
        for col in ("เฉลี่ย", "ต่ำสุด", "สูงสุด", "ปีก่อน"):
            if col in df.columns:
                df[col] = df[col].map(lambda v: fmt.big(v, ""))
        est_html += f"<h3>ประมาณการรายได้</h3>{table(df, index_name='ช่วงเวลา')}"

    return f"""<h2>ประกาศผลประกอบการและประมาณการ</h2>
<div class="grid">{cards}</div>
<h3>ประวัติเทียบประมาณการ</h3>
{record_html}
{rev_html}
{est_html}"""


def _section_targets(a: dict, figs: dict, chart) -> str:
    tg, cur, price = a["targets"], a["currency"], a["snapshot"]["price"]
    rows = ""
    for h in tg["horizons"]:
        def cell(key):
            v = h.get(key)
            up = h.get(f"{key}_upside")
            if v is None:
                return f"<td>{fmt.DASH}</td>"
            cls = "good" if (up or 0) > 0 else "bad"
            return f'<td>{fmt.money(v, "")}<br><span class="sub {cls}">{fmt.signed_pct(up)}</span></td>'
        rows += (f'<tr><td style="text-align:left"><b>{esc(h["label"])}</b><br>'
                 f'<span class="sub">{esc(h["method"])}</span></td>'
                 f'{cell("bear")}{cell("base")}{cell("bull")}'
                 f'<td>{fmt.pct(h.get("annualised"))}</td></tr>'
                 f'<tr><td colspan="5" class="sub" style="text-align:left;padding-top:0">'
                 f'{esc(h.get("note", ""))}</td></tr>')
    divergence = f'<div class="note">{esc(tg["divergence"])}</div>' if tg.get("divergence") else ""
    return f"""<h2>เป้าหมายราคา ระยะสั้น กลาง ยาว</h2>
<p class="sub">ราคาปัจจุบัน {fmt.money(price, cur)}</p>
<div class="scroll"><table><thead><tr><th>ช่วงเวลา / วิธีคำนวณ</th><th>Bear</th><th>Base</th>
<th>Bull</th><th>ผลตอบแทนต่อปี (Base)</th></tr></thead><tbody>{rows}</tbody></table></div>
{divergence}
<div class="chart">{chart(figs["targets"])}</div>"""


def _section_ownership(a: dict, figs: dict, chart) -> str:
    own, ins, off, sc = a["ownership"], a["insiders"], a["officers"], a["share_count"]
    cur = a["currency"]
    cards = "".join([
        card("ผู้บริหาร/ผู้ก่อตั้งถือ", fmt.pct(own["insiders_pct"], 2)),
        card("นักลงทุนสถาบันถือ", fmt.pct(own["institutions_pct"], 2)),
        card("จำนวนสถาบันที่ถือ", fmt.num(own["institutions_count"])),
        card("หุ้นหมุนเวียนอิสระ (Float)", fmt.big(own["float_shares"], "หุ้น")),
    ])

    ceo = off.get("ceo")
    ceo_html = '<p class="muted">ไม่พบข้อมูล CEO</p>'
    if ceo:
        # Built with concatenation rather than nested f-strings so the file stays
        # importable on Python 3.11, which predates PEP 701 quote reuse.
        age_part = f" · อายุ {ceo['age']} ปี" if ceo.get("age") else ""
        pay_part = f" · ค่าตอบแทน {fmt.big(ceo['pay'], cur)}" if ceo.get("pay") else ""
        ceo_html = (f'<p><b style="font-size:1.15rem">{esc(ceo["name"])}</b> — '
                    f'{esc(ceo["title"])}{esc(age_part)}{esc(pay_part)}</p>')

    roster = own_mod.officers_display(off, cur)
    officers_html = table(roster.set_index("ชื่อ"), index_name="ชื่อ") if not roster.empty else ""

    insider_html = f'<p><span class="badge w">{esc(ins["verdict"])}</span></p>'
    if ins.get("available") and ins.get("net") is not None:
        insider_html += (f'<p class="sub">6 เดือนล่าสุด — ซื้อ {fmt.num(ins.get("purchases"))} หุ้น · '
                         f'ขาย {fmt.num(ins.get("sales"))} หุ้น · สุทธิ {fmt.num(ins.get("net"))} หุ้น</p>')
    if not ins["transactions"].empty:
        trans = ins["transactions"].copy()
        for col in ("จำนวนหุ้น", "มูลค่า"):
            if col in trans.columns:
                trans[col] = trans[col].map(lambda v: fmt.num(v))
        insider_html += table(trans.set_index("วันที่"), index_name="วันที่")

    share_html = ""
    if sc.get("available"):
        share_html = (f'<h3>จำนวนหุ้น</h3><p>{esc(sc["verdict"])}</p>'
                      f'<div class="chart">{chart(figs["share_count"])}</div>')

    funds = a["funds"]
    funds_html = ""
    if not funds.empty:
        f = funds.copy()
        if "% ถือครอง" in f.columns:
            f["% ถือครอง"] = f["% ถือครอง"].map(lambda v: fmt.pct(v, 2))
        for col in ("จำนวนหุ้น", "มูลค่า"):
            if col in f.columns:
                f[col] = f[col].map(lambda v: fmt.big(v, ""))
        if "เปลี่ยนแปลง" in f.columns:
            f["เปลี่ยนแปลง"] = f["เปลี่ยนแปลง"].map(lambda v: fmt.signed_pct(v))
        funds_html = f'<h3>กองทุนรวมรายใหญ่</h3>{table(f.set_index("ผู้ถือหุ้น"), index_name="กองทุน")}'

    inst = a["institutions"]
    inst_html = ""
    if not inst.empty:
        i = inst.copy()
        if "% ถือครอง" in i.columns:
            i["% ถือครอง"] = i["% ถือครอง"].map(lambda v: fmt.pct(v, 2))
        for col in ("จำนวนหุ้น", "มูลค่า"):
            if col in i.columns:
                i[col] = i[col].map(lambda v: fmt.big(v, ""))
        if "เปลี่ยนแปลง" in i.columns:
            i["เปลี่ยนแปลง"] = i["เปลี่ยนแปลง"].map(lambda v: fmt.signed_pct(v))
        inst_html = table(i.set_index("ผู้ถือหุ้น"), index_name="ผู้ถือหุ้น")

    f4 = a.get("form4", {})
    f4_html = '<h3>ต้นทุนจริงของสถาบัน (จาก Form 4)</h3>'
    if f4.get("available"):
        f4_html += ('<div class="note">ตัวเลขชุดนี้ <b>ไม่ใช่ค่าประมาณ</b> — ผู้ถือหุ้นเกิน 10% '
                    'ต้องยื่น Form 4 ต่อ ก.ล.ต.สหรัฐทุกครั้งที่ซื้อขาย พร้อมระบุวันที่ จำนวนหุ้น '
                    'และราคาต่อหุ้นจริง ถัวเฉลี่ยข้างล่างคำนวณจากรายการเหล่านั้นโดยตรง</div>')
        for h in f4["holders"]:
            cards = "".join([
                card("ราคาถัวเฉลี่ยที่ซื้อจริง", fmt.money(h["buy_avg_price"], cur)),
                card("จำนวนหุ้นที่ซื้อ", fmt.num(h["buy_shares"])),
                card("เงินที่ใช้ซื้อ", fmt.big(h["buy_value"], cur)),
                card("กำไร/ขาดทุนยังไม่รับรู้", fmt.signed_pct(h["unrealised_pct"]),
                     fmt.tone(h["unrealised_pct"], good_above=0.0, bad_below=-0.001)),
            ])
            sells = ""
            if h.get("sell_shares"):
                sells = ("".join([
                    card("ขายในตลาด", fmt.num(h["sell_shares"])),
                    card("ราคาถัวเฉลี่ยที่ขาย", fmt.money(h["sell_avg_price"], cur)),
                    card("ถือสุทธิจากรายการเหล่านี้", fmt.num(h["net_shares"])),
                ]))
            tbl = h["table"].copy()
            tbl["จำนวนหุ้น"] = tbl["จำนวนหุ้น"].map(lambda v: fmt.num(v))
            tbl["ราคาต่อหุ้น"] = tbl["ราคาต่อหุ้น"].map(lambda v: fmt.money(v, cur, 4))
            tbl["มูลค่า"] = tbl["มูลค่า"].map(lambda v: fmt.big(v, cur))
            f4_html += (f'<h4>{esc(h["name"])}</h4>'
                        f'<div class="grid">{cards}{sells}</div>'
                        f'<p class="sub">รายการซื้อขาย {h["transactions"]} ครั้ง ระหว่าง '
                        f'{esc(h["first_date"])} ถึง {esc(h["last_date"])} · CIK {esc(h["cik"])} · '
                        f'ถัวเฉลี่ยถ่วงน้ำหนักด้วยจำนวนหุ้น นับเฉพาะรายการซื้อขายในตลาด</p>'
                        + table(tbl.set_index("วันที่"), index_name="วันที่"))
    else:
        f4_html += (f'<div class="note">{esc(f4.get("reason") or "ไม่มีข้อมูล Form 4")}<br>'
                    '13F ที่กองทุนทุกรายยื่นบอกแค่จำนวนหุ้นและมูลค่า ณ สิ้นงวด ไม่มีช่องราคา '
                    'ส่วนที่ประมาณได้อยู่ในหัวข้อถัดไป</div>')

    acc = a.get("accumulation", {})
    acc_html = ""
    if acc.get("available"):
        cards = ""
        if acc.get("quarter_vwap"):
            cards += card(f'VWAP ไตรมาสที่รายงาน ({acc["report_date"]})',
                          fmt.money(acc["quarter_vwap"], cur),
                          fmt.tone(acc.get("quarter_vs_current"), good_above=0.0, bad_below=-0.001))
        for w in acc["windows"]:
            cards += card(f'VWAP {w["label"]}', fmt.money(w["vwap"], cur),
                          fmt.tone(w["vs_current"], good_above=0.0, bad_below=-0.001))
        deltas = ""
        if acc.get("quarter_vs_current") is not None:
            deltas += (f'<tr><td style="text-align:left">ราคาปัจจุบันเทียบ VWAP ไตรมาสที่รายงาน '
                       f'({esc(acc["report_date"])})</td>'
                       f'<td class="{fmt.tone(acc["quarter_vs_current"], good_above=0.0, bad_below=-0.001)}">'
                       f'{fmt.signed_pct(acc["quarter_vs_current"])}</td></tr>')
        for w in acc["windows"]:
            deltas += (f'<tr><td style="text-align:left">ราคาปัจจุบันเทียบ VWAP ย้อนหลัง {esc(w["label"])}</td>'
                       f'<td class="{fmt.tone(w["vs_current"], good_above=0.0, bad_below=-0.001)}">'
                       f'{fmt.signed_pct(w["vs_current"])}</td></tr>')
        net = ""
        if acc.get("net_shares") is not None:
            direction = "ซื้อสุทธิ" if acc["net_shares"] > 0 else "ขายสุทธิ" if acc["net_shares"] < 0 else "ไม่เปลี่ยน"
            net = (f'<p>10 สถาบันใหญ่ <b>{direction}</b> {fmt.num(acc["net_shares"])} หุ้นในไตรมาสล่าสุด '
                   f'คิดเป็นมูลค่าประมาณ <b>{fmt.big(acc.get("net_value"), cur)}</b></p>')
        flow = acc["table"].copy()
        flow_html = ""
        if not flow.empty:
            flow["จำนวนหุ้น"] = flow["จำนวนหุ้น"].map(lambda v: fmt.num(v))
            flow["% ถือครอง"] = flow["% ถือครอง"].map(lambda v: fmt.pct(v, 2))
            flow["เปลี่ยนแปลง"] = flow["เปลี่ยนแปลง"].map(lambda v: fmt.signed_pct(v, 2))
            flow["หุ้นที่เพิ่ม/ลด"] = flow["หุ้นที่เพิ่ม/ลด"].map(lambda v: fmt.num(v))
            flow["มูลค่าที่ซื้อ/ขาย (ประมาณ)"] = flow["มูลค่าที่ซื้อ/ขาย (ประมาณ)"].map(lambda v: fmt.big(v, cur))
            flow["กำไร/ขาดทุนจากรายการนั้น"] = flow["กำไร/ขาดทุนจากรายการนั้น"].map(lambda v: fmt.big(v, cur))
            flow_html = table(flow.set_index("ผู้ถือหุ้น"), index_name="ผู้ถือหุ้น")
        acc_html = f"""<h3>สถาบันเข้าซื้อที่ราคาไหน (ประมาณการ)</h3>
<div class="note">รายงาน 13F เปิดเผยแค่จำนวนหุ้นกับมูลค่า ณ สิ้นงวด <b>ไม่เปิดเผยราคาที่ซื้อจริง</b>
และช่อง Value ถูกตีมูลค่าด้วยราคาปัจจุบันเหมือนกันทุกราย จึงนำมาหาต้นทุนไม่ได้
ตัวเลขข้างล่างใช้ <b>VWAP</b> (ราคาเฉลี่ยถ่วงน้ำหนักปริมาณซื้อขาย) ของช่วงที่สถาบันสะสม
ซึ่งเป็นค่าประมาณที่ใกล้เคียงที่สุดจากข้อมูลสาธารณะ ไม่ใช่ต้นทุนจริง</div>
<div class="grid">{cards}</div>
<div class="scroll"><table><tbody>{deltas}</tbody></table></div>
{net}
{flow_html}"""

    return f"""<h2>ผู้ถือหุ้นและทีมผู้บริหาร</h2>
<div class="grid">{cards}</div>
<div class="chart">{chart(figs["ownership"])}</div>
{f4_html}
{acc_html}
<h3>ผู้ถือหุ้นสถาบันรายใหญ่</h3>
<div class="chart">{chart(figs["holders"])}</div>
{inst_html}
{funds_html}
{share_html}
<h3>ผู้บริหารสูงสุด</h3>
{ceo_html}
{officers_html}
<h3>ผู้บริหารซื้อขายหุ้นตัวเองอย่างไร</h3>
{insider_html}
<div class="note">ไม่มีฐานข้อมูลสาธารณะที่ให้ "วิสัยทัศน์ CEO" เป็นข้อมูลสำเร็จรูป
ส่วนนี้จึงแสดงเฉพาะสิ่งที่ตรวจสอบได้จริง — ตัวผู้บริหาร ค่าตอบแทน และการซื้อขายหุ้นด้วยเงินตัวเอง
ส่วนวิสัยทัศน์ที่ผู้บริหารเขียนเอง อ่านได้จากลิงก์ 10-K และ DEF 14A ในหัวข้อ "บริษัททำอะไร ขายอะไร"</div>"""


# --------------------------------------------------------------
# Assembly
# --------------------------------------------------------------

def _macro_strip(macro: dict) -> str:
    rows = (macro or {}).get("rows", [])
    if not rows:
        return ""
    cells = ""
    for r in rows:
        change = r.get("change")
        cls = "muted" if change is None else ("good" if change > 0 else "bad" if change < 0 else "muted")
        arrow = "" if change is None else ("▲" if change > 0 else "▼" if change < 0 else "•")
        unit = f" {r['unit']}" if r.get("unit") else ""
        cells += (f'<div class="card"><div class="k">{esc(r["label"])}</div>'
                  f'<div class="v">{fmt.num(r["value"], 2)}{esc(unit)}</div>'
                  f'<div class="sub {cls}">{arrow} {fmt.num(change, 2) if change is not None else fmt.DASH}'
                  f' · {esc(r["asof"])}</div></div>')
    return f'<h2>ภาวะตลาดโดยรวม</h2><div class="grid">{cells}</div>'


def build_report(analysis: dict, figures: dict, macro: dict | None = None,
                 inline_plotly: bool = True) -> str:
    """Render the whole analysis as one self-contained HTML document."""
    info = analysis["info"]
    name = info.get("longName") or info.get("shortName") or analysis["ticker"]
    generated = datetime.now().strftime("%d %b %Y %H:%M")

    first = {"done": False}

    def chart(fig) -> str:
        """Ship the Plotly bundle with the first figure only; the rest reference it."""
        if first["done"]:
            include = False
        else:
            first["done"] = True
            include = True if inline_plotly else "cdn"
        return pio.to_html(fig, full_html=False, include_plotlyjs=include,
                           config={"displayModeBar": False, "responsive": True})

    body = "\n".join([
        _macro_strip(macro),
        _section_overview(analysis, figures, chart),
        _section_company(analysis),
        _section_earnings(analysis),
        _section_strength(analysis, figures, chart),
        _section_profit(analysis, figures, chart),
        _section_valuation(analysis, figures, chart),
        _section_reverse(analysis, figures, chart),
        _section_targets(analysis, figures, chart),
        _section_ownership(analysis, figures, chart),
    ])

    return f"""<!doctype html>
<html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(analysis['ticker'])} — วิเคราะห์ปัจจัยพื้นฐาน</title>
<style>{CSS}</style></head>
<body><div class="wrap">
<header>
  <h1>{esc(name)} <span class="muted">({esc(analysis['ticker'])})</span></h1>
  <div class="sub">{esc(info.get('sector') or '')} · {esc(info.get('industry') or '')}
   · สกุลเงินงบการเงิน {esc(analysis['currency'])}</div>
  <div class="sub">ข้อมูล ณ {esc(analysis.get('fetched_at') or generated)}
   · สร้างรายงาน {esc(generated)}</div>
</header>
{body}
<footer>
  <p><b>ข้อจำกัดความรับผิดชอบ</b> — รายงานนี้สร้างอัตโนมัติจากข้อมูลสาธารณะ (Yahoo Finance, SEC EDGAR, FRED)
  เพื่อการศึกษาและค้นคว้าเท่านั้น ไม่ใช่คำแนะนำการลงทุน ตัวเลขประเมินมูลค่าทั้งหมดขึ้นกับสมมติฐาน
  ที่ระบุไว้ในแต่ละหัวข้อ การเปลี่ยนสมมติฐานเพียงเล็กน้อยเปลี่ยนผลลัพธ์ได้มาก
  โปรดตรวจสอบข้อมูลจากงบการเงินตัวจริงก่อนตัดสินใจลงทุน</p>
  <p class="muted">Stock Fundamental Dashboard · ข้อมูลงบการเงินจาก Yahoo Finance ·
  เอกสารกำกับจาก SEC EDGAR · ข้อมูลมหภาคจาก FRED</p>
</footer>
</div></body></html>"""
