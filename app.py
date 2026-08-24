"""
Stock Fundamental Dashboard
===========================
Type a US ticker, get the whole fundamental picture: financial strength, profit
and loss, debt, what the company actually sells, DCF and reverse DCF, price
targets across three horizons, the share register and the management team.

Data: Yahoo Finance (statements, holders, estimates), SEC EDGAR (filings),
FRED (macro). Run with:  streamlit run app.py
"""

from __future__ import annotations

import warnings
from datetime import datetime

import pandas as pd
import streamlit as st

from fundamentals import analysis as an
from fundamentals import charts
from fundamentals import datasource as ds
from fundamentals import fmt
from fundamentals import ownership as own
from fundamentals import report as rp

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Stock Fundamental Dashboard", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
  .stApp { background-color: #0e1117; }
  section[data-testid="stSidebar"] { background-color: #0d1117; border-right: 1px solid #21262d; }
  .block-container { padding-top: 2rem; }
  .sec-head {
      background: linear-gradient(90deg, rgba(31,111,235,.16) 0%, transparent 100%);
      border-left: 4px solid #1f6feb; padding: 10px 18px; border-radius: 0 8px 8px 0;
      margin: 26px 0 14px 0;
  }
  .sec-head h3 { color: #e6edf3; margin: 0; font-size: 1.15rem; }
  .flag { padding: 9px 14px; border-radius: 8px; margin: 7px 0; background: #161b26;
          border-left: 4px solid #8b95a5; font-size: .93rem; color: #e6edf3; }
  .flag.red { border-left-color: #f85149; }
  .flag.amber { border-left-color: #fbbf24; }
  .flag.good { border-left-color: #3fb950; }
  .macro-row { display: flex; justify-content: space-between; align-items: baseline;
               padding: 7px 0; border-bottom: 1px solid #21262d; }
  .macro-row .lbl { color: #8b95a5; font-size: .78rem; }
  .macro-row .val { color: #e6edf3; font-weight: 700; font-size: .95rem; }
  .macro-row .chg { font-size: .72rem; margin-left: 6px; }
  .up { color: #3fb950; } .down { color: #f85149; } .flat { color: #8b95a5; }
  .verdict { background: #161b26; border: 1px solid #262d3d; border-radius: 12px;
             padding: 16px 20px; margin: 10px 0; color: #e6edf3; }
  .badge { display:inline-block; padding:3px 12px; border-radius:20px; font-size:.75rem;
           font-weight:600; margin-right:6px; }
  .badge.g { background: rgba(63,185,80,.18); color:#3fb950; border:1px solid rgba(63,185,80,.5); }
  .badge.b { background: rgba(248,81,73,.18); color:#f85149; border:1px solid rgba(248,81,73,.5); }
  .badge.w { background: rgba(251,191,36,.18); color:#fbbf24; border:1px solid rgba(251,191,36,.5); }
</style>
""", unsafe_allow_html=True)


def head(text: str) -> None:
    st.markdown(f'<div class="sec-head"><h3>{text}</h3></div>', unsafe_allow_html=True)


def metric_row(items: list, per_row: int = 4) -> None:
    """items = [(label, value, delta_or_None), ...]"""
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, item in zip(cols, items[start:start + per_row]):
            label, value = item[0], item[1]
            delta = item[2] if len(item) > 2 else None
            with col:
                st.metric(label, value, delta, border=True)


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def frame(df: pd.DataFrame, height: int | None = None) -> None:
    if df is None or df.empty:
        st.caption("ไม่มีข้อมูล")
        return
    # height=None is rejected by Streamlit >= 1.49; omit the kwarg instead.
    kwargs = {"height": height} if height else {}
    st.dataframe(df, width="stretch", **kwargs)


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 📊 วิเคราะห์ปัจจัยพื้นฐาน")
    # ?ticker=NVDA in the URL preselects a stock, so a view can be linked or bookmarked.
    _param = (st.query_params.get("ticker") or "AAPL").upper().strip()
    ticker = st.text_input("ชื่อย่อหุ้น (US)", value=_param, max_chars=10,
                           help="เช่น AAPL, NVDA, MSFT, KO").upper().strip()
    if ticker and ticker != _param:
        st.query_params["ticker"] = ticker

    name_hint = ds.get_sec_ticker_map().get(ticker, {}).get("title")
    if name_hint:
        st.caption(f"✓ {name_hint}")
    elif ticker:
        st.caption("⚠️ ไม่พบใน SEC — อาจเป็น ETF, ADR หรือพิมพ์ผิด")

    st.markdown("---")
    st.markdown("#### 🌐 ภาวะตลาด")
    macro = ds.get_macro()
    if not macro["rows"]:
        st.caption("ดึงข้อมูลมหภาคไม่สำเร็จ")
    for row in macro["rows"]:
        change = row.get("change")
        cls = "flat" if change is None else ("up" if change > 0 else "down" if change < 0 else "flat")
        arrow = "" if change is None else ("▲" if change > 0 else "▼" if change < 0 else "•")
        chg_txt = "" if change is None else f'<span class="chg {cls}">{arrow} {change:+.2f}</span>'
        unit = f" {row['unit']}" if row.get("unit") else ""
        st.markdown(
            f'<div class="macro-row"><span class="lbl">{row["label"]}<br>'
            f'<span style="font-size:.68rem;opacity:.7">{row["asof"]}</span></span>'
            f'<span class="val">{row["value"]:,.2f}{unit}{chg_txt}</span></div>',
            unsafe_allow_html=True)
    with st.expander("ตัวเลขพวกนี้บอกอะไร"):
        for row in macro["rows"]:
            st.caption(f"**{row['label']}** — {row['hint']}")

    st.markdown("---")
    st.markdown("#### ⚙️ สมมติฐานการประเมินมูลค่า")
    fcf_basis = st.selectbox(
        "ฐาน FCF ตั้งต้น", ["avg3", "latest", "ttm"], index=0,
        format_func=lambda v: {"avg3": "เฉลี่ย 3 ปี (แนะนำ)", "latest": "ปีล่าสุด",
                               "ttm": "TTM 4 ไตรมาส"}[v],
        help="เฉลี่ย 3 ปีช่วยลดผลของปีที่ลงทุนหนักผิดปกติ")
    use_custom_growth = st.checkbox("กำหนดการเติบโตเอง", value=False)
    growth_override = None
    if use_custom_growth:
        growth_override = st.slider("การเติบโต FCF ปีที่ 1–5 (%)", -10.0, 30.0, 8.0, 0.5) / 100
    terminal = st.slider("การเติบโตระยะยาว (Terminal, %)", 0.0, 4.0, 2.5, 0.1) / 100
    use_custom_wacc = st.checkbox("กำหนด WACC เอง", value=False)
    wacc_override = None
    if use_custom_wacc:
        wacc_override = st.slider("WACC (%)", 4.0, 20.0, 9.0, 0.25) / 100
    erp = st.slider("ส่วนชดเชยความเสี่ยงตลาด (%)", 3.0, 8.0, 5.0, 0.25) / 100
    years = st.slider("จำนวนปีที่พยากรณ์", 5, 15, 10, 1)
    mos = st.slider("ส่วนเผื่อความปลอดภัย (%)", 0, 50, 30, 5) / 100

    with st.expander("โหมดบริษัทที่ยังขาดทุน"):
        target_margin = st.slider("FCF margin เป้าหมาย (%)", 1.0, 30.0, 10.0, 0.5) / 100
        st.caption("ใช้เมื่อ FCF ปัจจุบันติดลบ — ประเมินจากเส้นทางรายได้แทน")

    st.markdown("---")
    with st.expander("🔌 สถานะการเชื่อมต่อข้อมูล"):
        ua = ds.sec_user_agent_status()
        st.caption(f"{'✅' if ua['custom'] else '⚠️'} **SEC User-Agent** — {ua['detail']}")
        sec_map = ds.get_sec_ticker_map()
        if sec_map:
            st.caption(f"✅ **SEC EDGAR** — โหลดรายชื่อบริษัท {len(sec_map):,} รายการแล้ว")
        else:
            st.caption("❌ **SEC EDGAR** — โหลดรายชื่อไม่สำเร็จ (อาจโดนจำกัดการเรียก) "
                       "ลิงก์เอกสาร 10-K/DEF 14A จะไม่แสดง")
        st.caption(f"{'✅' if macro['rows'] else '❌'} **FRED + Yahoo** — "
                   f"ข้อมูลมหภาค {len(macro['rows'])}/7 รายการ · ดึงเมื่อ {macro['fetched_at']}")

    if st.button("🔄 ล้างแคชและดึงใหม่", width="stretch"):
        st.cache_data.clear()
        st.rerun()

ASSUMPTIONS = {
    "fcf_basis": fcf_basis, "growth_override": growth_override,
    "terminal_growth": terminal, "wacc_override": wacc_override, "erp": erp,
    "years": years, "high_years": min(5, years - 1), "margin_of_safety": mos,
    "target_fcf_margin": target_margin,
}


# ──────────────────────────────────────────────
# LOAD
# ──────────────────────────────────────────────

if not ticker:
    st.info("พิมพ์ชื่อย่อหุ้นในแถบซ้ายเพื่อเริ่มวิเคราะห์")
    st.stop()

with st.spinner(f"กำลังดึงข้อมูล {ticker} ..."):
    bundle = ds.load_all(ticker)

if not bundle.get("ok"):
    # Read the message as well as the flag: during a deploy the entry script can
    # run against the previous datasource module, which sets no flag, and the
    # user would then be told to check their spelling for a rate-limit error.
    _err = str(bundle.get("error") or "").lower()
    _rate_limited = bool(bundle.get("rate_limited")) or any(
        marker in _err for marker in ("ratelimit", "too many requests", "429"))
    if _rate_limited:
        st.warning(f"⏳ Yahoo Finance จำกัดการเรียกข้อมูลชั่วคราว จึงยังโหลด **{ticker}** ไม่ได้")
        st.markdown(
            "Yahoo จำกัดจำนวนการเรียกต่อหนึ่งหมายเลข IP และแอปนี้ทำงานบน Streamlit Cloud "
            "ซึ่งใช้ IP ร่วมกับแอปอื่นจำนวนมาก โควตาจึงหมดเร็วกว่าตอนรันในเครื่องตัวเอง "
            "ปกติจะคลายตัวเองภายในไม่กี่นาที")
        st.markdown("**สิ่งที่ทำได้ตอนนี้**")
        st.markdown("- กดปุ่มด้านล่างเพื่อลองใหม่ (ระบบจะไม่จำผลที่ล้มเหลวไว้ จึงเรียกใหม่จริง)")
        st.markdown("- หรือรอสัก 1–2 นาทีแล้วลองอีกครั้ง")
        st.markdown("- หุ้นที่โหลดสำเร็จไปแล้ว**ในช่วงนี้**ยังเปิดดูได้ เพราะข้อมูลถูกเก็บไว้ แต่ถ้าเพิ่งมีการอัปเดตแอป แคชจะถูกล้างและต้องดึงใหม่ทั้งหมด")
        col_a, col_b = st.columns([1, 3])
        with col_a:
            if st.button("🔄 ลองใหม่", width="stretch"):
                st.rerun()
        st.caption("อย่าเพิ่งกด 'ล้างแคช' ตอนโดนจำกัด — การล้างแคชจะบังคับให้ดึงข้อมูลใหม่ทั้งหมด "
                   "ซึ่งยิ่งทำให้ติดลิมิตหนักขึ้น")
    else:
        st.error(f"ดึงข้อมูล {ticker} ไม่สำเร็จ — {bundle.get('error')}")
        st.caption("ตรวจว่าพิมพ์ชื่อย่อถูกต้อง (เครื่องมือนี้รองรับเฉพาะหุ้นสหรัฐ) "
                   "เช่น AAPL, NVDA, MU")
    st.stop()

if bundle["info"].get("quoteType", "").upper() in ("ETF", "MUTUALFUND", "INDEX",
                                                   "CURRENCY", "CRYPTOCURRENCY", "FUTURE"):
    st.warning(f"**{bundle['info'].get('longName') or ticker}** เป็น "
               f"{bundle['info'].get('quoteType')} ไม่ใช่หุ้นรายตัว")
    st.markdown("กองทุนและ ETF ไม่ได้ยื่นงบการเงินของตัวเอง — ไม่มีรายได้ กำไร หนี้ "
                "หรือกระแสเงินสดให้วิเคราะห์ เครื่องมือนี้จึงใช้กับหุ้นรายตัวเท่านั้น")
    st.markdown("ถ้าอยากดู ETF ให้ไล่ดูหุ้นที่เป็นส่วนประกอบภายในกองแทน")
    st.stop()

A = an.analyse(bundle, ASSUMPTIONS)
def pending(key) -> bool:
    """True when analyse() never produced this key at all.

    Distinguishes "the app has not caught up with the deploy yet" from "the
    analysis ran and legitimately found nothing", which need different messages:
    the second states a fact about the company, and saying it when the section
    simply is not loaded yet would be a confident wrong claim.
    """
    return not (isinstance(A, dict) and key in A)


def field(key, default=None):
    """Read an analysis key defensively.

    Streamlit reloads the entry script without reliably reloading imported
    modules - locally and on Streamlit Cloud alike. A deploy that adds a key to
    analysis.py can therefore run the new app.py against the previous
    analysis.py for a while, and a bare subscript turns that window into a
    KeyError that takes down the whole page. Hiding one section until the
    container restarts is the better failure.
    """
    return A.get(key, default) if isinstance(A, dict) else default

FIGS = charts.build_all(A)
info, snap, health, dcf, cur = A["info"], A["snapshot"], A["health"], A["dcf"], A["currency"]

# ──────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────

left, right = st.columns([3, 1])
with left:
    st.title(f"{info.get('longName') or ticker}")
    st.caption(f"{ticker} · {info.get('sector') or '—'} · {info.get('industry') or '—'} "
               f"· สกุลเงินงบ {cur} · ข้อมูล ณ {A['fetched_at']}")
with right:
    change = info.get("regularMarketChangePercent")
    st.metric("ราคาปัจจุบัน", fmt.money(snap["price"], cur),
              fmt.signed_pct(change / 100 if change is not None else None), border=True)

nr = field("next_report", {})
if nr.get("date") and nr.get("days_away") is not None and 0 <= nr["days_away"] <= 21:
    st.warning(f"📅 ประกาศงบไตรมาสถัดไป **{nr['date']}** — อีก {nr['days_away']} วัน "
               f"(ตลาดคาด EPS {fmt.num(nr.get('eps_avg'), 2)}, รายได้ {fmt.big(nr.get('revenue_avg'), cur)})")

with st.expander("📥 บันทึกรายงานฉบับเต็มเป็นไฟล์ HTML"):
    st.caption("ไฟล์เดียวจบ เปิดได้โดยไม่ต้องต่อเน็ต ส่งต่อหรือเก็บไว้อ่านย้อนหลังได้")
    if st.button("สร้างรายงาน", width="stretch"):
        with st.spinner("กำลังประกอบรายงาน..."):
            st.session_state["report_html"] = rp.build_report(A, FIGS, macro, inline_plotly=True)
            st.session_state["report_ticker"] = ticker
    # Held in session state: st.download_button triggers a rerun, and a button
    # built inside the generate branch would vanish on that rerun.
    if st.session_state.get("report_ticker") == ticker and st.session_state.get("report_html"):
        html = st.session_state["report_html"]
        st.success(f"พร้อมแล้ว — ขนาดไฟล์ {len(html) / 1024 / 1024:.1f} MB")
        st.download_button(
            "⬇️ ดาวน์โหลด", data=html.encode("utf-8"),
            file_name=f"{ticker}_fundamental_{datetime.now():%Y-%m-%d}.html",
            mime="text/html", width="stretch")

TABS = st.tabs(["📊 ภาพรวม", "🏢 บริษัทและสินค้า", "📅 งบและประมาณการ",
                "🛡️ ความแข็งแกร่ง", "💰 กำไร", "🧮 DCF", "🔄 Reverse DCF",
                "🎯 เป้าหมายราคา", "👥 ผู้ถือหุ้นและผู้บริหาร"])


# ──────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ──────────────────────────────────────────────

with TABS[0]:
    metric_row([
        ("มูลค่าตลาด", fmt.big(snap["market_cap"], cur)),
        ("P/E ย้อนหลัง", fmt.ratio(snap["pe_trailing"], 1, "")),
        ("P/E ล่วงหน้า", fmt.ratio(snap["pe_forward"], 1, "")),
        ("P/B", fmt.ratio(snap["pb"], 2, "")),
        ("EV/EBITDA", fmt.ratio(snap["ev_ebitda"], 1, "")),
        ("อัตราปันผล", fmt.pct(snap["dividend_yield"], 2)),
        ("FCF Yield", fmt.pct(snap["fcf_yield"], 2)),
        ("Beta", fmt.num(snap["beta"], 2)),
    ])

    col1, col2 = st.columns([1, 1])
    with col1:
        head("คะแนนสุขภาพงบการเงิน")
        show(FIGS["health_gauge"])
        st.markdown(f'<div class="verdict"><b>{health["verdict"]}</b></div>', unsafe_allow_html=True)
        if A["applicability"].get("is_reit"):
            st.caption("⚠️ REIT — ดูคำเตือนเรื่องการประเมินมูลค่าในแท็บ DCF และกำไร")
        if health["is_financial"]:
            st.caption("ใช้เกณฑ์สำหรับสถาบันการเงิน — วัดความหนาของทุนแทนสภาพคล่องและ FCF")
    with col2:
        head("คะแนนรายด้าน")
        show(FIGS["pillars"])

    head("สัญญาณความเสี่ยงที่ตรวจพบ")
    for flag in A["flags"]:
        st.markdown(f'<div class="flag {flag["level"]}">{flag["text"]}</div>', unsafe_allow_html=True)

    if dcf.get("ok"):
        head("สรุปมูลค่าเทียบราคา")
        metric_row([
            ("มูลค่าเหมาะสม (DCF)", fmt.money(dcf["fair_value"], cur),
             fmt.signed_pct(dcf["upside"])),
            (f'ราคาซื้อเผื่อความปลอดภัย {mos:.0%}', fmt.money(dcf["margin_of_safety_price"], cur)),
            ("ตลาดกำลังคาดการเติบโต",
             fmt.pct(A["reverse_dcf"]["implied_growth"]) if A["reverse_dcf"].get("solved") else fmt.DASH),
            ("เป้าหมายนักวิเคราะห์ (12 เดือน)",
             fmt.money(A["targets"]["horizons"][0].get("base"), cur)),
        ])
    else:
        st.info(dcf.get("reason") or "ประเมิน DCF ไม่ได้สำหรับกิจการนี้")

    head("ราคาย้อนหลัง 5 ปี")
    show(FIGS["price_history"])


# ──────────────────────────────────────────────
# TAB 2 — COMPANY
# ──────────────────────────────────────────────

with TABS[1]:
    sec = A["sec"]
    metric_row([
        ("กลุ่มอุตสาหกรรม", info.get("sector") or "—"),
        ("อุตสาหกรรมย่อย", info.get("industry") or "—"),
        ("การจัดประเภทของ SEC", sec.get("sic") or "—"),
        ("พนักงาน", fmt.num(info.get("fullTimeEmployees"))),
    ])
    head("บริษัทนี้ทำอะไร ขายอะไร")
    st.write(info.get("longBusinessSummary") or "ไม่มีคำอธิบายธุรกิจ")

    head("เอกสารต้นทาง — อ่านวิสัยทัศน์และแผนจากปากผู้บริหารเอง")
    st.caption("ไม่มี API ไหนให้ 'วิสัยทัศน์ CEO' เป็นข้อมูลสำเร็จรูป "
               "ทางที่เชื่อถือได้คืออ่านจากเอกสารที่บริษัทยื่นเอง — "
               "10-K หัวข้อ Item 1 คือธุรกิจและสินค้า, Item 1A คือความเสี่ยงที่ผู้บริหารยอมรับเอง "
               "ส่วน DEF 14A คือค่าตอบแทนผู้บริหารและวาระที่เสนอผู้ถือหุ้น")
    links = []
    if info.get("website"):
        links.append(f"- 🌐 [เว็บไซต์บริษัท]({info['website']})")
    if info.get("irWebsite"):
        links.append(f"- 📈 [นักลงทุนสัมพันธ์]({info['irWebsite']})")
    for f in sec.get("filings", []):
        label = {"10-K": "รายงานประจำปี 10-K", "DEF 14A": "หนังสือเชิญประชุม DEF 14A",
                 "10-Q": "งบไตรมาส 10-Q", "8-K": "รายงานเหตุการณ์สำคัญ 8-K"}.get(f["form"], f["form"])
        links.append(f"- 📄 {f['date']} — [{label}]({f['url']})")
    if sec.get("edgar_url"):
        links.append(f"- 🗂️ [ดูเอกสารทั้งหมดใน SEC EDGAR]({sec['edgar_url']})")
    st.markdown("\n".join(links) if links else "ไม่พบเอกสาร")

    if A["news"]:
        head("ข่าวล่าสุด")
        for n in A["news"]:
            if n.get("title"):
                line = f"- [{n['title']}]({n['url']})" if n.get("url") else f"- {n['title']}"
                st.markdown(f"{line}  \n  <span style='color:#8b95a5;font-size:.8rem'>"
                            f"{n.get('date', '')} · {n.get('publisher', '')}</span>",
                            unsafe_allow_html=True)


# ──────────────────────────────────────────────
# TAB 3 — EARNINGS & ESTIMATES
# ──────────────────────────────────────────────

with TABS[2]:
    nr, rec, rev = field("next_report", {}), field("earnings_record", {}), field("estimate_revisions", {})
    when = str(nr["date"]) if nr.get("date") else "—"
    # days_away is absent for companies with no scheduled date; the old guard
    # let a missing value through as 0 and then subscripted it.
    days_away = nr.get("days_away")
    countdown = f"อีก {days_away} วัน" if isinstance(days_away, (int, float)) and days_away >= 0 else None
    metric_row([
        ("ประกาศงบครั้งต่อไป", when, countdown),
        ("EPS ที่ตลาดคาด", fmt.num(nr.get("eps_avg"), 2)),
        ("รายได้ที่ตลาดคาด", fmt.big(nr.get("revenue_avg"), cur)),
        ("ช่วง EPS ที่คาด", f'{fmt.num(nr.get("eps_low"), 2)} – {fmt.num(nr.get("eps_high"), 2)}'),
        ("วัน XD", str(nr.get("ex_dividend") or "—")),
        ("วันจ่ายปันผล", str(nr.get("dividend_date") or "—")),
    ], per_row=3)

    head("ทำได้ตามที่ตลาดคาดหรือไม่")
    if rec.get("available"):
        st.markdown(f"ทำได้เหนือคาด **{rec['beats']}** จาก **{rec['quarters']}** ไตรมาสล่าสุด "
                    f"· เซอร์ไพรส์เฉลี่ย **{fmt.pct(rec.get('avg_surprise'))}**")
        hist = rec["table"].copy()
        hist.index = [str(i)[:10] for i in hist.index]
        hist = hist.rename(columns={"epsActual": "EPS จริง", "epsEstimate": "EPS ที่คาด",
                                    "epsDifference": "ส่วนต่าง", "surprisePercent": "เซอร์ไพรส์"})
        if "เซอร์ไพรส์" in hist.columns:
            hist["เซอร์ไพรส์"] = hist["เซอร์ไพรส์"].map(lambda v: fmt.pct(v))
        frame(hist)
    else:
        st.caption("ไม่มีประวัติผลประกอบการเทียบประมาณการ")

    head("นักวิเคราะห์กำลังปรับประมาณการไปทางไหน")
    if rev.get("available"):
        badge = {"good": "g", "bad": "b", "warn": "w"}[rev["color"]]
        st.markdown(f'<span class="badge {badge}">{rev["direction"]}</span>', unsafe_allow_html=True)
        st.caption(f"EPS ช่วง {rev['period']}: {fmt.num(rev['ninety_days_ago'], 2)} → "
                   f"{fmt.num(rev['current'], 2)} ({fmt.signed_pct(rev['drift'])} ใน 90 วัน)")
        if rev.get("up_30d") is not None:
            st.caption(f"30 วันล่าสุด — ปรับขึ้น {rev['up_30d']} ราย / ปรับลง {rev['down_30d']} ราย")
        frame(rev["trend"])
    else:
        st.caption("ไม่มีข้อมูลการปรับประมาณการ")

    col1, col2 = st.columns(2)
    with col1:
        head("ประมาณการ EPS")
        frame(field("estimates", {}).get("eps"))
    with col2:
        head("ประมาณการรายได้")
        frame(field("estimates", {}).get("revenue"))
    st.caption("รหัสช่วงเวลา: 0q = ไตรมาสปัจจุบัน · +1q = ไตรมาสหน้า · "
               "0y = ปีบัญชีปัจจุบัน · +1y = ปีบัญชีหน้า")


# ──────────────────────────────────────────────
# TAB 4 — FINANCIAL STRENGTH
# ──────────────────────────────────────────────

with TABS[3]:
    liq, lev = A["ratios"]["liquidity"], A["ratios"]["leverage"]
    if A["applicability"]["is_financial"]:
        st.info("กิจการนี้เป็นสถาบันการเงิน — ไม่แสดง Current ratio, หนี้สุทธิ/EBITDA, "
                "ความสามารถจ่ายดอกเบี้ย และ Altman Z-Score เพราะเงินฝากและสินเชื่อทำให้ตัวเลข "
                "เหล่านี้ไม่มีความหมาย ให้ดูความหนาของทุนและ ROE แทน")
        metric_row([
            ("ส่วนของผู้ถือหุ้น/สินทรัพย์", fmt.pct(lev["equity_to_assets"])),
            ("หนี้/ส่วนของผู้ถือหุ้น", fmt.ratio(lev["debt_to_equity"])),
            ("หนี้สินรวม", fmt.big(lev["total_debt"], cur)),
            ("เงินสด", fmt.big(lev["cash"], cur)),
        ])
    else:
        metric_row([
            ("Current ratio", fmt.ratio(liq["current_ratio"])),
            ("Quick ratio", fmt.ratio(liq["quick_ratio"])),
            ("Cash ratio", fmt.ratio(liq["cash_ratio"])),
            ("เงินทุนหมุนเวียน", fmt.big(liq["working_capital"], cur)),
            ("หนี้/ส่วนของผู้ถือหุ้น", fmt.ratio(lev["debt_to_equity"])),
            ("หนี้สุทธิ/EBITDA", fmt.ratio(lev["net_debt_to_ebitda"])),
            ("ความสามารถจ่ายดอกเบี้ย", fmt.ratio(lev["interest_coverage"], 1)),
            ("หนี้สุทธิ", fmt.big(lev["net_debt"], cur)),
        ])

    _basis = field("basis", {})
    if _basis:
        st.caption(f"อัตราส่วนสภาพคล่องและหนี้คำนวณจาก{_basis.get('balance', '')} · "
                   f"ตัวเลขงบกำไรขาดทุนใช้{_basis.get('flow', '')}")

    head("เงินสดเทียบหนี้สิน")
    show(FIGS["cash_vs_debt"])
    with st.expander("รายละเอียดโครงสร้างหนี้"):
        metric_row([
            ("หนี้ระยะสั้น", fmt.big(lev["short_term_debt"], cur)),
            ("หนี้ระยะยาว", fmt.big(lev["long_term_debt"], cur)),
            ("หนี้/สินทรัพย์", fmt.pct(lev["debt_to_assets"])),
            ("หนี้/FCF (ปีที่ต้องใช้ใช้หนี้)", fmt.ratio(lev["debt_to_fcf"], 1, " ปี")),
        ])

    f = A["scores"]["piotroski"]
    head("Piotroski F-Score — 9 สัญญาณคุณภาพงบ")
    if f.get("available"):
        skipped = f" · ข้ามไป {f['skipped']} ข้อเพราะไม่มีข้อมูล" if f["skipped"] else ""
        st.markdown(f"### {f['score']} / {f['max']} — {f['verdict']} ({f['grade']}){skipped}")
        for s in f["signals"]:
            icon = "✅" if s["pass"] else ("⚪" if s["pass"] is None else "❌")
            st.markdown(f"{icon} **{s['label']}** — <span style='color:#8b95a5'>{s['detail']}</span>",
                        unsafe_allow_html=True)
    else:
        st.caption(f.get("reason"))

    z = A["scores"]["altman"]
    head("Altman Z-Score — ระยะห่างจากการล้มละลาย")
    if z.get("available"):
        badge = {"good": "g", "warn": "w", "bad": "b"}[z["color"]]
        st.markdown(f"### {z['score']:.2f} "
                    f'<span class="badge {badge}">{z["zone"]}</span>', unsafe_allow_html=True)
        st.caption(f"{z['variant']} · ต่ำกว่า {z['thresholds'][0]} = เสี่ยง, "
                   f"สูงกว่า {z['thresholds'][1]} = ปลอดภัย · "
                   f"คำนวณจากงบปีล่าสุดตามนิยามดั้งเดิมของ Altman (ต่างจากการ์ดด้านบนที่ใช้ TTM)")
        frame(pd.DataFrame(z["components"]).rename(columns={
            "label": "องค์ประกอบ", "value": "ค่า", "weight": "น้ำหนัก", "contribution": "ผลรวม"}))
    else:
        st.caption(z.get("reason"))

    mm = A["scores"]["beneish"]
    head("Beneish M-Score — สัญญาณตกแต่งบัญชี")
    if mm.get("available"):
        badge = "b" if mm["flagged"] else "g"
        st.markdown(f"### {mm['score']:.2f} "
                    f'<span class="badge {badge}">{mm["verdict"]}</span>', unsafe_allow_html=True)
        st.caption(f"เกณฑ์: สูงกว่า {mm['threshold']} ถือว่ามีสัญญาณ")
        if mm["components"].get("SGI", 0) > 1.5:
            st.caption("⚠️ หมายเหตุ: สูตรนี้ลงโทษบริษัทที่รายได้โตเร็วมากโดยธรรมชาติ "
                       "(ตัวแปร SGI สูง) จึงควรอ่านคู่กับเหตุผลเชิงธุรกิจ")
        frame(pd.DataFrame([mm["components"]]).T.rename(columns={0: "ค่า"}))
    else:
        st.caption(mm.get("reason"))


# ──────────────────────────────────────────────
# TAB 5 — PROFITABILITY
# ──────────────────────────────────────────────

with TABS[4]:
    prof, dup, grw, sy = (A["ratios"]["profitability"], A["ratios"]["dupont"],
                          A["ratios"]["growth"], A["shareholder_yield"])
    if A["applicability"].get("is_reit"):
        st.info("REIT มีค่าเสื่อมราคาสูงมากตามลักษณะธุรกิจ ทำให้กำไรสุทธิและ EPS ต่ำกว่า "
                "ความสามารถจ่ายเงินสดจริง — P/E ของ REIT จึงดูแพงเสมอ ควรดู FFO/AFFO ประกอบ")
    metric_row([
        ("รายได้", fmt.big(prof["revenue"], cur), fmt.signed_pct(grw["revenue_yoy"])),
        ("กำไรสุทธิ", fmt.big(prof["net_income"], cur), fmt.signed_pct(grw["net_income_yoy"])),
        ("อัตรากำไรขั้นต้น", fmt.pct(prof["gross_margin"])),
        ("อัตรากำไรสุทธิ", fmt.pct(prof["net_margin"])),
        ("ROE", fmt.pct(prof["roe"])),
        ("ROA", fmt.pct(prof["roa"])),
        ("ROIC", fmt.pct(prof["roic"])),
        ("EPS (ปรับลด)", fmt.num(prof["eps_diluted"], 2)),
    ])

    _flow = field("basis", {}).get("flow", "")
    if _flow:
        st.caption(f"ตัวเลขด้านบนคำนวณจาก{_flow} และงบดุลเฉลี่ย (ต้นงวด+ปลายงวด)/2 "
                   "ตามนิยามมาตรฐาน — เว็บอื่นที่ใช้ยอดปลายงวดอย่างเดียวจะได้ ROE/ROA ต่างไปเล็กน้อย")

    head("รายได้และกำไรย้อนหลัง")
    show(FIGS["revenue_profit"])
    head("อัตรากำไร")
    show(FIGS["margins"])

    head("คุณภาพกำไร — กำไรที่รายงานมีเงินสดหนุนไหม")
    show(FIGS["fcf_vs_income"])
    if prof["fcf_to_net_income"] is not None:
        ratio_txt = fmt.pct(prof["fcf_to_net_income"])
        if A["applicability"].get("is_reit"):
            # A REIT clears 300% here purely because depreciation depresses net
            # income and property purchases sit outside capex - praising it as
            # "great cash conversion" would be reading an accounting artefact.
            st.info(f"FCF คิดเป็น {ratio_txt} ของกำไรสุทธิ — ตัวเลขสูงผิดปกตินี้เป็นลักษณะปกติของ REIT "
                    "เพราะค่าเสื่อมราคากดกำไรสุทธิลง และเงินที่ใช้ซื้ออสังหาฯ ไม่ถูกนับเป็น capex "
                    "จึงไม่ได้แปลว่าคุณภาพกำไรดีเป็นพิเศษ")
        elif prof["fcf_to_net_income"] >= 0.9:
            st.success(f"FCF คิดเป็น {ratio_txt} ของกำไรสุทธิ — กำไรแปลงเป็นเงินสดได้ดี")
        elif prof["fcf_to_net_income"] >= 0.6:
            st.warning(f"FCF คิดเป็น {ratio_txt} ของกำไรสุทธิ — ยังพอรับได้แต่ควรติดตาม")
        else:
            st.error(f"FCF คิดเป็นเพียง {ratio_txt} ของกำไรสุทธิ — "
                     "กำไรส่วนใหญ่ยังไม่กลายเป็นเงินสดจริง")

    col1, col2 = st.columns(2)
    with col1:
        head("แยกที่มาของ ROE (DuPont)")
        frame(pd.DataFrame({
            "องค์ประกอบ": ["อัตรากำไรสุทธิ", "รอบหมุนสินทรัพย์", "ตัวคูณส่วนทุน (ใช้หนี้)", "= ROE"],
            "ค่า": [fmt.pct(dup["net_margin"]), fmt.ratio(dup["asset_turnover"]),
                   fmt.ratio(dup["equity_multiplier"]), fmt.pct(dup["roe"])],
        }).set_index("องค์ประกอบ"))
    with col2:
        head("ผลตอบแทนที่คืนสู่ผู้ถือหุ้น")
        frame(pd.DataFrame({
            "รายการ": ["เงินปันผลจ่าย", "ซื้อหุ้นคืน", "อัตราปันผล", "อัตราซื้อหุ้นคืน",
                      "รวมผลตอบแทนสู่ผู้ถือหุ้น", "อัตราจ่ายปันผลต่อกำไร"],
            "ค่า": [fmt.big(sy["dividends_paid"], cur), fmt.big(sy["buybacks"], cur),
                   fmt.pct(sy["dividend_yield"], 2), fmt.pct(sy["buyback_yield"], 2),
                   fmt.pct(sy["shareholder_yield"], 2), fmt.pct(sy["payout_ratio"])],
        }).set_index("รายการ"))

    head("การเติบโตย้อนหลัง")
    metric_row([
        ("รายได้ CAGR", fmt.pct(grw["revenue_cagr"])),
        ("กำไรสุทธิ CAGR", fmt.pct(grw["net_income_cagr"])),
        ("EPS CAGR", fmt.pct(grw["eps_cagr"])),
        ("FCF CAGR", fmt.pct(grw["fcf_cagr"])),
    ])
    st.caption(f"คำนวณจากข้อมูล {grw['years']} ปี")

    head("งบการเงินย้อนหลัง")
    hist = A["history"]
    if not hist.empty:
        frame(hist.map(lambda v: fmt.big(v, "")))
    with st.expander("ดูงบดิบทั้งหมด"):
        stmt_choice = st.radio("เลือกงบ", ["งบกำไรขาดทุน", "งบดุล", "งบกระแสเงินสด"],
                               horizontal=True, key="raw_stmt")
        key = {"งบกำไรขาดทุน": "income", "งบดุล": "balance", "งบกระแสเงินสด": "cashflow"}[stmt_choice]
        raw = A["statements"].get(key, pd.DataFrame())
        if not raw.empty:
            display = raw.copy()
            display.columns = [c.strftime("%Y-%m-%d") if hasattr(c, "strftime") else str(c)
                               for c in display.columns]
            frame(display.map(lambda v: fmt.big(v, "")), height=520)
        else:
            st.caption("ไม่มีข้อมูล")


# ──────────────────────────────────────────────
# TAB 6 — DCF
# ──────────────────────────────────────────────

with TABS[5]:
    w = A["wacc"]
    if A["applicability"].get("is_reit"):
        st.warning("**กิจการนี้เป็น REIT** — การซื้ออสังหาริมทรัพย์ของ REIT ถูกบันทึกใน "
                   "กิจกรรมลงทุน ไม่ใช่ capex ปกติ ทำให้ Free Cash Flow ที่คำนวณได้ "
                   "**สูงกว่าเงินสดที่จ่ายผู้ถือหุ้นได้จริง** และมูลค่า DCF ด้านล่างจะดูสูงเกินจริง "
                   "มาตรฐานของ REIT คือประเมินด้วย FFO/AFFO และ Dividend Discount Model "
                   "ซึ่งข้อมูลชุดนี้ไม่มีให้ — ให้ถือว่าตัวเลข DCF เป็นเพดานบน ไม่ใช่เป้าหมาย")
    if not dcf.get("ok"):
        st.warning(dcf.get("reason") or "ประเมิน DCF ไม่ได้สำหรับกิจการนี้")
    else:
        if dcf["mode"] == "revenue_path":
            st.warning(f"FCF ปัจจุบันติดลบ ({fmt.big(dcf['base_fcf'], cur)}) — "
                       f"สลับไปโหมดประเมินจากเส้นทางรายได้ โดยสมมติว่าบริษัทไปถึง FCF margin "
                       f"{ASSUMPTIONS['target_fcf_margin']:.0%} ภายในปีที่ {ASSUMPTIONS['high_years']} "
                       f"ปรับค่านี้ได้ในแถบซ้าย")
        if dcf.get("base_fcf_note"):
            st.warning(dcf["base_fcf_note"])
        options = dcf.get("base_fcf_options") or {}
        if len(options) > 1:
            spread = max(options.values()) - min(options.values())
            scale = max(abs(v) for v in options.values()) or 1
            if spread / scale > 0.5:
                labels = {"ttm": "TTM", "avg3": "เฉลี่ย 3 ปี", "latest": "ปีล่าสุด"}
                st.caption("FCF ตามแต่ละฐานต่างกันมาก — " +
                           " · ".join(f'{labels.get(k, k)} {fmt.big(v, cur)}' for k, v in options.items()) +
                           " · หุ้นวัฏจักรแบบนี้มูลค่าจะขยับตามฐานที่เลือกอย่างมีนัยสำคัญ "
                           "ลองสลับฐานในแถบซ้ายเพื่อดูช่วงของมูลค่า แทนที่จะเชื่อตัวเลขเดียว")

        gi = dcf.get("growth_info", {})
        if gi.get("capped"):
            st.info(f"การเติบโตที่คำนวณได้จริงคือ **{gi['raw']:.1%}**/ปี แต่ถูกจำกัดไว้ที่ "
                    f"**{dcf['growth']:.1%}** เพราะแทบไม่มีบริษัทใดโตเกินระดับนี้ต่อเนื่อง "
                    f"{ASSUMPTIONS['years']} ปี — ตัวเลขมูลค่าจึงเป็นมุมมองแบบระมัดระวัง")

        metric_row([
            ("มูลค่าเหมาะสมต่อหุ้น", fmt.money(dcf["fair_value"], cur), fmt.signed_pct(dcf["upside"])),
            (f"ราคาซื้อเผื่อความปลอดภัย {mos:.0%}", fmt.money(dcf["margin_of_safety_price"], cur)),
            ("WACC ที่ใช้", fmt.pct(w["wacc"], 2)),
            ("FCF ตั้งต้น", fmt.big(dcf["base_fcf"], cur)),
            ("การเติบโตปีที่ 1–5", fmt.pct(dcf["growth"])),
            ("การเติบโตระยะยาว", fmt.pct(dcf["terminal_growth"])),
            ("มูลค่ากิจการ (EV)", fmt.big(dcf.get("enterprise_value"), cur)),
            ("สัดส่วนมูลค่าจาก Terminal", fmt.pct(dcf.get("terminal_share"))),
        ])
        st.caption(f"ฐาน FCF: {dcf['base_fcf_label']} · ที่มาการเติบโต: {dcf['growth_source']}")
        if (dcf.get("terminal_share") or 0) > 0.75:
            st.caption("⚠️ มูลค่ากว่า 75% มาจาก Terminal Value — ผลลัพธ์อ่อนไหวต่อสมมติฐานระยะยาวมาก")

        head("กระแสเงินสดที่พยากรณ์")
        show(FIGS["dcf_projection"])
        proj = pd.DataFrame(dcf.get("rows", []))
        if not proj.empty:
            disp = proj.copy()
            disp["growth"] = disp["growth"].map(lambda v: fmt.pct(v))
            for col in ("fcf", "pv", "revenue"):
                if col in disp.columns:
                    disp[col] = disp[col].map(lambda v: fmt.big(v, ""))
            if "margin" in disp.columns:
                disp["margin"] = disp["margin"].map(lambda v: fmt.pct(v))
            frame(disp.rename(columns={"year": "ปีที่", "growth": "การเติบโต", "fcf": "FCF",
                                       "pv": "มูลค่าปัจจุบัน", "revenue": "รายได้",
                                       "margin": "FCF margin"}).set_index("ปีที่"))

        head("ความอ่อนไหวของมูลค่า")
        show(FIGS["sensitivity"])

        head("ที่มาของ WACC")
        frame(pd.DataFrame({
            "องค์ประกอบ": ["อัตราปลอดความเสี่ยง (พันธบัตร 10 ปี)", "Beta", "ส่วนชดเชยความเสี่ยงตลาด",
                          "ต้นทุนส่วนของผู้ถือหุ้น (CAPM)", "ต้นทุนหนี้ก่อนภาษี",
                          "ต้นทุนหนี้หลังภาษี", "อัตราภาษีที่ใช้จริง",
                          "น้ำหนักส่วนทุน", "น้ำหนักหนี้", "= WACC"],
            "ค่า": [fmt.pct(w["risk_free"], 2), f'{fmt.num(w["beta"], 2)} ({w["beta_source"]})',
                   fmt.pct(w["erp"], 2), fmt.pct(w["cost_equity"], 2), fmt.pct(w["cost_debt"], 2),
                   fmt.pct(w["cost_debt_after_tax"], 2), fmt.pct(w["tax_rate"], 1),
                   fmt.pct(w["weight_equity"], 1), fmt.pct(w["weight_debt"], 1),
                   fmt.pct(w["wacc"], 2)],
        }).set_index("องค์ประกอบ"))

    mult = A["multiples"]
    head("ตลาดเคยให้มูลค่าหุ้นนี้เท่าไร")
    if mult.get("available"):
        rows = [{"ตัวคูณ": k, "ต่ำสุด": fmt.num(v["min"], 1), "ควอไทล์ล่าง": fmt.num(v["low"], 1),
                 "มัธยฐาน": fmt.num(v["median"], 1), "ควอไทล์บน": fmt.num(v["high"], 1),
                 "สูงสุด": fmt.num(v["max"], 1)} for k, v in mult["summary"].items()]
        frame(pd.DataFrame(rows).set_index("ตัวคูณ"))
        show(FIGS["multiples"])
        st.caption("คำนวณจากราคาปิด ณ วันสิ้นงวดบัญชีแต่ละปี เทียบกับตัวเลขงบปีนั้น")
    else:
        st.caption("ไม่มีข้อมูลย้อนหลังเพียงพอ")


# ──────────────────────────────────────────────
# TAB 7 — REVERSE DCF
# ──────────────────────────────────────────────

with TABS[6]:
    rv = A["reverse_dcf"]
    st.caption("DCF ปกติถามว่า 'หุ้นควรราคาเท่าไร' — Reverse DCF กลับด้าน "
               "โดยรับราคาตลาดเป็นความจริง แล้วถามว่า 'ต้องโตเท่าไรราคานี้ถึงจะสมเหตุสมผล' "
               "คำตอบที่ได้เทียบกับผลงานจริงในอดีตได้ตรง ๆ")
    if not rv.get("solved"):
        st.warning(rv.get("reason"))
    else:
        view = rv["view"]
        badge = {"good": "g", "warn": "w", "bad": "b"}[view["color"]]
        st.markdown(
            f'<div class="verdict"><div style="font-size:1.05rem">ราคาปัจจุบันสมเหตุสมผล'
            f'ก็ต่อเมื่อบริษัทเติบโต</div>'
            f'<div style="font-size:2.6rem;font-weight:800;color:#a78bfa;line-height:1.2">'
            f'{rv["implied_growth"]:.1%} ต่อปี</div>'
            f'<div>ติดต่อกัน {ASSUMPTIONS["years"]} ปี '
            f'<span class="badge {badge}">{view["verdict"]}</span></div></div>',
            unsafe_allow_html=True)
        st.markdown(f"- **ในเชิงสัมบูรณ์** — {view['absolute_note']}")
        st.markdown(f"- **เทียบกับอดีตของบริษัทเอง** — {view['relative_note']}")
        show(FIGS["reverse_dcf"])
        frame(pd.DataFrame({"ตัวเปรียบเทียบ": list(view["refs"].keys()),
                            "การเติบโตต่อปี": [fmt.pct(v) for v in view["refs"].values()]}
                           ).set_index("ตัวเปรียบเทียบ"))
        st.caption(f"คงที่ไว้ทั้งหมด: WACC {fmt.pct(A['wacc']['wacc'], 2)}, "
                   f"terminal growth {fmt.pct(dcf['terminal_growth'])}, "
                   f"FCF ตั้งต้น {fmt.big(dcf['base_fcf'], cur)} — "
                   f"เปลี่ยนสมมติฐานเหล่านี้ในแถบซ้ายแล้วดูว่าคำตอบขยับแค่ไหน")


# ──────────────────────────────────────────────
# TAB 8 — PRICE TARGETS
# ──────────────────────────────────────────────

with TABS[7]:
    tg = A["targets"]
    st.caption("แต่ละช่วงเวลาใช้วิธีคำนวณคนละแบบโดยตั้งใจ — ระยะสั้นสะท้อนมุมมองนักวิเคราะห์, "
               "ระยะกลางอิงตัวคูณที่ตลาดเคยให้, ระยะยาวอิงกระแสเงินสดล้วน")
    show(FIGS["targets"])

    for h in tg["horizons"]:
        head(h["label"])
        st.caption(f"วิธี: {h['method']}")
        metric_row([
            ("Bear", fmt.money(h.get("bear"), cur), fmt.signed_pct(h.get("bear_upside"))),
            ("Base", fmt.money(h.get("base"), cur), fmt.signed_pct(h.get("base_upside"))),
            ("Bull", fmt.money(h.get("bull"), cur), fmt.signed_pct(h.get("bull_upside"))),
            ("ผลตอบแทนต่อปี (Base)", fmt.pct(h.get("annualised"))),
        ])
        if h.get("note"):
            st.caption(h["note"])

    if tg.get("divergence"):
        st.warning(tg["divergence"])

    targets = field("analyst", {}).get("targets") or {}
    if targets:
        head("ราคาเป้าหมายของนักวิเคราะห์")
        metric_row([
            ("ต่ำสุด", fmt.money(targets.get("low"), cur)),
            ("เฉลี่ย", fmt.money(targets.get("mean"), cur)),
            ("มัธยฐาน", fmt.money(targets.get("median"), cur)),
            ("สูงสุด", fmt.money(targets.get("high"), cur)),
        ])
        st.caption(f"จากนักวิเคราะห์ {info.get('numberOfAnalystOpinions') or '—'} ราย · "
                   f"คำแนะนำโดยรวม: {info.get('recommendationKey') or '—'}")


# ──────────────────────────────────────────────
# TAB 9 — OWNERSHIP & MANAGEMENT
# ──────────────────────────────────────────────

with TABS[8]:
    o, ins, off, sc = A["ownership"], A["insiders"], A["officers"], A["share_count"]
    metric_row([
        ("ผู้บริหาร/ผู้ก่อตั้งถือ", fmt.pct(o["insiders_pct"], 2)),
        ("นักลงทุนสถาบันถือ", fmt.pct(o["institutions_pct"], 2)),
        ("จำนวนสถาบันที่ถือ", fmt.num(o["institutions_count"])),
        ("หุ้นหมุนเวียนอิสระ", fmt.big(o["float_shares"], "หุ้น")),
    ])
    col1, col2 = st.columns([1, 1])
    with col1:
        show(FIGS["ownership"])
        if o.get("concentrated"):
            st.caption("⚠️ สถาบันถือเกิน 90% — แรงซื้อใหม่จากกลุ่มนี้เหลือน้อย "
                       "และการขายพร้อมกันกดราคาได้แรง")
    with col2:
        show(FIGS["holders"])

    f4 = field("form4", {})
    head("ต้นทุนจริงของสถาบัน (จาก Form 4)")
    if pending("form4"):
        st.caption("ส่วนนี้ยังโหลดไม่ครบหลังอัปเดตแอป — รีเฟรชหน้าอีกครั้งในสักครู่")
    elif f4.get("available"):
        st.caption("ตัวเลขชุดนี้ **ไม่ใช่ค่าประมาณ** — ผู้ถือหุ้นเกิน 10% ต้องยื่น Form 4 ต่อ ก.ล.ต.สหรัฐ "
                   "ทุกครั้งที่ซื้อขาย พร้อมระบุ **วันที่ จำนวนหุ้น และราคาต่อหุ้นจริง** "
                   "ถัวเฉลี่ยข้างล่างคำนวณจากรายการเหล่านั้นโดยตรง")
        for h in f4["holders"]:
            st.markdown(f"#### {h['name']}")
            metric_row([
                ("ราคาถัวเฉลี่ยที่ซื้อจริง", fmt.money(h["buy_avg_price"], cur)),
                ("จำนวนหุ้นที่ซื้อ", f'{fmt.num(h["buy_shares"])} หุ้น'),
                ("เงินที่ใช้ซื้อ", fmt.big(h["buy_value"], cur)),
                ("กำไร/ขาดทุนยังไม่รับรู้", fmt.signed_pct(h["unrealised_pct"]),
                 fmt.big(h["unrealised_value"], cur)),
            ])
            if h.get("sell_shares"):
                metric_row([
                    ("ขายในตลาด", f'{fmt.num(h["sell_shares"])} หุ้น'),
                    ("ราคาถัวเฉลี่ยที่ขาย", fmt.money(h["sell_avg_price"], cur)),
                    ("ถือสุทธิจากรายการเหล่านี้", f'{fmt.num(h["net_shares"])} หุ้น'),
                ], per_row=3)
            st.caption(f'รายการซื้อขาย {h["transactions"]} ครั้ง ระหว่าง {h["first_date"]} ถึง {h["last_date"]} '
                       f'· CIK {h["cik"]} · ถัวเฉลี่ยถ่วงน้ำหนักด้วยจำนวนหุ้น '
                       "และนับเฉพาะรายการซื้อขายในตลาด (ไม่รวมหุ้นรางวัล การให้ หรือใช้สิทธิ)")
            with st.expander(f'ดูรายการทั้งหมดของ {h["name"]}'):
                tbl = h["table"].copy()
                tbl["จำนวนหุ้น"] = tbl["จำนวนหุ้น"].map(lambda v: fmt.num(v))
                tbl["ราคาต่อหุ้น"] = tbl["ราคาต่อหุ้น"].map(lambda v: fmt.money(v, cur, 4))
                tbl["มูลค่า"] = tbl["มูลค่า"].map(lambda v: fmt.big(v, cur))
                frame(tbl)
    else:
        st.info(f4.get("reason") or "ไม่มีข้อมูล Form 4 สำหรับหุ้นตัวนี้")
        st.caption("นี่คือเหตุผลที่แอปอื่นแสดง 'ราคาเฉลี่ยสถาบัน' ได้เฉพาะบางตัว — "
                   "13F ที่กองทุนทุกรายยื่นนั้นบอกแค่จำนวนหุ้นและมูลค่า ณ สิ้นงวด ไม่มีช่องราคา "
                   "ส่วนที่ประมาณได้อยู่ในหัวข้อถัดไป")

    acc = field("accumulation", {})
    if pending("accumulation"):
        st.caption("ส่วนราคาที่สถาบันสะสมยังโหลดไม่ครบหลังอัปเดตแอป — รีเฟรชอีกครั้งในสักครู่")
    elif acc.get("available"):
        head("สถาบันเข้าซื้อที่ราคาไหน (ประมาณการ)")
        st.caption("รายงาน 13F เปิดเผยแค่จำนวนหุ้นกับมูลค่า ณ สิ้นงวด **ไม่เปิดเผยราคาที่ซื้อจริง** "
                   "และช่อง Value ที่ได้มาถูกตีมูลค่าด้วยราคาปัจจุบันเหมือนกันทุกราย จึงเอามาหาต้นทุนไม่ได้ "
                   "ตัวเลขข้างล่างจึงใช้ **VWAP** (ราคาเฉลี่ยถ่วงน้ำหนักปริมาณซื้อขาย) ของช่วงที่สถาบันสะสม "
                   "ซึ่งเป็นค่าประมาณที่ใกล้เคียงที่สุดที่คำนวณได้จากข้อมูลสาธารณะ")
        cards = []
        if acc.get("quarter_vwap"):
            cards.append((f'VWAP ไตรมาสที่รายงาน ({acc["report_date"]})',
                          fmt.money(acc["quarter_vwap"], cur),
                          fmt.signed_pct(acc.get("quarter_vs_current"))))
        for w in acc["windows"]:
            cards.append((f'VWAP {w["label"]}', fmt.money(w["vwap"], cur),
                          fmt.signed_pct(w["vs_current"])))
        metric_row(cards)
        st.caption("ตัวเลขสีเขียว/แดงคือราคาปัจจุบันสูงหรือต่ำกว่า VWAP ช่วงนั้นกี่ % — "
                   "บอกคร่าว ๆ ว่าเงินที่เข้ามาสะสมในช่วงนั้นกำไรหรือขาดทุนอยู่")

        if acc.get("net_shares") is not None:
            direction = "ซื้อสุทธิ" if acc["net_shares"] > 0 else "ขายสุทธิ" if acc["net_shares"] < 0 else "ไม่เปลี่ยน"
            metric_row([
                (f"10 สถาบันใหญ่ {direction} (ไตรมาสล่าสุด)", f'{fmt.num(acc["net_shares"])} หุ้น'),
                ("คิดเป็นมูลค่าประมาณ", fmt.big(acc.get("net_value"), cur)),
            ], per_row=2)

        flow = acc["table"].copy()
        if not flow.empty:
            flow["จำนวนหุ้น"] = flow["จำนวนหุ้น"].map(lambda v: fmt.num(v))
            flow["% ถือครอง"] = flow["% ถือครอง"].map(lambda v: fmt.pct(v, 2))
            flow["เปลี่ยนแปลง"] = flow["เปลี่ยนแปลง"].map(lambda v: fmt.signed_pct(v, 2))
            flow["หุ้นที่เพิ่ม/ลด"] = flow["หุ้นที่เพิ่ม/ลด"].map(lambda v: fmt.num(v))
            flow["มูลค่าที่ซื้อ/ขาย (ประมาณ)"] = flow["มูลค่าที่ซื้อ/ขาย (ประมาณ)"].map(lambda v: fmt.big(v, cur))
            flow["กำไร/ขาดทุนจากรายการนั้น"] = flow["กำไร/ขาดทุนจากรายการนั้น"].map(lambda v: fmt.big(v, cur))
            frame(flow)
            st.caption(f'ประเมินโดยใช้ VWAP {fmt.money(acc["quarter_vwap"], cur)} ของไตรมาสที่รายงาน '
                       f'เทียบราคาปัจจุบัน {fmt.money(acc["current_price"], cur)} — '
                       "สถาบันอาจทยอยซื้อขายไม่เท่ากันตลอดไตรมาส ตัวเลขจึงเป็นค่าประมาณ ไม่ใช่ต้นทุนจริง")

    head("ผู้ถือหุ้นสถาบันรายใหญ่")
    inst = A["institutions"].copy()
    if not inst.empty:
        if "% ถือครอง" in inst.columns:
            inst["% ถือครอง"] = inst["% ถือครอง"].map(lambda v: fmt.pct(v, 2))
        for c in ("จำนวนหุ้น", "มูลค่า"):
            if c in inst.columns:
                inst[c] = inst[c].map(lambda v: fmt.big(v, ""))
        if "เปลี่ยนแปลง" in inst.columns:
            inst["เปลี่ยนแปลง"] = inst["เปลี่ยนแปลง"].map(lambda v: fmt.signed_pct(v))
    frame(inst)

    funds = A["funds"].copy()
    if not funds.empty:
        head("กองทุนรวมรายใหญ่")
        if "% ถือครอง" in funds.columns:
            funds["% ถือครอง"] = funds["% ถือครอง"].map(lambda v: fmt.pct(v, 2))
        for c in ("จำนวนหุ้น", "มูลค่า"):
            if c in funds.columns:
                funds[c] = funds[c].map(lambda v: fmt.big(v, ""))
        if "เปลี่ยนแปลง" in funds.columns:
            funds["เปลี่ยนแปลง"] = funds["เปลี่ยนแปลง"].map(lambda v: fmt.signed_pct(v))
        frame(funds)

    if sc.get("available"):
        head("จำนวนหุ้น — ซื้อคืนหรือ dilute")
        show(FIGS["share_count"])
        st.info(sc["verdict"])

    head("ทีมผู้บริหาร")
    ceo = off.get("ceo")
    if ceo:
        bits = [f"**{ceo['name']}** — {ceo['title']}"]
        if ceo.get("age"):
            bits.append(f"อายุ {ceo['age']} ปี")
        if ceo.get("pay"):
            bits.append(f"ค่าตอบแทน {fmt.big(ceo['pay'], cur)}")
        st.markdown(" · ".join(bits))
    frame(own.officers_display(off, cur))

    head("ผู้บริหารซื้อขายหุ้นตัวเองอย่างไร")
    st.caption("ไม่มีฐานข้อมูลไหนให้ 'วิสัยทัศน์ CEO' เป็นตัวเลข แต่การที่ผู้บริหาร "
               "เอาเงินตัวเองซื้อหรือขายหุ้นบริษัท เป็นสัญญาณความเชื่อมั่นที่วัดได้จริง")
    st.info(ins["verdict"])
    if ins.get("available") and ins.get("net") is not None:
        metric_row([
            ("ซื้อ (6 เดือน)", f'{fmt.num(ins.get("purchases"))} หุ้น'),
            ("ขาย (6 เดือน)", f'{fmt.num(ins.get("sales"))} หุ้น'),
            ("สุทธิ", f'{fmt.num(ins.get("net"))} หุ้น'),
            ("ผู้บริหารถือรวม", f'{fmt.num(ins.get("held"))} หุ้น'),
        ])
    trans = ins["transactions"].copy()
    if not trans.empty:
        for c in ("จำนวนหุ้น", "มูลค่า"):
            if c in trans.columns:
                trans[c] = trans[c].map(lambda v: fmt.num(v))
        frame(trans)

st.markdown("---")
st.caption("⚠️ เครื่องมือนี้สร้างขึ้นเพื่อการศึกษาและค้นคว้าเท่านั้น ไม่ใช่คำแนะนำการลงทุน · "
           "ข้อมูลงบการเงินจาก Yahoo Finance · เอกสารกำกับจาก SEC EDGAR · ข้อมูลมหภาคจาก FRED · "
           "ตัวเลขประเมินมูลค่าขึ้นกับสมมติฐานที่ปรับได้ในแถบซ้าย โปรดตรวจสอบงบการเงินตัวจริงก่อนตัดสินใจ")
