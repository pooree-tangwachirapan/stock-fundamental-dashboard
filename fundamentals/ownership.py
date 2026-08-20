"""
Who owns the company, and what the people running it do with their own money.

There is no public data feed for "the CEO's vision", so this module sticks to
what is verifiable: the officer roster, insider buying and selling, the
institutional register, and the share count. The UI pairs these with direct
links to the filings where management states its plans in its own words.
"""

from __future__ import annotations

import pandas as pd

from . import metrics as m


def _mh(major: pd.DataFrame, key: str):
    """major_holders arrives as a one-column frame keyed by breakdown label."""
    if major is None or major.empty:
        return None
    try:
        if key in major.index:
            return float(major.loc[key].iloc[0])
    except Exception:
        pass
    return None


def breakdown(info: dict, holders: dict) -> dict:
    """Insider / institutional / everyone-else split of the share register."""
    major = holders.get("major_holders", pd.DataFrame())
    insiders = _mh(major, "insidersPercentHeld")
    if insiders is None:
        insiders = info.get("heldPercentInsiders")
    institutions = _mh(major, "institutionsPercentHeld")
    if institutions is None:
        institutions = info.get("heldPercentInstitutions")

    parts = []
    if insiders is not None:
        parts.append(("ผู้บริหาร/ผู้ก่อตั้ง (Insiders)", float(insiders)))
    if institutions is not None:
        parts.append(("นักลงทุนสถาบัน", float(institutions)))
    covered = sum(v for _, v in parts)
    if parts and covered < 1.0:
        parts.append(("รายย่อย/อื่น ๆ", max(0.0, 1.0 - covered)))

    return {
        "insiders_pct": insiders,
        "institutions_pct": institutions,
        "institutions_float_pct": _mh(major, "institutionsFloatPercentHeld"),
        "institutions_count": _mh(major, "institutionsCount"),
        "float_shares": info.get("floatShares"),
        "shares_outstanding": info.get("sharesOutstanding"),
        "parts": parts,
        # A register that is >95% institutional leaves little room for new demand.
        "concentrated": bool(institutions and institutions > 0.90),
    }


def top_holders(holders: dict, key: str = "institutional_holders", n: int = 10) -> pd.DataFrame:
    """Cleaned top-N table, with percentages left as fractions for formatting."""
    df = holders.get(key, pd.DataFrame())
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    keep = [c for c in ("Holder", "Shares", "pctHeld", "Value", "Date Reported", "pctChange")
            if c in df.columns]
    df = df[keep].head(n)
    rename = {"Holder": "ผู้ถือหุ้น", "Shares": "จำนวนหุ้น", "pctHeld": "% ถือครอง",
              "Value": "มูลค่า", "Date Reported": "ณ วันที่", "pctChange": "เปลี่ยนแปลง"}
    return df.rename(columns=rename)


def insider_activity(holders: dict) -> dict:
    """Net insider buying over the last six months, plus the recent trade log."""
    summary = holders.get("insider_purchases", pd.DataFrame())
    out = {"available": False, "purchases": None, "sales": None, "net": None,
           "net_pct": None, "held": None, "transactions": pd.DataFrame(), "verdict": ""}

    if summary is not None and not summary.empty and "Shares" in summary.columns:
        label_col = summary.columns[0]
        rows = {str(r[label_col]).strip(): r for _, r in summary.iterrows()}

        def val(label):
            row = rows.get(label)
            if row is None:
                return None
            try:
                v = float(row["Shares"])
                return None if pd.isna(v) else v
            except Exception:
                return None

        out.update({
            "available": True,
            "purchases": val("Purchases"),
            "sales": val("Sales"),
            "net": val("Net Shares Purchased (Sold)"),
            "held": val("Total Insider Shares Held"),
            "net_pct": val("% Net Shares Purchased (Sold)"),
        })

    trans = holders.get("insider_transactions", pd.DataFrame())
    if trans is not None and not trans.empty:
        df = trans.copy()
        keep = [c for c in ("Start Date", "Insider", "Position", "Text", "Shares", "Value")
                if c in df.columns]
        df = df[keep].head(15)
        if "Start Date" in df.columns:
            df["Start Date"] = pd.to_datetime(df["Start Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        out["transactions"] = df.rename(columns={
            "Start Date": "วันที่", "Insider": "ผู้บริหาร", "Position": "ตำแหน่ง",
            "Text": "รายการ", "Shares": "จำนวนหุ้น", "Value": "มูลค่า"})

    net = out["net"]
    if net is None:
        out["verdict"] = "ไม่มีข้อมูลการซื้อขายของผู้บริหารในช่วง 6 เดือน"
    elif net > 0:
        out["verdict"] = "ผู้บริหารซื้อสุทธิในรอบ 6 เดือน — สัญญาณความเชื่อมั่นเชิงบวก"
    elif net < 0:
        out["verdict"] = "ผู้บริหารขายสุทธิในรอบ 6 เดือน — ปกติสำหรับการขายตามแผน แต่ควรดูขนาดรายการ"
    else:
        out["verdict"] = "ผู้บริหารซื้อขายสุทธิเป็นศูนย์"
    return out


CEO_TITLES = ("chief executive", "ceo", "president & ceo", "managing director")


def officers(info: dict) -> dict:
    """Management roster with the CEO singled out."""
    people = info.get("companyOfficers") or []
    rows, ceo = [], None
    for person in people:
        title = person.get("title") or ""
        row = {
            "ชื่อ": person.get("name", ""),
            "ตำแหน่ง": title,
            "อายุ": person.get("age"),
            "ค่าตอบแทน (ล่าสุด)": person.get("totalPay"),
            "ปีที่เข้ารับตำแหน่ง": person.get("yearBorn"),
        }
        rows.append(row)
        if ceo is None and any(word in title.lower() for word in CEO_TITLES):
            ceo = {"name": person.get("name", ""), "title": title,
                   "age": person.get("age"), "pay": person.get("totalPay")}
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.drop(columns=["ปีที่เข้ารับตำแหน่ง"])
    return {"table": table, "ceo": ceo, "count": len(rows)}


def share_count(stmts: dict) -> dict:
    """Buybacks shrink the pie; issuance grows it. Five years shows which."""
    series = m.share_count_history(stmts)
    if series.empty or len(series) < 2:
        return {"available": False, "series": series}
    first, last = float(series.iloc[0]), float(series.iloc[-1])
    years = len(series) - 1
    change = last / first - 1 if first else None
    annual = ((last / first) ** (1 / years) - 1) if first > 0 and last > 0 and years else None
    if change is None:
        verdict = ""
    elif change < -0.01:
        verdict = f"ซื้อหุ้นคืนสุทธิ — จำนวนหุ้นลดลง {abs(change):.1%} ใน {years} ปี (ดีต่อผู้ถือหุ้นเดิม)"
    elif change > 0.01:
        verdict = f"ออกหุ้นเพิ่ม — จำนวนหุ้นเพิ่มขึ้น {change:.1%} ใน {years} ปี (ผู้ถือหุ้นเดิมถูก dilute)"
    else:
        verdict = "จำนวนหุ้นแทบไม่เปลี่ยน"
    return {"available": True, "series": series, "change": change,
            "annualised": annual, "years": years, "verdict": verdict}


def officers_display(officers_result: dict, currency: str = "") -> pd.DataFrame:
    """Render-ready roster: ages as whole numbers, pay in readable units.

    Yahoo leaves age and pay blank for many officers; without this the raw NaN
    reaches the page and looks like a reported value of zero.
    """
    from . import fmt

    table = officers_result.get("table")
    if table is None or table.empty:
        return pd.DataFrame()
    out = table.copy()
    if "อายุ" in out.columns:
        out["อายุ"] = out["อายุ"].map(lambda v: fmt.num(v, 0))
    if "ค่าตอบแทน (ล่าสุด)" in out.columns:
        out["ค่าตอบแทน (ล่าสุด)"] = out["ค่าตอบแทน (ล่าสุด)"].map(lambda v: fmt.big(v, currency))
    return out.fillna(fmt.DASH)
