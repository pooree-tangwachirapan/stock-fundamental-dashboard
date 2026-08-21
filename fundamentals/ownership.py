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


# --------------------------------------------------------------
# What institutions paid
# --------------------------------------------------------------

def _naive_index(df: pd.DataFrame) -> pd.DataFrame:
    """Strip tz so a 13F report date can be compared against price history."""
    out = df.copy()
    try:
        out.index = out.index.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    return out


def vwap(prices: pd.DataFrame, start, end):
    """Volume-weighted average of the typical price over a window.

    This is the honest stand-in for a cost basis: 13F filings disclose share
    counts and quarter-end market values, never purchase prices. An institution
    accumulating across a quarter transacts near that quarter's VWAP.
    """
    if prices is None or prices.empty:
        return None
    need = {"High", "Low", "Close", "Volume"}
    if not need.issubset(prices.columns):
        return None
    window = prices.loc[(prices.index >= pd.Timestamp(start)) & (prices.index <= pd.Timestamp(end))]
    window = window[window["Volume"] > 0]
    if window.empty:
        return None
    typical = (window["High"] + window["Low"] + window["Close"]) / 3.0
    volume = window["Volume"]
    total = float(volume.sum())
    if total <= 0:
        return None
    return float((typical * volume).sum() / total)


def accumulation_prices(holders: dict, prices: pd.DataFrame, current_price) -> dict:
    """Estimated transaction prices for institutional positions.

    Deliberately does NOT divide Value by Shares. In this data feed that ratio
    is the same number for every holder - the current quote restated - so it
    would render as a per-holder cost basis while carrying no information.
    """
    blank = {"available": False, "windows": [], "table": pd.DataFrame(),
             "report_date": None, "quarter_vwap": None, "quarter_vs_current": None,
             "net_shares": None, "net_value": None, "current_price": current_price}
    inst = holders.get("institutional_holders", pd.DataFrame())
    if prices is None or prices.empty:
        return blank
    px = _naive_index(prices)
    end = px.index.max()

    windows = []
    # No rolling-92-day entry here: quarter_vwap below is anchored to the 13F
    # report date, and two differently-anchored "last quarter" figures side by
    # side read as one number with two values.
    for label, days in (("1 ปี", 365), ("2 ปี", 730), ("5 ปี", 1825)):
        value = vwap(px, end - pd.Timedelta(days=days), end)
        if value is None:
            continue
        windows.append({
            "label": label,
            "vwap": value,
            "vs_current": (current_price / value - 1) if (current_price and value) else None,
        })
    if not windows:
        return blank

    # Every holder in a 13F batch reports the same quarter, so the quarter's
    # VWAP is one number for all of them - shown once above the table rather
    # than repeated down a column where it would read as per-holder data.
    report_date, quarter_vwap = None, None
    if inst is not None and not inst.empty and "Date Reported" in inst.columns:
        try:
            report_date = pd.Timestamp(inst["Date Reported"].iloc[0]).tz_localize(None)
        except Exception:
            try:
                report_date = pd.Timestamp(inst["Date Reported"].iloc[0])
            except Exception:
                report_date = None
    if report_date is not None:
        quarter_vwap = vwap(px, report_date - pd.Timedelta(days=92), report_date)

    rows, net_shares = [], 0.0
    if inst is not None and not inst.empty and {"Holder", "Shares"}.issubset(inst.columns):
        for _, holder in inst.iterrows():
            shares = holder.get("Shares")
            change_pct = holder.get("pctChange")
            share_delta = None
            if shares is not None and change_pct is not None and (1 + float(change_pct)) != 0:
                share_delta = float(shares) * float(change_pct) / (1 + float(change_pct))
                net_shares += share_delta
            rows.append({
                "ผู้ถือหุ้น": holder.get("Holder", ""),
                "จำนวนหุ้น": shares,
                "% ถือครอง": holder.get("pctHeld"),
                "เปลี่ยนแปลง": change_pct,
                "หุ้นที่เพิ่ม/ลด": share_delta,
                "มูลค่าที่ซื้อ/ขาย (ประมาณ)": (share_delta * quarter_vwap
                                             if (share_delta is not None and quarter_vwap) else None),
                "กำไร/ขาดทุนจากรายการนั้น": (share_delta * (current_price - quarter_vwap)
                                            if (share_delta is not None and quarter_vwap and current_price) else None),
            })

    return {
        "available": True,
        "windows": windows,
        "table": pd.DataFrame(rows),
        "report_date": report_date.date() if report_date is not None else None,
        "quarter_vwap": quarter_vwap,
        "quarter_vs_current": ((current_price / quarter_vwap - 1)
                               if (current_price and quarter_vwap) else None),
        "net_shares": net_shares if rows else None,
        "net_value": (net_shares * quarter_vwap) if (rows and quarter_vwap) else None,
        "current_price": current_price,
    }


# --------------------------------------------------------------
# Real prices, from Form 4
# --------------------------------------------------------------

BUY_CODES = {"P"}      # open-market purchase
SELL_CODES = {"S"}     # open-market sale
# A=grant, G=gift, M=option exercise, F=tax withholding: real events, but not
# market transactions, so they must not pollute an average purchase price.


def ten_percent_holders(institutions: pd.DataFrame, threshold: float = 0.10) -> tuple:
    """Holders above the threshold that triggers Section 16 / Form 4 filing."""
    if institutions is None or institutions.empty:
        return ()
    col = "% ถือครอง" if "% ถือครอง" in institutions.columns else "pctHeld"
    name_col = "ผู้ถือหุ้น" if "ผู้ถือหุ้น" in institutions.columns else "Holder"
    if col not in institutions.columns or name_col not in institutions.columns:
        return ()
    big = institutions[pd.to_numeric(institutions[col], errors="coerce") >= threshold]
    return tuple(str(n) for n in big[name_col].tolist())


def form4_summary(form4: dict, current_price) -> dict:
    """Weighted average of actual reported prices - not an estimate."""
    if not form4 or not form4.get("available"):
        return {"available": False, "reason": (form4 or {}).get("reason", ""), "holders": []}

    summaries = []
    for entry in form4.get("holders", []):
        rows = entry["transactions"]
        buys = [t for t in rows if t["code"] in BUY_CODES and t["price"] > 0]
        sells = [t for t in rows if t["code"] in SELL_CODES and t["price"] > 0]

        def weighted(items):
            shares = sum(t["shares"] for t in items)
            if shares <= 0:
                return None, 0.0, 0.0
            value = sum(t["shares"] * t["price"] for t in items)
            return value / shares, shares, value

        buy_avg, buy_shares, buy_value = weighted(buys)
        sell_avg, sell_shares, sell_value = weighted(sells)

        table = pd.DataFrame([{
            "วันที่": t["date"],
            "รายการ": {"P": "ซื้อในตลาด", "S": "ขายในตลาด"}.get(t["code"], f'อื่น ๆ ({t["code"]})'),
            "จำนวนหุ้น": t["shares"],
            "ราคาต่อหุ้น": t["price"],
            "มูลค่า": t["shares"] * t["price"],
        } for t in rows])

        summaries.append({
            "holder": entry["holder"],
            "name": entry["owner"]["name"],
            "cik": entry["owner"]["cik"],
            "transactions": len(rows),
            "table": table,
            "buy_avg_price": buy_avg,
            "buy_shares": buy_shares,
            "buy_value": buy_value,
            "sell_avg_price": sell_avg,
            "sell_shares": sell_shares,
            "sell_value": sell_value,
            "net_shares": buy_shares - sell_shares,
            "unrealised_pct": ((current_price / buy_avg - 1)
                               if (current_price and buy_avg) else None),
            "unrealised_value": ((current_price - buy_avg) * buy_shares
                                 if (current_price and buy_avg) else None),
            "first_date": min((t["date"] for t in rows if t["date"]), default=None),
            "last_date": max((t["date"] for t in rows if t["date"]), default=None),
        })
    summaries.sort(key=lambda s: s["buy_value"] or 0, reverse=True)
    return {"available": bool(summaries), "holders": summaries,
            "filings_read": form4.get("filings_read"),
            "reason": "" if summaries else "ไม่พบรายการซื้อขายในตลาด"}
