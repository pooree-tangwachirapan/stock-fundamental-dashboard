"""
Self-test across the four cases that break naive fundamental dashboards.

    AAPL  healthy large cap - every model should produce a number
    NVDA  hyper-growth - growth assumptions must be capped and disclosed
    JPM   a bank - no working capital, no EBIT, meaningless FCF
    RIVN  loss maker - negative FCF must switch the DCF to revenue-path mode
    KO    mature, leveraged, dividend payer
    O     a REIT - free cash flow overstates distributable cash
    SPY   an ETF - files no statements at all
    MU    deep cyclical - three-year average FCF is negative while TTM is +26B

Run:  python selftest.py [TICKER ...]
"""

import argparse
import warnings

warnings.filterwarnings("ignore")

from fundamentals import analysis as an
from fundamentals import datasource as ds

DEFAULT = ["AAPL", "NVDA", "JPM", "RIVN", "KO", "O", "SPY", "MU"]


def check(symbol: str) -> bool:
    bundle = ds.load_all(symbol)
    if not bundle.get("ok"):
        print(f"{symbol}: FAILED to load - {bundle.get('error')}")
        return False

    a = an.analyse(bundle)
    snap, dcf, health = a["snapshot"], a["dcf"], a["health"]
    f, z, mm = a["scores"]["piotroski"], a["scores"]["altman"], a["scores"]["beneish"]
    problems = []

    print("=" * 66)
    print(f"{symbol} — {a['info'].get('longName')} ({a['info'].get('sector')})")
    print(f"  basis        {a['basis']['flow']} / {a['basis']['balance']}")
    kinds = [k for k in ("is_fund", "is_reit", "is_financial") if a["applicability"].get(k)]
    print(f"  kind         {', '.join(kinds) or 'ordinary operating company'}")
    print(f"  price        {snap['price']}   mcap {snap['market_cap']}")
    print(f"  health       {health['score']} ({health['grade']}) {health['verdict']}")
    print(f"  F-Score      {f.get('score')}/{f.get('max')} " if f.get("available")
          else f"  F-Score      n/a - {f.get('reason')}")
    print(f"  Altman       {z.get('score'):.2f} {z.get('zone')}" if z.get("available")
          else f"  Altman       n/a - {z.get('reason')}")
    print(f"  Beneish      {mm.get('score'):.2f}" if mm.get("available")
          else f"  Beneish      n/a - {mm.get('reason')}")
    print(f"  DCF          mode={dcf['mode']} fair={dcf.get('fair_value')} "
          f"upside={dcf.get('upside')}")
    rv = a["reverse_dcf"]
    print(f"  Reverse DCF  {'implied ' + format(rv['implied_growth'], '.2%') if rv.get('solved') else rv.get('reason')}")
    for h in a["targets"]["horizons"]:
        print(f"  target       {h['label']}: {h.get('bear')} / {h.get('base')} / {h.get('bull')}")

    # Invariants that must hold whatever the company
    if a["applicability"]["is_fund"]:
        if dcf.get("ok"):
            problems.append("ran a DCF on a fund")
        if health["score"] is not None:
            problems.append("scored a fund that files no statements")
    if a["applicability"]["is_financial"]:
        if dcf.get("ok"):
            problems.append("ran a DCF on a financial company")
        if z.get("available"):
            problems.append("published an Altman Z for a bank")
    if dcf.get("ok") and (dcf.get("fair_value") or 0) <= 0:
        problems.append("DCF returned a non-positive fair value")
    if (dcf.get("base_fcf") or 0) <= 0 and dcf["mode"] == "standard":
        problems.append("standard DCF ran on a non-positive base FCF")
    # A company with any positive FCF basis must not be routed to the
    # loss-maker model just because the selected basis averaged below zero.
    options = dcf.get("base_fcf_options") or {}
    if dcf["mode"] == "revenue_path" and any(v > 0 for v in options.values()):
        problems.append(f"used the loss-maker model despite a positive FCF basis: {options}")
    if health["score"] is not None and not 0 <= health["score"] <= 100:
        problems.append(f"health score out of range: {health['score']}")
    for flag in a["flags"]:
        if flag["level"] not in ("red", "amber", "good"):
            problems.append(f"unknown flag level {flag['level']}")

    print("  flags        " + " | ".join(f["text"][:70] for f in a["flags"]))
    if problems:
        for problem in problems:
            print(f"  ✗ {problem}")
    else:
        print("  ✓ invariants hold")
    return not problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*", default=DEFAULT)
    args = parser.parse_args()
    results = [check(t.upper()) for t in (args.tickers or DEFAULT)]
    print("=" * 66)
    print(f"{sum(results)}/{len(results)} passed")
    raise SystemExit(0 if all(results) else 1)
