"""Generate a standalone HTML report from the command line."""
import argparse, warnings, pathlib
warnings.filterwarnings("ignore")
from fundamentals import datasource as ds, analysis as an, charts, report

ap = argparse.ArgumentParser()
ap.add_argument("tickers", nargs="+")
ap.add_argument("--out", default="reports")
ap.add_argument("--cdn", action="store_true", help="link plotly from CDN instead of inlining")
args = ap.parse_args()

outdir = pathlib.Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
macro = ds.get_macro()
for sym in args.tickers:
    sym = sym.upper()
    bundle = ds.load_all(sym)
    if not bundle.get("ok"):
        print(f"{sym}: FAILED - {bundle.get('error')}"); continue
    a = an.analyse(bundle)
    figs = charts.build_all(a)
    html = report.build_report(a, figs, macro, inline_plotly=not args.cdn)
    path = outdir / f"{sym}_fundamental_report.html"
    path.write_text(html, encoding="utf-8")
    print(f"{sym}: {path} ({len(html)/1024/1024:.2f} MB)")
