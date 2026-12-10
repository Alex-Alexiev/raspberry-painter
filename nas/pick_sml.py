"""Pick TinyNAS s / m / l students from a finished search: the lowest validation LPIPS (AlexNet) among the evaluated
architectures in each estimated-latency bracket (compiled, Pi 4, 3 threads, Winograd latency table).
    python pick_sml.py runs/sn_u_<tag>/search_step100000/pareto.csv [--brackets 12,25,50] -> prints "size cfg est_ms lpips"
Latencies come from --table (the Winograd latency table) for every style, so runs searched with an older latency model
are bracketed the same way; the csv's own est_ms is used only for architectures missing from the table.
"""
import argparse, csv, json, os
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--brackets", default="12,25,50")
ap.add_argument("--table", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "latency_table_u_f43.json"))
a = ap.parse_args()
T = json.load(open(a.table))["table"] if a.table and os.path.exists(a.table) else {}
rows = list(csv.DictReader(open(a.csv)))
for r in rows:
    r["est_ms"] = T.get(r["name"], r["est_ms"])
for size, hi in zip("sml", map(float, a.brackets.split(","))):
    ok = [r for r in rows if float(r["est_ms"]) <= hi]
    best = min(ok, key=lambda r: float(r["lpips"]))
    print(size, best["name"], round(float(best["est_ms"]), 1), round(float(best["lpips"]), 4))
