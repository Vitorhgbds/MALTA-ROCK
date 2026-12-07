"""Summarize the row-wise vs well-wise comparison.

Collects every results.json under ROOT into one table, the mean and standard
deviation over split seeds of the 400-well Random Forest, and per-class recall
for each well/row pair. ROOT holds results-400/ and results-full/, the --output
directories of the row-wise-400 and row-wise-full configs.

Usage: python summarize.py [ROOT]   (default: current directory)
"""
import json, glob, statistics as st, sys

ROOT = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "."
rows = []
for f in sorted(glob.glob(f"{ROOT}/results-*/*/results.json")):
    run = f.split("/")[-2]
    if run.endswith(".bak-original-run"):
        continue
    d = json.load(open(f))
    e = d.get("experiment", {})
    rows.append((f.split("/")[-3], run, d["accuracy"], d["f1_macro"], d["f1_weighted"], d.get("n_samples"),
                 e.get("split_mode"), e.get("n_train_rows"), e.get("n_test_rows")))
print("| set | run | split | acc | F1 macro | F1 weighted | n_test |")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[6]} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:.4f} | {r[5]} |")
# seeds
for mode, suf in (("well", ""), ("row", "-rowwise")):
    accs, f1s = [], []
    for s in ("", "-seed1", "-seed2"):
        d = json.load(open(f"{ROOT}/results-400/randomforest-policy-clean-400-wells{s}{suf}/results.json"))
        accs.append(d["accuracy"]); f1s.append(d["f1_macro"])
    print(f"RF Clean 400 {mode}: acc {st.mean(accs):.3f} ± {st.stdev(accs):.3f}  F1m {st.mean(f1s):.3f} ± {st.stdev(f1s):.3f}  ({['%.3f'%x for x in f1s]})")
# per-class recall for each well/row pair
pairs = [("results-400", "randomforest-policy-clean-400-wells"), ("results-400", "lstm-policy-clean-400-wells"),
         ("results-full", "randomforest-policy-rolling(5)-1665-wells"), ("results-full", "lstm-policy-presence-1665-wells")]
d0 = json.load(open(f"{ROOT}/results-400/randomforest-policy-clean-400-wells/results.json"))
print("per_class sample:", json.dumps(d0["per_class"], default=str)[:400])
print("experiment block:", json.dumps(d0.get("experiment"), default=str)[:600])
for base, run in pairs:
    w = json.load(open(f"{ROOT}/{base}/{run}/results.json"))
    r = json.load(open(f"{ROOT}/{base}/{run}-rowwise/results.json"))
    print(f"\n## {base}/{run}  (class: recall well -> row | support well / row)")
    pw, pr = w["per_class"], r["per_class"]
    keys = pw.keys() if isinstance(pw, dict) else []
    for k in sorted(set(pw) | set(pr)):
        a, b = pw.get(k, {}), pr.get(k, {})
        print(f"{k:28s} {a.get('recall', float('nan')):.2f} -> {b.get('recall', float('nan')):.2f} | {a.get('support')} / {b.get('support')}")
