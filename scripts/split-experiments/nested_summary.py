"""Summarize the nested check: internal score (what each split protocol reports)
vs score on held-out wells (never seen in training), per model and protocol.

Usage: python nested_summary.py [DIR]   (DIR: --output of the nested-400 configs;
       default: results-nested)
"""
import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results-nested")
runs = {}
for exp_file in sorted(root.glob("*-nested-*-s*/experiment.json")):
    d = exp_file.parent
    exp = json.loads(exp_file.read_text())
    key = (exp["model_type"], exp["split_mode"])
    runs.setdefault(key, []).append({
        "seed": exp["policy"]["holdout"]["seed"],
        "internal": json.loads((d / "internal.json").read_text()),
        "holdout": json.loads((d / "holdout.json").read_text()),
        "holdout_wells": exp["holdout_wells"],
    })


def ms(values):
    return f"{st.mean(values):.3f} ± {st.stdev(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


print("| Model | Split | n | Internal acc | Held-out acc | Internal Macro-F1 | Held-out Macro-F1 | Gap Macro-F1 |")
print("|---|---|---|---|---|---|---|---|")
for (model, split), rs in sorted(runs.items()):
    ia = [r["internal"]["accuracy"] for r in rs]; ha = [r["holdout"]["accuracy"] for r in rs]
    im = [r["internal"]["f1_macro"] for r in rs]; hm = [r["holdout"]["f1_macro"] for r in rs]
    gap = [a - b for a, b in zip(im, hm)]
    print(f"| {model} | {split} | {len(rs)} | {ms(ia)} | {ms(ha)} | {ms(im)} | {ms(hm)} | {ms(gap)} |")

print("\nPer seed (Macro-F1 internal -> held-out):")
for (model, split), rs in sorted(runs.items()):
    print(f"  {model:12s} {split:4s} " + "  ".join(
        f"s{r['seed']}: {r['internal']['f1_macro']:.3f} -> {r['holdout']['f1_macro']:.3f}"
        for r in sorted(rs, key=lambda r: r["seed"])))

# Same held-out wells for both protocols of a seed
for model in sorted({m for m, _ in runs}):
    row = {r["seed"]: r["holdout_wells"] for r in runs.get((model, "row"), [])}
    well = {r["seed"]: r["holdout_wells"] for r in runs.get((model, "well"), [])}
    for seed in sorted(set(row) & set(well)):
        print(f"  held-out wells identical row/well, {model} s{seed}: {row[seed] == well[seed]}")

for model in sorted({m for m, _ in runs}):
    print(f"\n## {model}: per-class recall, mean over seeds (row internal / row held-out / well internal / well held-out)")
    classes = sorted({c for rs in runs.values() for r in rs for c in r["holdout"].get("per_class", {})})

    def rec(split, part, c):
        vals = [r[part]["per_class"].get(c, {}).get("recall") for r in runs.get((model, split), [])]
        vals = [v for v in vals if v is not None]
        return f"{st.mean(vals):.2f}" if vals else "  - "
    for c in classes:
        print(f"{c:14s} {rec('row', 'internal', c)} / {rec('row', 'holdout', c)} / "
              f"{rec('well', 'internal', c)} / {rec('well', 'holdout', c)}")
