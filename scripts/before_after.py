"""Before/after table for the three fixes (scan-row correction, noise-adaptive re-measure threshold).
'before' = results/robustness_table.csv, 'after' = results/testset_summary_fix3.csv (methods with _scan).
Writes results/fixes_before_after.md."""
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
b = pd.read_csv(R / "robustness_table.csv")
a = pd.read_csv(R / "testset_summary_fix3.csv")
a["base"] = a.method.str.replace("_scan", "")
m = a.merge(b, left_on=["case", "base"], right_on=["case", "method"], suffixes=("_after", "_before"))
cols = [("disp_rmse_all", "RMSE px", "{:.3f}"), ("eeq_rmse_all", "strain RMSE", "{:.4f}"),
        ("frac_subsets", "subsets", "{:.2f}"), ("ms", "ms", "{:.0f}"), ("cover90", "cover90", "{:.2f}")]
out = ["# Before / after the fixes (MEASURED, 14 held-out cases, per-frame means)\n"]
for meth in ["gp_dic", "gp_dic_flow", "ai_dic", "full_dic_warm", "dis_flow"]:
    s = m[m.base == meth]
    hdr = ["case"] + [f"{t} before" for _, t, _ in cols] + [f"{t} after" for _, t, _ in cols]
    out += [f"\n## {meth}\n", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for _, r in s.iterrows():
        cells = [r.case] + [("" if pd.isna(r[c + "_before"]) else f.format(r[c + "_before"])) for c, _, f in cols] \
            + [("" if pd.isna(r[c + "_after"]) else f.format(r[c + "_after"])) for c, _, f in cols]
        out.append("| " + " | ".join(cells) + " |")
(R / "fixes_before_after.md").write_text("\n".join(out) + "\n")
print("wrote", R / "fixes_before_after.md")
