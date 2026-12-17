"""Merge per-case test-set summaries into one robustness table (results/robustness_table.md/.csv).

Later files override earlier ones for the same (case, method): the _gpfix runs replace
the GP-DIC rows scored before the fallback fix.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
ORDER = ["testset_summary_a.csv", "testset_summary_b.csv", "testset_summary_piv.csv",
         "testset_summary_gpfix.csv", "testset_summary_gpfix2.csv", "testset_summary_live.csv"]
NAMES = {"full_dic_warm": "Full DIC 31 px", "full_dic_warm_M8": "Full DIC 17 px",
         "gp_dic": "GP-DIC", "gp_dic_flow": "GP-DIC + DIS", "ai_dic": "AI net",
         "dis_flow": "DIS flow", "farneback_flow": "Farneback", "openpiv": "OpenPIV", "live_incremental": "GP-DIC incremental"}

frames = [pd.read_csv(R / f) for f in ORDER if (R / f).exists()]
df = pd.concat(frames).drop_duplicates(["case", "method"], keep="last")
df = df[df.method.isin(NAMES)].copy()
df["name"] = df.method.map(NAMES)
df.to_csv(R / "robustness_table.csv", index=False)

def pivot(col, fmt):
    p = df.pivot(index="case", columns="name", values=col)[[n for n in NAMES.values() if n in df.name.values]]
    return p.map(lambda x: "" if pd.isna(x) else fmt.format(x))

def md(p):
    cols = ["case"] + list(p.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join([i] + list(r)) + " |" for i, r in zip(p.index, p.values)]
    return "\n".join(rows)

out = ["# Robustness table (held-out cases T01-T14, MEASURED, per-frame means, 4-core CPU)\n"]
for col, title, fmt in [("disp_rmse_all", "Displacement RMSE, all nodes (px)", "{:.3f}"),
                        ("disp_rmse_smooth", "Displacement RMSE, smooth region (px)", "{:.3f}"),
                        ("disp_rmse_band", "Displacement RMSE, shear band (px)", "{:.3f}"),
                        ("disp_rmse_crack", "Displacement RMSE, crack zone (px)", "{:.2f}"),
                        ("eeq_rmse_all", "Equivalent strain RMSE", "{:.4f}"),
                        ("ms", "Runtime per frame (ms)", "{:.0f}"),
                        ("frac_subsets", "Fraction of subsets correlated", "{:.2f}"),
                        ("cover90", "Coverage of the 90 % interval (target 0.90)", "{:.2f}")]:
    out += [f"\n## {title}\n", md(pivot(col, fmt)), ""]
(R / "robustness_table.md").write_text("\n".join(out))
print("\n".join(out[:8]))
