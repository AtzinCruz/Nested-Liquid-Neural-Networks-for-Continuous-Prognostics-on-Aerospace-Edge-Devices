"""
Extract the headline numbers from the dynamics runs into a single JSON +
human-readable block, so the LaTeX placeholders can be filled consistently.

Run after the full suite completes:
    python scripts/extract_paper_numbers.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs_dynamics"


def load(subset):
    p = RUNS / subset / "dynamics_agg.json"
    return json.load(open(p)) if p.exists() else None


out = {}
fd1 = load("FD001")
if fd1:
    def g(m, k):
        return fd1[m][k]
    out["NSEEDS"] = fd1["lstm"]["n_seeds"]
    out["NL_BASE"] = round(g("nested_lnn", "rmse_base_mean"), 2)
    out["NL_ANOM0"] = round(fd1["nested_lnn"]["anomaly_rmse_mean"][0], 1)
    out["NL_ANOMF"] = round(fd1["nested_lnn"]["anomaly_rmse_mean"][-1], 1)
    out["WIDE_PARAMS"] = fd1["nested_lnn_wide"]["parameters"]["total"]
    out["WIDE_BASE"] = round(g("nested_lnn_wide", "rmse_base_mean"), 2)
    out["WIDE_VS_LSTM"] = round(
        fd1["lstm"]["parameters"]["total"] / fd1["nested_lnn_wide"]["parameters"]["total"], 1)
    out["LSTM_BWT"] = round(g("lstm", "bwt_mean"), 2)
    if "ewc" in fd1:
        out["EWC_BWT"] = round(g("ewc", "bwt_mean"), 2)
        # EWC SRAM overhead = Fisher (one float per param) + anchor (one per param)
        n = fd1["ewc"]["parameters"]["total"]
        out["EWC_OVERHEAD_KB"] = round(n * 2 * 4 / 1024, 1)

# Cross-dataset table rows.
rows = []
disp = {"nested_lnn": "Nested LNN", "cfc": "CfC", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM"}
for s in ["FD001", "FD002", "FD003", "FD004"]:
    a = load(s)
    if not a:
        continue
    post = " & ".join(
        f"{a[m]['rmse_post_mean']:.1f}" if m in a else "---"
        for m in ["nested_lnn", "cfc", "lstm", "cnn_lstm"])
    bwt = " & ".join(
        f"{a[m]['bwt_mean']:+.1f}" if m in a else "---"
        for m in ["nested_lnn", "cfc", "lstm", "cnn_lstm"])
    rows.append(f"    \\multirow{{2}}{{*}}{{{s}}} & RMSE$_\\text{{post}}$ & {post} \\\\")
    rows.append(f"     & BWT & {bwt} \\\\ \\midrule")
out["CROSS_DATASET_ROWS"] = "\n".join(rows)

with open(RUNS / "paper_numbers.json", "w") as f:
    json.dump(out, f, indent=2)

print("=== PAPER NUMBERS ===")
for k, v in out.items():
    if k != "CROSS_DATASET_ROWS":
        print(f"  {k} = {v}")
print("\n=== CROSS-DATASET ROWS ===")
print(out.get("CROSS_DATASET_ROWS", "(no data)"))
print(f"\nsaved -> {RUNS / 'paper_numbers.json'}")
