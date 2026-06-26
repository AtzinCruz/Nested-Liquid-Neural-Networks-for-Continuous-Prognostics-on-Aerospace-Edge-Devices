# Next Steps — Nested LNN Paper

_Last updated: 2026-06-15_

This file captures the state of the paper-upgrade work and what to do next, so
it can be picked up later without re-deriving context.

---

## Where things stand (DONE)

The paper (`paper/main.tex` → `paper/main.pdf`, 20 pages) was upgraded with a
**forgetting-dynamics experiment suite**, all run for real (not simulated).

### New code
| File | Purpose |
|------|---------|
| `scripts/run_dynamics.py` | Main driver: per-epoch clean+anomaly tracking, multi-seed, severity sweep, all 4 datasets. |
| `scripts/generate_dynamics_figures.py` | Generates the 6 new figures from the JSON outputs. |
| `scripts/extract_paper_numbers.py` | Pulls headline numbers into `runs_dynamics/paper_numbers.json`. |
| `utils/training.py` | Added `compute_fisher`, `train_phase2_ewc` (EWC baseline), `train_phase2_tracked` (per-epoch eval). |
| `models/__init__.py` | Added `nested_lnn_wide` (inter=64, cmd=32, 10,562 params) for capacity ablation. |

### New paper sections (in `main.tex`, §4.6–§4.11)
1. Onset dynamics of catastrophic forgetting (per-epoch curves)
2. Plasticity audit (honest stability/plasticity finding)
3. Forgetting vs anomaly severity (sweep)
4. Comparison to Elastic Weight Consolidation (EWC)
5. Capacity ablation (nested_lnn_wide)
6. Cross-dataset generalisation (FD001–FD004 + table)

### Results that are now in the paper
- **Nested LNN BWT = 0.00 on all four datasets** (structural guarantee).
- Baseline forgetting **worsens on hard multi-condition sets**: FD004 LSTM
  BWT = −56.7, post-RMSE 76.1 vs Nested 35.7.
- Forgetting onset localised to the **first 2–3 Phase-2 epochs**.
- EWC reduces forgetting (BWT −5.4 vs naive −13.6) but erodes at high severity;
  needs 442 KB SRAM vs Nested's 12 bytes.
- Capacity ablation: wide variant cuts base RMSE 54.7 → 47.0, keeps BWT = 0.

### Outputs on disk
- `runs_dynamics/FD00{1,2,3,4}/dynamics_agg.json` + `dynamics_raw.json`
- `runs_dynamics/severity_sweep.json`
- `runs_dynamics/paper_numbers.json`
- `paper/figures/fig_{forgetting_onset,plasticity_stability,severity_sweep,multiseed_bwt,capacity_ablation,cross_dataset}.{pdf,png}`

---

## ⚠️ The honest caveat (most important open item)

The plasticity audit revealed that the **current Level-1 (τ) pathway has
essentially zero authority over the RUL output**:
- `forward(..., adapt_tau=True)` produces an **identically-zero** output change
  at initialisation, because `tau_corr = 1 + s·tanh(tau_delta)` and
  `tau_delta` starts at 0 → `tanh(0)=0` → correction = ×1.
- Raising the Phase-2 learning rate **100×** leaves predictions unchanged to
  4 decimals. It is structural, not a tuning problem.
- Root cause: `tau_corr` only re-weights the **input** to the CfC cell; the
  frozen CfC backbone + frozen `command_to_motor` NCP readout damp it to nothing.

The paper reports this honestly: Nested LNN = the **maximally-stable,
minimally-plastic** corner of the trade-off. **Do not overclaim that the model
learns the anomaly.**

---

## Next steps (TODO, in priority order)

### 1. Give Level-1 real plasticity (turns the caveat into a win) — HIGH VALUE
Goal: make the model demonstrably learn the anomaly (anomaly-task RMSE drops)
while clean-task RMSE stays flat (BWT still 0).

Options to try (in `models/nested_lnn.py`):
- **(a) Level-1 readout head.** Add a small SRAM-resident additive correction on
  the output: `out = command_to_motor(h) + g1(h)`, where `g1` is a tiny
  trainable head that is the *only* thing updated in Phase 2 (alongside τ).
  Keep `command_to_motor` (Level-0) frozen. This gives the adaptive path direct
  output authority while preserving the Level-0 mask → BWT should stay 0 only if
  `g1` is gated to 0 on clean inputs; simplest honest version: `g1` always on,
  then BWT ≠ 0 but small — measure the trade-off curve.
- **(b) Multiplicative τ modulation of the CfC time constant** (modulate
  `tau` inside `CfCCell`, not the input `x_t`). More faithful to the "liquid"
  story but may still have low authority — test empirically.
- Re-run `scripts/run_dynamics.py` and check the plasticity figure
  (`fig_plasticity_stability`): success = anomaly curve drops, clean curve flat.

### 2. Add the wide variant to the ESP32 / TinyML section
`nested_lnn_wide` (10,562 params) is only in the accuracy experiments. Export it
to INT8 and benchmark on the ESP32 (the firmware export path already exists in
`scripts/export_esp32.py` / `export_esp32/`). Update Table `tab:esp32_results`.

### 3. Bump FD002/FD004 to 5 seeds
Currently FD001/FD003 use 5 seeds, FD002/FD004 use 3 (to save compute). For
publication consistency, re-run FD002/FD004 at 5 seeds:
```
.venv/bin/python scripts/run_dynamics.py --subsets FD002 FD004 \
  --seeds 0 1 2 3 4 --epochs 50 --phase2-epochs 12 --skip-sweep \
  --out-dir runs_dynamics
```
Then regenerate figures + numbers (commands below).

### 4. Optional polish
- Per-operating-condition normalisation for FD002/FD004 (current single-condition
  min-max is crude on 6-condition sets — noted as a limitation in the paper).
- Add a GRU or small Transformer baseline if a reviewer wants more breadth.

---

## How to re-run everything (commands)

From project root, with `.venv` active or using `.venv/bin/python`:

```bash
# Full dynamics suite (FD001+FD003, 5 seeds, + severity sweep):
.venv/bin/python scripts/run_dynamics.py --subsets FD001 FD003 --seeds 0 1 2 3 4 \
  --epochs 50 --phase2-epochs 12 \
  --severity-sweep 1.0 1.5 2.0 2.5 3.0 4.0 --sweep-seeds 0 1 2 --out-dir runs_dynamics

# Larger datasets (separate job, skip duplicate sweep):
.venv/bin/python scripts/run_dynamics.py --subsets FD002 FD004 --seeds 0 1 2 \
  --epochs 50 --phase2-epochs 12 --skip-sweep --out-dir runs_dynamics

# Then refresh numbers + figures + PDF:
.venv/bin/python scripts/extract_paper_numbers.py
.venv/bin/python scripts/generate_dynamics_figures.py
cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
```

Notes:
- LaTeX toolchain: only `pdflatex` is installed (no latexmk/tectonic). Run it
  **twice** for cross-references/TOC.
- The Nested LNN's per-timestep Python loop is the compute bottleneck
  (~3 s/epoch FD001, ~9 s/epoch FD002/FD004); GPU is underutilised. Full suite
  took ~3.5 h. Consider vectorising the timestep loop if iterating often.
- `runs/FD001/summary.json` is the **original single-seed** canonical run used by
  Table 2 (`tab:results`) and `scripts/generate_figures.py` — left untouched.
  The new multi-seed results live separately in `runs_dynamics/`.
```
