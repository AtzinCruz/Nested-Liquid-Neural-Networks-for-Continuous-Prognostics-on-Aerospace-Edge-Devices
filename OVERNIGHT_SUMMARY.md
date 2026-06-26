# Overnight Run Summary — Reviewer Revision

_Completed autonomously 2026-06-18 ~04:00. Machine powered off after this file._

## What ran
Full paper-grade re-run: `scripts/run_dynamics.py` over **9 models × 5 seeds × 4 datasets (FD001–FD004) + 6-point severity sweep**, 50 Phase-1 epochs, 12 Phase-2 epochs, `--nested-lr 2e-3`. Total wall-clock ≈ 8 h on the RTX 5060 (CPU-launch-bound; tiny recurrent models). Plus `scripts/run_experiment.py --subset FD001` for the main table with PHM Score.

## Verification — ALL CHECKS PASSED
- All 9 models present per dataset, `n_seeds == 5`, no NaN/inf.
- BWT ≈ 0 for all three Nested variants on **all 4 datasets** (worst: FD004 head −0.08).
- FD001 head plasticity **+17.0%** (anomaly 34.8 → 28.9); tau-only ablation **+0.0%** (flat).

## Final headline numbers (FD001, 5 seeds)
| model | clean RMSE_post | BWT | anomaly plast. |
|---|---|---|---|
| nested_lnn (head) | 54.7 | **0.00** | **+17%** (34.8→28.9) |
| nested_lnn_tauonly | 54.7 | 0.00 | +0% (flat) |
| nested_lnn_wide | 47.1 | 0.00 | +4% |

CL baselines (FD001, LSTM backbone): naive −13.57 · **EWC −5.37** · MIR −12.36 · HAT −13.43.
Cross-dataset BWT: Nested ≈0 everywhere; FD004 LSTM −56.6 (post-RMSE 76.0) vs Nested 34.4.

## Reviewer items — all four addressed
1. **Level-1 redesign (plasticity):** SRAM read-out head added to `models/nested_lnn.py` (gate init 0 → BWT=0 at init; tanh+clip stable). Gives +17% plasticity with BWT=0. `nested_lnn_tauonly` ablation isolates it.
2. **MIR + HAT baselines:** `train_phase2_mir`, `train_phase2_hat` in `utils/training.py`, wired into dynamics driver. Honest finding reported: **MIR/HAT do NOT beat EWC** on this RUL-regression benchmark (designed for class-incremental classification).
3. **PHM Score metric:** `phm_score()` in `utils/metrics.py` (asymmetric Saxena 2008), in both drivers, Score columns/values in tables.
4. **Related Work + Discussion:** new streaming-CL subsection (EWC/MIR/HAT/NatSR/CNAP/MAGIC-Net) + Broader-Impact caveat.

## Paper changes (both `paper/main.tex` and `LaTeX2e Proceedings Template ZIP/main.tex`, kept in sync)
- Plasticity audit (Sec 4.7) rewritten: problem → read-out head → resolution (+17%, BWT=0).
- Abstract + Conclusions: head resolves plasticity gap; new conclusion bullet.
- New `tab:cl_baselines` (EWC/MIR/HAT/naive vs Nested).
- PHM Score columns in main FD001 table.
- Cross-dataset table refreshed with new 5-seed numbers.
- Figures regenerated from fresh results.

## Build status
- `paper/main.pdf` — 22 pages, 0 errors, 0 undefined refs.
- `LaTeX2e Proceedings Template ZIP/main.pdf` — 26 pages, 0 errors, 0 undefined refs.
- `nested_lnn_overleaf.zip` — flat, root-level main.tex+llncs.cls+splncs04.bst + 36 figures, compiles standalone.

## Caveats for your review
1. **Narrative framing** ("rewrite as resolved" vs "add as new section") was my call per your "decide after numbers" — I presented the head as the paper's *resolution* of its own audit, since +17% with BWT=0 strongly supports it. Reversible if you prefer it framed as future work.
2. **References:** NatSR (arXiv:2601.12931) and MAGIC Net (arXiv:2603.08600) were verified against arXiv. MIR/HAT/EWC/CNAP cites are standard. Double-check the exact MAGIC-Net author/venue formatting before camera-ready.
3. **Numbers shifted slightly** from the prior run (fresh 5-seed): e.g. FD004 Nested 35.7→34.4, CNN-LSTM forgetting deeper. All tables/prose updated to match.
4. PHM Score for Nested is high (≈19.5k) — honest reflection of its higher RMSE; reported straight, not spun.
