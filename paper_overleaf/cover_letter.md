# Cover Letter — Reliability Engineering & System Safety

Dear Editor-in-Chief,

Please consider our manuscript, **"Certifiable Continual Learning for
Safety-Critical Remaining-Useful-Life Estimation: A Structurally Bounded
Zero-Forgetting Liquid Neural Network on Edge Hardware,"** for publication in
*Reliability Engineering & System Safety*.

We address a reliability hazard specific to safety-critical prognostics: online
model adaptation can silently corrupt a certified RUL model deployed on a sealed
edge controller that has no rollback path and no ground link. Our contribution
is an architecture whose forgetting is **eliminated by construction** —
parameters are partitioned into a frozen, certified Flash base (Level 0) and a
small, SRAM-resident adaptive set (Level 1); the certified clean-task pathway
references no adaptable parameter, so it is bit-identical across any online
adaptation trajectory (BWT = 0 exactly), and the residual exposure of the
adaptive read-out head is capped a priori at $s|g|$ and observable at runtime
from a single scalar. This makes continual prognostics auditable and
certifiable — at **no accuracy cost**: the safeguarded model matches its
LSTM/CNN-LSTM/CfC baselines offline (14.1 vs. 13.6–13.8 RMSE on FD001) with
19× fewer parameters. We validate the safeguard across all four NASA C-MAPSS
regimes and a real FEMTO bearing fault, against the fine-tuned baselines and
three established continual-learning methods (EWC, MIR, HAT), and on physical
ESP32 hardware, where the complete on-device Level-1 update costs 21 µs with
zero Flash writes.

Three aspects address the expectations of a reliability audience directly:

1. **Calibrated uncertainty.** The model reports 90% predictive intervals that
   are nominally calibrated on the deployed operating point (PICP 0.91,
   cal-MAE 0.088, at less than half the width of an LSTM-ensemble baseline),
   with the entire uncertainty pathway (heteroscedastic ensemble heads)
   carried at Level 1 — so interval calibration and the zero-forgetting
   safeguard coexist by construction. We report honestly that coverage
   degrades under the unseen anomaly shift, and show the architecture
   localises the remedy to a single SRAM-resident recalibration scalar
   (Section "Calibrated Predictive Intervals").

2. **Operational consequence.** We map forgetting-induced RUL error through the
   asymmetric PHM cost to a maintenance-decision consequence, connecting the
   BWT metric to missed-detection / unnecessary-removal outcomes.

3. **Statistical rigor.** All headline comparisons carry 95% confidence
   intervals and paired significance tests over five seeds, reproducible from
   the archived per-seed results with a single script in the public repository.

Two points of candour are stated in the manuscript itself. First, an earlier
configuration of this architecture carried a large offline accuracy gap; we
diagnose it as a read-out conditioning artifact (bounded recurrent state into a
sparse read-out spanning a 125-cycle label range), resolve it with a constant,
untrained output scale, and report the diagnosis as a transferable lesson for
TinyML regression. Second, on **evaluation honesty**, the certified clean-task
output is read from the frozen Level-0 pathway (the deployed dual-pathway
arrangement); the adaptive head's gate genuinely engages during adaptation
(up to $|g| = 0.41$), and we report the resulting worst-case head-engaged
exposure (≤ 16.4 cycles on FD001) alongside the properties that distinguish it
from baseline forgetting: it never touches the certified pathway, it is
runtime-observable, and it is design-capped.

All data are from public benchmarks (NASA C-MAPSS, FEMTO/PRONOSTIA); all code,
firmware, and per-seed results are openly available at the repository cited in
the Data Availability statement. The manuscript is not under consideration
elsewhere, and all authors have approved the submission.

Thank you for your consideration.

Sincerely,

Atzin Cruz and Ricardo Espinosa (corresponding author, respinosa@up.edu.mx)
Facultad de Ingeniería, Universidad Panamericana, Campus Bonaterra,
Aguascalientes, Mexico
