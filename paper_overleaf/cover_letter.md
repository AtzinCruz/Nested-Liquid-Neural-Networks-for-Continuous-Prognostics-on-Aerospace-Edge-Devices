# Cover Letter — Reliability Engineering & System Safety

Dear Editor-in-Chief,

Please consider our manuscript, **"Certifiable Continual Learning for
Safety-Critical Remaining-Useful-Life Estimation: A Structurally Bounded
Zero-Forgetting Liquid Neural Network on Edge Hardware,"** for publication in
*Reliability Engineering & System Safety*.

We address a reliability hazard specific to safety-critical prognostics: online
model adaptation can silently corrupt a certified RUL model deployed on a sealed
edge controller that has no rollback path and no ground link. Our contribution
is an architecture whose forgetting is **bounded by construction** — parameters
are partitioned into a frozen, certified Flash base (Level 0) and a small,
SRAM-resident adaptive set (Level 1), so the worst-case degradation of the
certified task is capped a priori at $s|g|$ rather than controlled by a learned
heuristic. This makes continual prognostics auditable and certifiable. We
validate the safeguard across all four NASA C-MAPSS regimes and a real FEMTO
bearing fault, against fine-tuned LSTM/CNN-LSTM/CfC baselines and three
established continual-learning methods (EWC, MIR, HAT), and on physical
ESP32 hardware, where the complete on-device Level-1 update costs 21 µs with
zero Flash writes.

Three aspects address the expectations of a reliability audience directly:

1. **Calibrated uncertainty.** The model reports calibrated 90% predictive
   intervals, with the entire uncertainty pathway (heteroscedastic ensemble
   heads) carried at Level 1 — so interval calibration and the zero-forgetting
   safeguard coexist by construction, and calibration is preserved under the
   anomaly shift (Section "Calibrated Predictive Intervals").

2. **Operational consequence.** We map forgetting-induced RUL error through the
   asymmetric PHM cost to a maintenance-decision consequence, connecting the
   BWT metric to missed-detection / unnecessary-removal outcomes.

3. **Statistical rigor.** All headline comparisons carry 95% confidence
   intervals and paired significance tests over five seeds, reproducible from
   the archived per-seed results with a single script in the public repository.

We anticipate two natural objections and address both in the manuscript. First,
the **offline accuracy gap** of the smallest configuration is a tunable capacity
knob, decoupled from the safety guarantee: the width sweep traces the
accuracy–size Pareto front, and under harder regimes (FD002–FD004, higher
anomaly severities) the safeguarded model is competitive with — or better
than — the *post-forgetting* baselines it would actually be compared against in
service. Second, on **evaluation honesty**, the certified clean-task output is
read from the frozen Level-0 pathway (the deployed dual-pathway arrangement),
and we additionally report the adapted gate magnitude, which caps the
head-engaged clean-output shift at 1.9 cycles on FD001.

All data are from public benchmarks (NASA C-MAPSS, FEMTO/PRONOSTIA); all code,
firmware, and per-seed results are openly available at the repository cited in
the Data Availability statement. The manuscript is not under consideration
elsewhere, and all authors have approved the submission.

Thank you for your consideration.

Sincerely,

Atzin Cruz and Ricardo Espinosa (corresponding author, respinosa@up.edu.mx)
Facultad de Ingeniería, Universidad Panamericana, Campus Bonaterra,
Aguascalientes, Mexico
