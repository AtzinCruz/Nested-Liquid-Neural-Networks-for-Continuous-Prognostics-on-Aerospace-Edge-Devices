# Nested Liquid Neural Networks for Continuous Prognostics on Aerospace Edge Devices

PyTorch implementation, continual-learning experiment suite, and ESP32 firmware for
the paper *"Nested Liquid Neural Networks for Continuous Prognostics on Aerospace
Edge Devices"* (A. Cruz). The **Nested LNN** combines Closed-form Continuous-time
(CfC) cells under Neural Circuit Policy (NCP) sparse wiring with a Nested-Learning
**Level-0 / Level-1 parameter split**, giving a *structural* safeguard against
catastrophic forgetting that fits within TinyML memory and latency budgets.

## Key results

- **Near-zero backward transfer (BWT ≈ 0)** after online adaptation, while LSTM,
  CNN-LSTM, and CfC baselines forget catastrophically — held across anomaly
  severity (1.0×–4.0×), all four C-MAPSS subsets (FD001–FD004), and the real-fault
  FEMTO/PRONOSTIA bearing dataset.
- **Plasticity without forgetting:** a bounded 18-parameter Level-1 read-out head
  delivers a 17 % reduction in anomaly-task RMSE while the clean-task perturbation
  stays bounded by construction (≤ s|g|).
- **Measured on real hardware (ESP32-D0WD-V3, 240 MHz, 520 KB SRAM):**
  **8.7 ms** INT8 inference (10× faster, 16× smaller than the LSTM) and an
  on-device Level-1 DGD update that adds only **21 µs** with zero dynamic
  allocation and no Flash write.

## Quick start

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Datasets (not redistributed in this repo)
#    - NASA C-MAPSS: place the txt files in ./data/cmapss/ (see data/README.md)
#    - FEMTO/PRONOSTIA: auto-downloaded via the rul_datasets package on first run

# 3. Offline + Phase-2 adaptation, single subset
python scripts/run_experiment.py --subset FD001 --models nested_lnn lstm cnn_lstm cfc

# 4. Forgetting-dynamics suite (per-epoch onset, severity sweep, multi-seed)
python scripts/run_dynamics.py

# 5. Continual-learning baselines (EWC / MIR / HAT) and comparison-fairness
python scripts/run_fairness.py

# 6. Real-fault validation
python scripts/run_femto.py

# 7. Export INT8 weights as C headers for the ESP32
python scripts/export_esp32.py
```

## ESP32 hardware validation

Firmware lives in `esp32_firmware/` (PlatformIO, Arduino framework):

```bash
cd esp32_firmware
pio run -e esp32dev      -t upload   # inference benchmark (all 4 models) -> src/main.cpp
pio run -e esp32_update  -t upload   # Level-1 DGD update-cost benchmark  -> src/bench_update.cpp
```

Read results over serial at 115200 baud. The update benchmark prints
`BENCH_BEGIN … BENCH_END` blocks every 3 s (latency, backward+DGD cost, SRAM,
heap delta). Target: **ESP32-D0WD-V3** — Level-0 weights in Flash (read-only,
INT8), Level-1 τ-pathway + read-out head in SRAM (read/write, FP32).

## Directory layout

```
nested_lnn/
├── data/                    # C-MAPSS loader, FEMTO features, Phase-2 perturbations
│   ├── cmapss.py            #   sliding window + Min-Max (fit on train only)
│   ├── femto.py             #   raw vibration -> time/freq features
│   └── perturbations.py     #   synthetic in-flight anomaly (Phase 2)
├── models/
│   ├── ltc_cell.py / cfc_cell.py     # Liquid / Closed-form continuous-time cells
│   ├── ncp_wiring.py                 # Neural Circuit Policy sparse topology
│   ├── nested_lnn.py                 # Nested LNN (Level-0/Level-1 split + head)
│   └── lstm_baseline.py / cnn_lstm.py / cfc_baseline.py
├── utils/                   # metrics (RMSE, R², BWT), training loop, seeds
│   └── training.py          #   incl. EWC (Fisher) + tracked Phase-2 variants
├── scripts/
│   ├── run_experiment.py    # Phase 1 + Phase 2 pipeline
│   ├── run_dynamics.py      # forgetting onset / severity / multi-seed driver
│   ├── run_fairness.py      # frozen-base comparison fairness
│   ├── run_femto.py         # real-fault FEMTO validation
│   ├── run_width_sweep.py   # NCP width Pareto frontier (capacity ablation)
│   ├── export_esp32.py / export_int8.py   # PyTorch -> INT8 -> C headers
│   └── generate_*_figures.py / extract_paper_numbers.py
├── esp32_firmware/          # PlatformIO project (inference + update benchmark)
├── runs_dynamics/           # experiment outputs (JSON backing the paper numbers)
└── paper_overleaf/          # LNCS paper (main.tex, figures, compiled main.pdf)
```

## Paper

The full write-up — methodology, the Backward-Transfer analysis, experimental
results, and the ESP32 hardware validation — is in `paper_overleaf/`
(LNCS format; `main.tex` compiles with `pdflatex`).
