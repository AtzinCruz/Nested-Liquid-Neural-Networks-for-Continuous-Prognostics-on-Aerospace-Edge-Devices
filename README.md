# Nested LNN — Aerospace Edge Prognostics

End-to-end PyTorch pipeline for Remaining Useful Life (RUL) estimation on NASA C-MAPSS,
comparing Nested Liquid Neural Networks against LSTM, CNN-LSTM, and a plain CfC baseline.

## Quick start

```bash
# 1. Create env
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download NASA C-MAPSS dataset (see data/README.md)
#    Place txt files in ./data/cmapss/

# 3. Run the full experiment
python scripts/run_experiment.py --subset FD001 --models nested_lnn lstm cnn_lstm cfc

# 4. Export INT8 weights for STM32
python scripts/export_int8.py --checkpoint runs/FD001/nested_lnn/best.pt
```

## Directory layout

```
nested_lnn/
├── data/
│   ├── __init__.py
│   ├── cmapss.py            # C-MAPSS loader + sliding window + Min-Max
│   └── perturbations.py     # Adversarial perturbations for Phase 2
├── models/
│   ├── __init__.py
│   ├── ltc_cell.py          # Liquid Time-Constant cell (PyTorch)
│   ├── cfc_cell.py          # Closed-form Continuous-time cell
│   ├── ncp_wiring.py        # Neural Circuit Policy sparse topology
│   ├── nested_lnn.py        # Nested LNN with Level-0/Level-1 split
│   ├── lstm_baseline.py     # LSTM baseline
│   ├── cnn_lstm.py          # CNN-LSTM hybrid baseline
│   └── cfc_baseline.py      # Plain CfC (no NCP, no nested split)
├── utils/
│   ├── __init__.py
│   ├── metrics.py           # RMSE, R^2, BWT
│   ├── training.py          # Generic training loop
│   └── seeds.py             # Reproducibility
├── scripts/
│   ├── run_experiment.py    # Full pipeline (Phase 1 + Phase 2)
│   └── export_int8.py       # PyTorch -> INT8 -> C header
└── export_c/
    └── cfc_kernel_template.h
```

## Hardware target

STM32H743ZI (Cortex-M7 @ 480 MHz, 512 KB SRAM, 2 MB Flash).
Level-0 weights → Flash (read-only, INT8).
Level-1 tau params → SRAM (read/write, FP32).
