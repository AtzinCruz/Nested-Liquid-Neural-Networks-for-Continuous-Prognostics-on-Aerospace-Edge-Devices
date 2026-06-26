from .cfc_baseline import CfCBaseline
from .cfc_cell import CfCCell
from .cnn_lstm import CNNLSTMBaseline
from .ltc_cell import LTCCell
from .lstm_baseline import LSTMBaseline
from .ncp_wiring import NCPWiring
from .nested_lnn import DeltaGradientDescent, NestedLNN

__all__ = [
    "CfCBaseline",
    "CfCCell",
    "CNNLSTMBaseline",
    "DeltaGradientDescent",
    "LTCCell",
    "LSTMBaseline",
    "NCPWiring",
    "NestedLNN",
]


def build_model(name: str, input_size: int = 17):
    name = name.lower()
    if name in ("nested_lnn", "nl", "nested", "nested_lnn_head"):
        # Default: Level-1 SRAM read-out head (genuine online plasticity,
        # BWT=0 preserved structurally at init).
        return NestedLNN(input_size=input_size)
    if name in ("nested_lnn_tauonly", "nested_tauonly", "nl_tauonly"):
        # Ablation: original tau-only Level-1 pathway (no read-out head).
        # Reproduces the paper's pre-redesign zero-plasticity configuration.
        return NestedLNN(input_size=input_size, level1_head=False)
    if name in ("nested_lnn_wide", "nested_wide", "nl_wide"):
        # Capacity ablation: wider NCP, same Level-0/Level-1 split + BWT guarantee.
        return NestedLNN(input_size=input_size, inter_size=64, command_size=32)
    if name in ("lstm",):
        return LSTMBaseline(input_size=input_size)
    if name in ("cnn_lstm", "cnnlstm"):
        return CNNLSTMBaseline(input_size=input_size)
    if name in ("cfc",):
        return CfCBaseline(input_size=input_size)
    raise ValueError(f"Unknown model name: {name}")
