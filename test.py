from typing import Any, Optional, List, Tuple, Dict
from pathlib import Path
import random
import torch
import torch.nn as nn
import numpy as np

from src.models.lightweight_predictor import LightweightTCNPredictor

def load_pipe_ids_from_inp(inp_path: str | Path) -> List[str]:
    """Read EPANET pipe ids in [PIPES] order without importing WNTR in this script."""
    pipe_ids: List[str] = []
    current_section: Optional[str] = None
    with Path(inp_path).open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current_section = line[1:-1].strip().upper()
                continue
            if current_section == "PIPES":
                toks = line.split()
                if toks:
                    pipe_ids.append(str(toks[0]))
    if not pipe_ids:
        raise ValueError(f"No pipe ids found in [PIPES] section: {inp_path}")
    return pipe_ids

def load_predictor(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_family = str(ckpt.get("model_family", ckpt.get("arch", ""))).lower()
    if model_family != "lightweight_tcn":
        raise ValueError(
            f"Unsupported predictor checkpoint model_family/arch={model_family!r}. "
            "This detector training script only supports LightweightTCNPredictor checkpoints."
        )

    model_config = dict(ckpt.get("model_config", {}))
    if not model_config:
        raise ValueError("Lightweight predictor checkpoint must contain model_config")
    if "model_state_dict" not in ckpt:
        raise KeyError("Lightweight predictor checkpoint must contain model_state_dict")
    if "sensor_ids" not in ckpt:
        raise KeyError("Lightweight predictor checkpoint must contain sensor_ids")

    model = LightweightTCNPredictor(**model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


if __name__ == "__main__":
    inp_path = "data/raw/L-TOWN-A/L-TOWN_AreaA.inp"
    pipe_ids = load_pipe_ids_from_inp(inp_path)
    rng = random.Random(302)
    rng.shuffle(pipe_ids)
    print(pipe_ids[:10])
