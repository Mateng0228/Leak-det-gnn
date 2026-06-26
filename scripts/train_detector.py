from __future__ import annotations
import os
import sys
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import SensorStandardizer, LeakScenarioCorpus, LeakWindowDataset
from src.models.lightweight_predictor import LightweightTCNPredictor
from src.models.detector import LeakDetector, LeakDetectorLoss
from src.eval.window_evaluator import PipeDistanceOracle, DetectorEvaluator


LTOWN_NON_TARGET_PIPES = frozenset({"p37", "p251", "p227", "p235"})


# -----------------------------------------------------------------------------
# Basic utils
# -----------------------------------------------------------------------------

def now() -> str:
    return pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device: str) -> torch.device:
    if device == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        gpu_memory = []
        for i in range(torch.cuda.device_count()):
            free_mem, total_mem = torch.cuda.mem_get_info(i)
            used_mem = total_mem - free_mem
            gpu_memory.append(used_mem)
        gpu_id = gpu_memory.index(min(gpu_memory))
        return torch.device(f"cuda:{gpu_id}")
    return torch.device(device)


def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _filter_ok(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if str(r.get("status", "ok")).lower() == "ok"]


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


def _extract_area_from_comment(comment: str) -> Optional[str]:
    """Extract the last Area token from an EPANET inline comment.

    L-TOWN comments often look like:
        ... ; AMR & PRESSURE SENSOR ; Area C
    The last semicolon-separated comment field is normally the area, but the
    regex fallback keeps the parser tolerant to small comment-format changes.
    """
    if not comment:
        return None

    comment_fields = [p.strip() for p in str(comment).split(";") if p.strip()]
    for field in reversed(comment_fields):
        m = re.search(r"\bArea\s+([A-Za-z0-9_-]+)\b", field, flags=re.IGNORECASE)
        if m:
            return f"Area {m.group(1).upper()}"

    matches = re.findall(r"\bArea\s+([A-Za-z0-9_-]+)\b", str(comment), flags=re.IGNORECASE)
    if matches:
        return f"Area {matches[-1].upper()}"
    return None


def load_pipe_area_map_from_inp(inp_path: str | Path) -> Dict[str, str]:
    """Read pipe -> area labels from an EPANET INP file.

    Priority:
      1) [PIPES] inline comment area, because detector labels are pipe-level.
      2) Endpoint node area fallback if the two endpoints have the same area.
      3) Boundary if endpoint areas disagree.
      4) Unknown if no reliable area can be inferred.
    """
    pipe_area: Dict[str, str] = {}
    pipe_endpoints: Dict[str, Tuple[str, str]] = {}
    node_area: Dict[str, str] = {}
    current_section: Optional[str] = None
    node_sections = {"JUNCTIONS", "RESERVOIRS", "TANKS"}

    with Path(inp_path).open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line_no_comment = raw.split(";", 1)[0].strip()
            if line_no_comment.startswith("[") and line_no_comment.endswith("]"):
                current_section = line_no_comment[1:-1].strip().upper()
                continue
            if not line_no_comment:
                continue

            comment = raw.split(";", 1)[1] if ";" in raw else ""
            area = _extract_area_from_comment(comment)
            toks = line_no_comment.split()
            if not toks:
                continue

            if current_section in node_sections:
                if area is not None:
                    node_area[str(toks[0])] = area
            elif current_section == "PIPES":
                pipe_id = str(toks[0])
                if len(toks) >= 3:
                    pipe_endpoints[pipe_id] = (str(toks[1]), str(toks[2]))
                if area is not None:
                    pipe_area[pipe_id] = area

    for pipe_id, (u, v) in pipe_endpoints.items():
        if pipe_id in pipe_area:
            continue
        au = node_area.get(u)
        av = node_area.get(v)
        if au is not None and av is not None:
            pipe_area[pipe_id] = au if au == av else "Boundary"
        else:
            pipe_area[pipe_id] = "Unknown"

    return pipe_area


def make_pipe_label_to_area(pipe_ids_in_order: Sequence[str], pipe_area_map: Dict[str, str]) -> List[str]:
    return [str(pipe_area_map.get(str(pid), "Unknown")) for pid in pipe_ids_in_order]


def parse_area_list(value: str) -> List[str]:
    """Parse comma-separated Area labels into canonical strings like 'Area A'."""
    text = str(value or "").strip()
    if not text:
        return []
    out: List[str] = []
    seen = set()
    for part in text.split(","):
        raw = part.strip()
        if not raw:
            continue
        m = re.search(r"\bArea\s+([A-Za-z0-9_-]+)\b", raw, flags=re.IGNORECASE)
        area = f"Area {m.group(1).upper()}" if m else raw
        if area not in seen:
            out.append(area)
            seen.add(area)
    return out


def _validate_pipe_regions(
    *,
    pipe_ids: Sequence[str],
    pipe_area_map: Dict[str, str],
    region_names: Sequence[str],
    context: str,
) -> Dict[str, str]:
    region_set = set(str(x) for x in region_names)
    out: Dict[str, str] = {}
    missing: List[str] = []
    bad: Dict[str, str] = {}
    for pid in pipe_ids:
        area = str(pipe_area_map.get(str(pid), "Unknown"))
        if not area:
            missing.append(str(pid))
        elif area not in region_set:
            bad[str(pid)] = area
        else:
            out[str(pid)] = area
    if missing or bad:
        bad_preview = list(bad.items())[:20]
        raise ValueError(
            f"{context}: every selected pipe must map to one of region_names={list(region_names)}. "
            f"missing_count={len(missing)} bad_count={len(bad)} bad_preview={bad_preview}"
        )
    return out

# -----------------------------------------------------------------------------
# Residual / detector input builders
# -----------------------------------------------------------------------------

def build_predictor_outputs_from_segment(
    predictor: nn.Module,
    noisy_seg: torch.Tensor,
    time_seg: torch.Tensor,
    l_pred: int,
    l_det: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return predictor outputs aligned to the detector window.

    input  noisy_seg/time_seg: (B, l_pred+l_det, ...)
    output pred_seq:           (B, l_det, S)
    """
    if noisy_seg.dim() == 2:
        noisy_seg = noisy_seg.unsqueeze(0)
        time_seg = time_seg.unsqueeze(0)
        squeeze_back = True
    else:
        squeeze_back = False

    bsz, seg_len, s = noisy_seg.shape
    assert seg_len == l_pred + l_det, (seg_len, l_pred, l_det)

    if device is not None:
        noisy_seg = noisy_seg.to(device)
        time_seg = time_seg.to(device)

    xs = []
    xt = []
    for kk in range(l_det):
        k = l_pred + kk
        xs.append(noisy_seg[:, k - l_pred : k, :])
        xt.append(time_seg[:, k - l_pred : k, :])

    x = torch.cat(xs, dim=0)
    tfeat = torch.cat(xt, dim=0)

    y_hat = predictor(x, tfeat, return_dict=False)

    if isinstance(y_hat, dict):
        y_hat = y_hat["pred"]
    if y_hat.dim() == 3:
        y_hat = y_hat[:, -1, :]

    pred = y_hat.view(l_det, bsz, s).transpose(0, 1).contiguous()
    if squeeze_back:
        pred = pred.squeeze(0)
    return pred


@torch.no_grad()
def precompute_predictor_for_corpus(
    *,
    corpus: LeakScenarioCorpus,
    scene_indices: Sequence[int],
    predictor: nn.Module,
    l_pred: int,
    device: torch.device,
    batch_size: int = 8192,
    quiet: bool = False,
) -> None:
    """Precompute scene-level predictor outputs and attach them to ``corpus``.

    For every selected scene, this stores ``predictor_pred[t]`` aligned with the
    original time axis. Entries before ``l_pred`` are filled with zeros because
    they are never consumed by detector windows.
    """
    predictor.eval()
    scene_indices = [int(x) for x in scene_indices]
    batch_size = max(1, int(batch_size))
    if hasattr(corpus, "clear_predictor_predictions"):
        # Keep any unselected scenes empty; selected scenes are overwritten below.
        pass

    for pos, scene_idx in enumerate(scene_indices, start=1):
        meta = corpus.get_scene_arrays(scene_idx)
        x_all = np.asarray(meta["leak_noisy"], dtype=np.float32)
        t_all = np.asarray(meta["time_feat"], dtype=np.float32)
        T, N = x_all.shape
        pred_all = np.zeros((T, N), dtype=np.float32)
        if T <= int(l_pred):
            corpus.set_predictor_prediction(scene_idx, pred_all)
            continue

        target_times = list(range(int(l_pred), T))
        for start in range(0, len(target_times), batch_size):
            ts = target_times[start: start + batch_size]
            x_hist_np = np.stack([x_all[t - int(l_pred): t, :] for t in ts], axis=0).astype(np.float32, copy=False)
            time_hist_np = np.stack([t_all[t - int(l_pred): t, :] for t in ts], axis=0).astype(np.float32, copy=False)

            x_hist = torch.from_numpy(np.ascontiguousarray(x_hist_np)).to(device)
            time_hist = torch.from_numpy(np.ascontiguousarray(time_hist_np)).to(device)

            y_hat = predictor(x_hist, time_hist, return_dict=False)
            if isinstance(y_hat, dict):
                y_hat = y_hat["pred"]
            if y_hat.dim() == 3:
                y_hat = y_hat[:, -1, :]
            pred_all[np.asarray(ts, dtype=np.int64), :] = y_hat.detach().cpu().numpy().astype(np.float32, copy=False)

        corpus.set_predictor_prediction(scene_idx, pred_all)
        # if (not quiet) and (pos == 1 or pos % 100 == 0 or pos == len(scene_indices)):
        #     print(f"{now()} [precompute_predictor] scenes={pos}/{len(scene_indices)} last_scene_idx={scene_idx} T={T}")


def prepare_detector_inputs(
    *,
    detector: LeakDetector,
    residual_source: str,
    predictor: Optional[nn.Module],
    leak_noisy_seg: torch.Tensor,
    baseline_noisy_seg: torch.Tensor,
    leak_gt_seg: torch.Tensor,
    baseline_gt_seg: torch.Tensor,
    time_seg: torch.Tensor,
    l_pred: int,
    l_det: int,
    device: torch.device,
    predictor_pred_seg: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    if residual_source == "predictor":
        obs_seq = leak_noisy_seg[:, l_pred:, :]
        if predictor_pred_seg is not None:
            pred_seq = predictor_pred_seg[:, l_pred:, :].to(device=device, dtype=obs_seq.dtype)
        else:
            if predictor is None:
                raise ValueError("predictor must not be None when residual_source='predictor' and predictor_pred_seg is unavailable")
            with torch.no_grad():
                pred_seq = build_predictor_outputs_from_segment(
                    predictor,
                    leak_noisy_seg,
                    time_seg,
                    l_pred=l_pred,
                    l_det=l_det,
                    device=device,
                )
        residual = obs_seq - pred_seq
    elif residual_source == "oracle":
        obs_seq = leak_gt_seg[:, l_pred:, :]
        pred_seq = baseline_gt_seg[:, l_pred:, :]
        residual = obs_seq - pred_seq
    else:
        raise ValueError(f"Unknown residual_source={residual_source}")

    tfeat = time_seg[:, l_pred:, :]
    if getattr(detector, "input_mode", "residual") == "triple":
        return {"obs": obs_seq, "pred": pred_seq, "residual": residual, "tfeat": tfeat}
    return {"residual": residual, "tfeat": tfeat}


# -----------------------------------------------------------------------------
# Manifest parsing / scene planning
# -----------------------------------------------------------------------------

def infer_dataset_backend(rows: Sequence[Dict[str, Any]]) -> str:
    """Infer the simulator backend recorded in a dataset manifest.

    Compatibility rules:
      - if every row omits simulator_backend, treat the dataset as ``default``;
      - if some rows omit it but all non-empty values agree, use that value;
      - reject mixed or unsupported non-empty backend values.
    """
    backends = {
        str(row.get("simulator_backend", "")).strip().lower()
        for row in rows
        if str(row.get("simulator_backend", "")).strip()
    }
    if not backends:
        return "default"
    if len(backends) > 1:
        raise ValueError(
            "Mixed simulator_backend values found in manifest: "
            f"{sorted(backends)}"
        )

    backend = next(iter(backends))
    if backend not in {"default", "ltown"}:
        raise ValueError(
            f"Unsupported simulator_backend={backend!r}; "
            "expected 'default' or 'ltown'"
        )
    return backend


def load_scene_rows(data_root: Path) -> List[Dict[str, Any]]:
    """Load single-leak matched baseline rows generated by leak_generation.py."""
    manifest_path = data_root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    rows = _filter_ok(_read_manifest_jsonl(manifest_path))
    out: List[Dict[str, Any]] = []
    for r in rows:
        if r.get("pipe_id") is None:
            raise ValueError(f"Single-leak manifest row must include pipe_id: keys={list(r.keys())}")
        if r.get("h5_path") is None and r.get("h5_full_path") is None:
            raise ValueError(f"Single-leak manifest row must include h5_path or h5_full_path: keys={list(r.keys())}")

        rr = dict(r)
        rr["data_root"] = str(data_root)
        if rr.get("h5_full_path") is None:
            rr["h5_full_path"] = str(data_root / str(rr["h5_path"]))
        rr["scene_uid"] = str(rr.get("group_uid", rr.get("scene_uid", rr.get("leak_scenario_id", rr["pipe_id"]))))
        rr["pipe_id"] = str(rr["pipe_id"])
        out.append(rr)
    return out


def split_scene_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    train_scene_count: int,
    val_scene_count: int,
    test_scene_count: int,
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    if not rows:
        raise ValueError("No scene rows to split")

    for name, value in {"train_scene_count": train_scene_count, "val_scene_count": val_scene_count, "test_scene_count": test_scene_count}.items():
        if int(value) < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")

    by_pipe: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pipe[str(r["pipe_id"])].append(dict(r))

    rng = random.Random(seed)
    plan: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    per_pipe: Dict[str, Any] = {}
    required = int(train_scene_count) + int(val_scene_count) + int(test_scene_count)
    for pipe_id in sorted(by_pipe.keys()):
        pipe_rows = list(by_pipe[pipe_id])
        rng.shuffle(pipe_rows)
        n_avail = len(pipe_rows)

        i0 = 0
        i1 = min(i0 + int(train_scene_count), n_avail)
        i2 = min(i1 + int(val_scene_count), n_avail)
        i3 = min(i2 + int(test_scene_count), n_avail)

        train_rows = pipe_rows[i0:i1]
        val_rows = pipe_rows[i1:i2]
        test_rows = pipe_rows[i2:i3]
        for split_name, split_rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
            for rr in split_rows:
                rr["split"] = split_name
                plan[split_name].append(rr)

        per_pipe[pipe_id] = {
            "available": int(n_avail),
            "requested_total": int(required),
            "train": int(len(train_rows)),
            "val": int(len(val_rows)),
            "test": int(len(test_rows)),
            "shortage": int(max(0, required - n_avail)),
        }

    for split_name in plan:
        rng.shuffle(plan[split_name])

    debug = {
        "num_pipes": int(len(by_pipe)),
        "requested_per_pipe": {
            "train": int(train_scene_count),
            "val": int(val_scene_count),
            "test": int(test_scene_count),
        },
        "total_selected": {k: int(len(v)) for k, v in plan.items()},
        "per_pipe": per_pipe,
    }
    return plan, debug


def split_scene_rows_for_eval_only(rows: Sequence[Dict[str, Any]], *, test_scene_count: int, seed: int) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Build a test-only plan for eval-only mode."""
    if not rows:
        raise ValueError("No scene rows to split")

    by_pipe: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pipe[str(r["pipe_id"])].append(dict(r))

    rng = random.Random(seed)
    plan: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    per_pipe: Dict[str, Any] = {}
    limit = int(test_scene_count)
    for pipe_id in sorted(by_pipe.keys()):
        pipe_rows = list(by_pipe[pipe_id])
        rng.shuffle(pipe_rows)
        n_avail = len(pipe_rows)
        n_select = n_avail if limit <= 0 else min(limit, n_avail)
        test_rows = pipe_rows[:n_select]
        for rr in test_rows:
            rr["split"] = "test"
            plan["test"].append(rr)
        per_pipe[pipe_id] = {
            "available": int(n_avail),
            "requested_total": int(limit) if limit > 0 else "all",
            "train": 0,
            "val": 0,
            "test": int(len(test_rows)),
            "shortage": 0,
        }

    rng.shuffle(plan["test"])
    debug = {
        "num_pipes": int(len(by_pipe)),
        "requested_per_pipe": {
            "train": 0,
            "val": 0,
            "test": int(limit) if limit > 0 else "all",
        },
        "total_selected": {k: int(len(v)) for k, v in plan.items()},
        "per_pipe": per_pipe,
    }
    return plan, debug


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_pipe: Dict[str, int] = defaultdict(int)
    by_type: Dict[str, int] = defaultdict(int)
    for r in rows:
        by_pipe[str(r["pipe_id"])] += 1
        by_type[str(r.get("leak_type", ""))] += 1
    counts = list(by_pipe.values())
    return {
        "num_rows": int(len(rows)),
        "num_pipes": int(len(by_pipe)),
        "pipe_scene_count_min": int(min(counts)) if counts else 0,
        "pipe_scene_count_mean": float(np.mean(counts)) if counts else 0.0,
        "pipe_scene_count_max": int(max(counts)) if counts else 0,
        "leak_type_counts": dict(sorted(by_type.items())),
    }


# -----------------------------------------------------------------------------
# Evaluator helpers
# -----------------------------------------------------------------------------

def make_prepare_inputs_fn(
    *,
    detector: LeakDetector,
    residual_source: str,
    predictor: Optional[nn.Module],
    l_pred: int,
    l_det: int,
):
    def _prepare_inputs(batch: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
        return prepare_detector_inputs(
            detector=detector,
            residual_source=residual_source,
            predictor=predictor,
            leak_noisy_seg=batch["leak_noisy_seg"].to(device),
            baseline_noisy_seg=batch["baseline_noisy_seg"].to(device),
            leak_gt_seg=batch["leak_gt_seg"].to(device),
            baseline_gt_seg=batch["baseline_gt_seg"].to(device),
            time_seg=batch["time_seg"].to(device),
            l_pred=l_pred,
            l_det=l_det,
            device=device,
            predictor_pred_seg=batch.get("predictor_pred_seg", None).to(device) if batch.get("predictor_pred_seg", None) is not None else None,
        )

    return _prepare_inputs


def metric_better(new_v: float, best_v: Optional[float], metric_name: str) -> bool:
    if best_v is None:
        return True
    name = metric_name.lower()
    if name in {"loss", "atd"} or "mae" in name or "rmse" in name:
        return float(new_v) < float(best_v)
    return float(new_v) > float(best_v)


# -----------------------------------------------------------------------------
# Severity calibration
# -----------------------------------------------------------------------------

def _load_detector_checkpoint(detector: LeakDetector, ckpt_path: str | Path, device: torch.device, *, expected_pipe_ids_in_order: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if expected_pipe_ids_in_order is not None and isinstance(ckpt, dict):
        saved_pipe_ids = ckpt.get("pipe_ids_in_order")
        if saved_pipe_ids is not None:
            expected = [str(x) for x in expected_pipe_ids_in_order]
            saved = [str(x) for x in saved_pipe_ids]
            if saved != expected:
                first_diff = next(
                    (
                        i
                        for i, (saved_id, expected_id) in enumerate(
                            zip(saved, expected)
                        )
                        if saved_id != expected_id
                    ),
                    min(len(saved), len(expected)),
                )
                raise ValueError(
                    "Detector checkpoint pipe_ids_in_order is incompatible "
                    "with the current backend-filtered target-pipe set. "
                    f"checkpoint_count={len(saved)}, current_count={len(expected)}, "
                    f"first_diff_index={first_diff}. "
                    "Please use a Detector checkpoint trained with the same "
                    "pipe order and target-pipe policy."
                )

    state = ckpt.get("model_state", ckpt)
    detector.load_state_dict(state)
    return ckpt


def _set_severity_calibration_trainable(detector: LeakDetector) -> List[str]:
    for p in detector.parameters():
        p.requires_grad = False
    if not hasattr(detector, "severity_head"):
        raise AttributeError("detector has no attribute 'severity_head'; cannot run severity calibration")
    for p in detector.severity_head.parameters():
        p.requires_grad = True
    return [name for name, p in detector.named_parameters() if p.requires_grad]


def _trainable_parameters(module: nn.Module) -> List[torch.nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad]


# -----------------------------------------------------------------------------
# Training / experiment runner
# -----------------------------------------------------------------------------

def train_one_epoch(
    detector: LeakDetector,
    loader: Iterable[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    residual_source: str,
    predictor: Optional[nn.Module],
    l_pred: int,
    l_det: int,
    loss_fn: LeakDetectorLoss,
    grad_clip_max_norm: Optional[float] = None,
    log_every: int = 50,
    quiet: bool = False,
    severity_calibrate: bool = False,
) -> float:
    if severity_calibrate and not getattr(detector, "enable_severity_head", True):
        raise ValueError("severity_calibrate requires detector.enable_severity_head=True")

    if severity_calibrate:
        detector.eval()
        detector.severity_head.train()
    else:
        detector.train()
    if predictor is not None:
        predictor.eval()

    total_loss = 0.0
    total_n = 0
    grad_norm_sum = 0.0
    grad_norm_count = 0
    grad_norm_max = 0.0
    grad_clipped_count = 0
    for it, batch in enumerate(loader, start=1):
        leak_noisy_seg = batch["leak_noisy_seg"].to(device)
        baseline_noisy_seg = batch["baseline_noisy_seg"].to(device)
        leak_gt_seg = batch["leak_gt_seg"].to(device)
        baseline_gt_seg = batch["baseline_gt_seg"].to(device)
        time_seg = batch["time_seg"].to(device)
        predictor_pred_seg = batch.get("predictor_pred_seg", None)
        if predictor_pred_seg is not None:
            predictor_pred_seg = predictor_pred_seg.to(device)

        detector_inputs = prepare_detector_inputs(
            detector=detector,
            residual_source=residual_source,
            predictor=predictor,
            leak_noisy_seg=leak_noisy_seg,
            baseline_noisy_seg=baseline_noisy_seg,
            leak_gt_seg=leak_gt_seg,
            baseline_gt_seg=baseline_gt_seg,
            time_seg=time_seg,
            l_pred=l_pred,
            l_det=l_det,
            device=device,
            predictor_pred_seg=predictor_pred_seg,
        )
        out = detector.forward(**detector_inputs)

        pipe_label = torch.as_tensor(batch["pipe_label"], dtype=torch.long, device=device)
        det_target_value = batch.get("det_target", batch.get("event_target", None))
        det_target = None
        if det_target_value is not None:
            det_target = torch.as_tensor(det_target_value, dtype=torch.float32, device=device)
        severity_target = batch.get("severity_target", None)
        if severity_target is not None:
            severity_target = torch.as_tensor(severity_target, dtype=torch.float32, device=device)
        region_label = batch.get("region_label", None)
        if region_label is not None:
            region_label = torch.as_tensor(region_label, dtype=torch.long, device=device)

        loss_dict = loss_fn(
            out,
            pipe_label=pipe_label,
            det_target=det_target,
            severity_target=severity_target,
            region_label=region_label,
        )
        loss = loss_dict["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm_value: Optional[float] = None
        grad_was_clipped = False
        if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                _trainable_parameters(detector),
                max_norm=float(grad_clip_max_norm),
            )
            grad_norm_value = float(grad_norm_tensor.detach().cpu().item() if torch.is_tensor(grad_norm_tensor) else grad_norm_tensor)
            grad_was_clipped = grad_norm_value > float(grad_clip_max_norm)
            grad_norm_sum += grad_norm_value
            grad_norm_count += 1
            grad_norm_max = max(grad_norm_max, grad_norm_value)
            grad_clipped_count += int(grad_was_clipped)
        optimizer.step()

        bsz = int(pipe_label.size(0))
        total_loss += float(loss.item()) * bsz
        total_n += bsz
        if (not quiet) and (it % log_every == 0):
            parts = [f"{now()} [{residual_source}] train iter={it}", f"loss={loss.item():.4f}"]
            if "loss_loc" in loss_dict:
                parts.append(f"loc={loss_dict['loss_loc'].item():.4f}")
            if "loss_det" in loss_dict:
                parts.append(f"det={loss_dict['loss_det'].item():.4f}")
            if "loss_severity" in loss_dict:
                parts.append(f"sev={loss_dict['loss_severity'].item():.4f}")
            if "loss_region" in loss_dict:
                parts.append(f"region={loss_dict['loss_region'].item():.4f}")
            if grad_clip_max_norm is not None and grad_clip_max_norm > 0 and grad_norm_count > 0:
                grad_norm_mean = grad_norm_sum / max(grad_norm_count, 1)
                clipped_pct = 100.0 * grad_clipped_count / max(grad_norm_count, 1)
                parts.append(f"grad_norm_mean={grad_norm_mean:.3f}")
                parts.append(f"grad_norm_max={grad_norm_max:.3f}")
                parts.append(f"clip_max={float(grad_clip_max_norm):.3f}")
                parts.append(f"clipped={clipped_pct:.1f}%")
                grad_norm_sum = 0.0
                grad_norm_count = 0
                grad_norm_max = 0.0
                grad_clipped_count = 0
            print(" ".join(parts))

    return float(total_loss / max(total_n, 1))


# -----------------------------------------------------------------------------
# Args
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train full-network or local-area pipe-supervised WDS detector")

    # data / task
    ap.add_argument("--data_root", type=str, required=True, help="single-leak dataset root generated by leak_generation.py")
    ap.add_argument("--train_scene_count", type=int, default=12, help="number of training scenes per pipe")
    ap.add_argument("--val_scene_count", type=int, default=6, help="number of validation scenes per pipe")
    ap.add_argument("--test_scene_count", type=int, default=6, help="number of test scenes per pipe")
    ap.add_argument("--leak_samples_per_scene", type=int, default=30, help="number of leak windows randomly sampled per target scene in training mode")
    ap.add_argument("--noleak_samples_per_scene", type=int, default=0, help="number of pre-onset no-leak windows randomly sampled per target scene in training mode")
    ap.add_argument(
        "--detector_task",
        type=str,
        default="full_network",
        choices=["full_network", "local_area"],
        help=(
            "full_network: default full-network detector with pipe, detection, severity, and auxiliary region heads; "
            "local_area: backup experiment restricted to explicitly selected target_areas without a region head"
        ),
    )
    ap.add_argument("--target_areas", type=str, default="", help="local_area only: required comma-separated target areas, e.g. 'Area C'")
    ap.add_argument("--region_names", type=str, default="Area A,Area B,Area C", help="full_network only: comma-separated region class names in stable label order")

    ap.add_argument("--predictor_ckpt", type=str, required=True, help="predictor ckpt used for stats and predictor residual")
    ap.add_argument("--init_detector_ckpt", type=str, default=None, help="optional detector checkpoint used to initialize the detector")
    ap.add_argument("--inp_path", type=str, required=True, help="EPANET inp path")
    ap.add_argument("--out_dir", type=str, default="results/Tmp")
    ap.add_argument("--residual_sources", type=str, nargs="+", default=["predictor", "oracle"], choices=["predictor", "oracle"])
    ap.add_argument("--precompute_predictor", action="store_true", help="precompute predictor outputs once per selected scene and reuse them for predictor residuals")
    ap.add_argument("--precompute_predictor_batch_size", type=int, default=8192, help="number of one-step predictor windows per precompute forward batch")
    ap.add_argument("--severity_calibrate", action="store_true", help="freeze detector except severity_head and train only severity calibration")
    ap.add_argument("--eval_only", action="store_true", help="load --init_detector_ckpt and evaluate only on the test split without training")

    ap.add_argument("--l_pred", type=int, default=36)
    ap.add_argument("--l_det", type=int, default=36)
    ap.add_argument("--step_min", type=int, default=5)
    ap.add_argument("--severity_scale", type=float, default=32.0, help="m3/h scale used to normalize severity targets")
    ap.add_argument("--q0", type=float, default=1e-6)
    ap.add_argument("--early_hours", type=float, default=6.0)

    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip_epochs", type=int, default=0, help="gradient clipping schedule: 0 disables, -1 enables for all epochs, N>0 enables for the first N epochs")
    ap.add_argument("--grad_clip_max_norm", type=float, default=5.0)

    # detector
    ap.add_argument("--dt_sensor_hidden", type=int, default=128)
    ap.add_argument("--dt_pipe_hidden", type=int, default=128)
    ap.add_argument("--dt_num_heads", type=int, default=4)
    ap.add_argument("--dt_refine_layers", type=int, default=2)
    ap.add_argument("--dt_head_hidden", type=int, default=384)
    ap.add_argument("--dt_dropout", type=float, default=0.1)
    ap.add_argument("--dt_pe_dim", type=int, default=16)
    ap.add_argument("--dt_anchor_k", type=int, default=6)
    ap.add_argument("--dt_input_mode", type=str, default="residual", choices=["residual", "triple"])
    ap.add_argument("--dt_triple_channels", type=str, default="obs,pred,residual")
    ap.add_argument("--dt_triple_channel_scales", type=str, default=None)
    ap.add_argument("--region_detach_pipe_logits", action=argparse.BooleanOptionalAction, default=True, help="whether the region head uses detached pipe logits")

    # loss
    ap.add_argument("--det_weight", type=float, default=1.0, help="detection/eventness loss weight")
    ap.add_argument("--loc_weight", type=float, default=1.0, help="pipe localization loss weight")
    ap.add_argument("--severity_weight", type=float, default=0.5, help="severity loss weight")
    ap.add_argument("--region_weight", type=float, default=0.5, help="full_network auxiliary region-classification loss weight")
    ap.add_argument("--pipe_ignore_index", type=int, default=-1)
    ap.add_argument("--region_ignore_index", type=int, default=-1)
    ap.add_argument("--label_smoothing", type=float, default=0.0)

    # eval metrics
    ap.add_argument(
        "--select_metric",
        type=str,
        default="auto",
        choices=[
            "auto", "loss",
            "det_f1", "accuracy_1", "accuracy_5", "accuracy_10", "accuracy_20",
            "success_at_50", "success_at_100", "success_at_300", "ATD",
            "severity_mae_m3h", "severity_rmse_m3h",
            "region_accuracy", "region_top2_accuracy", "region_macro_recall",
        ],
    )
    ap.add_argument("--topk_values", type=str, default="1,10,20")
    ap.add_argument("--success_radii_m", type=str, default="100,300")
    ap.add_argument("--det_threshold", type=float, default=0.5)
    ap.add_argument("--eval_by_area", action="store_true", help="include area-grouped metrics parsed from INP comments")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--eval_source", type=str, default="all", choices=["all", "early", "late"])
    ap.add_argument("--eval_stride", type=int, default=1)
    ap.add_argument("--test_source", type=str, default="all", choices=["all", "early", "late"])
    ap.add_argument("--test_stride", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--quiet", action="store_true")
    return ap


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = build_argparser().parse_args()
    args.detector_task = str(args.detector_task).lower()
    if args.detector_task not in {"full_network", "local_area"}:
        raise ValueError(f"detector_task must be 'full_network' or 'local_area', got {args.detector_task!r}")

    enable_region_head = args.detector_task == "full_network"
    enable_severity_head = True

    if enable_region_head and str(args.target_areas).strip():
        raise ValueError("--target_areas is only used with --detector_task local_area; full_network uses all configured regions")
    if args.detector_task == "local_area" and not str(args.target_areas).strip():
        raise ValueError("--detector_task local_area requires a non-empty --target_areas")

    selected_metric = str(args.select_metric)
    if selected_metric == "auto":
        selected_metric = "success_at_300"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    set_seed(args.seed)
    if args.severity_calibrate and not args.init_detector_ckpt:
        raise ValueError("--severity_calibrate requires --init_detector_ckpt")
    if args.eval_only and not args.init_detector_ckpt:
        raise ValueError("--eval_only requires --init_detector_ckpt")

    region_names = parse_area_list(args.region_names)
    if enable_region_head and not region_names:
        raise ValueError("--region_names must define at least one region for full_network")

    if not args.quiet:
        print(f"{now()} device={device} seed={args.seed}")
        print(f"{now()} detector_task={args.detector_task} select_metric={selected_metric}")
        print(f"{now()} data_root={args.data_root}")
        print(f"{now()} scene_count_per_pipe train={args.train_scene_count} val={args.val_scene_count} test={args.test_scene_count}")
        print(f"{now()} samples_per_scene leak={args.leak_samples_per_scene} clean_noleak={args.noleak_samples_per_scene}")
        if enable_region_head:
            print(f"{now()} full_network region_names={region_names} region_weight={args.region_weight} region_detach_pipe_logits={args.region_detach_pipe_logits}")
        else:
            print(f"{now()} local_area target_areas={args.target_areas}")
        print(f"{now()} severity_scale={args.severity_scale} severity_weight={args.severity_weight}")
        if args.init_detector_ckpt:
            print(f"{now()} init_detector_ckpt={args.init_detector_ckpt}")
        if args.severity_calibrate:
            print(f"{now()} severity_calibrate=True; only severity_head parameters will be trainable")
        if args.eval_only:
            print(f"{now()} eval_only=True; skip training/validation and evaluate test split only")
        if int(args.grad_clip_epochs) != 0:
            clip_desc = "all epochs" if int(args.grad_clip_epochs) < 0 else f"first {int(args.grad_clip_epochs)} epochs"
            print(f"{now()} grad_clip={clip_desc} max_norm={float(args.grad_clip_max_norm)}")

    predictor, predictor_ckpt = load_predictor(args.predictor_ckpt, device)
    sensor_ids: List[str] = list(predictor_ckpt["sensor_ids"])
    std_mean = predictor_ckpt.get("standardizer_mean", None)
    std_std = predictor_ckpt.get("standardizer_std", None)
    if std_mean is None or std_std is None:
        raise ValueError("predictor ckpt missing standardizer_mean / standardizer_std")
    stdzr = SensorStandardizer(mean=np.asarray(std_mean, dtype=np.float32), std=np.asarray(std_std, dtype=np.float32))

    full_pipe_ids_from_inp = load_pipe_ids_from_inp(args.inp_path)
    pipe_area_map = load_pipe_area_map_from_inp(args.inp_path)
    all_rows_raw = load_scene_rows(Path(args.data_root))
    dataset_backend = infer_dataset_backend(all_rows_raw)

    excluded_target_pipes = LTOWN_NON_TARGET_PIPES if dataset_backend == "ltown" else frozenset()
    full_pipe_ids_in_order = [pipe_id for pipe_id in full_pipe_ids_from_inp if pipe_id not in excluded_target_pipes]
    all_rows = [dict(row) for row in all_rows_raw if str(row["pipe_id"]) not in excluded_target_pipes]
    removed_manifest_rows = len(all_rows_raw) - len(all_rows)

    if not full_pipe_ids_in_order:
        raise ValueError("No Detector target pipes remain after backend-specific filtering")
    if not all_rows:
        raise ValueError("No manifest rows remain after backend-specific target filtering")

    if not args.quiet:
        print(f"{now()} dataset_backend={dataset_backend}")
        if dataset_backend == "ltown":
            effective_excluded = sorted(set(full_pipe_ids_from_inp).intersection(LTOWN_NON_TARGET_PIPES))
            print(f"{now()} L-Town non-target pipes={effective_excluded}")
        print(
            f"{now()} target_pipe_count={len(full_pipe_ids_in_order)} / "
            f"{len(full_pipe_ids_from_inp)} INP pipes; "
            f"removed_manifest_rows={removed_manifest_rows}"
        )

    target_areas = parse_area_list(args.target_areas) if args.detector_task == "local_area" else []
    local_area_mode = args.detector_task == "local_area"
    pipe_region_map_for_corpus: Optional[Dict[str, str]] = None

    if enable_region_head:
        pipe_ids_in_order = list(full_pipe_ids_in_order)
        pipe_region_map_for_corpus = _validate_pipe_regions(
            pipe_ids=pipe_ids_in_order,
            pipe_area_map=pipe_area_map,
            region_names=region_names,
            context="full_network pipe_region_map",
        )
        selected_rows: List[Dict[str, Any]] = []
        row_bad: Dict[str, str] = {}
        region_set = set(region_names)
        for r in all_rows:
            pid = str(r["pipe_id"])
            area = str(pipe_area_map.get(pid, "Unknown"))
            if area not in region_set:
                row_bad[pid] = area
            else:
                selected_rows.append(dict(r))
        if row_bad:
            raise ValueError(f"full_network found manifest rows outside region_names={region_names}: preview={list(row_bad.items())[:20]}")
        if not selected_rows:
            raise ValueError("full_network selected no manifest rows")
    else:
        target_area_set = set(target_areas)
        pipe_ids_in_order = [pid for pid in full_pipe_ids_in_order if pipe_area_map.get(str(pid), "Unknown") in target_area_set]
        if not pipe_ids_in_order:
            raise ValueError(f"No target pipes found for target_areas={target_areas}")
        target_pipe_set = set(pipe_ids_in_order)
        selected_rows = [dict(r) for r in all_rows if str(r["pipe_id"]) in target_pipe_set]
        if not selected_rows:
            raise ValueError("local_area selected no target rows from the manifest")

    if args.eval_only:
        scene_plan, plan_debug = split_scene_rows_for_eval_only(selected_rows, test_scene_count=args.test_scene_count, seed=args.seed)
    else:
        scene_plan, plan_debug = split_scene_rows(
            selected_rows,
            train_scene_count=args.train_scene_count,
            val_scene_count=args.val_scene_count,
            test_scene_count=args.test_scene_count,
            seed=args.seed,
        )
    plan_debug["dataset_backend"] = dataset_backend
    plan_debug["excluded_target_pipes"] = sorted(excluded_target_pipes)
    plan_debug["removed_manifest_rows"] = int(removed_manifest_rows)
    plan_debug["inp_pipe_count"] = int(len(full_pipe_ids_from_inp))
    plan_debug["target_pipe_count_after_backend_filter"] = int(len(full_pipe_ids_in_order))
    plan_debug["detector_task"] = args.detector_task
    plan_debug["local_area_mode"] = bool(local_area_mode)
    plan_debug["target_areas"] = target_areas
    plan_debug["region_names"] = region_names if enable_region_head else []

    if not args.quiet:
        for split_name in ("train", "val", "test"):
            info = summarize_rows(scene_plan.get(split_name, []))
            print(f"{now()} split={split_name} summary={info}")
        if local_area_mode:
            print(f"{now()} local_area target_pipe_count={len(pipe_ids_in_order)} target_areas={target_areas}")
        if enable_region_head:
            counts_by_region: Dict[str, int] = defaultdict(int)
            assert pipe_region_map_for_corpus is not None
            for pid in pipe_ids_in_order:
                counts_by_region[pipe_region_map_for_corpus[str(pid)]] += 1
            print(f"{now()} region pipe_counts={dict(sorted(counts_by_region.items()))}")
        shortage = {p: d for p, d in plan_debug["per_pipe"].items() if isinstance(d, dict) and int(d.get("shortage", 0)) > 0}
        if shortage and not args.eval_only:
            print(f"{now()} [WARN] some pipes have fewer scenes than requested; num_shortage_pipes={len(shortage)}")

    all_scene_rows: List[Dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        all_scene_rows.extend(scene_plan[split_name])

    corpus = LeakScenarioCorpus(
        all_scene_rows,
        sensor_ids=sensor_ids,
        pipe_ids_in_order=pipe_ids_in_order,
        standardizer=stdzr,
        step_min=args.step_min,
        early_hours=args.early_hours,
        q0=args.q0,
        pipe_region_map=pipe_region_map_for_corpus,
        region_names=region_names if enable_region_head else None,
        region_ignore_index=args.region_ignore_index,
    )
    pipe_ids_in_order = corpus.get_pipe_ids_in_order()
    region_names_for_model = corpus.get_region_names() if enable_region_head else []
    pipe_region_index = corpus.get_pipe_region_index() if enable_region_head else None

    pipe_label_to_area: Optional[List[str]] = None
    if args.eval_by_area:
        pipe_label_to_area = make_pipe_label_to_area(pipe_ids_in_order, pipe_area_map)
        if not args.quiet:
            area_pipe_counts = dict(sorted((area, pipe_label_to_area.count(area)) for area in set(pipe_label_to_area)))
            print(f"{now()} eval_by_area=True pipe_counts_by_area={area_pipe_counts}")

    oracle = PipeDistanceOracle.build(args.inp_path, pipe_ids_in_order)
    if hasattr(oracle, "ensure_pipe_matrix"):
        oracle.ensure_pipe_matrix()

    train_scene_indices = corpus.scene_idx_from_rows(scene_plan["train"])
    val_scene_indices = corpus.scene_idx_from_rows(scene_plan["val"])
    test_scene_indices = corpus.scene_idx_from_rows(scene_plan["test"])

    ds_common = dict(
        l_pred_steps=args.l_pred,
        l_det_steps=args.l_det,
        severity_scale=args.severity_scale,
        pipe_ignore_index=args.pipe_ignore_index,
        region_ignore_index=args.region_ignore_index,
        use_precomputed_predictor=bool(args.precompute_predictor and "predictor" in args.residual_sources),
    )
    if args.eval_only:
        train_ds = None
        val_ds = None
    else:
        train_ds = LeakWindowDataset(
            corpus,
            train_scene_indices,
            train_mode=True,
            leak_samples_per_scene=args.leak_samples_per_scene,
            noleak_samples_per_scene=args.noleak_samples_per_scene,
            eval_source=args.eval_source,
            eval_stride=args.eval_stride,
            seed=args.seed,
            **ds_common,
        )
        val_ds = LeakWindowDataset(
            corpus,
            val_scene_indices,
            train_mode=False,
            eval_source=args.eval_source,
            eval_stride=args.eval_stride,
            seed=args.seed + 1,
            **ds_common,
        )
    test_ds = LeakWindowDataset(
        corpus,
        test_scene_indices,
        train_mode=False,
        eval_source=args.test_source,
        eval_stride=args.test_stride,
        seed=args.seed + 2,
        **ds_common,
    )

    if bool(args.precompute_predictor and "predictor" in args.residual_sources):
        selected_scene_indices = sorted(set(train_scene_indices + val_scene_indices + test_scene_indices))
        if not args.quiet:
            print(f"{now()} [precompute_predictor] start scenes={len(selected_scene_indices)} batch_size={args.precompute_predictor_batch_size}")
        precompute_predictor_for_corpus(
            corpus=corpus,
            scene_indices=selected_scene_indices,
            predictor=predictor,
            l_pred=args.l_pred,
            device=device,
            batch_size=args.precompute_predictor_batch_size,
            quiet=args.quiet,
        )
        if not args.quiet:
            print(f"{now()} [precompute_predictor] done")

    train_loader = None if train_ds is None else DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = None if val_ds is None else DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    detector = LeakDetector(
        inp_path=args.inp_path,
        sensor_node_ids=sensor_ids,
        pipe_ids_in_order=pipe_ids_in_order,
        sensor_hidden=args.dt_sensor_hidden,
        pipe_hidden=args.dt_pipe_hidden,
        refine_layers=args.dt_refine_layers,
        head_hidden=args.dt_head_hidden,
        dropout=args.dt_dropout,
        input_mode=args.dt_input_mode,
        triple_channels=args.dt_triple_channels,
        triple_channel_scales=args.dt_triple_channel_scales,
        num_heads=args.dt_num_heads,
        pe_dim=args.dt_pe_dim,
        anchor_k=args.dt_anchor_k,
        enable_severity_head=enable_severity_head,
        enable_region_head=enable_region_head,
        region_names=region_names_for_model if enable_region_head else None,
        pipe_region_index=pipe_region_index if enable_region_head else None,
        region_detach_pipe_logits=bool(args.region_detach_pipe_logits),
    )
    detector.to(device)
    initial_detector_state = {k: v.detach().clone() for k, v in detector.state_dict().items()}

    effective_det_weight = 0.0 if args.severity_calibrate else float(args.det_weight)
    effective_loc_weight = 0.0 if args.severity_calibrate else float(args.loc_weight)
    effective_severity_weight = float(args.severity_weight)
    effective_region_weight = (0.0 if args.severity_calibrate else (float(args.region_weight) if enable_region_head else 0.0))
    loss_fn = LeakDetectorLoss(
        det_weight=effective_det_weight,
        loc_weight=effective_loc_weight,
        severity_weight=effective_severity_weight,
        region_weight=effective_region_weight,
        pipe_ignore_index=args.pipe_ignore_index,
        region_ignore_index=args.region_ignore_index,
        label_smoothing=args.label_smoothing,
    )
    if args.severity_calibrate and not args.quiet:
        print(f"{now()} severity_calibrate=True: effective det_weight=0.0, loc_weight=0.0, region_weight=0.0; only severity loss is optimized")

    topk_values = [int(x.strip()) for x in args.topk_values.split(",") if x.strip()]
    success_radii_m = [float(x.strip()) for x in args.success_radii_m.split(",") if x.strip()]
    evaluator = DetectorEvaluator(
        oracle=oracle,
        topk_values=topk_values,
        success_radii_m=success_radii_m,
        det_threshold=args.det_threshold,
        pipe_ignore_index=args.pipe_ignore_index,
        region_names=region_names_for_model if enable_region_head else None,
        region_ignore_index=args.region_ignore_index,
        pipe_label_to_area=pipe_label_to_area,
    )
    effective_loss_weights = {
        "det_weight": float(effective_det_weight),
        "loc_weight": float(effective_loc_weight),
        "severity_weight": float(effective_severity_weight),
        "region_weight": float(effective_region_weight),
    }

    summary: Dict[str, Any] = {
        "dataset_backend": dataset_backend,
        "excluded_target_pipes": sorted(excluded_target_pipes),
        "args": vars(args),
        "selected_metric": selected_metric,
        "scene_plan_debug": plan_debug,
        "scene_plan": {
            k: [f"{r['data_root']}::{r.get('group_uid', r['scene_uid'])}" for r in rows]
            for k, rows in scene_plan.items()
        },
        "split_summary": {k: summarize_rows(v) for k, v in scene_plan.items()},
        "effective_loss_weights": effective_loss_weights,
        "detector_config": {
            "dataset_backend": dataset_backend,
            "excluded_target_pipes": sorted(excluded_target_pipes),
            "detector_task": args.detector_task,
            "enable_region_head": bool(enable_region_head),
            "enable_severity_head": bool(enable_severity_head),
            "region_detach_pipe_logits": bool(args.region_detach_pipe_logits),
            "target_areas": target_areas,
            "region_names": region_names_for_model,
            "pipe_count": int(len(pipe_ids_in_order)),
            "sensor_count": int(len(sensor_ids)),
        },
        "results": {},
    }

    for residual_source in args.residual_sources:
        if not args.quiet:
            print(f"{now()} ===== residual_source={residual_source} =====")

        predictor_used = predictor if residual_source == "predictor" else None
        prepare_inputs_fn = make_prepare_inputs_fn(
            detector=detector,
            residual_source=residual_source,
            predictor=predictor_used,
            l_pred=args.l_pred,
            l_det=args.l_det,
        )
        if args.eval_only:
            _ = _load_detector_checkpoint(detector, args.init_detector_ckpt, device, expected_pipe_ids_in_order=pipe_ids_in_order)
            test_metrics = evaluator.evaluate(
                detector,
                test_loader,
                device,
                prepare_inputs_fn=prepare_inputs_fn,
                loss_fn=loss_fn,
            )
            print(evaluator.format_brief(f"{residual_source} - TEST", test_metrics))
            severity_bins_line = evaluator.format_severity_bins_brief(f"{residual_source} - TEST", test_metrics)
            if severity_bins_line is not None:
                print(severity_bins_line)
            region_line = evaluator.format_region_brief(f"{residual_source} - TEST", test_metrics)
            if region_line is not None:
                print(region_line)
            for line in evaluator.format_area_briefs(f"{residual_source} - TEST", test_metrics):
                print(line)
            summary["results"][residual_source] = {
                "eval_only": True,
                "detector_ckpt": str(args.init_detector_ckpt),
                "test_metrics": test_metrics,
            }
            continue

        best_metric: Optional[float] = None
        best_epoch = -1
        best_path = out_dir / f"best_{residual_source}.ckpt"
        last_path = out_dir / f"last_{residual_source}.ckpt"
        epoch_logs: List[Dict[str, Any]] = []

        set_seed(args.seed)
        if args.init_detector_ckpt:
            _ = _load_detector_checkpoint(detector, args.init_detector_ckpt, device, expected_pipe_ids_in_order=pipe_ids_in_order)
        else:
            detector.load_state_dict(initial_detector_state)

        if args.severity_calibrate:
            trainable_names = _set_severity_calibration_trainable(detector)
            if not args.quiet:
                print(f"{now()} [{residual_source}] severity calibration trainable params={trainable_names}")
        else:
            for p in detector.parameters():
                p.requires_grad = True

        optimizer = torch.optim.AdamW(_trainable_parameters(detector), lr=args.lr, weight_decay=args.weight_decay)

        for epoch in range(1, args.epochs + 1):
            assert train_ds is not None and train_loader is not None and val_loader is not None
            train_ds.resample_epoch(train_ds.seed + epoch)
            use_grad_clip = (int(args.grad_clip_epochs) < 0) or (int(args.grad_clip_epochs) > 0 and epoch <= int(args.grad_clip_epochs))
            current_grad_clip = args.grad_clip_max_norm if use_grad_clip else None

            train_loss = train_one_epoch(
                detector,
                train_loader,
                optimizer,
                device,
                residual_source=residual_source,
                predictor=predictor_used,
                l_pred=args.l_pred,
                l_det=args.l_det,
                loss_fn=loss_fn,
                grad_clip_max_norm=current_grad_clip,
                log_every=args.log_every,
                quiet=args.quiet,
                severity_calibrate=args.severity_calibrate,
            )
            val_metrics = evaluator.evaluate(detector, val_loader, device, prepare_inputs_fn=prepare_inputs_fn, loss_fn=loss_fn)
            if selected_metric not in val_metrics:
                raise KeyError(f"select_metric={selected_metric!r} not found in validation metrics. Available keys: {sorted(val_metrics.keys())}")
            sel_v = float(val_metrics[selected_metric])
            epoch_logs.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})
            if not args.quiet:
                print(
                    f"{now()} [{residual_source}] VAL "
                    f"{evaluator.format_brief(f'epoch={epoch:03d}', val_metrics)} "
                    f"train_loss={train_loss:.4f} sel({selected_metric})={sel_v:.4f}"
                )
                severity_bins_line = evaluator.format_severity_bins_brief(f"epoch={epoch:03d}", val_metrics)
                if severity_bins_line is not None:
                    print(f"{now()} [{residual_source}] VAL {severity_bins_line}")
                region_line = evaluator.format_region_brief(f"epoch={epoch:03d}", val_metrics)
                if region_line is not None:
                    print(f"{now()} [{residual_source}] VAL {region_line}")
            if metric_better(sel_v, best_metric, selected_metric):
                best_metric = sel_v
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "residual_source": residual_source,
                        "model_state": detector.state_dict(),
                        "sensor_ids": sensor_ids,
                        "pipe_ids_in_order": pipe_ids_in_order,
                        "args": vars(args),
                        "detector_config": summary.get("detector_config", {}),
                        "best_metric": best_metric,
                        "select_metric": selected_metric,
                    },
                    best_path,
                )

        torch.save(
            {
                "epoch": epoch_logs[-1]["epoch"] if epoch_logs else 0,
                "residual_source": residual_source,
                "model_state": detector.state_dict(),
                "sensor_ids": sensor_ids,
                "pipe_ids_in_order": pipe_ids_in_order,
                "args": vars(args),
                "detector_config": summary.get("detector_config", {}),
            },
            last_path,
        )
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        detector.load_state_dict(best_ckpt["model_state"])
        test_metrics = evaluator.evaluate(
            detector,
            test_loader,
            device,
            prepare_inputs_fn=prepare_inputs_fn,
            loss_fn=loss_fn,
        )
        print(evaluator.format_brief(f"{residual_source} - TEST", test_metrics))
        severity_bins_line = evaluator.format_severity_bins_brief(f"{residual_source} - TEST", test_metrics)
        if severity_bins_line is not None:
            print(severity_bins_line)
        region_line = evaluator.format_region_brief(f"{residual_source} - TEST", test_metrics)
        if region_line is not None:
            print(region_line)
        for line in evaluator.format_area_briefs(f"{residual_source} - TEST", test_metrics):
            print(line)

        summary["results"][residual_source] = {
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "val_history": epoch_logs,
            "test_metrics": test_metrics,
            "best_ckpt": str(best_path),
            "last_ckpt": str(last_path),
        }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if not args.quiet:
        print(f"{now()} summary saved to {summary_path}")


if __name__ == "__main__":
    main()
