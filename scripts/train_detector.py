from __future__ import annotations
import os
import sys
import argparse
import json
import math
import random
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
from src.models.predictor import NormalPredictorTCN, NormalPredictorGRU
from src.models.adaptive_predictor import AdaptivePredictor, build_sensor_static_and_topology
from src.models.lightweight_predictor import LightweightTCNPredictor
from src.models.detector import LeakDetector, LeakDetectorLoss
from src.eval.window_evaluator import PipeDistanceOracle, DetectorEvaluator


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


def load_predictor(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    inp_path: Optional[str | Path] = None,
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sensor_ids = [str(s) for s in ckpt["sensor_ids"]]

    # New lightweight predictor checkpoint.
    model_family = str(ckpt.get("model_family", ckpt.get("arch", ""))).lower()
    if model_family == "lightweight_tcn":
        model_config = dict(ckpt.get("model_config", {}))
        if not model_config:
            raise ValueError("Lightweight predictor checkpoint must contain model_config")
        model = LightweightTCNPredictor(**model_config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        predictor_runtime = {
            "is_adaptive": False,
            "is_lightweight": True,
            "sensor_static": None,
            "topology_bias": None,
        }
        return model, ckpt, predictor_runtime

    # New adaptive predictor checkpoint.
    if isinstance(ckpt.get("model_config", None), dict) and "model_state_dict" in ckpt:
        if inp_path is None:
            raise ValueError("AdaptivePredictor checkpoint requires inp_path to rebuild sensor_static/topology_bias")
        model_config = dict(ckpt["model_config"])
        anchor_k = int(ckpt.get("anchor_k", max(0, int(model_config.get("sensor_static_dim", 3)) - 3)))
        use_topology_bias = bool(ckpt.get("use_topology_bias", True))
        sensor_static, topology_bias, _ = build_sensor_static_and_topology(
            inp_path=inp_path,
            sensor_ids=sensor_ids,
            anchor_k=anchor_k,
            include_region=(anchor_k > 0),
            include_topology_bias=use_topology_bias,
        )
        if int(model_config.get("sensor_static_dim", -1)) != int(sensor_static.shape[1]):
            raise ValueError(
                f"AdaptivePredictor sensor_static_dim mismatch: checkpoint={model_config.get('sensor_static_dim')}, "
                f"rebuilt={int(sensor_static.shape[1])}. Check anchor_k/use_topology_bias/INP settings."
            )

        # Be defensive if metadata keys were stored inside model_config.
        model_config.pop("anchor_k", None)
        model_config.pop("use_topology_bias", None)
        model = AdaptivePredictor(
            **model_config,
            sensor_static=sensor_static,
            topology_bias=topology_bias,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        predictor_runtime = {
            "is_adaptive": True,
            "is_lightweight": False,
            "sensor_static": sensor_static.to(device),
            "topology_bias": None if topology_bias is None else topology_bias.to(device),
        }
        return model, ckpt, predictor_runtime

    # Backward-compatible old predictor checkpoint.
    arch = ckpt.get("arch", "tcn")
    s = len(sensor_ids)
    if arch == "gru":
        model = NormalPredictorGRU(num_sensors=s, time_dim=9)
    else:
        model = NormalPredictorTCN(num_sensors=s, time_dim=9)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    predictor_runtime = {
        "is_adaptive": False,
        "is_lightweight": False,
        "sensor_static": None,
        "topology_bias": None,
    }
    return model, ckpt, predictor_runtime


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
    predictor_runtime: Optional[Dict[str, Any]] = None,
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
    tt = []
    for kk in range(l_det):
        k = l_pred + kk
        xs.append(noisy_seg[:, k - l_pred : k, :])
        xt.append(time_seg[:, k - l_pred : k, :])
        tt.append(time_seg[:, k, :])

    x = torch.cat(xs, dim=0)
    tfeat = torch.cat(xt, dim=0)
    ttarget = torch.cat(tt, dim=0)

    runtime = predictor_runtime or {}
    if bool(runtime.get("is_adaptive", False)):
        y_hat = predictor(
            x,
            tfeat,
            ttarget,
            sensor_static=runtime.get("sensor_static", None),
            topology_bias=runtime.get("topology_bias", None),
        )
    elif bool(runtime.get("is_lightweight", False)):
        y_hat = predictor(x, tfeat, ttarget, return_dict=False)
    else:
        y_hat = predictor(x, tfeat)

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
    predictor_runtime: Optional[Dict[str, Any]],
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
            time_target_np = np.stack([t_all[t, :] for t in ts], axis=0).astype(np.float32, copy=False)

            x_hist = torch.from_numpy(np.ascontiguousarray(x_hist_np)).to(device)
            time_hist = torch.from_numpy(np.ascontiguousarray(time_hist_np)).to(device)
            time_target = torch.from_numpy(np.ascontiguousarray(time_target_np)).to(device)

            runtime = predictor_runtime or {}
            if bool(runtime.get("is_adaptive", False)):
                y_hat = predictor(
                    x_hist,
                    time_hist,
                    time_target,
                    sensor_static=runtime.get("sensor_static", None),
                    topology_bias=runtime.get("topology_bias", None),
                )
            elif bool(runtime.get("is_lightweight", False)):
                y_hat = predictor(x_hist, time_hist, time_target, return_dict=False)
            else:
                y_hat = predictor(x_hist, time_hist)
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
    predictor_runtime: Optional[Dict[str, Any]] = None,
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
                    predictor_runtime=predictor_runtime,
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
    predictor_runtime: Optional[Dict[str, Any]],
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
            predictor_runtime=predictor_runtime,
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

def _load_detector_checkpoint(detector: LeakDetector, ckpt_path: str | Path, device: torch.device) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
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
    predictor_runtime: Optional[Dict[str, Any]],
    l_pred: int,
    l_det: int,
    loss_fn: LeakDetectorLoss,
    grad_clip_max_norm: Optional[float] = None,
    log_every: int = 50,
    quiet: bool = False,
    severity_calibrate: bool = False,
) -> float:
    if severity_calibrate:
        detector.eval()
        detector.severity_head.train()
    else:
        detector.train()
    if predictor is not None:
        predictor.eval()

    total_loss = 0.0
    total_n = 0
    for it, batch in enumerate(loader, start=1):
        leak_noisy_seg = batch["leak_noisy_seg"].to(device)
        baseline_noisy_seg = batch["baseline_noisy_seg"].to(device)
        leak_gt_seg = batch["leak_gt_seg"].to(device)
        baseline_gt_seg = batch["baseline_gt_seg"].to(device)
        time_seg = batch["time_seg"].to(device)
        predictor_pred_seg = batch.get("predictor_pred_seg", None)
        if predictor_pred_seg is not None:
            predictor_pred_seg = predictor_pred_seg.to(device)
        pipe_label = torch.as_tensor(batch["pipe_label"], dtype=torch.long, device=device)
        det_target = torch.as_tensor(batch.get("det_target", torch.ones_like(pipe_label, dtype=torch.float32)), dtype=torch.float32, device=device)
        severity_target = batch.get("severity_target", None)
        if severity_target is not None:
            severity_target = torch.as_tensor(severity_target, dtype=torch.float32, device=device)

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
            predictor_runtime=predictor_runtime,
            predictor_pred_seg=predictor_pred_seg,
        )
        out = detector.forward(**detector_inputs)
        loss_dict = loss_fn(out, pipe_label=pipe_label, det_target=det_target, severity_target=severity_target)
        loss = loss_dict["loss"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(_trainable_parameters(detector), max_norm=float(grad_clip_max_norm))
        optimizer.step()

        bsz = int(pipe_label.size(0))
        total_loss += float(loss.item()) * bsz
        total_n += bsz
        if (not quiet) and (it % log_every == 0):
            print(
                f"{now()} [{residual_source}] train iter={it} "
                f"loss={loss.item():.4f} loc={loss_dict['loss_loc'].item():.4f} "
                f"det={loss_dict['loss_det'].item():.4f} sev={loss_dict['loss_severity'].item():.4f}"
            )

    return float(total_loss / max(total_n, 1))


# -----------------------------------------------------------------------------
# Args
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train pipe-centric detector on single-leak matched baseline dataset")

    # data
    ap.add_argument("--data_root", type=str, required=True, help="single-leak dataset root generated by leak_generation.py")
    ap.add_argument("--train_scene_count", type=int, default=12, help="number of training scenes per pipe")
    ap.add_argument("--val_scene_count", type=int, default=6, help="number of validation scenes per pipe")
    ap.add_argument("--test_scene_count", type=int, default=6, help="number of test scenes per pipe")
    ap.add_argument("--leak_samples_per_scene", type=int, default=30, help="number of leak windows randomly sampled per scene in training mode")
    ap.add_argument("--noleak_samples_per_scene", type=int, default=0, help="number of pre-onset no-leak windows randomly sampled per scene in training mode")

    ap.add_argument("--predictor_ckpt", type=str, required=True, help="predictor ckpt used for stats and predictor residual")
    ap.add_argument("--init_detector_ckpt", type=str, default=None, help="optional detector checkpoint used to initialize the detector")
    ap.add_argument("--inp_path", type=str, required=True, help="EPANET inp path")
    ap.add_argument("--out_dir", type=str, default="results/Tmp")
    ap.add_argument("--residual_sources", type=str, nargs="+", default=["predictor", "oracle"], choices=["predictor", "oracle"])
    ap.add_argument("--precompute_predictor", action="store_true", help="precompute predictor outputs once per selected scene and reuse them for predictor residuals")
    ap.add_argument("--precompute_predictor_batch_size", type=int, default=8192, help="number of one-step predictor windows per precompute forward batch")
    ap.add_argument("--severity_calibrate", action="store_true", help="freeze detector except severity_head and train only severity calibration")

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
    ap.add_argument("--grad_clip_warmup", type=int, default=0, help="apply gradient clipping for the first N epochs")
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

    # loss
    ap.add_argument("--det_weight", type=float, default=1.0)
    ap.add_argument("--loc_weight", type=float, default=1.0)
    ap.add_argument("--severity_weight", type=float, default=1.0)
    ap.add_argument("--pipe_ignore_index", type=int, default=-1)
    ap.add_argument("--label_smoothing", type=float, default=0.0)

    # eval metrics
    ap.add_argument(
        "--select_metric",
        type=str,
        default="success_at_300",
        choices=[
            "loss", "det_f1", "accuracy_1", "accuracy_5", "accuracy_10", "accuracy_20",
            "success_at_50", "success_at_100", "success_at_300", "ATD",
            "severity_mae_m3h", "severity_rmse_m3h",
        ],
    )
    ap.add_argument("--topk_values", type=str, default="1,10,20")
    ap.add_argument("--success_radii_m", type=str, default="100,300")
    ap.add_argument("--det_threshold", type=float, default=0.5)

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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    set_seed(args.seed)
    if args.severity_calibrate and not args.init_detector_ckpt:
        raise ValueError("--severity_calibrate requires --init_detector_ckpt")

    if not args.quiet:
        print(f"{now()} device={device} seed={args.seed}")
        print(f"{now()} data_root={args.data_root}")
        print(f"{now()} scene_count_per_pipe train={args.train_scene_count} val={args.val_scene_count} test={args.test_scene_count}")
        print(f"{now()} samples_per_scene leak={args.leak_samples_per_scene} noleak={args.noleak_samples_per_scene}")
        print(f"{now()} severity_scale={args.severity_scale} severity_weight={args.severity_weight}")
        if args.init_detector_ckpt:
            print(f"{now()} init_detector_ckpt={args.init_detector_ckpt}")
        if args.severity_calibrate:
            print(f"{now()} severity_calibrate=True; only severity_head parameters will be trainable")

    predictor, predictor_ckpt, predictor_runtime = load_predictor(args.predictor_ckpt, device, inp_path=args.inp_path)
    sensor_ids: List[str] = list(predictor_ckpt["sensor_ids"])
    std_mean = predictor_ckpt.get("standardizer_mean", None)
    std_std = predictor_ckpt.get("standardizer_std", None)
    if std_mean is None or std_std is None:
        raise ValueError("predictor ckpt missing standardizer_mean / standardizer_std")
    stdzr = SensorStandardizer(mean=np.asarray(std_mean, dtype=np.float32), std=np.asarray(std_std, dtype=np.float32))

    pipe_ids_in_order = load_pipe_ids_from_inp(args.inp_path)
    all_rows = load_scene_rows(Path(args.data_root))
    scene_plan, plan_debug = split_scene_rows(
        all_rows,
        train_scene_count=args.train_scene_count,
        val_scene_count=args.val_scene_count,
        test_scene_count=args.test_scene_count,
        seed=args.seed,
    )

    if not args.quiet:
        for split_name in ("train", "val", "test"):
            info = summarize_rows(scene_plan.get(split_name, []))
            print(f"{now()} split={split_name} summary={info}")
        shortage = {p: d for p, d in plan_debug["per_pipe"].items() if int(d.get("shortage", 0)) > 0}
        if shortage:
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
    )
    if sensor_ids != corpus.get_sensor_node_ids():
        raise ValueError("Sensor IDs do not match between predictor ckpt and dataset corpus")
    pipe_ids_in_order = corpus.get_pipe_ids_in_order()

    oracle = PipeDistanceOracle.build(args.inp_path, pipe_ids_in_order)
    if hasattr(oracle, "ensure_pipe_matrix"):
        oracle.ensure_pipe_matrix()

    train_scene_indices = corpus.scene_idx_from_rows(scene_plan["train"])
    val_scene_indices = corpus.scene_idx_from_rows(scene_plan["val"])
    test_scene_indices = corpus.scene_idx_from_rows(scene_plan["test"])

    train_ds = LeakWindowDataset(
        corpus,
        train_scene_indices,
        train_mode=True,
        l_pred_steps=args.l_pred,
        l_det_steps=args.l_det,
        leak_samples_per_scene=args.leak_samples_per_scene,
        noleak_samples_per_scene=args.noleak_samples_per_scene,
        severity_scale=args.severity_scale,
        eval_source=args.eval_source,
        eval_stride=args.eval_stride,
        seed=args.seed,
        use_precomputed_predictor=bool(args.precompute_predictor and "predictor" in args.residual_sources),
    )
    val_ds = LeakWindowDataset(
        corpus,
        val_scene_indices,
        train_mode=False,
        l_pred_steps=args.l_pred,
        l_det_steps=args.l_det,
        severity_scale=args.severity_scale,
        eval_source=args.eval_source,
        eval_stride=args.eval_stride,
        seed=args.seed + 1,
        use_precomputed_predictor=bool(args.precompute_predictor and "predictor" in args.residual_sources),
    )
    test_ds = LeakWindowDataset(
        corpus,
        test_scene_indices,
        train_mode=False,
        l_pred_steps=args.l_pred,
        l_det_steps=args.l_det,
        severity_scale=args.severity_scale,
        eval_source=args.test_source,
        eval_stride=args.test_stride,
        seed=args.seed + 2,
        use_precomputed_predictor=bool(args.precompute_predictor and "predictor" in args.residual_sources),
    )

    if bool(args.precompute_predictor and "predictor" in args.residual_sources):
        selected_scene_indices = sorted(set(train_scene_indices + val_scene_indices + test_scene_indices))
        if not args.quiet:
            print(f"{now()} [precompute_predictor] start scenes={len(selected_scene_indices)} batch_size={args.precompute_predictor_batch_size}")
        precompute_predictor_for_corpus(
            corpus=corpus,
            scene_indices=selected_scene_indices,
            predictor=predictor,
            predictor_runtime=predictor_runtime,
            l_pred=args.l_pred,
            device=device,
            batch_size=args.precompute_predictor_batch_size,
            quiet=args.quiet,
        )
        if not args.quiet:
            print(f"{now()} [precompute_predictor] done")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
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
    )
    detector.to(device)

    effective_det_weight = 0.0 if args.severity_calibrate else args.det_weight
    effective_loc_weight = 0.0 if args.severity_calibrate else args.loc_weight
    loss_fn = LeakDetectorLoss(
        det_weight=effective_det_weight,
        loc_weight=effective_loc_weight,
        severity_weight=args.severity_weight,
        pipe_ignore_index=args.pipe_ignore_index,
        label_smoothing=args.label_smoothing,
    )
    if args.severity_calibrate and (args.det_weight != 0.0 or args.loc_weight != 0.0) and not args.quiet:
        print(f"{now()} [WARN] severity_calibrate=True: effective det_weight=0.0 and loc_weight=0.0; only severity loss is optimized")

    topk_values = [int(x.strip()) for x in args.topk_values.split(",") if x.strip()]
    success_radii_m = [float(x.strip()) for x in args.success_radii_m.split(",") if x.strip()]
    evaluator = DetectorEvaluator(
        oracle=oracle,
        topk_values=topk_values,
        success_radii_m=success_radii_m,
        det_threshold=args.det_threshold,
        pipe_ignore_index=args.pipe_ignore_index,
    )

    summary: Dict[str, Any] = {
        "args": vars(args),
        "scene_plan_debug": plan_debug,
        "scene_plan": {
            k: [f"{r['data_root']}::{r.get('group_uid', r['scene_uid'])}" for r in rows]
            for k, rows in scene_plan.items()
        },
        "split_summary": {k: summarize_rows(v) for k, v in scene_plan.items()},
        "effective_loss_weights": {
            "det_weight": float(effective_det_weight),
            "loc_weight": float(effective_loc_weight),
            "severity_weight": float(args.severity_weight),
        },
        "results": {},
    }

    for residual_source in args.residual_sources:
        if not args.quiet:
            print(f"{now()} ===== residual_source={residual_source} =====")

        predictor_used = predictor if residual_source == "predictor" else None
        predictor_runtime_used = predictor_runtime if residual_source == "predictor" else None
        prepare_inputs_fn = make_prepare_inputs_fn(
            detector=detector,
            residual_source=residual_source,
            predictor=predictor_used,
            predictor_runtime=predictor_runtime_used,
            l_pred=args.l_pred,
            l_det=args.l_det,
        )
        best_metric: Optional[float] = None
        best_epoch = -1
        best_path = out_dir / f"best_{residual_source}.ckpt"
        last_path = out_dir / f"last_{residual_source}.ckpt"
        epoch_logs: List[Dict[str, Any]] = []

        # Fair init across residual sources, unless a checkpoint is provided.
        set_seed(args.seed)
        if args.init_detector_ckpt:
            _ = _load_detector_checkpoint(detector, args.init_detector_ckpt, device)
        else:
            detector.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)

        if args.severity_calibrate:
            trainable_names = _set_severity_calibration_trainable(detector)
            if not args.quiet:
                print(f"{now()} [{residual_source}] severity calibration trainable params={trainable_names}")
        else:
            for p in detector.parameters():
                p.requires_grad = True

        optimizer = torch.optim.AdamW(_trainable_parameters(detector), lr=args.lr, weight_decay=args.weight_decay)

        for epoch in range(1, args.epochs + 1):
            train_ds.resample_epoch(train_ds.seed + epoch)
            current_grad_clip = args.grad_clip_max_norm if epoch <= args.grad_clip_warmup else None

            train_loss = train_one_epoch(
                detector,
                train_loader,
                optimizer,
                device,
                residual_source=residual_source,
                predictor=predictor_used,
                predictor_runtime=predictor_runtime_used,
                l_pred=args.l_pred,
                l_det=args.l_det,
                loss_fn=loss_fn,
                grad_clip_max_norm=current_grad_clip,
                log_every=args.log_every,
                quiet=args.quiet,
                severity_calibrate=args.severity_calibrate,
            )
            val_metrics = evaluator.evaluate(detector, val_loader, device, prepare_inputs_fn=prepare_inputs_fn, loss_fn=loss_fn)
            if args.select_metric not in val_metrics:
                raise KeyError(f"select_metric={args.select_metric!r} not found in validation metrics. Available keys: {sorted(val_metrics.keys())}")
            sel_v = float(val_metrics[args.select_metric])
            epoch_logs.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})
            if not args.quiet:
                print(
                    f"{now()} [{residual_source}] VAL "
                    f"{evaluator.format_brief(f'epoch={epoch:03d}', val_metrics)} "
                    f"train_loss={train_loss:.4f} sel({args.select_metric})={sel_v:.4f}"
                )
            if metric_better(sel_v, best_metric, args.select_metric):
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
                        "best_metric": best_metric,
                        "select_metric": args.select_metric,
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
