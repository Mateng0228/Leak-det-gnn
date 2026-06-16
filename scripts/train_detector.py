from __future__ import annotations
import os
import sys
import argparse
import json
import math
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


def _distance_weighted_sample_without_replacement(items: Sequence[str], distances: Sequence[float], k: int, seed: int) -> List[str]:
    """Sample k items without replacement using exp(-d / median(d)) weights."""
    items = [str(x) for x in items]
    k = int(k)
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)

    d = np.asarray([float(x) for x in distances], dtype=np.float64)
    finite = np.isfinite(d)
    if not finite.any():
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(len(items), size=k, replace=False)
        return [items[int(i)] for i in idx.tolist()]

    max_finite = float(np.max(d[finite]))
    d[~finite] = max_finite * 10.0 + 1.0
    positive = d[d > 0]
    tau = float(np.median(positive)) if positive.size > 0 else float(np.median(d))
    if not math.isfinite(tau) or tau <= 0:
        tau = max(float(np.mean(d)), 1.0)
    w = np.exp(-d / tau)
    w = np.asarray(w, dtype=np.float64)
    if not np.isfinite(w).all() or float(w.sum()) <= 0:
        w = np.ones_like(w, dtype=np.float64)
    p = w / float(w.sum())
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(len(items), size=k, replace=False, p=p)
    return [items[int(i)] for i in idx.tolist()]


def select_external_pipes(
    *,
    inp_path: str | Path,
    external_pipes: Sequence[str],
    target_pipe_ids: Sequence[str],
    external_pipe_count: int,
    sampling_mode: str,
    seed: int,
) -> Tuple[List[str], Dict[str, Any]]:
    """Select external pipes for regional detector hard negatives."""
    external_pipes = [str(p) for p in external_pipes]
    n_available = len(external_pipes)
    count = int(external_pipe_count)
    mode = str(sampling_mode).lower()
    debug: Dict[str, Any] = {
        "available_external_pipes": int(n_available),
        "requested_external_pipe_count": int(count),
        "sampling_mode": mode,
        "selected_external_pipe_count": 0,
    }
    if count == 0 or n_available == 0:
        debug["selection_reason"] = "disabled_or_empty"
        return [], debug
    if count < -1:
        raise ValueError("external_pipe_count must be -1, 0, or a positive integer")
    if count == -1 or count >= n_available:
        debug["selection_reason"] = "all"
        debug["selected_external_pipe_count"] = int(n_available)
        return list(external_pipes), debug

    if mode == "random":
        rng = random.Random(int(seed))
        selected = list(external_pipes)
        rng.shuffle(selected)
        selected = selected[:count]
        debug["selection_reason"] = "random"
    elif mode == "distance":
        target_pipe_ids = [str(p) for p in target_pipe_ids]
        if not target_pipe_ids:
            raise ValueError("distance external sampling requires at least one target pipe")

        sampling_pipe_ids = list(target_pipe_ids) + list(external_pipes)
        sampling_oracle = PipeDistanceOracle.build(inp_path, sampling_pipe_ids)
        sampling_oracle.ensure_pipe_matrix()
        if sampling_oracle.pipe_dist is None:
            raise RuntimeError("PipeDistanceOracle.ensure_pipe_matrix() did not populate pipe_dist")

        nt = len(target_pipe_ids)
        ne = len(external_pipes)
        dist_ext_to_target = sampling_oracle.pipe_dist[nt: nt + ne, :nt]
        distances = dist_ext_to_target.min(axis=1).astype(np.float64, copy=False).tolist()

        selected = _distance_weighted_sample_without_replacement(items=external_pipes, distances=distances, k=count, seed=seed)
        finite_d = [float(x) for x in distances if math.isfinite(float(x))]
        debug["selection_reason"] = "distance_weighted_pipe_to_target_pipe"
        debug["distance_definition"] = "min pipe distance from each external pipe to target pipes via PipeDistanceOracle"
        debug["distance_stats_m"] = {
            "min": float(np.min(finite_d)) if finite_d else None,
            "median": float(np.median(finite_d)) if finite_d else None,
            "max": float(np.max(finite_d)) if finite_d else None,
        }
        distance_by_pipe = {p: float(d) for p, d in zip(external_pipes, distances)}
        selected_finite_d = [distance_by_pipe[p] for p in selected if math.isfinite(float(distance_by_pipe[p]))]
        debug["selected_distance_stats_m"] = {
            "min": float(np.min(selected_finite_d)) if selected_finite_d else None,
            "median": float(np.median(selected_finite_d)) if selected_finite_d else None,
            "max": float(np.max(selected_finite_d)) if selected_finite_d else None,
        }
    else:
        raise ValueError(f"Unknown external_pipe_sampling_mode={sampling_mode!r}; expected random or distance")

    selected = [str(x) for x in selected]
    debug["selected_external_pipe_count"] = int(len(selected))
    debug["selected_external_pipes_preview"] = selected[:20]
    return selected, debug


def merge_scene_plans(
    target_plan: Dict[str, List[Dict[str, Any]]],
    external_plan: Optional[Dict[str, List[Dict[str, Any]]]],
    *,
    seed: int,
) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(int(seed))
    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for split in out.keys():
        rows = []
        for r in target_plan.get(split, []):
            rr = dict(r)
            rr["region_sample_role"] = "target"
            rows.append(rr)
        if external_plan is not None:
            for r in external_plan.get(split, []):
                rr = dict(r)
                rr["region_sample_role"] = "external"
                rows.append(rr)
        rng.shuffle(rows)
        out[split] = rows
    return out


def _slice_batch_for_area(batch: Dict[str, Any], keep_indices: torch.Tensor) -> Dict[str, Any]:
    """Slice a collated batch along dimension 0 while preserving non-batch metadata."""
    if keep_indices.dim() != 1:
        keep_indices = keep_indices.view(-1)
    keep_cpu = keep_indices.detach().cpu().numpy().astype(np.int64, copy=False)
    n0 = int(batch["pipe_label"].shape[0]) if hasattr(batch.get("pipe_label"), "shape") else len(batch["pipe_label"])

    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if value is None:
            out[key] = None
        elif torch.is_tensor(value):
            if value.dim() > 0 and int(value.shape[0]) == n0:
                out[key] = value.index_select(0, keep_indices.to(value.device))
            else:
                out[key] = value
        elif isinstance(value, np.ndarray):
            if value.ndim > 0 and int(value.shape[0]) == n0:
                out[key] = value[keep_cpu]
            else:
                out[key] = value
        elif isinstance(value, list):
            if len(value) == n0:
                out[key] = [value[int(i)] for i in keep_cpu]
            else:
                out[key] = value
        elif isinstance(value, tuple):
            if len(value) == n0:
                out[key] = tuple(value[int(i)] for i in keep_cpu)
            else:
                out[key] = value
        else:
            out[key] = value
    return out


class AreaFilteredLoader:
    """View of a DataLoader that keeps samples whose true pipe label is in one area."""

    def __init__(self, base_loader: Iterable[Dict[str, Any]], pipe_label_to_area: Sequence[str], area: str):
        self.base_loader = base_loader
        self.pipe_label_to_area = list(pipe_label_to_area)
        self.area = str(area)

    def __iter__(self):
        for batch in self.base_loader:
            labels = torch.as_tensor(batch["pipe_label"], dtype=torch.long)
            keep_list = []
            for i, label in enumerate(labels.detach().cpu().tolist()):
                if 0 <= int(label) < len(self.pipe_label_to_area) and self.pipe_label_to_area[int(label)] == self.area:
                    keep_list.append(i)
            if not keep_list:
                continue
            keep = torch.as_tensor(keep_list, dtype=torch.long)
            yield _slice_batch_for_area(batch, keep)

    def __len__(self) -> int:
        return len(self.base_loader) if hasattr(self.base_loader, "__len__") else 0


def count_area_samples(loader: Iterable[Dict[str, Any]], pipe_label_to_area: Sequence[str]) -> Tuple[Dict[str, int], int]:
    counts: Dict[str, int] = defaultdict(int)
    skipped_ignore = 0
    for batch in loader:
        labels = torch.as_tensor(batch["pipe_label"], dtype=torch.long)
        for label in labels.detach().cpu().tolist():
            lab = int(label)
            if 0 <= lab < len(pipe_label_to_area):
                counts[pipe_label_to_area[lab]] += 1
            else:
                # no-leak / external-leak samples have ignore labels and do not
                # belong to any true target-pipe area for localization metrics.
                skipped_ignore += 1
    return dict(sorted(counts.items())), int(skipped_ignore)


def print_area_evaluation(
    *,
    evaluator: DetectorEvaluator,
    detector: LeakDetector,
    loader: Iterable[Dict[str, Any]],
    device: torch.device,
    prepare_inputs_fn,
    loss_fn: LeakDetectorLoss,
    pipe_label_to_area: Sequence[str],
    prefix: str,
) -> Dict[str, Dict[str, Any]]:
    counts, skipped_ignore = count_area_samples(loader, pipe_label_to_area)
    results: Dict[str, Dict[str, Any]] = {}
    if not counts:
        print(f"{now()} {prefix} by-area: no target localization samples skipped_ignore={skipped_ignore}")
        return results

    print(f"{now()} {prefix} by-area sample_counts={counts} skipped_ignore={skipped_ignore}")
    area_order = sorted([a for a in counts.keys() if a not in {"Unknown", "Boundary"}])
    for special in ("Boundary", "Unknown"):
        if special in counts:
            area_order.append(special)

    for area in area_order:
        area_loader = AreaFilteredLoader(loader, pipe_label_to_area, area)
        metrics = evaluator.evaluate(
            detector,
            area_loader,
            device,
            prepare_inputs_fn=prepare_inputs_fn,
            loss_fn=loss_fn,
        )
        results[area] = metrics
        print(evaluator.format_brief(f"{prefix} | {area} (n={counts.get(area, 0)})", metrics))
    return results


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
        severity_sample_weight = batch.get("severity_sample_weight", None)
        if severity_sample_weight is not None:
            severity_sample_weight = torch.as_tensor(severity_sample_weight, dtype=torch.float32, device=device)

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
        loss_dict = loss_fn(
            out,
            pipe_label=pipe_label,
            det_target=det_target,
            severity_target=severity_target,
            severity_sample_weight=severity_sample_weight,
        )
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
    ap.add_argument("--leak_samples_per_scene", type=int, default=30, help="number of leak windows randomly sampled per target scene in training mode")
    ap.add_argument("--noleak_samples_per_scene", type=int, default=0, help="number of pre-onset no-leak windows randomly sampled per target scene in training mode")
    ap.add_argument("--target_areas", type=str, default="", help="comma-separated target areas for regional detector training, e.g. 'Area A,Area B'. Empty keeps full-network training")
    ap.add_argument("--external_pipe_count", type=int, default=0, help="regional mode only: 0 disables external leaks, -1 uses all external pipes, >0 samples that many external pipes")
    ap.add_argument("--external_pipe_sampling_mode", type=str, default="random", choices=["random", "distance"], help="how to sample external pipes when 0 < external_pipe_count < available external pipes")
    ap.add_argument("--external_samples_per_scene", type=int, default=0, help="regional mode only: active external-leak windows sampled per external scene in training mode")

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
    ap.add_argument("--eval_by_area", action="store_true", help="print test metrics grouped by true leak pipe area parsed from INP comments")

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
    if args.eval_only and not args.init_detector_ckpt:
        raise ValueError("--eval_only requires --init_detector_ckpt")

    if not args.quiet:
        print(f"{now()} device={device} seed={args.seed}")
        print(f"{now()} data_root={args.data_root}")
        print(f"{now()} scene_count_per_pipe train={args.train_scene_count} val={args.val_scene_count} test={args.test_scene_count}")
        print(f"{now()} samples_per_scene target_leak={args.leak_samples_per_scene} clean_noleak={args.noleak_samples_per_scene} external_leak={args.external_samples_per_scene}")
        if str(args.target_areas).strip():
            print(f"{now()} regional target_areas={args.target_areas} external_pipe_count={args.external_pipe_count} external_pipe_sampling_mode={args.external_pipe_sampling_mode}")
        print(f"{now()} severity_scale={args.severity_scale} severity_weight={args.severity_weight}")
        if args.init_detector_ckpt:
            print(f"{now()} init_detector_ckpt={args.init_detector_ckpt}")
        if args.severity_calibrate:
            print(f"{now()} severity_calibrate=True; only severity_head parameters will be trainable")
        if args.eval_only:
            print(f"{now()} eval_only=True; skip training/validation and evaluate test split only")

    predictor, predictor_ckpt = load_predictor(args.predictor_ckpt, device)
    sensor_ids: List[str] = list(predictor_ckpt["sensor_ids"])
    std_mean = predictor_ckpt.get("standardizer_mean", None)
    std_std = predictor_ckpt.get("standardizer_std", None)
    if std_mean is None or std_std is None:
        raise ValueError("predictor ckpt missing standardizer_mean / standardizer_std")
    stdzr = SensorStandardizer(mean=np.asarray(std_mean, dtype=np.float32), std=np.asarray(std_std, dtype=np.float32))

    full_pipe_ids_in_order = load_pipe_ids_from_inp(args.inp_path)
    pipe_area_map = load_pipe_area_map_from_inp(args.inp_path)
    target_areas = parse_area_list(args.target_areas)
    regional_mode = bool(target_areas)
    all_rows = load_scene_rows(Path(args.data_root))

    selected_external_pipes: List[str] = []
    external_debug: Dict[str, Any] = {}
    if regional_mode:
        target_area_set = set(target_areas)
        target_pipe_ids = [pid for pid in full_pipe_ids_in_order if pipe_area_map.get(str(pid), "Unknown") in target_area_set]
        if not target_pipe_ids:
            raise ValueError(f"No target pipes found for target_areas={target_areas}")
        target_pipe_set = set(target_pipe_ids)
        external_candidate_pipes = [pid for pid in full_pipe_ids_in_order if pid not in target_pipe_set]
        selected_external_pipes, external_debug = select_external_pipes(
            inp_path=args.inp_path,
            external_pipes=external_candidate_pipes,
            target_pipe_ids=target_pipe_ids,
            external_pipe_count=args.external_pipe_count,
            sampling_mode=args.external_pipe_sampling_mode,
            seed=args.seed,
        )
        selected_external_pipe_set = set(selected_external_pipes)
        target_rows = [dict(r) for r in all_rows if str(r["pipe_id"]) in target_pipe_set]
        external_rows = [dict(r) for r in all_rows if str(r["pipe_id"]) in selected_external_pipe_set]
        if not target_rows:
            raise ValueError("Regional training selected no target rows from the manifest")

        if args.eval_only:
            target_plan, target_debug = split_scene_rows_for_eval_only(target_rows, test_scene_count=args.test_scene_count, seed=args.seed)
            if external_rows:
                external_plan, ext_plan_debug = split_scene_rows_for_eval_only(external_rows, test_scene_count=args.test_scene_count, seed=args.seed + 1009)
            else:
                external_plan, ext_plan_debug = {"train": [], "val": [], "test": []}, {"num_pipes": 0, "per_pipe": {}, "total_selected": {"train": 0, "val": 0, "test": 0}}
        else:
            target_plan, target_debug = split_scene_rows(
                target_rows,
                train_scene_count=args.train_scene_count,
                val_scene_count=args.val_scene_count,
                test_scene_count=args.test_scene_count,
                seed=args.seed,
            )
            if external_rows:
                external_plan, ext_plan_debug = split_scene_rows(
                    external_rows,
                    train_scene_count=args.train_scene_count,
                    val_scene_count=args.val_scene_count,
                    test_scene_count=args.test_scene_count,
                    seed=args.seed + 1009,
                )
            else:
                external_plan, ext_plan_debug = {"train": [], "val": [], "test": []}, {"num_pipes": 0, "per_pipe": {}, "total_selected": {"train": 0, "val": 0, "test": 0}}
        scene_plan = merge_scene_plans(target_plan, external_plan, seed=args.seed + 2003)
        plan_debug = {
            "regional_mode": True,
            "target_areas": target_areas,
            "target_pipe_count": int(len(target_pipe_ids)),
            "external": external_debug,
            "target": target_debug,
            "external_split": ext_plan_debug,
            "per_pipe": {**target_debug.get("per_pipe", {}), **ext_plan_debug.get("per_pipe", {})},
            "total_selected": {k: int(len(v)) for k, v in scene_plan.items()},
        }
        pipe_ids_in_order = target_pipe_ids
    else:
        if int(args.external_pipe_count) != 0 or int(args.external_samples_per_scene) != 0:
            raise ValueError("external_pipe_count/external_samples_per_scene require --target_areas regional training")
        pipe_ids_in_order = full_pipe_ids_in_order
        if args.eval_only:
            scene_plan, plan_debug = split_scene_rows_for_eval_only(
                all_rows,
                test_scene_count=args.test_scene_count,
                seed=args.seed,
            )
        else:
            scene_plan, plan_debug = split_scene_rows(
                all_rows,
                train_scene_count=args.train_scene_count,
                val_scene_count=args.val_scene_count,
                test_scene_count=args.test_scene_count,
                seed=args.seed,
            )
        plan_debug["regional_mode"] = False

    if not args.quiet:
        for split_name in ("train", "val", "test"):
            info = summarize_rows(scene_plan.get(split_name, []))
            print(f"{now()} split={split_name} summary={info}")
        if regional_mode:
            print(f"{now()} regional target_pipe_count={len(pipe_ids_in_order)} selected_external_pipe_count={len(selected_external_pipes)}")
            print(f"{now()} regional external_debug={external_debug}")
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
    )
    if sensor_ids != corpus.get_sensor_node_ids():
        raise ValueError("Sensor IDs do not match between predictor ckpt and dataset corpus")
    pipe_ids_in_order = corpus.get_pipe_ids_in_order()

    pipe_label_to_area: Optional[List[str]] = None
    if args.eval_by_area:
        pipe_area_map = load_pipe_area_map_from_inp(args.inp_path)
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

    if args.eval_only:
        train_ds = None
        val_ds = None
    else:
        train_ds = LeakWindowDataset(
            corpus,
            train_scene_indices,
            train_mode=True,
            l_pred_steps=args.l_pred,
            l_det_steps=args.l_det,
            leak_samples_per_scene=args.leak_samples_per_scene,
            noleak_samples_per_scene=args.noleak_samples_per_scene,
            external_samples_per_scene=args.external_samples_per_scene,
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
            external_samples_per_scene=args.external_samples_per_scene,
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
        external_samples_per_scene=args.external_samples_per_scene,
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
        "region_config": {
            "regional_mode": bool(regional_mode),
            "target_areas": target_areas,
            "target_pipe_count": int(len(pipe_ids_in_order)),
            "selected_external_pipe_count": int(len(selected_external_pipes)),
            "selected_external_pipes": selected_external_pipes,
            "external_pipe_sampling_mode": str(args.external_pipe_sampling_mode),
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
            _ = _load_detector_checkpoint(detector, args.init_detector_ckpt, device)
            test_metrics = evaluator.evaluate(
                detector,
                test_loader,
                device,
                prepare_inputs_fn=prepare_inputs_fn,
                loss_fn=loss_fn,
            )
            print(evaluator.format_brief(f"{residual_source} - TEST", test_metrics))
            if args.eval_by_area:
                if pipe_label_to_area is None:
                    raise RuntimeError("eval_by_area=True but pipe_label_to_area was not initialized")
                print_area_evaluation(
                    evaluator=evaluator,
                    detector=detector,
                    loader=test_loader,
                    device=device,
                    prepare_inputs_fn=prepare_inputs_fn,
                    loss_fn=loss_fn,
                    pipe_label_to_area=pipe_label_to_area,
                    prefix=f"{residual_source} - TEST",
                )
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
                        "region_config": summary.get("region_config", {}),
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
                "region_config": summary.get("region_config", {}),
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
        if args.eval_by_area:
            if pipe_label_to_area is None:
                raise RuntimeError("eval_by_area=True but pipe_label_to_area was not initialized")
            print_area_evaluation(
                evaluator=evaluator,
                detector=detector,
                loader=test_loader,
                device=device,
                prepare_inputs_fn=prepare_inputs_fn,
                loss_fn=loss_fn,
                pipe_label_to_area=pipe_label_to_area,
                prefix=f"{residual_source} - TEST",
            )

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
