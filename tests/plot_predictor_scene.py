#!/usr/bin/env python3
"""Plot noisy observed pressure vs Lightweight Predictor prediction for one scene.

This diagnostic script:
  1) loads a LightweightTCNPredictor checkpoint;
  2) reads one scene from a predictor HDF5 dataset manifest;
  3) runs sliding-window prediction over a time span, e.g. 24 hours;
  4) automatically selects sensors by Area from the EPANET INP comments;
  5) saves a PNG comparing noisy observation and predictor prediction.

Expected checkpoint fields follow train_lightweight_predictor.py/v2.py:
  - model_state_dict or model_state
  - sensor_ids
  - standardizer_mean / standardizer_std
  - model_config

The model predicts one target pressure vector at target time t from
x_hist = observed[t-window_steps:t].
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch

# Use a non-interactive backend before importing pyplot.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------
def _decode_h5_str(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.bytes_):
        return x.astype(str)
    return str(x)


def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("status", "ok")).lower() == "ok":
                rows.append(row)
    return rows


def _manifest_rows_with_root(data_root: str | Path, manifest_name: str = "manifest.jsonl") -> List[Dict[str, Any]]:
    root = Path(data_root)
    rows = _read_manifest_jsonl(root / manifest_name)
    for r in rows:
        r.setdefault("data_root", str(root))
    return rows


def _h5_full_path(row: Dict[str, Any]) -> Path:
    if row.get("h5_full_path") is not None:
        return Path(str(row["h5_full_path"]))
    if row.get("h5_path") is not None and row.get("data_root") is not None:
        return Path(str(row["data_root"])) / str(row["h5_path"])
    raise ValueError("Manifest row must include h5_full_path, or data_root + h5_path")


def _require_scene_uid(row: Dict[str, Any]) -> str:
    if row.get("scene_uid") is not None:
        return str(row["scene_uid"])
    if row.get("group_uid") is not None:
        return str(row["group_uid"])
    raise ValueError("Manifest row must include scene_uid or group_uid")


def _load_flat_timeseries_from_h5(h5: Any, prefix: str, group_idx: int) -> Optional[Dict[str, Any]]:
    off_key = f"{prefix}_offsets"
    len_key = f"{prefix}_lengths"
    val_key = f"{prefix}_values"
    ts_key = f"{prefix}_timestamps"
    col_key = f"{prefix}_columns_json"
    if off_key not in h5 or len_key not in h5 or val_key not in h5 or ts_key not in h5:
        return None
    offset = int(h5[off_key][group_idx])
    length = int(h5[len_key][group_idx])
    if offset < 0 or length <= 0:
        return None
    cols_json = _decode_h5_str(h5[col_key][group_idx]) if col_key in h5 else ""
    cols = json.loads(cols_json) if cols_json else []
    return {
        "timestamps_ns": np.asarray(h5[ts_key][offset: offset + length], dtype=np.int64),
        "values": np.asarray(h5[val_key][offset: offset + length], dtype=np.float32),
        "columns": [str(c) for c in cols],
    }


def _reorder_matrix_columns(values: np.ndarray, columns: Sequence[str], wanted: Sequence[str], *, what: str) -> np.ndarray:
    col_to_idx = {str(c): i for i, c in enumerate(columns)}
    missing = [str(c) for c in wanted if str(c) not in col_to_idx]
    if missing:
        raise ValueError(f"Missing {len(missing)} sensors for {what}: {missing[:20]}")
    idx = [col_to_idx[str(c)] for c in wanted]
    return np.asarray(values[:, idx], dtype=np.float32)


def make_time_features(dt_index: pd.DatetimeIndex) -> np.ndarray:
    """Return (T, 9): hour_sin, hour_cos, day-of-week one-hot."""
    hour = dt_index.hour.astype(np.float32) + (dt_index.minute.astype(np.float32) / 60.0) + (dt_index.second.astype(np.float32) / 3600.0)
    hour = np.asarray(hour, dtype=np.float32)
    angle = (2.0 * np.pi) * (hour / 24.0)
    hour_sin = np.sin(angle).astype(np.float32)
    hour_cos = np.cos(angle).astype(np.float32)
    dow = dt_index.dayofweek.to_numpy()
    dow_oh = np.eye(7, dtype=np.float32)[dow]
    return np.concatenate([hour_sin[:, None], hour_cos[:, None], dow_oh], axis=1).astype(np.float32)


# -----------------------------------------------------------------------------
# Area / sensor selection helpers
# -----------------------------------------------------------------------------
def _clean_epanet_id(token: str) -> str:
    return str(token).strip().strip('"').strip("'")


def _normalize_area_label(area: str) -> str:
    text = str(area).strip()
    if not text:
        return ""
    m = re.search(r"\bArea\s+(.+)\Z", text, flags=re.IGNORECASE)
    suffix = m.group(1).strip() if m else text
    return f"Area {suffix}".strip()


def _parse_area_list(text: str) -> List[str]:
    if not str(text or "").strip():
        return []
    out: List[str] = []
    seen: set[str] = set()
    for part in str(text).split(","):
        area = _normalize_area_label(part)
        if not area:
            continue
        key = area.lower()
        if key not in seen:
            out.append(area)
            seen.add(key)
    return out


def _extract_area_from_comment(raw_line: str) -> Optional[str]:
    if ";" not in raw_line:
        return None
    comment = raw_line.split(";", 1)[1]
    matches = re.findall(r"\bArea\s+[A-Za-z0-9_\-]+\b", comment, flags=re.IGNORECASE)
    if not matches:
        return None
    return _normalize_area_label(matches[-1])


def load_node_areas_from_inp(inp_path: str | Path) -> Dict[str, str]:
    node_sections = {"JUNCTIONS", "RESERVOIRS", "TANKS"}
    node_area: Dict[str, str] = {}
    current_section: Optional[str] = None
    with Path(inp_path).open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped:
                continue
            data_part = raw.split(";", 1)[0].strip()
            if data_part.startswith("[") and data_part.endswith("]"):
                current_section = data_part[1:-1].strip().upper()
                continue
            if current_section not in node_sections or not data_part:
                continue
            toks = data_part.split()
            if not toks:
                continue
            area = _extract_area_from_comment(raw)
            if area is None:
                continue
            node_id = _clean_epanet_id(toks[0])
            if node_id:
                node_area[node_id] = area
    return node_area


def select_sensors_by_area(
    *,
    sensor_ids: Sequence[str],
    inp_path: Optional[str],
    areas_text: str,
    sensors_per_area: int,
    seed: int,
    explicit_sensor_ids: str = "",
) -> Tuple[List[str], Dict[str, str], Dict[str, Any]]:
    sensor_ids = [str(s) for s in sensor_ids]
    sensor_set = set(sensor_ids)

    if str(explicit_sensor_ids or "").strip():
        selected = [str(x).strip() for x in explicit_sensor_ids.split(",") if str(x).strip()]
        missing = [s for s in selected if s not in sensor_set]
        if missing:
            raise ValueError(f"Explicit --sensor_ids not in checkpoint sensor_ids: {missing}")
        return selected, {s: "manual" for s in selected}, {"mode": "manual", "selected": selected}

    if not inp_path:
        rng = np.random.default_rng(int(seed))
        n = min(max(1, int(sensors_per_area)), len(sensor_ids))
        selected = rng.choice(np.asarray(sensor_ids, dtype=object), size=n, replace=False).astype(str).tolist()
        return selected, {s: "unknown" for s in selected}, {"mode": "random_no_inp", "selected": selected}

    node_area = load_node_areas_from_inp(inp_path)
    desired = _parse_area_list(areas_text)
    area_by_sensor: Dict[str, str] = {}
    for sid in sensor_ids:
        area = node_area.get(sid)
        if area is None:
            area = node_area.get(sid.lower())
        if area is not None:
            area_by_sensor[sid] = _normalize_area_label(area)

    if not desired:
        # Default: all areas represented in the checkpoint sensor subset, sorted by label.
        desired = sorted(set(area_by_sensor.values()))

    rng = np.random.default_rng(int(seed))
    selected: List[str] = []
    debug: Dict[str, Any] = {
        "mode": "area_auto",
        "desired_areas": desired,
        "available_area_counts": {},
        "selected_by_area": {},
        "missing_area_sensors": [s for s in sensor_ids if s not in area_by_sensor],
    }

    for area in desired:
        candidates = [s for s in sensor_ids if area_by_sensor.get(s, "").lower() == area.lower()]
        debug["available_area_counts"][area] = int(len(candidates))
        if not candidates:
            debug["selected_by_area"][area] = []
            continue
        n = min(max(1, int(sensors_per_area)), len(candidates))
        chosen = rng.choice(np.asarray(candidates, dtype=object), size=n, replace=False).astype(str).tolist()
        chosen = sorted(chosen, key=lambda x: sensor_ids.index(x))
        selected.extend(chosen)
        debug["selected_by_area"][area] = chosen

    # Deduplicate while preserving checkpoint order.
    selected_set = set(selected)
    selected_ordered = [s for s in sensor_ids if s in selected_set]
    if not selected_ordered:
        raise RuntimeError(
            "No sensors selected. Check --inp_path, --areas, and whether the checkpoint sensor_ids contain those areas."
        )
    return selected_ordered, area_by_sensor, debug


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------
def import_lightweight_predictor(model_py: str = "") -> Any:
    if model_py:
        path = Path(model_py)
        if not path.is_file():
            raise FileNotFoundError(f"--model_py not found: {path}")
        spec = importlib.util.spec_from_file_location("lightweight_predictor_user", str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import model module from {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return getattr(mod, "LightweightTCNPredictor")

    # Try local/project imports.
    try:
        from lightweight_predictor import LightweightTCNPredictor  # type: ignore
        return LightweightTCNPredictor
    except Exception:
        pass
    try:
        from src.models.lightweight_predictor import LightweightTCNPredictor  # type: ignore
        return LightweightTCNPredictor
    except Exception as e:
        raise ImportError(
            "Could not import LightweightTCNPredictor. Pass --model_py /path/to/lightweight_predictor.py"
        ) from e


def load_checkpoint(path: str | Path) -> Dict[str, Any]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint must be a dict, got {type(ckpt)!r}")
    return ckpt


def get_model_state(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if "model_state" in ckpt:
        return ckpt["model_state"]
    raise KeyError("Checkpoint does not contain model_state_dict or model_state")


def make_model_from_ckpt(ckpt: Dict[str, Any], model_cls: Any) -> torch.nn.Module:
    sensor_ids = [str(s) for s in ckpt.get("sensor_ids", [])]
    if not sensor_ids:
        raise KeyError("Checkpoint does not contain non-empty sensor_ids")

    cfg = dict(ckpt.get("model_config") or {})
    if not cfg:
        # Conservative fallback.
        cfg = {
            "num_sensors": len(sensor_ids),
            "time_dim": 9,
            "hidden_channels": int(ckpt.get("hidden_channels", 128)),
            "kernel_size": int(ckpt.get("kernel_size", 3)),
            "num_blocks": int(ckpt.get("num_blocks", 4)),
            "dropout": float(ckpt.get("dropout", 0.1)),
        }
    cfg["num_sensors"] = int(len(sensor_ids))
    cfg.setdefault("time_dim", 9)
    model = model_cls(**cfg)
    model.load_state_dict(get_model_state(ckpt), strict=True)
    return model


def get_standardizer(ckpt: Dict[str, Any], num_sensors: int) -> Tuple[np.ndarray, np.ndarray]:
    mean = ckpt.get("standardizer_mean")
    std = ckpt.get("standardizer_std")
    if mean is None or std is None:
        raise KeyError("Checkpoint must contain standardizer_mean and standardizer_std for raw-pressure plotting")
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(-1)
    if mean_arr.shape[0] != int(num_sensors) or std_arr.shape[0] != int(num_sensors):
        raise ValueError(f"standardizer shape mismatch: mean={mean_arr.shape}, std={std_arr.shape}, num_sensors={num_sensors}")
    return mean_arr, np.maximum(std_arr, 1e-6).astype(np.float32)


# -----------------------------------------------------------------------------
# Scene loading and prediction
# -----------------------------------------------------------------------------
def choose_manifest_row(rows: Sequence[Dict[str, Any]], scene_index: int, scene_uid: str = "") -> Tuple[int, Dict[str, Any]]:
    if scene_uid:
        for i, r in enumerate(rows):
            if _require_scene_uid(r) == str(scene_uid):
                return i, r
        raise KeyError(f"scene_uid not found in manifest: {scene_uid}")
    idx = int(scene_index)
    if idx < 0 or idx >= len(rows):
        raise IndexError(f"scene_index={idx} out of range [0, {len(rows)})")
    return idx, rows[idx]


def load_scene_arrays(row: Dict[str, Any], sensor_ids: Sequence[str]) -> Dict[str, Any]:
    h5_path = _h5_full_path(row)
    group_idx = int(row["h5_group_index"])
    with h5py.File(str(h5_path), "r") as h5:
        observed = _load_flat_timeseries_from_h5(h5, "observed_sensors", group_idx)
        if observed is None:
            raise ValueError(f"observed_sensors missing for {h5_path}, group_idx={group_idx}")
        observed_gt = _load_flat_timeseries_from_h5(h5, "observed_sensors_gt", group_idx)
        leak_flow = _load_flat_timeseries_from_h5(h5, "observed_leak_flow_m3h", group_idx)

    obs = _reorder_matrix_columns(observed["values"], observed["columns"], sensor_ids, what="observed_sensors")
    gt = None
    if observed_gt is not None:
        gt = _reorder_matrix_columns(observed_gt["values"], observed_gt["columns"], sensor_ids, what="observed_sensors_gt")
    timestamps = pd.to_datetime(np.asarray(observed["timestamps_ns"], dtype=np.int64))

    first_activation = None
    onset_pipe_id = row.get("onset_pipe_id")
    if onset_pipe_id is not None and leak_flow is not None:
        flow_cols = [str(c) for c in leak_flow.get("columns", [])]
        if str(onset_pipe_id) in flow_cols:
            q = np.asarray(leak_flow["values"], dtype=np.float32)[:, flow_cols.index(str(onset_pipe_id))]
            active = q > 1e-6
            if np.any(active):
                first_activation = int(np.argmax(active))

    return {
        "h5_path": str(h5_path),
        "group_idx": int(group_idx),
        "scene_uid": _require_scene_uid(row),
        "timestamps": pd.DatetimeIndex(timestamps),
        "observed_raw": np.ascontiguousarray(obs.astype(np.float32, copy=False)),
        "observed_gt_raw": None if gt is None else np.ascontiguousarray(gt.astype(np.float32, copy=False)),
        "first_activation": first_activation,
        "onset_pipe_id": None if onset_pipe_id is None else str(onset_pipe_id),
    }


def infer_step_minutes(timestamps: pd.DatetimeIndex) -> float:
    if len(timestamps) < 2:
        return 5.0
    diffs = np.diff(timestamps.view("int64")).astype(np.float64) / 1e9 / 60.0
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return 5.0
    return float(np.median(diffs))


@torch.no_grad()
def run_sliding_prediction(
    *,
    model: torch.nn.Module,
    observed_raw: np.ndarray,
    timestamps: pd.DatetimeIndex,
    mean: np.ndarray,
    std: np.ndarray,
    window_steps: int,
    start_index: int,
    end_index: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    T, N = observed_raw.shape
    window_steps = int(window_steps)
    stride = max(1, int(stride))
    start = max(int(start_index), window_steps)
    end = min(int(end_index), T)
    if end <= start:
        raise ValueError(f"No prediction target times: start={start}, end={end}, T={T}, window_steps={window_steps}")
    target_t = np.arange(start, end, stride, dtype=np.int64)

    obs_std = ((observed_raw - mean[None, :]) / std[None, :]).astype(np.float32)
    time_feat = make_time_features(timestamps)

    preds_std: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    for off in range(0, len(target_t), bs):
        chunk = target_t[off: off + bs]
        x_list = [obs_std[int(t) - window_steps: int(t), :] for t in chunk]
        tf_list = [time_feat[int(t) - window_steps: int(t), :] for t in chunk]
        x = torch.from_numpy(np.stack(x_list, axis=0).astype(np.float32, copy=False)).to(device)
        tf = torch.from_numpy(np.stack(tf_list, axis=0).astype(np.float32, copy=False)).to(device)
        out = model(x, tf, return_dict=True)
        pred = out["pred"] if isinstance(out, dict) else out
        preds_std.append(pred.detach().cpu().numpy().astype(np.float32, copy=False))
    pred_std = np.concatenate(preds_std, axis=0)
    pred_raw = pred_std * std[None, :] + mean[None, :]
    return target_t, pred_raw.astype(np.float32, copy=False)


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def save_plot(
    *,
    output_png: str | Path,
    timestamps: pd.DatetimeIndex,
    observed_raw: np.ndarray,
    pred_t: np.ndarray,
    pred_raw: np.ndarray,
    sensor_ids: Sequence[str],
    selected_sensors: Sequence[str],
    area_by_sensor: Dict[str, str],
    observed_gt_raw: Optional[np.ndarray] = None,
    first_activation: Optional[int] = None,
    plot_gt: bool = False,
    title: str = "",
) -> None:
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    sensor_to_idx = {str(s): i for i, s in enumerate(sensor_ids)}
    selected = [str(s) for s in selected_sensors]
    n = len(selected)
    fig_h = max(3.2, 2.6 * n)
    fig, axes = plt.subplots(n, 1, figsize=(13.0, fig_h), sharex=True)
    if n == 1:
        axes = [axes]

    x_pred = timestamps[pred_t]
    for ax, sid in zip(axes, selected):
        j = sensor_to_idx[sid]
        area = area_by_sensor.get(sid, "unknown")
        ax.plot(x_pred, observed_raw[pred_t, j], label="noisy observed", linewidth=1.2)
        ax.plot(x_pred, pred_raw[:, j], label="predictor", linewidth=1.2)
        if bool(plot_gt) and observed_gt_raw is not None:
            ax.plot(x_pred, observed_gt_raw[pred_t, j], label="observed_gt", linewidth=1.0, linestyle="--")
        if first_activation is not None and 0 <= int(first_activation) < len(timestamps):
            fa_time = timestamps[int(first_activation)]
            if x_pred[0] <= fa_time <= x_pred[-1]:
                ax.axvline(fa_time, linestyle=":", linewidth=1.0, label="first_activation")
        err = pred_raw[:, j] - observed_raw[pred_t, j]
        mae = float(np.mean(np.abs(err))) if err.size else float("nan")
        rmse = float(math.sqrt(np.mean(err * err))) if err.size else float("nan")
        ax.set_ylabel("Pressure")
        ax.set_title(f"{sid} ({area}) | pred vs noisy obs: MAE={mae:.3f}, RMSE={rmse:.3f}")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    if title:
        fig.suptitle(title, y=0.995)
    axes[-1].set_xlabel("Time")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98 if title else 1.0))
    fig.savefig(str(output_png), dpi=160)
    plt.close(fig)


def save_csv(
    *,
    output_csv: str | Path,
    timestamps: pd.DatetimeIndex,
    pred_t: np.ndarray,
    observed_raw: np.ndarray,
    pred_raw: np.ndarray,
    sensor_ids: Sequence[str],
    selected_sensors: Sequence[str],
    observed_gt_raw: Optional[np.ndarray] = None,
) -> None:
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    sensor_to_idx = {str(s): i for i, s in enumerate(sensor_ids)}
    data: Dict[str, Any] = {"timestamp": timestamps[pred_t].astype(str)}
    for sid in selected_sensors:
        j = sensor_to_idx[str(sid)]
        data[f"{sid}__observed"] = observed_raw[pred_t, j]
        data[f"{sid}__predictor"] = pred_raw[:, j]
        if observed_gt_raw is not None:
            data[f"{sid}__observed_gt"] = observed_gt_raw[pred_t, j]
    pd.DataFrame(data).to_csv(output_csv, index=False)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot noisy observed pressure vs Lightweight Predictor prediction for one scene.")
    p.add_argument("--checkpoint", type=str, required=True, help="Predictor checkpoint path, e.g. best.pt")
    p.add_argument("--data_path", type=str, required=True, help="Predictor dataset directory containing manifest.jsonl and HDF5 shards")
    p.add_argument("--manifest_name", type=str, default="manifest.jsonl")
    p.add_argument("--model_py", type=str, default="", help="Optional path to lightweight_predictor.py. Use this if import fails.")
    p.add_argument("--inp_path", type=str, default="", help="EPANET INP path for Area-based sensor selection")

    p.add_argument("--scene_index", type=int, default=0, help="Index among OK manifest rows")
    p.add_argument("--scene_uid", type=str, default="", help="Optional scene_uid override")
    p.add_argument("--start_index", type=int, default=-1, help="Start target time index. -1 means first valid prediction index")
    p.add_argument("--duration_hours", type=float, default=24.0, help="Duration to plot. <=0 means until scene end")
    p.add_argument("--window_steps", type=int, default=36, help="Predictor input window length; must match training")
    p.add_argument("--stride", type=int, default=1, help="Prediction stride in time steps")

    p.add_argument("--areas", type=str, default="", help="Comma-separated areas to sample sensors from. Empty means all areas available in checkpoint sensor_ids.")
    p.add_argument("--sensors_per_area", type=int, default=1)
    p.add_argument("--sensor_ids", type=str, default="", help="Explicit comma-separated sensor ids; overrides --areas")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_png", type=str, default="predictor_scene_compare.png")
    p.add_argument("--output_csv", type=str, default="", help="Optional CSV output for plotted curves")
    p.add_argument("--plot_gt", action="store_true", help="Also plot observed_sensors_gt if available")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    ckpt = load_checkpoint(args.checkpoint)
    sensor_ids = [str(s) for s in ckpt.get("sensor_ids", [])]
    if not sensor_ids:
        raise KeyError("Checkpoint does not contain sensor_ids")
    mean, std = get_standardizer(ckpt, len(sensor_ids))

    model_cls = import_lightweight_predictor(args.model_py)
    model = make_model_from_ckpt(ckpt, model_cls)
    device = torch.device(args.device)
    model.to(device)

    rows = _manifest_rows_with_root(args.data_path, manifest_name=args.manifest_name)
    if not rows:
        raise ValueError(f"No OK rows found in {Path(args.data_path) / args.manifest_name}")
    row_idx, row = choose_manifest_row(rows, scene_index=args.scene_index, scene_uid=args.scene_uid)
    scene = load_scene_arrays(row, sensor_ids)

    timestamps: pd.DatetimeIndex = scene["timestamps"]
    observed_raw = scene["observed_raw"]
    observed_gt_raw = scene["observed_gt_raw"]
    T = int(observed_raw.shape[0])
    step_min = infer_step_minutes(timestamps)

    start = int(args.start_index)
    if start < 0:
        start = int(args.window_steps)
    if float(args.duration_hours) <= 0:
        end = T
    else:
        steps = int(round(float(args.duration_hours) * 60.0 / max(step_min, 1e-6)))
        end = min(T, start + max(1, steps))

    pred_t, pred_raw = run_sliding_prediction(
        model=model,
        observed_raw=observed_raw,
        timestamps=timestamps,
        mean=mean,
        std=std,
        window_steps=int(args.window_steps),
        start_index=start,
        end_index=end,
        stride=int(args.stride),
        batch_size=int(args.batch_size),
        device=device,
    )

    selected_sensors, area_by_sensor, select_debug = select_sensors_by_area(
        sensor_ids=sensor_ids,
        inp_path=args.inp_path or None,
        areas_text=args.areas,
        sensors_per_area=int(args.sensors_per_area),
        seed=int(args.seed),
        explicit_sensor_ids=args.sensor_ids,
    )

    title = (
        f"scene={scene['scene_uid']} row={row_idx} | "
        f"{timestamps[int(pred_t[0])]} to {timestamps[int(pred_t[-1])]} | "
        f"checkpoint_sensors={len(sensor_ids)}"
    )
    save_plot(
        output_png=args.output_png,
        timestamps=timestamps,
        observed_raw=observed_raw,
        pred_t=pred_t,
        pred_raw=pred_raw,
        sensor_ids=sensor_ids,
        selected_sensors=selected_sensors,
        area_by_sensor=area_by_sensor,
        observed_gt_raw=observed_gt_raw,
        first_activation=scene.get("first_activation"),
        plot_gt=bool(args.plot_gt),
        title=title,
    )
    if args.output_csv:
        save_csv(
            output_csv=args.output_csv,
            timestamps=timestamps,
            pred_t=pred_t,
            observed_raw=observed_raw,
            pred_raw=pred_raw,
            sensor_ids=sensor_ids,
            selected_sensors=selected_sensors,
            observed_gt_raw=observed_gt_raw if bool(args.plot_gt) else None,
        )

    # Console summary.
    print("=== Predictor scene diagnostic ===")
    print(f"checkpoint: {args.checkpoint}")
    print(f"data_path: {args.data_path}")
    print(f"scene_uid: {scene['scene_uid']}  manifest_row_index: {row_idx}")
    print(f"h5: {scene['h5_path']}  group_idx: {scene['group_idx']}")
    print(f"onset_pipe_id: {scene.get('onset_pipe_id')}  first_activation: {scene.get('first_activation')}")
    print(f"num_checkpoint_sensors: {len(sensor_ids)}")
    print(f"selected_sensors: {selected_sensors}")
    print(f"selection_debug: {json.dumps(select_debug, ensure_ascii=False)}")
    print(f"time_range: {timestamps[int(pred_t[0])]} -> {timestamps[int(pred_t[-1])]}  n_pred={len(pred_t)}  step_min≈{step_min:.3f}")
    print(f"saved_png: {args.output_png}")
    if args.output_csv:
        print(f"saved_csv: {args.output_csv}")


if __name__ == "__main__":
    main()
# python tests/plot_predictor_scene.py \
#   --checkpoint results/L-TOWN/best.pt \
#   --data_path data/simulate/L-TOWN/normal/normal_200x14d \
#   --model_py src/models/lightweight_predictor.py \
#   --inp_path data/raw/L-TOWN/L-TOWN.inp \
#   --scene_index 100 \
#   --duration_hours 3 \
#   --window_steps 36 \
#   --areas "Area A,Area B,Area C" \
#   --sensors_per_area 1 \
#   --seed 102 \
#   --output_png predictor_C_scene0_1d.png
