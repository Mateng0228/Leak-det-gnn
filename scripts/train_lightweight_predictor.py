from __future__ import annotations
import os
import sys
import argparse
import json
import math
import random
import re
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import SensorStandardizer, PredictorScenarioCorpus, PredictorWindowDataset, compute_sensor_stats
from src.models.lightweight_predictor import LightweightTCNPredictor, LightweightPredictorLoss


# -----------------------------------------------------------------------------
# Reproducibility / small helpers
# -----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def json_dump(obj: Any, path: str | Path) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_print(message: str, *, quiet: bool = False) -> None:
    if not bool(quiet):
        print(f"{now()} {message}")


def best_checkpoint_name(best_suffix: str) -> str:
    suffix = str(best_suffix or "").strip()
    if not suffix:
        return "best.pt"
    suffix = suffix.replace("/", "_").replace("\\", "_")
    if suffix.endswith(".pt"):
        return suffix
    if suffix.startswith("best_"):
        return f"{suffix}.pt"
    return f"best_{suffix}.pt"




# -----------------------------------------------------------------------------
# INP area helpers for regional predictor training
# -----------------------------------------------------------------------------
def _clean_epanet_id(token: str) -> str:
    return str(token).strip().strip('"').strip("'")


def _normalize_area_label(area: str) -> str:
    text = str(area).strip()
    if not text:
        return ""
    m = re.search(r"\bArea\s+(.+)\Z", text, flags=re.IGNORECASE)
    if m:
        suffix = m.group(1).strip()
    else:
        suffix = text
    return f"Area {suffix}".strip()


def _parse_target_areas(text: str) -> List[str]:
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
    """Parse node_id -> Area label from EPANET INP comments.

    The BattLeDIM/L-TOWN files annotate node lines with comments such as
    ``; ... ; Area C``.  Predictor regionalization only needs node/sensor
    areas, so this parser reads JUNCTIONS plus common boundary-node sections.
    """
    node_sections = {"JUNCTIONS", "RESERVOIRS", "TANKS"}
    node_area: Dict[str, str] = {}
    current_section: Optional[str] = None
    with Path(inp_path).open("r", encoding="utf-8") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped:
                continue
            data_part = raw.split(";", 1)[0].strip()
            if data_part.startswith("[") and data_part.endswith("]"):
                current_section = data_part[1:-1].strip().upper()
                continue
            if current_section not in node_sections:
                continue
            if not data_part:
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


def filter_sensor_ids_by_area(sensor_ids: Sequence[str], node_area: Dict[str, str], target_areas: Sequence[str]) -> Tuple[List[str], Dict[str, Any]]:
    """Return target-area sensor ids, preserving the original HDF5 order."""
    wanted = {_normalize_area_label(a).lower() for a in target_areas if str(a).strip()}
    area_by_exact = {str(k): str(v) for k, v in node_area.items()}
    area_by_lower = {str(k).lower(): str(v) for k, v in node_area.items()}

    selected: List[str] = []
    missing_area: List[str] = []
    area_counts: Dict[str, int] = defaultdict(int)
    for sid_obj in sensor_ids:
        sid = str(sid_obj)
        area = area_by_exact.get(sid)
        if area is None:
            area = area_by_lower.get(sid.lower())
        if area is None:
            missing_area.append(sid)
            continue
        area_norm = _normalize_area_label(area)
        area_counts[area_norm] += 1
        if area_norm.lower() in wanted:
            selected.append(sid)

    debug = {
        "target_areas": [_normalize_area_label(a) for a in target_areas],
        "num_all_sensors": int(len(sensor_ids)),
        "num_selected_sensors": int(len(selected)),
        "area_sensor_counts": dict(sorted(area_counts.items())),
        "missing_area_sensors": missing_area,
    }
    return selected, debug


# -----------------------------------------------------------------------------
# Predictor-HDF5 small IO helpers for sensor-id inference
# -----------------------------------------------------------------------------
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


def _decode_h5_str(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.bytes_):
        return x.astype(str)
    return str(x)


def _load_flat_timeseries_from_h5(h5: Any, prefix: str, group_idx: int) -> Optional[Dict[str, Any]]:
    off_key = f"{prefix}_offsets"
    len_key = f"{prefix}_lengths"
    if off_key not in h5 or len_key not in h5:
        return None
    offset = int(h5[off_key][group_idx])
    length = int(h5[len_key][group_idx])
    if offset < 0 or length <= 0:
        return None
    cols_json = _decode_h5_str(h5[f"{prefix}_columns_json"][group_idx]) if f"{prefix}_columns_json" in h5 else ""
    ts = np.asarray(h5[f"{prefix}_timestamps"][offset: offset + length], dtype=np.int64)
    vals = np.asarray(h5[f"{prefix}_values"][offset: offset + length], dtype=np.float32)
    cols = json.loads(cols_json) if cols_json else []
    return {"timestamps_ns": ts, "values": vals, "columns": [str(c) for c in cols]}


def _infer_sensor_ids_from_predictor_rows(rows: Sequence[Dict[str, Any]]) -> List[str]:
    if not rows:
        raise ValueError("Cannot infer sensor_ids from empty rows")
    row = rows[0]
    h5_path = _h5_full_path(row)
    group_idx = int(row["h5_group_index"])
    with h5py.File(str(h5_path), "r") as h5:
        for prefix in ("observed_sensors_gt", "observed_sensors"):
            ent = _load_flat_timeseries_from_h5(h5, prefix, group_idx)
            if ent is not None and ent.get("columns"):
                return [str(c) for c in ent["columns"]]
    raise ValueError(f"Unable to infer sensor ids from {h5_path}, group_idx={group_idx}")


# -----------------------------------------------------------------------------
# Dataset construction and splitting
# -----------------------------------------------------------------------------
def split_scene_indices(num_scenes: int, train_count: int, val_count: int, test_count: int, seed: int) -> Tuple[List[int], List[int], List[int]]:
    train_count = int(train_count)
    val_count = int(val_count)
    test_count = int(test_count)
    if min(train_count, val_count, test_count) < 0:
        raise ValueError("train/val/test scene counts must be >= 0")
    total = train_count + val_count + test_count
    if total > int(num_scenes):
        raise ValueError(f"Requested {total} scenes, but corpus only has {num_scenes}")
    rng = np.random.default_rng(int(seed))
    idx = np.arange(int(num_scenes), dtype=np.int64)
    rng.shuffle(idx)
    train_idx = idx[:train_count].astype(int).tolist()
    val_idx = idx[train_count: train_count + val_count].astype(int).tolist()
    test_idx = idx[train_count + val_count: total].astype(int).tolist()
    return train_idx, val_idx, test_idx


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------
def batch_forward(model: torch.nn.Module, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return model(batch["x_hist"], batch["time_hist"], return_dict=True)


@torch.no_grad()
def evaluate(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    amp: bool = False,
    standardizer: Optional[SensorStandardizer] = None,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = defaultdict(float)
    n_batches = 0
    n_samples = 0
    pred_sum_abs = 0.0
    pred_sum_sq = 0.0

    std_mean_t: Optional[torch.Tensor] = None
    std_std_t: Optional[torch.Tensor] = None

    def to_raw_pressure(x: torch.Tensor) -> torch.Tensor:
        nonlocal std_mean_t, std_std_t
        if standardizer is None:
            return x
        if std_mean_t is None or std_mean_t.device != x.device or std_mean_t.dtype != x.dtype:
            std_mean_t = torch.as_tensor(standardizer.mean, device=x.device, dtype=x.dtype)
            std_std_t = torch.as_tensor(standardizer.std, device=x.device, dtype=x.dtype)
        return x * std_std_t[None, :] + std_mean_t[None, :]

    autocast_enabled = bool(amp and device.type == "cuda")
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        with torch.autocast(device_type="cuda", enabled=autocast_enabled):
            out = batch_forward(model, batch)
            loss_dict = criterion(out, batch)
        B = int(batch["y"].shape[0])
        n_batches += 1
        n_samples += B
        for k, v in loss_dict.items():
            if torch.is_tensor(v) and v.ndim == 0:
                totals[k] += float(v.detach().cpu().item())

        pred = out["pred"].detach()
        target = batch["y"].to(device=pred.device, dtype=pred.dtype)
        pred_raw = to_raw_pressure(pred)
        target_raw = to_raw_pressure(target)
        err_raw = pred_raw - target_raw
        abs_per_sample = err_raw.abs().mean(dim=1)
        sq_per_sample = err_raw.pow(2).mean(dim=1)
        pred_sum_abs += float(abs_per_sample.detach().sum().cpu().item())
        pred_sum_sq += float(sq_per_sample.detach().sum().cpu().item())

    out_metrics: Dict[str, float] = {}
    denom_batches = max(n_batches, 1)
    for k, v in totals.items():
        out_metrics[k] = v / denom_batches
    total_n = max(n_samples, 1)
    out_metrics["mae_raw"] = pred_sum_abs / total_n
    out_metrics["rmse_raw"] = math.sqrt(pred_sum_sq / total_n)
    return out_metrics

def _fmt_metric(metrics: Dict[str, float], key: str) -> str:
    val = metrics.get(key, float("nan"))
    if isinstance(val, float) and math.isnan(val):
        return "nan"
    return f"{float(val):.6f}"


def format_eval_metrics(prefix: str, metrics: Dict[str, float]) -> List[str]:
    line = (
        f"{prefix} "
        f"loss={_fmt_metric(metrics, 'loss')} "
        f"mae_raw={_fmt_metric(metrics, 'mae_raw')} "
        f"rmse_raw={_fmt_metric(metrics, 'rmse_raw')}"
    )
    return [line]



def resolve_best_metric(metrics: Dict[str, float], best_metric: str) -> float:
    """Resolve scalar metric used for best-checkpoint selection.

    Supported metrics:
      - loss
      - mae / mae_raw
      - rmse / rmse_raw
    """
    name = str(best_metric).strip().lower()
    if not name:
        raise ValueError("best_metric must be a non-empty string")

    if name == "loss":
        key = "loss"
    elif name in {"mae", "mae_raw"}:
        key = "mae_raw"
    elif name in {"rmse", "rmse_raw"}:
        key = "rmse_raw"
    else:
        raise ValueError(f"Unknown best_metric={best_metric!r}. Valid: loss, mae, rmse.")

    if key not in metrics:
        raise KeyError(f"best_metric={best_metric!r} resolved to missing metric key {key!r}")
    val = float(metrics[key])
    if not math.isfinite(val):
        raise ValueError(f"best_metric={best_metric!r} resolved to non-finite value: {val}")
    return val

def _trainable_parameters(module: torch.nn.Module) -> List[torch.nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad and p.grad is not None]


def _grad_norm_to_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def train_one_epoch(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp: bool = False,
    grad_clip_max_norm: Optional[float] = None,
    epoch: Optional[int] = None,
    log_every: int = 0,
    quiet: bool = False,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = defaultdict(float)
    interval_totals: Dict[str, float] = defaultdict(float)
    n_batches = 0
    interval_batches = 0
    use_amp = bool(amp and device.type == "cuda")
    log_every = int(log_every)
    total_batches = len(loader) if hasattr(loader, "__len__") else None

    clip_enabled = grad_clip_max_norm is not None and float(grad_clip_max_norm) > 0.0
    clip_max = float(grad_clip_max_norm) if clip_enabled else 0.0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    grad_norm_count = 0
    grad_clipped_count = 0
    interval_grad_norm_sum = 0.0
    interval_grad_norm_max = 0.0
    interval_grad_norm_count = 0
    interval_grad_clipped_count = 0

    def accumulate_loss_items(loss_dict: Dict[str, torch.Tensor]) -> None:
        for k, v in loss_dict.items():
            if torch.is_tensor(v) and v.ndim == 0:
                val = float(v.detach().cpu().item())
                totals[k] += val
                interval_totals[k] += val

    def accumulate_grad_norm(norm_value: Optional[float]) -> None:
        nonlocal grad_norm_sum, grad_norm_max, grad_norm_count, grad_clipped_count
        nonlocal interval_grad_norm_sum, interval_grad_norm_max, interval_grad_norm_count, interval_grad_clipped_count
        if norm_value is None:
            return
        norm_f = float(norm_value)
        grad_norm_sum += norm_f
        grad_norm_max = max(grad_norm_max, norm_f)
        grad_norm_count += 1
        interval_grad_norm_sum += norm_f
        interval_grad_norm_max = max(interval_grad_norm_max, norm_f)
        interval_grad_norm_count += 1
        if clip_enabled and norm_f > clip_max:
            grad_clipped_count += 1
            interval_grad_clipped_count += 1

    def maybe_log_batch() -> None:
        if bool(quiet) or log_every <= 0 or interval_batches <= 0:
            return
        if n_batches % log_every != 0:
            return
        prefix = "[train]" if epoch is None else f"[epoch {int(epoch):03d}]"
        if total_batches is None:
            msg = f"{prefix} batch {n_batches}"
        else:
            msg = f"{prefix} batch {n_batches}/{total_batches}"
        interval_avg: Dict[str, float] = {k: v / float(interval_batches) for k, v in interval_totals.items()}
        for key in ("loss", "loss_pred"):
            if key in interval_avg:
                msg += f" {key}={interval_avg[key]:.6f}"
        if clip_enabled and interval_grad_norm_count > 0:
            grad_mean = interval_grad_norm_sum / float(interval_grad_norm_count)
            clipped_pct = 100.0 * float(interval_grad_clipped_count) / float(interval_grad_norm_count)
            msg += (
                f" grad_norm_mean={grad_mean:.3f}"
                f" grad_norm_max={interval_grad_norm_max:.3f}"
                f" clip_max={clip_max:.3f}"
                f" clipped={clipped_pct:.1f}%"
            )
        log_print(msg, quiet=quiet)

    def reset_interval_stats() -> None:
        nonlocal interval_batches, interval_grad_norm_sum, interval_grad_norm_max, interval_grad_norm_count, interval_grad_clipped_count
        interval_totals.clear()
        interval_batches = 0
        interval_grad_norm_sum = 0.0
        interval_grad_norm_max = 0.0
        interval_grad_norm_count = 0
        interval_grad_clipped_count = 0

    if use_amp:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                out = batch_forward(model, batch)
                loss_dict = criterion(out, batch)
                loss = loss_dict["loss"]
            scaler.scale(loss).backward()
            grad_norm_before_clip: Optional[float] = None
            if clip_enabled:
                scaler.unscale_(optimizer)
                trainable_params = _trainable_parameters(model)
                if trainable_params:
                    grad_norm_before_clip = _grad_norm_to_float(
                        torch.nn.utils.clip_grad_norm_(trainable_params, clip_max)
                    )
            scaler.step(optimizer)
            scaler.update()

            n_batches += 1
            interval_batches += 1
            accumulate_loss_items(loss_dict)
            accumulate_grad_norm(grad_norm_before_clip)
            maybe_log_batch()
            if log_every > 0 and n_batches % log_every == 0:
                reset_interval_stats()
    else:
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = batch_forward(model, batch)
            loss_dict = criterion(out, batch)
            loss = loss_dict["loss"]
            loss.backward()
            grad_norm_before_clip = None
            if clip_enabled:
                trainable_params = _trainable_parameters(model)
                if trainable_params:
                    grad_norm_before_clip = _grad_norm_to_float(
                        torch.nn.utils.clip_grad_norm_(trainable_params, clip_max)
                    )
            optimizer.step()

            n_batches += 1
            interval_batches += 1
            accumulate_loss_items(loss_dict)
            accumulate_grad_norm(grad_norm_before_clip)
            maybe_log_batch()
            if log_every > 0 and n_batches % log_every == 0:
                reset_interval_stats()

    metrics = {k: v / max(n_batches, 1) for k, v in totals.items()}
    if clip_enabled and grad_norm_count > 0:
        metrics["grad_norm_mean"] = float(grad_norm_sum / float(grad_norm_count))
        metrics["grad_norm_max"] = float(grad_norm_max)
        metrics["grad_clip_max_norm"] = float(clip_max)
        metrics["grad_clipped_ratio"] = float(grad_clipped_count) / float(grad_norm_count)
    return metrics


# -----------------------------------------------------------------------------
# Checkpoints
# -----------------------------------------------------------------------------
def load_checkpoint_object(path: str | Path) -> Dict[str, Any]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError(f"Checkpoint must be a dict, got {type(obj)} from {path}")
    return obj


def get_model_state_from_checkpoint(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if "model_state" in ckpt:
        return ckpt["model_state"]
    raise KeyError("Checkpoint does not contain 'model_state_dict' or 'model_state'")


def make_model_config_from_args(args: argparse.Namespace, *, num_sensors: int) -> Dict[str, Any]:
    return {
        "num_sensors": int(num_sensors),
        "time_dim": 9,
        "hidden_channels": int(args.hidden_channels),
        "kernel_size": int(args.kernel_size),
        "num_blocks": int(args.num_blocks),
        "dropout": float(args.dropout),
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    epoch: int,
    best_metric: float,
    sensor_ids: Sequence[str],
    standardizer_mean: Optional[np.ndarray],
    standardizer_std: Optional[np.ndarray],
    model_config: Dict[str, Any],
    best_metric_name: str = "",
    region_config: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    ckpt: Dict[str, Any] = {
        "model_family": "lightweight_tcn",
        "arch": "lightweight_tcn",
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "best_metric_name": str(best_metric_name),
        "sensor_ids": [str(s) for s in sensor_ids],
        "standardizer_mean": None if standardizer_mean is None else np.asarray(standardizer_mean, dtype=np.float32),
        "standardizer_std": None if standardizer_std is None else np.asarray(standardizer_std, dtype=np.float32),
        "model_config": dict(model_config),
        "region_config": None if region_config is None else dict(region_config),
    }
    torch.save(ckpt, str(path))


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the lightweight WDS pressure Predictor")

    # Data.
    p.add_argument("--data_path", type=str, required=True, help="Predictor dataset directory containing manifest.jsonl and HDF5 shards.")
    p.add_argument("--inp_path", type=str, default="", help="EPANET INP path. Required when --target_areas is set.")
    p.add_argument("--target_areas", type=str, default="", help="Comma-separated Area labels for regional predictor training, e.g. 'Area A,Area B' or 'Area C'. Empty keeps all sensors.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input_source", type=str, default="observed", choices=["observed", "observed_gt"])
    p.add_argument("--target_source", type=str, default="observed_gt", choices=["observed", "observed_gt"])

    # Dataset/window.
    p.add_argument("--window_steps", type=int, default=36)
    p.add_argument("--train_scene_count", type=int, required=True)
    p.add_argument("--val_scene_count", type=int, required=True)
    p.add_argument("--test_scene_count", type=int, required=True)
    p.add_argument("--sampling_mode", type=str, default="epoch_random", choices=["epoch_random", "scene_balanced"])
    p.add_argument("--samples_per_epoch", type=int, default=100000, help="Used when --sampling_mode=epoch_random.")
    p.add_argument("--samples_per_scene", type=int, default=32, help="Used when --sampling_mode=scene_balanced.")
    p.add_argument("--eval_stride", type=int, default=4)

    # Model.
    p.add_argument("--hidden_channels", type=int, default=128)
    p.add_argument("--kernel_size", type=int, default=3)
    p.add_argument("--num_blocks", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)

    # Loss.
    p.add_argument("--loss_type", type=str, default="mse", choices=["huber", "smooth_l1", "mse", "l1"])
    p.add_argument("--huber_delta", type=float, default=1.0)

    # Optimization.
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip_epochs", type=int, default=0)
    p.add_argument("--grad_clip_max_norm", type=float, default=5.0, help="Max total gradient norm when gradient clipping is enabled.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--amp", action="store_true")

    # Checkpoint/logging.
    p.add_argument("--save_dir", type=str, default="results/Tmp")
    p.add_argument("--checkpoint", type=str, default="", help="Optional lightweight predictor checkpoint to initialize from. Uses its sensor_ids, standardizer, and model_config.")
    p.add_argument("--log_every", type=int, default=0, help="Print average training loss every N batches within each epoch. 0 disables batch-level logging.")
    p.add_argument("--quiet", action="store_true", help="Suppress all progress logs except the final test result.")
    p.add_argument("--best_metric", type=str, default="rmse", help="Metric for best checkpoint selection. Valid: loss, mae, rmse.")
    p.add_argument("--best_suffix", type=str, default="", help="Optional suffix for best checkpoint name. Empty -> best.pt; e.g. 'abs' -> best_abs.pt.")

    # Reserved for future observation mode.
    p.add_argument("--observation_csv", type=str, default="", help="Reserved; not implemented in first training script.")
    p.add_argument("--stable_intervals_json", type=str, default="", help="Reserved for observation calibration.")
    return p


def resolve_grad_clip_for_epoch(args: argparse.Namespace, epoch: int) -> Optional[float]:
    epochs = int(getattr(args, "grad_clip_epochs", 0))
    max_norm = float(getattr(args, "grad_clip_max_norm", 0.0))
    if epochs == 0 or max_norm <= 0.0:
        return None
    if epochs < 0:
        return max_norm
    return max_norm if int(epoch) <= epochs else None


def describe_grad_clip(args: argparse.Namespace) -> str:
    epochs = int(getattr(args, "grad_clip_epochs", 0))
    max_norm = float(getattr(args, "grad_clip_max_norm", 0.0))
    if epochs == 0 or max_norm <= 0.0:
        return "disabled"
    if epochs < 0:
        return f"all epochs max_norm={max_norm:g}"
    return f"first {epochs} epochs max_norm={max_norm:g}"


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)

    save_dir = ensure_dir(args.save_dir)
    best_path = save_dir / best_checkpoint_name(args.best_suffix)
    if args.observation_csv:
        raise NotImplementedError("Observation-mode training is reserved for a later version of train_lightweight_predictor.py")
    data_path = Path(args.data_path)
    manifest_name = "manifest.jsonl"
    if not data_path.is_dir():
        raise ValueError(f"First version expects --data_path to be a predictor dataset directory, got: {data_path}")

    rows = _manifest_rows_with_root(data_path, manifest_name)
    all_sensor_ids = _infer_sensor_ids_from_predictor_rows(rows)
    log_print(f"[data] inferred {len(all_sensor_ids)} sensor ids from {data_path}", quiet=args.quiet)

    target_areas = _parse_target_areas(args.target_areas)
    region_debug: Optional[Dict[str, Any]] = None
    regional_sensor_ids: Optional[List[str]] = None
    if target_areas:
        if not str(args.inp_path or "").strip():
            raise ValueError("--inp_path is required when --target_areas is set")
        node_area = load_node_areas_from_inp(args.inp_path)
        if not node_area:
            raise ValueError(f"No node Area annotations were parsed from INP: {args.inp_path}")
        regional_sensor_ids, region_debug = filter_sensor_ids_by_area(all_sensor_ids, node_area, target_areas)
        if not regional_sensor_ids:
            raise ValueError(
                f"No sensors matched target_areas={target_areas}. "
                f"Available area_sensor_counts={region_debug.get('area_sensor_counts') if region_debug else {}}"
            )
        missing = region_debug.get("missing_area_sensors", []) if region_debug else []
        log_print(
            f"[region] target_areas={target_areas} selected_sensors={len(regional_sensor_ids)}/{len(all_sensor_ids)} "
            f"area_counts={region_debug.get('area_sensor_counts') if region_debug else {}}",
            quiet=args.quiet,
        )
        if missing:
            log_print(f"[region][WARN] sensors without parsed Area annotations: {missing[:10]} count={len(missing)}", quiet=args.quiet)

    ckpt: Optional[Dict[str, Any]] = None
    ckpt_model_config: Optional[Dict[str, Any]] = None
    checkpoint_has_standardizer = False
    if args.checkpoint:
        ckpt = load_checkpoint_object(args.checkpoint)
        if "sensor_ids" not in ckpt:
            raise KeyError("Checkpoint must contain 'sensor_ids' so the current data can be reordered consistently")
        if "model_config" not in ckpt or ckpt.get("model_config") is None:
            raise KeyError("Checkpoint must contain 'model_config' for strict lightweight predictor loading")
        sensor_ids = [str(s) for s in ckpt["sensor_ids"]]
        ckpt_model_config = dict(ckpt["model_config"])
        if regional_sensor_ids is not None and sensor_ids != regional_sensor_ids:
            raise ValueError(
                "Checkpoint sensor_ids do not match --target_areas selection. "
                "Regional predictor checkpoints must use the same regional sensor set; "
                "initializing a regional predictor directly from a full predictor checkpoint is not supported by this script."
            )
        log_print(f"[checkpoint] using sensor_ids, model_config, and standardizer convention from {args.checkpoint}", quiet=args.quiet)
    else:
        sensor_ids = list(regional_sensor_ids) if regional_sensor_ids is not None else list(all_sensor_ids)

    std_mean: Optional[np.ndarray] = None
    std_std: Optional[np.ndarray] = None
    if ckpt is not None:
        std_mean_obj = ckpt.get("standardizer_mean")
        std_std_obj = ckpt.get("standardizer_std")
        if std_mean_obj is not None and std_std_obj is not None:
            std_mean = np.asarray(std_mean_obj, dtype=np.float32)
            std_std = np.asarray(std_std_obj, dtype=np.float32)
            checkpoint_has_standardizer = True
            log_print("[standardizer] loaded from checkpoint", quiet=args.quiet)

    if std_mean is None or std_std is None:
        std_mean, std_std, stats_sensor_ids = compute_sensor_stats(
            data_path,
            sensor_ids,
            manifest_name=manifest_name,
            source="observed_gt",
            fallback_source="observed",
        )
        if stats_sensor_ids != sensor_ids:
            raise ValueError("Internal sensor id mismatch while computing standardizer")
        log_print(f"[standardizer] computed from {data_path} using observed_gt fallback observed", quiet=args.quiet)
    standardizer = SensorStandardizer(mean=std_mean, std=std_std)
    region_config: Optional[Dict[str, Any]] = None
    if target_areas:
        region_config = {
            "enabled": True,
            "target_areas": target_areas,
            "inp_path": str(args.inp_path),
            "num_all_sensors": int(len(all_sensor_ids)),
            "num_selected_sensors": int(len(sensor_ids)),
            "area_sensor_counts": {} if region_debug is None else dict(region_debug.get("area_sensor_counts", {})),
            "missing_area_sensors": [] if region_debug is None else list(region_debug.get("missing_area_sensors", [])),
        }
    else:
        region_config = {"enabled": False, "target_areas": [], "inp_path": str(args.inp_path or "")}

    corpus = PredictorScenarioCorpus.from_manifest(data_path, manifest_name=manifest_name, sensor_ids=sensor_ids, standardizer=standardizer)
    num_scenes = len(corpus.scene_ids)
    train_idx, val_idx, test_idx = split_scene_indices(num_scenes, args.train_scene_count, args.val_scene_count, args.test_scene_count, args.seed)
    log_print(f"[data] scenes total={num_scenes}, train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}", quiet=args.quiet)

    train_ds = PredictorWindowDataset(
        corpus,
        train_idx,
        window_steps=args.window_steps,
        train_mode=True,
        sampling_mode=args.sampling_mode,
        samples_per_scene=args.samples_per_scene,
        samples_per_epoch=args.samples_per_epoch,
        eval_stride=args.eval_stride,
        input_source=args.input_source,
        target_source=args.target_source,
        seed=args.seed,
    )
    val_ds = PredictorWindowDataset(
        corpus,
        val_idx,
        window_steps=args.window_steps,
        train_mode=False,
        eval_stride=args.eval_stride,
        input_source=args.input_source,
        target_source=args.target_source,
        seed=args.seed,
    ) if val_idx else None
    test_ds = PredictorWindowDataset(
        corpus,
        test_idx,
        window_steps=args.window_steps,
        train_mode=False,
        eval_stride=args.eval_stride,
        input_source=args.input_source,
        target_source=args.target_source,
        seed=args.seed,
    ) if test_idx else None
    log_print(f"[dataset] sampling_mode={args.sampling_mode} train_samples={len(train_ds)}, val_samples={0 if val_ds is None else len(val_ds)}, test_samples={0 if test_ds is None else len(test_ds)}", quiet=args.quiet)

    device = torch.device(args.device)
    if ckpt_model_config:
        model_config = dict(ckpt_model_config)
        if int(model_config.get("num_sensors", -1)) != len(sensor_ids):
            raise ValueError(f"Checkpoint model_config num_sensors={model_config.get('num_sensors')} does not match sensor_ids={len(sensor_ids)}")
        log_print("[model] using model_config from checkpoint", quiet=args.quiet)
    else:
        model_config = make_model_config_from_args(args, num_sensors=len(sensor_ids))

    model = LightweightTCNPredictor(**model_config).to(device)
    criterion = LightweightPredictorLoss(loss_type=args.loss_type, huber_delta=args.huber_delta).to(device)

    best_metric = float("inf")
    if ckpt is not None:
        model.load_state_dict(get_model_state_from_checkpoint(ckpt), strict=True)
        log_print(f"[checkpoint] initialized model weights from {args.checkpoint}", quiet=args.quiet)

    n_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    n_total = sum(int(p.numel()) for p in model.parameters())
    log_print(f"[model] params trainable={n_trainable} total={n_total}", quiet=args.quiet)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log_print(f"[optim] lr={args.lr:g} weight_decay={args.weight_decay:g} grad_clip={describe_grad_clip(args)}", quiet=args.quiet)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = None if val_ds is None else DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = None if test_ds is None else DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    run_cfg = vars(args).copy()
    run_cfg.update({
        "sensor_ids": sensor_ids,
        "all_sensor_count": int(len(all_sensor_ids)),
        "region_config": region_config,
        "sampling": {
            "sampling_mode": args.sampling_mode,
            "samples_per_scene": int(args.samples_per_scene),
            "samples_per_epoch": int(args.samples_per_epoch),
            "eval_stride": int(args.eval_stride),
        },
        "model_config": model_config,
        "standardizer": {
            "enabled": standardizer is not None,
            "source": "checkpoint" if checkpoint_has_standardizer else "computed_from_data",
        },
        "best_checkpoint": str(best_path),
    })
    json_dump(run_cfg, save_dir / "config.json")

    for epoch in range(1, int(args.epochs) + 1):
        train_ds.resample_epoch(args.seed + epoch)
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            amp=args.amp,
            grad_clip_max_norm=resolve_grad_clip_for_epoch(args, epoch),
            epoch=epoch,
            log_every=args.log_every,
            quiet=args.quiet,
        )
        if not args.quiet:
            train_msg = f"[train] epoch={epoch:03d}"
            for key in ("loss", "loss_pred"):
                if key in train_metrics:
                    train_msg += f" {key}={float(train_metrics[key]):.6f}"
            if "grad_norm_mean" in train_metrics:
                train_msg += (
                    f" grad_norm_mean={float(train_metrics['grad_norm_mean']):.3f}"
                    f" grad_norm_max={float(train_metrics['grad_norm_max']):.3f}"
                    f" clip_max={float(train_metrics['grad_clip_max_norm']):.3f}"
                    f" clipped={100.0 * float(train_metrics['grad_clipped_ratio']):.1f}%"
                )
            log_print(train_msg, quiet=args.quiet)
        val_metrics: Dict[str, float] = {}
        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                amp=args.amp,
                standardizer=standardizer,
            )
        metric_source = val_metrics if val_metrics else train_metrics
        monitor = resolve_best_metric(metric_source, args.best_metric)
        if val_metrics:
            for line in format_eval_metrics("[val]", val_metrics):
                log_print(line, quiet=args.quiet)
            log_print(f"[best_metric] {args.best_metric}={monitor:.6f} best={best_metric:.6f}", quiet=args.quiet)

        save_checkpoint(
            save_dir / "last.pt",
            model=model,
            epoch=epoch,
            best_metric=best_metric,
            sensor_ids=sensor_ids,
            standardizer_mean=std_mean,
            standardizer_std=std_std,
            model_config=model_config,
            best_metric_name=args.best_metric,
            region_config=region_config,
        )
        if monitor < best_metric:
            best_metric = float(monitor)
            save_checkpoint(
                best_path,
                model=model,
                epoch=epoch,
                best_metric=best_metric,
                sensor_ids=sensor_ids,
                standardizer_mean=std_mean,
                standardizer_std=std_std,
                model_config=model_config,
                best_metric_name=args.best_metric,
                region_config=region_config,
            )

    if test_loader is not None:
        if best_path.exists():
            best_ckpt = load_checkpoint_object(best_path)
            model.load_state_dict(get_model_state_from_checkpoint(best_ckpt), strict=True)
            best_metric_name = best_ckpt.get("best_metric_name", "unknown")
            best_metric_value = best_ckpt.get("best_metric", best_ckpt.get("best_val_loss", float("nan")))
            best_epoch = best_ckpt.get("epoch", "unknown")
            log_print(
                f"[checkpoint] loaded best model for test: "
                f"path={best_path.name} epoch={best_epoch} {best_metric_name}={float(best_metric_value):.6f}",
                quiet=args.quiet,
            )
        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            amp=args.amp,
            standardizer=standardizer,
        )
        for line in format_eval_metrics("[test]", test_metrics):
            log_print(line, quiet=False)


if __name__ == "__main__":
    main()
