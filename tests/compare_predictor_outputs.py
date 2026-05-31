from __future__ import annotations

import os
import sys
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Script is expected to live under scripts/ or project root. Keep the same import
# style as the training scripts.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.datasets import SensorStandardizer, LeakScenarioCorpus
from src.models.predictor import NormalPredictorTCN, NormalPredictorGRU
from src.models.adaptive_predictor import AdaptivePredictor, build_sensor_static_and_topology
from src.models.lightweight_predictor import LightweightTCNPredictor


# -----------------------------------------------------------------------------
# Basic helpers
# -----------------------------------------------------------------------------
def now() -> str:
    return pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def pick_device(device: str) -> torch.device:
    if str(device).lower() == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        gpu_memory = []
        for i in range(torch.cuda.device_count()):
            free_mem, total_mem = torch.cuda.mem_get_info(i)
            used_mem = total_mem - free_mem
            gpu_memory.append(used_mem)
        gpu_id = int(gpu_memory.index(min(gpu_memory)))
        return torch.device(f"cuda:{gpu_id}")
    return torch.device(device)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def json_dump(obj: Any, path: str | Path) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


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


def load_pipe_ids_from_inp(inp_path: str | Path) -> List[str]:
    pipe_ids: List[str] = []
    current_section: Optional[str] = None
    with Path(inp_path).open("r", encoding="utf-8", errors="ignore") as f:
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
# Predictor loading and full-sequence inference
# -----------------------------------------------------------------------------
def _standardizer_from_ckpt(ckpt: Dict[str, Any], *, name: str) -> SensorStandardizer:
    mean = ckpt.get("standardizer_mean", None)
    std = ckpt.get("standardizer_std", None)
    if mean is None or std is None:
        raise ValueError(f"{name} predictor checkpoint is missing standardizer_mean / standardizer_std")
    return SensorStandardizer(mean=np.asarray(mean, dtype=np.float32), std=np.asarray(std, dtype=np.float32))


def load_predictor_for_compare(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    inp_path: str | Path,
    name: str,
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Any]]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if "sensor_ids" not in ckpt:
        raise KeyError(f"{name} predictor checkpoint must contain sensor_ids")
    sensor_ids = [str(s) for s in ckpt["sensor_ids"]]
    standardizer = _standardizer_from_ckpt(ckpt, name=name)

    model_family = str(ckpt.get("model_family", "")).lower().strip()

    # LightweightTCNPredictor checkpoint.
    if model_family == "lightweight_tcn":
        if not isinstance(ckpt.get("model_config", None), dict) or "model_state_dict" not in ckpt:
            raise KeyError(f"{name} lightweight predictor checkpoint must contain model_config and model_state_dict")
        model_config = dict(ckpt["model_config"])
        model = LightweightTCNPredictor(**model_config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        runtime = {
            "name": name,
            "is_adaptive": False,
            "is_lightweight": True,
            "sensor_ids": sensor_ids,
            "standardizer": standardizer,
            "sensor_static": None,
            "topology_bias": None,
            "model_family": model_family,
        }
        return model, ckpt, runtime

    # New AdaptivePredictor checkpoint.
    if isinstance(ckpt.get("model_config", None), dict) and "model_state_dict" in ckpt:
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
                f"{name} AdaptivePredictor sensor_static_dim mismatch: checkpoint={model_config.get('sensor_static_dim')}, "
                f"rebuilt={int(sensor_static.shape[1])}. Check anchor_k/use_topology_bias/INP settings."
            )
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
        runtime = {
            "name": name,
            "is_adaptive": True,
            "is_lightweight": False,
            "sensor_ids": sensor_ids,
            "standardizer": standardizer,
            "sensor_static": sensor_static.to(device),
            "topology_bias": None if topology_bias is None else topology_bias.to(device),
            "anchor_k": anchor_k,
            "use_topology_bias": use_topology_bias,
        }
        return model, ckpt, runtime

    # Old NormalPredictor checkpoint.
    arch = ckpt.get("arch", "tcn")
    s = len(sensor_ids)
    if arch == "gru":
        model = NormalPredictorGRU(num_sensors=s, time_dim=9)
    else:
        model = NormalPredictorTCN(num_sensors=s, time_dim=9)
    state = ckpt.get("model_state", ckpt.get("model_state_dict", None))
    if state is None:
        raise KeyError(f"{name} old predictor checkpoint does not contain model_state")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    runtime = {
        "name": name,
        "is_adaptive": False,
        "sensor_ids": sensor_ids,
        "standardizer": standardizer,
        "sensor_static": None,
        "topology_bias": None,
        "arch": arch,
        "is_lightweight": False,
    }
    return model, ckpt, runtime


@torch.no_grad()
def predict_full_scene_raw(
    model: nn.Module,
    runtime: Dict[str, Any],
    *,
    observed_raw: np.ndarray,
    time_feat: np.ndarray,
    l_pred: int,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    """Predict known-state pressure for all target times t >= l_pred.

    Returned array has shape [T, N] in raw pressure units. Entries t < l_pred
    are filled with NaN because they do not have enough history.
    """
    model.eval()
    observed_raw = np.asarray(observed_raw, dtype=np.float32)
    time_feat = np.asarray(time_feat, dtype=np.float32)
    T, N = observed_raw.shape
    pred_raw = np.full((T, N), np.nan, dtype=np.float32)
    if T <= int(l_pred):
        return pred_raw

    stdzr: SensorStandardizer = runtime["standardizer"]
    observed_std = stdzr.transform(observed_raw).astype(np.float32, copy=False)
    target_times = list(range(int(l_pred), T))
    batch_size = max(1, int(batch_size))

    for start in range(0, len(target_times), batch_size):
        ts = target_times[start: start + batch_size]
        x_hist_np = np.stack([observed_std[t - int(l_pred): t, :] for t in ts], axis=0).astype(np.float32, copy=False)
        time_hist_np = np.stack([time_feat[t - int(l_pred): t, :] for t in ts], axis=0).astype(np.float32, copy=False)
        time_target_np = np.stack([time_feat[t, :] for t in ts], axis=0).astype(np.float32, copy=False)

        x_hist = torch.from_numpy(np.ascontiguousarray(x_hist_np)).to(device)
        time_hist = torch.from_numpy(np.ascontiguousarray(time_hist_np)).to(device)
        time_target = torch.from_numpy(np.ascontiguousarray(time_target_np)).to(device)

        if bool(runtime.get("is_adaptive", False)):
            y_hat = model(
                x_hist,
                time_hist,
                time_target,
                sensor_static=runtime.get("sensor_static", None),
                topology_bias=runtime.get("topology_bias", None),
            )
        elif bool(runtime.get("is_lightweight", False)):
            y_hat = model(x_hist, time_hist, time_target, return_dict=False)
        else:
            y_hat = model(x_hist, time_hist)

        if isinstance(y_hat, dict):
            y_hat = y_hat["pred"]
        if y_hat.dim() == 3:
            y_hat = y_hat[:, -1, :]
        y_std = y_hat.detach().cpu().numpy().astype(np.float32, copy=False)
        y_raw = stdzr.inverse_transform(y_std).astype(np.float32, copy=False)
        pred_raw[np.asarray(ts, dtype=np.int64), :] = y_raw
    return pred_raw


# -----------------------------------------------------------------------------
# Dataset planning
# -----------------------------------------------------------------------------
def load_scene_rows(data_root: Path) -> List[Dict[str, Any]]:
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


def sample_scene_rows(rows: Sequence[Dict[str, Any]], *, scene_count: int, seed: int) -> List[Dict[str, Any]]:
    rows = list(rows)
    if int(scene_count) <= 0 or int(scene_count) >= len(rows):
        return rows
    rng = random.Random(int(seed))
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    return [rows[i] for i in idx[: int(scene_count)]]


def choose_sample_times(meta: Dict[str, Any], *, l_pred: int, samples_per_scene: int, source: str, seed: int) -> List[int]:
    source = str(source).lower()
    if source == "all":
        cand = np.asarray(meta["active_idx"], dtype=np.int64)
    elif source == "early":
        cand = np.asarray(meta["early_idx"], dtype=np.int64)
    elif source == "late":
        cand = np.asarray(meta["late_idx"], dtype=np.int64)
    elif source == "noleak":
        first_activation = int(meta["first_activation"])
        cand = np.arange(int(l_pred), first_activation, dtype=np.int64)
    else:
        raise ValueError(f"Unknown sample_source={source}; valid=all/early/late/noleak")
    cand = cand[cand >= int(l_pred)]
    if cand.size <= 0:
        return []
    rng = np.random.default_rng(int(seed))
    n = min(int(samples_per_scene), int(cand.size)) if int(samples_per_scene) > 0 else int(cand.size)
    sel = rng.choice(cand, size=n, replace=False)
    return [int(x) for x in np.sort(sel).tolist()]


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    mask = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[mask]
    bb = bb[mask]
    if aa.size == 0:
        return float("nan")
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(aa, bb) / denom)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    mask = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[mask]
    bb = bb[mask]
    if aa.size <= 1:
        return float("nan")
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(aa, bb) / denom)


def _rankdata_ordinal(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _safe_rank_corr_abs(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    mask = np.isfinite(aa) & np.isfinite(bb)
    aa = np.abs(aa[mask])
    bb = np.abs(bb[mask])
    if aa.size <= 1:
        return float("nan")
    return _safe_pearson(_rankdata_ordinal(aa), _rankdata_ordinal(bb))


def _norm_ratio(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    mask = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[mask]
    bb = bb[mask]
    denom = float(np.linalg.norm(bb))
    if denom <= 1e-12:
        return float("nan")
    return float(np.linalg.norm(aa) / denom)


def _masked_mean(x: np.ndarray, mask: np.ndarray) -> float:
    xx = np.asarray(x, dtype=np.float64)
    mm = np.asarray(mask, dtype=np.bool_) & np.isfinite(xx)
    if not np.any(mm):
        return float("nan")
    return float(np.mean(xx[mm]))


def _masked_rmse(x: np.ndarray, mask: np.ndarray) -> float:
    xx = np.asarray(x, dtype=np.float64)
    mm = np.asarray(mask, dtype=np.bool_) & np.isfinite(xx)
    if not np.any(mm):
        return float("nan")
    return float(np.sqrt(np.mean(xx[mm] ** 2)))


def _safe_cosine_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    mm = np.asarray(mask, dtype=np.bool_).reshape(-1)
    valid = mm & np.isfinite(aa) & np.isfinite(bb)
    aa = aa[valid]
    bb = bb[valid]
    if aa.size == 0:
        return float("nan")
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(aa, bb) / denom)


def _norm_ratio_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    mm = np.asarray(mask, dtype=np.bool_).reshape(-1)
    valid = mm & np.isfinite(aa) & np.isfinite(bb)
    aa = aa[valid]
    bb = bb[valid]
    denom = float(np.linalg.norm(bb))
    if aa.size == 0 or denom <= 1e-12:
        return float("nan")
    return float(np.linalg.norm(aa) / denom)


def severity_bin(q: float) -> str:
    q = float(q)
    if q < 8.0:
        return "0_8"
    if q < 16.0:
        return "8_16"
    if q < 24.0:
        return "16_24"
    return "24_inf"


def compute_window_metrics(
    *,
    old_pred: np.ndarray,
    new_pred: np.ndarray,
    leak_noisy: np.ndarray,
    leak_gt: np.ndarray,
    baseline_gt: np.ndarray,
    sl: slice,
    weak_oracle_eps: float = 0.02,
) -> Dict[str, float]:
    obs = np.asarray(leak_noisy[sl], dtype=np.float32)
    leak_gt_w = np.asarray(leak_gt[sl], dtype=np.float32)
    base_w = np.asarray(baseline_gt[sl], dtype=np.float32)
    old_p = np.asarray(old_pred[sl], dtype=np.float32)
    new_p = np.asarray(new_pred[sl], dtype=np.float32)

    oracle_res = leak_gt_w - base_w
    old_res = obs - old_p
    new_res = obs - new_p

    oracle_abs = np.abs(oracle_res)
    weak_mask = np.isfinite(oracle_abs) & (oracle_abs <= float(weak_oracle_eps))
    strong_mask = np.isfinite(oracle_abs) & (oracle_abs > float(weak_oracle_eps))

    metrics: Dict[str, float] = {
        "weak_oracle_eps": float(weak_oracle_eps),
        "weak_oracle_frac": float(np.mean(weak_mask.astype(np.float32))) if weak_mask.size > 0 else float("nan"),
        "strong_oracle_frac": float(np.mean(strong_mask.astype(np.float32))) if strong_mask.size > 0 else float("nan"),
        "weak_oracle_count": float(np.sum(weak_mask)),
        "strong_oracle_count": float(np.sum(strong_mask)),
    }
    for tag, pred, res in (("old", old_p, old_res), ("new", new_p, new_res)):
        err = res - oracle_res
        metrics[f"{tag}_pred_mae_to_baseline"] = float(np.nanmean(np.abs(pred - base_w)))
        metrics[f"{tag}_pred_rmse_to_baseline"] = float(np.sqrt(np.nanmean((pred - base_w) ** 2)))
        metrics[f"{tag}_pred_mae_to_observed"] = float(np.nanmean(np.abs(pred - obs)))
        metrics[f"{tag}_res_mae_to_oracle"] = float(np.nanmean(np.abs(err)))
        metrics[f"{tag}_res_rmse_to_oracle"] = float(np.sqrt(np.nanmean(err ** 2)))
        metrics[f"{tag}_res_bias_to_oracle"] = float(np.nanmean(err))
        metrics[f"{tag}_res_cosine_to_oracle"] = _safe_cosine(res, oracle_res)
        metrics[f"{tag}_res_pearson_to_oracle"] = _safe_pearson(res, oracle_res)
        metrics[f"{tag}_res_rankcorr_abs_to_oracle"] = _safe_rank_corr_abs(res, oracle_res)
        metrics[f"{tag}_res_norm_ratio_to_oracle"] = _norm_ratio(res, oracle_res)
        metrics[f"{tag}_res_mean_abs"] = float(np.nanmean(np.abs(res)))
        metrics[f"{tag}_res_mean_signed"] = float(np.nanmean(res))

        # False-residual diagnostics: where oracle residual is near zero, a good
        # predictor residual should also be near zero. These metrics directly
        # test whether the predictor creates spurious residuals in weak-response
        # sensor/time regions.
        metrics[f"{tag}_false_res_mae_weak_oracle"] = _masked_mean(np.abs(res), weak_mask)
        metrics[f"{tag}_false_res_rmse_weak_oracle"] = _masked_rmse(res, weak_mask)
        metrics[f"{tag}_false_res_bias_weak_oracle"] = _masked_mean(res, weak_mask)
        metrics[f"{tag}_res_error_mae_weak_oracle"] = _masked_mean(np.abs(err), weak_mask)
        metrics[f"{tag}_res_error_bias_weak_oracle"] = _masked_mean(err, weak_mask)

        # Strong-response diagnostics: where oracle residual is clearly nonzero,
        # check whether the predictor residual preserves the leak signature.
        metrics[f"{tag}_res_mae_to_oracle_strong"] = _masked_mean(np.abs(err), strong_mask)
        metrics[f"{tag}_res_rmse_to_oracle_strong"] = _masked_rmse(err, strong_mask)
        metrics[f"{tag}_res_bias_to_oracle_strong"] = _masked_mean(err, strong_mask)
        metrics[f"{tag}_res_cosine_to_oracle_strong"] = _safe_cosine_masked(res, oracle_res, strong_mask)
        metrics[f"{tag}_res_norm_ratio_to_oracle_strong"] = _norm_ratio_masked(res, oracle_res, strong_mask)
        metrics[f"{tag}_res_mean_abs_strong"] = _masked_mean(np.abs(res), strong_mask)

    metrics["delta_false_res_mae_weak_oracle_new_minus_old"] = metrics["new_false_res_mae_weak_oracle"] - metrics["old_false_res_mae_weak_oracle"]
    metrics["delta_res_mae_to_oracle_strong_new_minus_old"] = metrics["new_res_mae_to_oracle_strong"] - metrics["old_res_mae_to_oracle_strong"]
    metrics["delta_res_cosine_to_oracle_new_minus_old"] = metrics["new_res_cosine_to_oracle"] - metrics["old_res_cosine_to_oracle"]
    metrics["oracle_res_mean_abs"] = float(np.nanmean(np.abs(oracle_res)))
    metrics["oracle_res_mean_abs_weak"] = _masked_mean(np.abs(oracle_res), weak_mask)
    metrics["oracle_res_mean_abs_strong"] = _masked_mean(np.abs(oracle_res), strong_mask)
    metrics["oracle_res_norm"] = float(np.linalg.norm(oracle_res.reshape(-1)))
    return metrics


def summarize_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    out: Dict[str, Any] = {
        "num_windows": int(len(df)),
        "overall_mean": {c: float(df[c].mean()) for c in numeric_cols if c not in {"scene_idx", "t_idx"}},
    }
    for group_col in ("bucket", "severity_bin", "pipe_id"):
        if group_col not in df.columns:
            continue
        group_obj: Dict[str, Any] = {}
        for g, sub in df.groupby(group_col):
            group_obj[str(g)] = {
                "n": int(len(sub)),
                **{c: float(sub[c].mean()) for c in numeric_cols if c not in {"scene_idx", "t_idx"}},
            }
        out[f"by_{group_col}"] = group_obj
    return out


def _mean_col(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return float("nan")
    return float(pd.to_numeric(df[col], errors="coerce").mean())


def _std_col(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return float("nan")
    return float(pd.to_numeric(df[col], errors="coerce").std(ddof=0))


def _frac_true(mask: pd.Series) -> float:
    if len(mask) <= 0:
        return float("nan")
    return float(mask.astype(bool).mean())


def build_group_summary(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Build compact grouped residual-quality summaries.

    This is mainly for diagnosing whether a predictor works only for a subset
    of leak pipes. It intentionally keeps both absolute metrics and pairwise
    old-vs-new win rates, because means can hide pipe-specific failures.
    """
    if len(df) == 0:
        return pd.DataFrame()
    missing = [c for c in group_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Cannot build group summary; missing columns={missing}")

    rows: List[Dict[str, Any]] = []
    for key, sub in df.groupby(list(group_cols), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: Dict[str, Any] = {str(c): str(v) for c, v in zip(group_cols, key)}
        row["n_windows"] = int(len(sub))
        row["n_scenes"] = int(sub["scene_uid"].nunique()) if "scene_uid" in sub.columns else int(sub["scene_idx"].nunique())
        row["t_idx_min"] = int(pd.to_numeric(sub["t_idx"], errors="coerce").min()) if "t_idx" in sub.columns else -1
        row["t_idx_max"] = int(pd.to_numeric(sub["t_idx"], errors="coerce").max()) if "t_idx" in sub.columns else -1
        row["severity_flow_m3h_mean"] = _mean_col(sub, "severity_flow_m3h")
        row["weak_oracle_frac_mean"] = _mean_col(sub, "weak_oracle_frac")
        row["strong_oracle_frac_mean"] = _mean_col(sub, "strong_oracle_frac")
        row["oracle_res_mean_abs_mean"] = _mean_col(sub, "oracle_res_mean_abs")

        metric_cols = [
            "old_res_mae_to_oracle",
            "new_res_mae_to_oracle",
            "old_res_cosine_to_oracle",
            "new_res_cosine_to_oracle",
            "old_res_norm_ratio_to_oracle",
            "new_res_norm_ratio_to_oracle",
            "old_false_res_mae_weak_oracle",
            "new_false_res_mae_weak_oracle",
            "old_res_mae_to_oracle_strong",
            "new_res_mae_to_oracle_strong",
            "old_res_cosine_to_oracle_strong",
            "new_res_cosine_to_oracle_strong",
            "old_res_norm_ratio_to_oracle_strong",
            "new_res_norm_ratio_to_oracle_strong",
        ]
        for c in metric_cols:
            row[f"{c}_mean"] = _mean_col(sub, c)
            row[f"{c}_std"] = _std_col(sub, c)

        # Old-vs-new pairwise deltas. Negative MAE deltas mean new is better.
        pair_specs = [
            ("res_mae_to_oracle", "old_res_mae_to_oracle", "new_res_mae_to_oracle", "lower"),
            ("res_cosine_to_oracle", "old_res_cosine_to_oracle", "new_res_cosine_to_oracle", "higher"),
            ("false_res_mae_weak_oracle", "old_false_res_mae_weak_oracle", "new_false_res_mae_weak_oracle", "lower"),
            ("res_mae_to_oracle_strong", "old_res_mae_to_oracle_strong", "new_res_mae_to_oracle_strong", "lower"),
            ("res_cosine_to_oracle_strong", "old_res_cosine_to_oracle_strong", "new_res_cosine_to_oracle_strong", "higher"),
        ]
        for name, old_c, new_c, direction in pair_specs:
            if old_c not in sub.columns or new_c not in sub.columns:
                row[f"delta_{name}_new_minus_old_mean"] = float("nan")
                row[f"new_better_rate_{name}"] = float("nan")
                continue
            old_v = pd.to_numeric(sub[old_c], errors="coerce")
            new_v = pd.to_numeric(sub[new_c], errors="coerce")
            valid = old_v.notna() & new_v.notna()
            delta = new_v[valid] - old_v[valid]
            row[f"delta_{name}_new_minus_old_mean"] = float(delta.mean()) if len(delta) else float("nan")
            if direction == "lower":
                row[f"new_better_rate_{name}"] = _frac_true(new_v[valid] < old_v[valid])
            else:
                row[f"new_better_rate_{name}"] = _frac_true(new_v[valid] > old_v[valid])

        rows.append(row)

    out = pd.DataFrame(rows)
    # Put likely-problematic pipes first: low new cosine, high new MAE, or low win rate.
    sort_cols = [c for c in [
        "new_res_cosine_to_oracle_mean",
        "new_res_mae_to_oracle_mean",
        "new_better_rate_res_mae_to_oracle",
    ] if c in out.columns]
    if sort_cols:
        ascending = [False if c.endswith("cosine_to_oracle_mean") else True for c in sort_cols]
        # For diagnostics, lower cosine is worse, so sort cosine ascending.
        ascending = [True if c == "new_res_cosine_to_oracle_mean" else True for c in sort_cols]
        out = out.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    return out


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def _import_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def select_top_sensors_by_oracle(
    *,
    leak_gt: np.ndarray,
    baseline_gt: np.ndarray,
    sl: slice,
    sensor_ids: Sequence[str],
    k: int,
) -> List[int]:
    oracle = np.asarray(leak_gt[sl] - baseline_gt[sl], dtype=np.float32)
    score = np.nanmean(np.abs(oracle), axis=0)
    order = np.argsort(-score)
    return [int(i) for i in order[: max(1, int(k))].tolist()]


def select_top_sensors_by_new_false_residual(
    *,
    leak_noisy: np.ndarray,
    new_pred: np.ndarray,
    sl: slice,
    sensor_ids: Sequence[str],
    k: int,
) -> List[int]:
    # For noleak/pre-onset windows, oracle residual is close to zero and
    # selecting by oracle magnitude is uninformative. Select sensors where the
    # new predictor creates the largest residual magnitude instead.
    new_res = np.asarray(leak_noisy[sl] - new_pred[sl], dtype=np.float32)
    score = np.nanmean(np.abs(new_res), axis=0)
    order = np.argsort(-score)
    return [int(i) for i in order[: max(1, int(k))].tolist()]


def plot_short_window(
    *,
    out_path: Path,
    timestamps: pd.DatetimeIndex,
    sensor_ids: Sequence[str],
    sensor_idx: Sequence[int],
    sl: slice,
    leak_noisy: np.ndarray,
    leak_gt: np.ndarray,
    baseline_gt: np.ndarray,
    old_pred: np.ndarray,
    new_pred: np.ndarray,
    title: str,
) -> None:
    plt = _import_matplotlib()
    rows = len(sensor_idx)
    fig, axes = plt.subplots(rows, 2, figsize=(14, max(3.0, 2.5 * rows)), squeeze=False, sharex=True)
    x = timestamps[sl]
    for r, si in enumerate(sensor_idx):
        sid = str(sensor_ids[si])
        ax = axes[r][0]
        ax.plot(x, leak_noisy[sl, si], label="observed", linewidth=1.1)
        ax.plot(x, baseline_gt[sl, si], label="baseline_gt", linewidth=1.1)
        ax.plot(x, old_pred[sl, si], label="old_pred", linewidth=1.1)
        ax.plot(x, new_pred[sl, si], label="new_pred", linewidth=1.1)
        ax.set_ylabel(sid)
        if r == 0:
            ax.set_title("pressure")
            ax.legend(fontsize=8)

        oracle_res = leak_gt[sl, si] - baseline_gt[sl, si]
        old_res = leak_noisy[sl, si] - old_pred[sl, si]
        new_res = leak_noisy[sl, si] - new_pred[sl, si]
        ax2 = axes[r][1]
        ax2.plot(x, oracle_res, label="oracle_res", linewidth=1.1)
        ax2.plot(x, old_res, label="old_res", linewidth=1.1)
        ax2.plot(x, new_res, label="new_res", linewidth=1.1)
        if r == 0:
            ax2.set_title("residual")
            ax2.legend(fontsize=8)
    fig.suptitle(title)
    fig.autofmt_xdate()
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_long_trend(
    *,
    out_path: Path,
    timestamps: pd.DatetimeIndex,
    sensor_ids: Sequence[str],
    sensor_idx: Sequence[int],
    leak_noisy: np.ndarray,
    baseline_gt: np.ndarray,
    old_pred: np.ndarray,
    new_pred: np.ndarray,
    title: str,
    stride: int = 1,
) -> None:
    plt = _import_matplotlib()
    stride = max(1, int(stride))
    idx = np.arange(0, len(timestamps), stride, dtype=np.int64)
    rows = len(sensor_idx)
    fig, axes = plt.subplots(rows, 1, figsize=(13, max(3.0, 2.5 * rows)), squeeze=False, sharex=True)
    x = timestamps[idx]
    for r, si in enumerate(sensor_idx):
        sid = str(sensor_ids[si])
        ax = axes[r][0]
        ax.plot(x, leak_noisy[idx, si], label="observed", linewidth=1.0)
        ax.plot(x, baseline_gt[idx, si], label="baseline_gt", linewidth=1.0)
        ax.plot(x, old_pred[idx, si], label="old_pred", linewidth=1.0)
        ax.plot(x, new_pred[idx, si], label="new_pred", linewidth=1.0)
        ax.set_ylabel(sid)
        if r == 0:
            ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.autofmt_xdate()
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Compare old/new Predictor pressure curves and detector residual quality")
    ap.add_argument("--data_root", type=str, required=True, help="single-leak detector dataset root generated by leak_generation.py")
    ap.add_argument("--inp_path", type=str, required=True)
    ap.add_argument("--old_predictor_ckpt", type=str, required=True)
    ap.add_argument("--new_predictor_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="results/predictor_compare")
    ap.add_argument("--scene_count", type=int, default=20, help="number of scenes sampled for comparison; <=0 means all scenes")
    ap.add_argument("--samples_per_scene", type=int, default=5, help="number of target times sampled per selected scene")
    ap.add_argument("--sample_source", type=str, default="all", choices=["all", "early", "late", "noleak"], help="Target-time sampling source. all/early/late sample active leak times; noleak samples pre-onset times from the same leak scenes.")
    ap.add_argument("--l_pred", type=int, default=36)
    ap.add_argument("--l_det", type=int, default=36)
    ap.add_argument(
        "--time_length", "--short_window_mult",
        dest="time_length",
        type=float,
        default=1.0,
        help="short-window length multiplier relative to l_det; e.g. 2.0 plots/evaluates 2*l_det target steps ending at the sampled t",
    )
    ap.add_argument("--weak_oracle_eps", type=float, default=0.02, help="Raw-pressure threshold for weak-oracle diagnostics. Entries with abs(oracle_residual) <= eps are treated as near-zero residual regions.")
    ap.add_argument("--step_min", type=int, default=5)
    ap.add_argument("--early_hours", type=float, default=6.0)
    ap.add_argument("--q0", type=float, default=1e-6)
    ap.add_argument("--prediction_batch_size", type=int, default=8192)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_plot_sensors", type=int, default=4)
    ap.add_argument("--max_plot_windows", type=int, default=30)
    ap.add_argument("--plot_scene_count", type=int, default=8)
    ap.add_argument("--long_plot_stride", type=int, default=1)
    ap.add_argument("--no_plots", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(out_dir / "figures")
    device = pick_device(args.device)
    if not args.quiet:
        print(f"{now()} device={device} seed={args.seed}")

    old_model, old_ckpt, old_runtime = load_predictor_for_compare(args.old_predictor_ckpt, device, inp_path=args.inp_path, name="old")
    new_model, new_ckpt, new_runtime = load_predictor_for_compare(args.new_predictor_ckpt, device, inp_path=args.inp_path, name="new")
    old_sensor_ids = [str(s) for s in old_runtime["sensor_ids"]]
    new_sensor_ids = [str(s) for s in new_runtime["sensor_ids"]]
    if old_sensor_ids != new_sensor_ids:
        raise ValueError("old/new predictor sensor_ids differ; this comparison script requires the same sensor order")
    sensor_ids = old_sensor_ids

    pipe_ids_in_order = load_pipe_ids_from_inp(args.inp_path)
    all_rows = load_scene_rows(Path(args.data_root))
    selected_rows = sample_scene_rows(all_rows, scene_count=args.scene_count, seed=args.seed)
    if not args.quiet:
        print(f"{now()} loaded rows={len(all_rows)}, selected={len(selected_rows)}")

    # Use raw pressure arrays in the comparison corpus. Each predictor applies its
    # own checkpoint standardizer internally before inference and then converts
    # predictions back to raw pressure units.
    corpus = LeakScenarioCorpus(
        selected_rows,
        sensor_ids=sensor_ids,
        pipe_ids_in_order=pipe_ids_in_order,
        standardizer=None,
        step_min=args.step_min,
        early_hours=args.early_hours,
        q0=args.q0,
    )

    short_len = max(1, int(round(float(args.time_length) * int(args.l_det))))
    short_len = max(short_len, int(args.l_det))
    metrics_rows: List[Dict[str, Any]] = []
    plot_count = 0

    for local_scene_idx in range(len(corpus.scene_ids)):
        meta = corpus.get_scene_arrays(local_scene_idx)
        scene_uid = str(meta["scene_uid"])
        pipe_id = str(meta["pipe_id"])
        if not args.quiet:
            print(f"{now()} scene {local_scene_idx + 1}/{len(corpus.scene_ids)} scene_uid={scene_uid} pipe={pipe_id}")

        leak_noisy = np.asarray(meta["leak_noisy"], dtype=np.float32)
        leak_gt = np.asarray(meta["leak_gt"], dtype=np.float32)
        baseline_gt = np.asarray(meta["baseline_gt"], dtype=np.float32)
        time_feat = np.asarray(meta["time_feat"], dtype=np.float32)
        leak_flow = np.asarray(meta["leak_flow"], dtype=np.float32)
        timestamps = pd.DatetimeIndex(meta["timestamps"])

        old_pred = predict_full_scene_raw(
            old_model,
            old_runtime,
            observed_raw=leak_noisy,
            time_feat=time_feat,
            l_pred=args.l_pred,
            device=device,
            batch_size=args.prediction_batch_size,
        )
        new_pred = predict_full_scene_raw(
            new_model,
            new_runtime,
            observed_raw=leak_noisy,
            time_feat=time_feat,
            l_pred=args.l_pred,
            device=device,
            batch_size=args.prediction_batch_size,
        )

        sample_times = choose_sample_times(
            meta,
            l_pred=args.l_pred,
            samples_per_scene=args.samples_per_scene,
            source=args.sample_source,
            seed=args.seed + local_scene_idx,
        )
        for t in sample_times:
            start_t = max(int(args.l_pred), int(t) - short_len + 1)
            sl = slice(start_t, int(t) + 1)
            q = float(leak_flow[int(t)])
            if str(args.sample_source).lower() == "noleak":
                bucket = "noleak"
            else:
                bucket = "early" if int(t) < int(meta["early_end"]) else "late"
            row: Dict[str, Any] = {
                "scene_idx": int(local_scene_idx),
                "scene_uid": scene_uid,
                "pipe_id": pipe_id,
                "leak_type": str(meta.get("leak_type", "")),
                "bucket": bucket,
                "t_idx": int(t),
                "t": str(timestamps[int(t)]),
                "window_start_idx": int(start_t),
                "window_start_t": str(timestamps[int(start_t)]),
                "window_len": int(int(t) - int(start_t) + 1),
                "severity_flow_m3h": q,
                "severity_bin": severity_bin(q),
            }
            row.update(
                compute_window_metrics(
                    old_pred=old_pred,
                    new_pred=new_pred,
                    leak_noisy=leak_noisy,
                    leak_gt=leak_gt,
                    baseline_gt=baseline_gt,
                    sl=sl,
                    weak_oracle_eps=args.weak_oracle_eps,
                )
            )
            metrics_rows.append(row)

            if (not args.no_plots) and plot_count < int(args.max_plot_windows):
                if bucket == "noleak":
                    sensor_idx = select_top_sensors_by_new_false_residual(
                        leak_noisy=leak_noisy,
                        new_pred=new_pred,
                        sl=sl,
                        sensor_ids=sensor_ids,
                        k=args.num_plot_sensors,
                    )
                else:
                    sensor_idx = select_top_sensors_by_oracle(
                        leak_gt=leak_gt,
                        baseline_gt=baseline_gt,
                        sl=sl,
                        sensor_ids=sensor_ids,
                        k=args.num_plot_sensors,
                    )
                safe_uid = scene_uid.replace(os.sep, "_").replace(":", "_")
                out_path = fig_dir / "short" / f"{plot_count:04d}_{bucket}_scene{local_scene_idx:04d}_{safe_uid}_t{int(t)}.png"
                plot_short_window(
                    out_path=out_path,
                    timestamps=timestamps,
                    sensor_ids=sensor_ids,
                    sensor_idx=sensor_idx,
                    sl=sl,
                    leak_noisy=leak_noisy,
                    leak_gt=leak_gt,
                    baseline_gt=baseline_gt,
                    old_pred=old_pred,
                    new_pred=new_pred,
                    title=f"scene={scene_uid} pipe={pipe_id} bucket={bucket} t={timestamps[int(t)]} q={q:.3f} m3/h window={row['window_len']}",
                )
                plot_count += 1

        if (not args.no_plots) and local_scene_idx < int(args.plot_scene_count):
            active = np.asarray(meta["active_idx"], dtype=np.int64)
            if active.size > 0:
                long_sl = slice(max(int(args.l_pred), int(active[0])), int(active[-1]) + 1)
            else:
                long_sl = slice(int(args.l_pred), len(timestamps))
            sensor_idx = select_top_sensors_by_oracle(
                leak_gt=leak_gt,
                baseline_gt=baseline_gt,
                sl=long_sl,
                sensor_ids=sensor_ids,
                k=args.num_plot_sensors,
            )
            safe_uid = scene_uid.replace(os.sep, "_").replace(":", "_")
            out_path = fig_dir / "long" / f"scene{local_scene_idx:04d}_{safe_uid}.png"
            plot_long_trend(
                out_path=out_path,
                timestamps=timestamps,
                sensor_ids=sensor_ids,
                sensor_idx=sensor_idx,
                leak_noisy=leak_noisy,
                baseline_gt=baseline_gt,
                old_pred=old_pred,
                new_pred=new_pred,
                title=f"long trend scene={scene_uid} pipe={pipe_id}",
                stride=args.long_plot_stride,
            )

    df = pd.DataFrame(metrics_rows)
    metrics_path = out_dir / "metrics.csv"
    df.to_csv(metrics_path, index=False)

    # Per-pipe diagnostics. These are useful when global residual metrics look
    # good but Detector localization degrades, because a small subset of pipes
    # with poor predictor residuals can dominate localization failures.
    pipe_summary = build_group_summary(df, ["pipe_id"]) if len(df) > 0 and "pipe_id" in df.columns else pd.DataFrame()
    pipe_summary_path = out_dir / "pipe_summary.csv"
    pipe_summary.to_csv(pipe_summary_path, index=False)

    pipe_bucket_summary = (
        build_group_summary(df, ["pipe_id", "bucket"])
        if len(df) > 0 and "pipe_id" in df.columns and "bucket" in df.columns
        else pd.DataFrame()
    )
    pipe_bucket_summary_path = out_dir / "pipe_bucket_summary.csv"
    pipe_bucket_summary.to_csv(pipe_bucket_summary_path, index=False)

    pipe_severity_summary = (
        build_group_summary(df, ["pipe_id", "severity_bin"])
        if len(df) > 0 and "pipe_id" in df.columns and "severity_bin" in df.columns
        else pd.DataFrame()
    )
    pipe_severity_summary_path = out_dir / "pipe_severity_summary.csv"
    pipe_severity_summary.to_csv(pipe_severity_summary_path, index=False)

    summary = summarize_metrics(df) if len(df) > 0 else {"num_windows": 0}
    if len(pipe_summary) > 0:
        summary["pipe_summary_files"] = {
            "pipe_summary": str(pipe_summary_path),
            "pipe_bucket_summary": str(pipe_bucket_summary_path),
            "pipe_severity_summary": str(pipe_severity_summary_path),
        }
        # Record a few likely-problematic pipes directly in summary.json for a quick glance.
        problem_cols = [
            c for c in [
                "pipe_id",
                "n_windows",
                "new_res_mae_to_oracle_mean",
                "new_res_cosine_to_oracle_mean",
                "new_res_norm_ratio_to_oracle_mean",
                "new_better_rate_res_mae_to_oracle",
                "new_false_res_mae_weak_oracle_mean",
                "new_res_mae_to_oracle_strong_mean",
                "new_res_cosine_to_oracle_strong_mean",
            ] if c in pipe_summary.columns
        ]
        summary["worst_pipes_by_new_cosine"] = pipe_summary.nsmallest(20, "new_res_cosine_to_oracle_mean")[problem_cols].to_dict(orient="records") if "new_res_cosine_to_oracle_mean" in pipe_summary.columns else []
        summary["worst_pipes_by_new_mae"] = pipe_summary.nlargest(20, "new_res_mae_to_oracle_mean")[problem_cols].to_dict(orient="records") if "new_res_mae_to_oracle_mean" in pipe_summary.columns else []
    summary.update(
        {
            "args": vars(args),
            "num_selected_scenes": int(len(corpus.scene_ids)),
            "old_predictor": {
                "path": str(args.old_predictor_ckpt),
                "is_adaptive": bool(old_runtime.get("is_adaptive", False)),
                "arch": old_runtime.get("arch", "adaptive"),
            },
            "new_predictor": {
                "path": str(args.new_predictor_ckpt),
                "is_adaptive": bool(new_runtime.get("is_adaptive", False)),
                "anchor_k": new_runtime.get("anchor_k", None),
                "use_topology_bias": new_runtime.get("use_topology_bias", None),
            },
        }
    )
    json_dump(summary, out_dir / "summary.json")

    if not args.quiet:
        print(f"{now()} metrics saved to {metrics_path}")
        print(f"{now()} pipe summary saved to {pipe_summary_path}")
        print(f"{now()} pipe-bucket summary saved to {pipe_bucket_summary_path}")
        print(f"{now()} pipe-severity summary saved to {pipe_severity_summary_path}")
        print(f"{now()} summary saved to {out_dir / 'summary.json'}")
        if len(pipe_summary) > 0 and "new_res_cosine_to_oracle_mean" in pipe_summary.columns:
            print("\nWorst pipes by new_res_cosine_to_oracle_mean:")
            show_cols = [c for c in [
                "pipe_id", "n_windows", "new_res_cosine_to_oracle_mean",
                "new_res_mae_to_oracle_mean", "new_res_norm_ratio_to_oracle_mean",
                "new_better_rate_res_mae_to_oracle",
            ] if c in pipe_summary.columns]
            print(pipe_summary.nsmallest(min(10, len(pipe_summary)), "new_res_cosine_to_oracle_mean")[show_cols].to_string(index=False))
        if len(df) > 0:
            key_cols = [
                "old_pred_mae_to_baseline",
                "new_pred_mae_to_baseline",
                "old_res_mae_to_oracle",
                "new_res_mae_to_oracle",
                "old_res_cosine_to_oracle",
                "new_res_cosine_to_oracle",
                "old_res_norm_ratio_to_oracle",
                "new_res_norm_ratio_to_oracle",
                "old_false_res_mae_weak_oracle",
                "new_false_res_mae_weak_oracle",
                "delta_false_res_mae_weak_oracle_new_minus_old",
                "old_res_mae_to_oracle_strong",
                "new_res_mae_to_oracle_strong",
                "delta_res_mae_to_oracle_strong_new_minus_old",
            ]
            print("\nKey metric means:")
            for c in key_cols:
                if c in df.columns:
                    print(f"  {c}: {float(df[c].mean()):.6f}")


if __name__ == "__main__":
    main()
