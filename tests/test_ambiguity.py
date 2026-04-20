'''
python -u experiments/test_ambiguity.py \
  --data_root data/simulate/L-TOWN-A/leakage/pair_p395_p42 \
  --group_mode unmatched \
  --num_groups 200 --train_groups 36 --val_groups 50 --test_groups 100 \
  --offset_strategy random --samples_per_group 50 \
  --feature_mode point --seed 101
'''
from __future__ import annotations
import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.predictor import NormalPredictorGRU, NormalPredictorTCN
from models.datasets import SensorStandardizer, make_time_features

@dataclass
class Sample:
    scenario_id: str
    group_id: int
    member: str
    pipe_id: str
    label: int
    feature: np.ndarray
    timestamp: pd.Timestamp


# -----------------------------
# Utilities
# -----------------------------
def load_sensor_frame(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "datetime" not in df.columns:
        raise ValueError(f"CSV missing datetime column: {csv_path}")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")
    return df.astype(float)


def load_predictor(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "tcn")
    sensor_ids = ckpt["sensor_ids"]
    S = len(sensor_ids)
    if arch == "gru":
        model = NormalPredictorGRU(num_sensors=S, time_dim=9)
    else:
        model = NormalPredictorTCN(num_sensors=S, time_dim=9)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def parse_manifest(manifest_path: Path) -> Dict[int, Dict[str, dict]]:
    rows: List[dict] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    grouped: Dict[int, Dict[str, dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        if r.get("kind") != "pair_probe":
            continue
        gid = int(r["group_id"])
        grouped.setdefault(gid, {})[r["member"]] = r
    return grouped


def split_group_ids(
    all_group_ids: List[int],
    train_candidate_ids: List[int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    train_groups: Optional[int] = None,
    val_groups: Optional[int] = None,
    test_groups: Optional[int] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Legacy split logic with a dedicated training candidate pool.

    - val/test are always sampled from `all_group_ids`
    - train is always sampled from the remaining groups that also belong to `train_candidate_ids`
    - if train_groups == -1, train uses all remaining train-candidate groups
    """
    gids = sorted(set(all_group_ids))
    train_pool = set(int(g) for g in train_candidate_ids)
    rng = np.random.default_rng(seed)
    gids = list(gids)
    rng.shuffle(gids)
    n = len(gids)

    explicit_mode = (train_groups is not None) or (val_groups is not None) or (test_groups is not None)

    if explicit_mode:
        vg = 0 if val_groups is None else int(val_groups)
        sg = 0 if test_groups is None else int(test_groups)
        tg = None if train_groups is None else int(train_groups)

        if vg < 0 or sg < 0:
            raise ValueError("val_groups and test_groups must be >= 0")
        if vg + sg > n:
            raise ValueError(
                f"val_groups + test_groups exceeds total groups={n}: got {vg}+{sg}"
            )

        val_ids = gids[:vg]
        test_ids = gids[vg:vg + sg]
        remaining = gids[vg + sg:]
        remaining_train = [g for g in remaining if g in train_pool]

        if tg == -1:
            train_ids = remaining_train
        else:
            if tg is None:
                train_ids = remaining_train
            else:
                if tg < 0:
                    raise ValueError("train_groups must be >= 0 or -1")
                if tg > len(remaining_train):
                    raise ValueError(
                        f"Requested train_groups={tg}, but only {len(remaining_train)} "
                        f"eligible groups remain after reserving val/test."
                    )
                train_ids = remaining_train[:tg]
        return train_ids, val_ids, test_ids

    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Require 0 < train_ratio < 1, 0 <= val_ratio < 1, and train_ratio + val_ratio < 1")

    n_val = int(round(n * val_ratio))
    n_test = max(1, n - int(round(n * train_ratio)) - n_val)
    if n_val + n_test > n:
        n_test = max(1, n - n_val)

    val_ids = gids[:n_val]
    test_ids = gids[n_val:n_val + n_test]
    remaining = gids[n_val + n_test:]
    remaining_train = [g for g in remaining if g in train_pool]
    train_ids = remaining_train
    if len(train_ids) == 0:
        raise ValueError("No train groups remain after applying train candidate filter.")
    return train_ids, val_ids, test_ids


def split_group_ids_multi_pool(
    all_group_ids: List[int],
    train_candidate_ids: List[int],
    val_candidate_ids: List[int],
    test_candidate_ids: List[int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    train_groups: Optional[int] = None,
    val_groups: Optional[int] = None,
    test_groups: Optional[int] = None,
    use_all_available_if_insufficient: bool = False,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split logic with independently filtered candidate pools for train/val/test.

    Pools may overlap; the actual sampled splits are forced to be disjoint by
    sampling val first, then test, then train from the remaining eligible ids.
    """
    gids = sorted(set(int(g) for g in all_group_ids))
    train_pool = set(int(g) for g in train_candidate_ids)
    val_pool = set(int(g) for g in val_candidate_ids)
    test_pool = set(int(g) for g in test_candidate_ids)

    rng = np.random.default_rng(seed)
    shuffled = list(gids)
    rng.shuffle(shuffled)
    n = len(shuffled)

    explicit_mode = (train_groups is not None) or (val_groups is not None) or (test_groups is not None)

    def _take(pool: set[int], forbidden: set[int], k: int, name: str) -> List[int]:
        cand = [g for g in shuffled if g in pool and g not in forbidden]
        if k > len(cand):
            if not use_all_available_if_insufficient:
                raise ValueError(
                    f"Requested {name}_groups={k}, but only {len(cand)} eligible groups remain "
                    f"after applying pool filters and disjointness constraints."
                )
            print(
                f"[Warn] Requested {name}_groups={k}, but only {len(cand)} eligible groups remain "
                f"after applying pool filters and disjointness constraints. "
                f"Falling back to use all available groups: {name}_groups={len(cand)}."
            )
            return cand
        return cand[:k]

    if explicit_mode:
        vg = 0 if val_groups is None else int(val_groups)
        sg = 0 if test_groups is None else int(test_groups)
        tg = None if train_groups is None else int(train_groups)

        if vg < 0 or sg < 0:
            raise ValueError("val_groups and test_groups must be >= 0")

        forbidden: set[int] = set()

        # In fallback mode, reserve groups with priority train -> test -> val.
        # This avoids val consuming nearly all overlapping low/high candidate pools
        # before train/test get any groups.
        if use_all_available_if_insufficient:
            remaining_train = [g for g in shuffled if g in train_pool and g not in forbidden]
            if tg == -1 or tg is None:
                train_ids = remaining_train
            else:
                if tg < 0:
                    raise ValueError("train_groups must be >= 0 or -1")
                if tg > len(remaining_train):
                    print(
                        f"[Warn] Requested train_groups={tg}, but only {len(remaining_train)} eligible groups remain "
                        f"before reserving test/val. Falling back to use all available groups: "
                        f"train_groups={len(remaining_train)}."
                    )
                    train_ids = remaining_train
                else:
                    train_ids = remaining_train[:tg]
            forbidden.update(train_ids)

            test_ids = _take(test_pool, forbidden, sg, "test")
            forbidden.update(test_ids)

            val_ids = _take(val_pool, forbidden, vg, "val")
            forbidden.update(val_ids)
        else:
            val_ids = _take(val_pool, forbidden, vg, "val")
            forbidden.update(val_ids)

            test_ids = _take(test_pool, forbidden, sg, "test")
            forbidden.update(test_ids)

            remaining_train = [g for g in shuffled if g in train_pool and g not in forbidden]
            if tg == -1 or tg is None:
                train_ids = remaining_train
            else:
                if tg < 0:
                    raise ValueError("train_groups must be >= 0 or -1")
                if tg > len(remaining_train):
                    raise ValueError(
                        f"Requested train_groups={tg}, but only {len(remaining_train)} eligible groups remain "
                        f"after reserving val/test."
                    )
                train_ids = remaining_train[:tg]

        if len(train_ids) == 0:
            raise ValueError("No train groups remain after applying split-specific candidate filters.")
        if sg > 0 and len(test_ids) == 0:
            raise ValueError(
                "No test groups remain after applying split-specific candidate filters. "
                "Loosen test flow limits, reduce train/test/val group counts, or disable disjoint split-specific pools."
            )
        return train_ids, val_ids, test_ids

    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Require 0 < train_ratio < 1, 0 <= val_ratio < 1, and train_ratio + val_ratio < 1")

    n_val = int(round(n * val_ratio))
    n_test = max(1, n - int(round(n * train_ratio)) - n_val)
    if n_val + n_test > n:
        n_test = max(1, n - n_val)

    forbidden: set[int] = set()
    val_ids = _take(val_pool, forbidden, n_val, "val")
    forbidden.update(val_ids)

    test_ids = _take(test_pool, forbidden, n_test, "test")
    forbidden.update(test_ids)

    train_ids = [g for g in shuffled if g in train_pool and g not in forbidden]
    if len(train_ids) == 0:
        raise ValueError("No train groups remain after applying split-specific candidate filters.")
    return train_ids, val_ids, test_ids


def safe_metric_dict(y_true: np.ndarray, y_pred: np.ndarray, scores: Optional[np.ndarray] = None) -> Dict[str, float]:
    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    uniq_true = np.unique(y_true)
    uniq_pred = np.unique(y_pred)

    # avoid the single-label confusion-matrix warning
    if uniq_true.size >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    else:
        out["balanced_accuracy"] = float("nan")
        out["f1"] = float("nan")

    if scores is not None and uniq_true.size >= 2:
        try:
            if scores.ndim == 1:
                out["auc"] = float(roc_auc_score(y_true, scores))
        except Exception:
            pass
    return out


def eval_classifier(clf: Pipeline, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    y_pred = clf.predict(X)
    scores = None
    try:
        scores = clf.decision_function(X)
    except Exception:
        pass
    return safe_metric_dict(y, y_pred, scores=scores)


def fit_one_svm(X_train: np.ndarray, y_train: np.ndarray, kernel: str, C: float, gamma: str) -> Pipeline:
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel=kernel, C=C, gamma=gamma, probability=False, class_weight=None)),
    ])
    clf.fit(X_train, y_train)
    return clf


def print_metrics(tag: str, metrics: Dict[str, float]) -> None:
    items = []
    for k, v in metrics.items():
        if isinstance(v, float) and np.isnan(v):
            items.append(f"{k}=nan")
        else:
            items.append(f"{k}={v:.4f}")
    print(f"[{tag}] " + "  ".join(items))


def diagnose_binary_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    tag: str = "diag",
    grid_size: int = 201,
) -> None:
    """
    Lightweight score-threshold diagnostic for binary classification.

    Intended to answer: is poor hard classification mainly caused by threshold/
    score-scale mismatch, while ranking remains good?
    """
    y_true = np.asarray(y_true).astype(np.int64)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if y_true.shape[0] != scores.shape[0]:
        raise ValueError("y_true and scores must have the same length")
    uniq = np.unique(y_true)
    if uniq.size < 2:
        print(f"[{tag}] skipped: y_true has <2 classes")
        return

    def _fmt(x: float) -> str:
        return "nan" if np.isnan(x) else f"{x:.4f}"

    def _metrics_at(thr: float) -> Dict[str, float]:
        y_pred = (scores >= thr).astype(np.int64)
        return safe_metric_dict(y_true, y_pred, scores=scores)

    def _quantiles(arr: np.ndarray) -> str:
        qs = np.percentile(arr, [5, 25, 50, 75, 95]) if arr.size > 0 else [np.nan] * 5
        return "q05/q25/q50/q75/q95=" + "/".join(_fmt(float(x)) for x in qs)

    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    default_thr = 0.0
    m0 = _metrics_at(default_thr)

    lo, hi = float(np.min(scores)), float(np.max(scores))
    if lo == hi:
        thr_grid = np.array([lo], dtype=float)
    else:
        thr_grid = np.linspace(lo, hi, int(max(3, grid_size)), dtype=float)
        thr_grid = np.unique(np.concatenate(([default_thr], thr_grid)))

    best_acc = (-1.0, default_thr, m0)
    best_bacc = (-1.0, default_thr, m0)
    best_f1 = (-1.0, default_thr, m0)

    for thr in thr_grid:
        m = _metrics_at(float(thr))
        acc = m.get("accuracy", np.nan)
        bacc = m.get("balanced_accuracy", np.nan)
        f1 = m.get("f1", np.nan)
        if not np.isnan(acc) and acc > best_acc[0]:
            best_acc = (acc, float(thr), m)
        if not np.isnan(bacc) and bacc > best_bacc[0]:
            best_bacc = (bacc, float(thr), m)
        if not np.isnan(f1) and f1 > best_f1[0]:
            best_f1 = (f1, float(thr), m)

    sep = float(np.mean(pos) - np.mean(neg))
    print(f"[{tag}] n={len(scores)}  pos={len(pos)}  neg={len(neg)}  auc={_fmt(float(roc_auc_score(y_true, scores)))}")
    print(f"[{tag}] score_range=[{_fmt(lo)}, {_fmt(hi)}]  mean_pos={_fmt(float(np.mean(pos)))}  mean_neg={_fmt(float(np.mean(neg)))}  mean_gap={_fmt(sep)}")
    print(f"[{tag}] pos_{_quantiles(pos)}")
    print(f"[{tag}] neg_{_quantiles(neg)}")
    print(f"[{tag}] thr=0.0000  acc={_fmt(m0.get('accuracy', np.nan))}  bacc={_fmt(m0.get('balanced_accuracy', np.nan))}  f1={_fmt(m0.get('f1', np.nan))}")
    print(f"[{tag}] best_acc_thr={_fmt(best_acc[1])}  acc={_fmt(best_acc[2].get('accuracy', np.nan))}  bacc={_fmt(best_acc[2].get('balanced_accuracy', np.nan))}  f1={_fmt(best_acc[2].get('f1', np.nan))}")
    print(f"[{tag}] best_bacc_thr={_fmt(best_bacc[1])}  acc={_fmt(best_bacc[2].get('accuracy', np.nan))}  bacc={_fmt(best_bacc[2].get('balanced_accuracy', np.nan))}  f1={_fmt(best_bacc[2].get('f1', np.nan))}")
    print(f"[{tag}] best_f1_thr={_fmt(best_f1[1])}  acc={_fmt(best_f1[2].get('accuracy', np.nan))}  bacc={_fmt(best_f1[2].get('balanced_accuracy', np.nan))}  f1={_fmt(best_f1[2].get('f1', np.nan))}")


# -----------------------------
# Stratification helpers
# -----------------------------
def read_member_flow_stat(row: dict, flow_stat: str) -> float:
    flow_csv = row.get("leak_flow_m3h_csv", None)
    pipe_id = str(row.get("pipe_id", ""))
    if flow_csv is None:
        raise ValueError(f"Missing leak_flow_m3h_csv in scenario_id={row.get('scenario_id')}")
    df_q = pd.read_csv(flow_csv)
    if "datetime" in df_q.columns:
        df_q = df_q.drop(columns=["datetime"])
    if pipe_id not in df_q.columns:
        raise ValueError(f"pipe_id={pipe_id} not found in leak_flow_m3h_csv={flow_csv}")
    q = df_q[pipe_id].to_numpy(dtype=float)
    active = q[q > 1e-12]
    if active.size == 0:
        return 0.0
    flow_stat = str(flow_stat).lower()
    if flow_stat == "first_active":
        return float(active[0])
    if flow_stat == "max_active":
        return float(np.max(active))
    if flow_stat == "mean_active":
        return float(np.mean(active))
    raise ValueError(f"Unknown flow_stat={flow_stat}")


def get_group_tier(group: Dict[str, dict]) -> int:
    tiers = []
    for member_name in ("pipe_a", "pipe_b"):
        if member_name in group:
            t = group[member_name].get("tier", None)
            if t is not None:
                tiers.append(int(t))
    if len(tiers) == 0:
        raise ValueError("No tier found in group")
    if len(set(tiers)) > 1:
        raise ValueError(f"Inconsistent tier within group: {tiers}")
    return tiers[0]


def get_group_flow(group: Dict[str, dict], flow_stat: str, flow_reduce: str) -> float:
    vals = []
    for member_name in ("pipe_a", "pipe_b"):
        if member_name in group:
            vals.append(read_member_flow_stat(group[member_name], flow_stat))
    if len(vals) == 0:
        raise ValueError("No leak members found for group flow calculation")
    arr = np.asarray(vals, dtype=float)
    flow_reduce = str(flow_reduce).lower()
    if flow_reduce == "mean":
        return float(np.mean(arr))
    if flow_reduce == "min":
        return float(np.min(arr))
    if flow_reduce == "max":
        return float(np.max(arr))
    raise ValueError(f"Unknown flow_reduce={flow_reduce}")


def filter_group_ids_by_strata(
    grouped: Dict[int, Dict[str, dict]],
    group_ids: List[int],
    tier_values: Optional[List[int]],
    flow_stat: str,
    flow_reduce: str,
    flow_min: Optional[float],
    flow_max: Optional[float],
) -> Tuple[List[int], Dict[int, Dict[str, float]]]:
    selected: List[int] = []
    meta: Dict[int, Dict[str, float]] = {}
    tier_set = None if tier_values is None or len(tier_values) == 0 else set(int(x) for x in tier_values)

    for gid in sorted(group_ids):
        group = grouped[gid]
        tier = get_group_tier(group)
        flow_val = get_group_flow(group, flow_stat=flow_stat, flow_reduce=flow_reduce)
        meta[gid] = {"tier": float(tier), "flow": float(flow_val)}

        ok = True
        if tier_set is not None and int(tier) not in tier_set:
            ok = False
        if flow_min is not None and float(flow_val) < float(flow_min):
            ok = False
        if flow_max is not None and float(flow_val) > float(flow_max):
            ok = False

        if ok:
            selected.append(gid)

    return selected, meta


# -----------------------------
# Feature construction helpers
# -----------------------------
def get_candidate_timestamps(
    df_l: pd.DataFrame,
    pre: pd.Timedelta,
    *,
    offset_strategy: str,
    fixed_offset: pd.Timedelta,
    samples_per_group: int,
    rng: np.random.Generator,
    nearest_ok: bool,
    use_pred: bool,
    pred_l: int,
    feature_mode: str,
    window_steps: int,
) -> List[pd.Timestamp]:
    start_ts = pd.Timestamp(df_l.index[0])

    if feature_mode == "point":
        hist_needed = pred_l if use_pred else 0
        residual_steps = 1
    elif feature_mode == "window":
        hist_needed = pred_l if use_pred else 0
        residual_steps = int(window_steps)
    else:
        raise ValueError(f"Unknown feature_mode={feature_mode}")

    min_index = max(hist_needed, residual_steps - 1)

    if offset_strategy == "fixed":
        target_ts = start_ts + pre + fixed_offset
        if target_ts in df_l.index:
            return [target_ts]
        if not nearest_ok:
            raise KeyError(f"Timestamp {target_ts} not found and nearest_ok=False")
        pos = int(np.argmin(np.abs((df_l.index - target_ts).asi8)))
        ts = pd.Timestamp(df_l.index[pos])
        if df_l.index.get_loc(ts) < min_index:
            raise ValueError(f"Chosen fixed offset leads to insufficient history at ts={ts}")
        return [ts]

    pos_start = int(np.searchsorted(df_l.index.values.astype("datetime64[ns]"), (start_ts + pre).to_datetime64()))
    valid_positions = np.arange(max(pos_start, min_index), len(df_l), dtype=np.int64)
    if valid_positions.size == 0:
        raise ValueError("No valid timestamps available for random sampling")

    if samples_per_group < 0 or samples_per_group >= valid_positions.size:
        chosen = valid_positions
    else:
        chosen = np.sort(rng.choice(valid_positions, size=int(samples_per_group), replace=False))

    return [pd.Timestamp(df_l.index[int(p)]) for p in chosen.tolist()]


def build_feature_at_timestamp(
    *,
    df_l: pd.DataFrame,
    df_n: pd.DataFrame,
    ts: pd.Timestamp,
    use_pred: bool,
    pred_l: Optional[int],
    predictor: Optional[nn.Module],
    device: Optional[torch.device],
    stdzr: Optional[SensorStandardizer],
    feature_mode: str,
    window_steps: int,
) -> np.ndarray:
    if feature_mode == "point":
        leak_pos = int(df_l.index.get_loc(ts))
        if use_pred:
            if pred_l is None or predictor is None or device is None or stdzr is None:
                raise ValueError("Predictor branch requires pred_l / predictor / device / stdzr")
            if leak_pos < pred_l:
                raise ValueError(f"Not enough predictor history at ts={ts}: need {pred_l}, have {leak_pos}")
            df_window = df_l.iloc[leak_pos - pred_l:leak_pos]
            x_window = stdzr.transform(df_window.to_numpy(dtype=np.float32))
            tf_window = make_time_features(df_window.index)
            x_window = torch.from_numpy(x_window).unsqueeze(0).to(device)
            tf_window = torch.from_numpy(tf_window).unsqueeze(0).to(device)
            with torch.inference_mode():
                y_hat = predictor(x_window, tf_window).squeeze(0).detach().cpu().numpy()
            y_hat = y_hat * stdzr.std + stdzr.mean
            x_leak = df_l.loc[ts].to_numpy(dtype=float)
            feat = x_leak - y_hat
        else:
            x_leak = df_l.loc[ts].to_numpy(dtype=float)
            x_noleak = df_n.loc[ts].to_numpy(dtype=float)
            feat = x_leak - x_noleak
        return feat.astype(np.float32)

    if feature_mode == "window":
        leak_pos = int(df_l.index.get_loc(ts))
        residual_steps = int(window_steps)
        if leak_pos < residual_steps - 1:
            raise ValueError(f"Not enough residual window at ts={ts}: need {residual_steps}, have {leak_pos + 1}")

        sl = slice(leak_pos - residual_steps + 1, leak_pos + 1)
        x_leak_seq = df_l.iloc[sl].to_numpy(dtype=float)

        if use_pred:
            if pred_l is None or predictor is None or device is None or stdzr is None:
                raise ValueError("Predictor branch requires pred_l / predictor / device / stdzr")
            seg_len = pred_l + residual_steps
            if leak_pos < seg_len - 1:
                raise ValueError(f"Not enough predictor+residual window at ts={ts}: need {seg_len}, have {leak_pos + 1}")

            seg = df_l.iloc[leak_pos - seg_len + 1: leak_pos + 1]
            x_seg = stdzr.transform(seg.to_numpy(dtype=np.float32))
            tf_seg = make_time_features(seg.index).astype(np.float32)

            xs, xt, targets = [], [], []
            for kk in range(residual_steps):
                k = pred_l + kk
                xs.append(x_seg[k - pred_l:k, :])
                xt.append(tf_seg[k - pred_l:k, :])
                targets.append(x_seg[k, :])

            X = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            Tfeat = torch.from_numpy(np.stack(xt, axis=0)).to(device)
            with torch.inference_mode():
                y_hat = predictor(X, Tfeat)
                if y_hat.ndim == 3:
                    y_hat = y_hat[:, -1, :]
                y_hat = y_hat.detach().cpu().numpy()
            targets = np.stack(targets, axis=0)
            residual = targets - y_hat
            feat = residual.reshape(-1)
        else:
            x_n_seq = df_n.iloc[sl].to_numpy(dtype=float)
            feat = (x_leak_seq - x_n_seq).reshape(-1)

        return feat.astype(np.float32)

    raise ValueError(f"Unknown feature_mode={feature_mode}")


# -----------------------------
# Sample builders for matched / unmatched-like
# -----------------------------
def build_samples_matched(
    grouped: Dict[int, Dict[str, dict]],
    selected_group_ids: List[int],
    *,
    use_noisy: bool,
    nearest_ok: bool,
    use_pred: bool,
    pred_l: Optional[int],
    predictor: Optional[nn.Module],
    device: Optional[torch.device],
    stdzr: Optional[SensorStandardizer],
    offset_strategy: str,
    fixed_offset: pd.Timedelta,
    samples_per_group: int,
    feature_mode: str,
    window_steps: int,
    seed: int,
) -> List[Sample]:
    csv_key = "sensors_csv" if use_noisy else "sensors_gt_csv"
    samples: List[Sample] = []
    ref_sensors: Optional[List[str]] = None
    rng = np.random.default_rng(seed)

    for gid in sorted(selected_group_ids):
        members = grouped[gid]
        required = {"no_leak", "pipe_a", "pipe_b"}
        if set(members.keys()) != required:
            raise ValueError(f"group_id={gid} incomplete group: have {set(members.keys())}")

        r_n = members["no_leak"]
        r_a = members["pipe_a"]
        r_b = members["pipe_b"]

        df_n = load_sensor_frame(Path(r_n[csv_key]))
        if ref_sensors is None:
            ref_sensors = list(df_n.columns)
        elif ref_sensors != list(df_n.columns):
            raise ValueError(f"Sensor mismatch in no_leak group {gid}")

        pre = pd.to_timedelta(r_a["pre"])
        df_a = load_sensor_frame(Path(r_a[csv_key]))
        df_b = load_sensor_frame(Path(r_b[csv_key]))
        if list(df_a.columns) != ref_sensors or list(df_b.columns) != ref_sensors:
            raise ValueError(f"Sensor mismatch in leak scenes of group {gid}")

        ts_list = get_candidate_timestamps(
            df_a, pre,
            offset_strategy=offset_strategy,
            fixed_offset=fixed_offset,
            samples_per_group=samples_per_group,
            rng=rng,
            nearest_ok=nearest_ok,
            use_pred=use_pred,
            pred_l=pred_l or 0,
            feature_mode=feature_mode,
            window_steps=window_steps,
        )

        for ts in ts_list:
            feat_a = build_feature_at_timestamp(
                df_l=df_a, df_n=df_n, ts=ts,
                use_pred=use_pred, pred_l=pred_l,
                predictor=predictor, device=device, stdzr=stdzr,
                feature_mode=feature_mode, window_steps=window_steps,
            )
            feat_b = build_feature_at_timestamp(
                df_l=df_b, df_n=df_n, ts=ts,
                use_pred=use_pred, pred_l=pred_l,
                predictor=predictor, device=device, stdzr=stdzr,
                feature_mode=feature_mode, window_steps=window_steps,
            )
            samples.append(Sample(r_a["scenario_id"], gid, "pipe_a", r_a["pipe_id"], 0, feat_a, ts))
            samples.append(Sample(r_b["scenario_id"], gid, "pipe_b", r_b["pipe_id"], 1, feat_b, ts))

    return samples


def assign_unmatched_members(group_ids: List[int], seed: int) -> Dict[int, str]:
    gids = sorted(group_ids)
    rng = np.random.default_rng(seed)
    gids = list(gids)
    rng.shuffle(gids)
    out: Dict[int, str] = {}
    half = len(gids) // 2
    for i, gid in enumerate(gids):
        out[gid] = "pipe_a" if i < half else "pipe_b"
    return out


def build_samples_unmatched(
    grouped: Dict[int, Dict[str, dict]],
    selected_group_ids: List[int],
    *,
    use_noisy: bool,
    nearest_ok: bool,
    use_pred: bool,
    pred_l: Optional[int],
    predictor: Optional[nn.Module],
    device: Optional[torch.device],
    stdzr: Optional[SensorStandardizer],
    offset_strategy: str,
    fixed_offset: pd.Timedelta,
    samples_per_group: int,
    feature_mode: str,
    window_steps: int,
    seed: int,
) -> List[Sample]:
    csv_key = "sensors_csv" if use_noisy else "sensors_gt_csv"
    samples: List[Sample] = []
    ref_sensors: Optional[List[str]] = None
    rng = np.random.default_rng(seed)
    chosen_member = assign_unmatched_members(selected_group_ids, seed + 999)

    for gid in sorted(selected_group_ids):
        members = grouped[gid]
        required = {"no_leak", "pipe_a", "pipe_b"}
        if set(members.keys()) != required:
            raise ValueError(f"group_id={gid} incomplete group: have {set(members.keys())}")

        member_name = chosen_member[gid]
        row = members[member_name]
        row_n = members["no_leak"]

        df_n = load_sensor_frame(Path(row_n[csv_key]))
        if ref_sensors is None:
            ref_sensors = list(df_n.columns)
        elif ref_sensors != list(df_n.columns):
            raise ValueError(f"Sensor mismatch in no_leak group {gid}")

        df_l = load_sensor_frame(Path(row[csv_key]))
        if list(df_l.columns) != ref_sensors:
            raise ValueError(f"Sensor mismatch in {row['scenario_id']}")

        pre = pd.to_timedelta(row["pre"])
        ts_list = get_candidate_timestamps(
            df_l, pre,
            offset_strategy=offset_strategy,
            fixed_offset=fixed_offset,
            samples_per_group=samples_per_group,
            rng=rng,
            nearest_ok=nearest_ok,
            use_pred=use_pred,
            pred_l=pred_l or 0,
            feature_mode=feature_mode,
            window_steps=window_steps,
        )

        label = 0 if member_name == "pipe_a" else 1
        for ts in ts_list:
            feat = build_feature_at_timestamp(
                df_l=df_l, df_n=df_n, ts=ts,
                use_pred=use_pred, pred_l=pred_l,
                predictor=predictor, device=device, stdzr=stdzr,
                feature_mode=feature_mode, window_steps=window_steps,
            )
            samples.append(Sample(row["scenario_id"], gid, member_name, row["pipe_id"], label, feat, ts))

    return samples


def stack_samples(samples: List[Sample]) -> Tuple[np.ndarray, np.ndarray]:
    if len(samples) == 0:
        raise ValueError("No samples available to stack")
    X = np.stack([s.feature for s in samples], axis=0)
    y = np.asarray([s.label for s in samples], dtype=np.int64)
    return X, y


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Diagnostic pair-probe script with matched/unmatched, explicit group counts, and tier/flow stratification."
    )
    ap.add_argument("--data_root", type=str, required=True, help="pair probe dataset root containing manifest.jsonl")

    # residual / feature source
    ap.add_argument("--use_clean", action="store_true", default=False, help="use sensors_gt_csv instead of sensors_csv")
    ap.add_argument("--use_pred", action="store_true", default=False)
    ap.add_argument("--pred_l", type=int, default=None)
    ap.add_argument("--pred_ckpt_path", type=str, default=None)

    # diagnostic factors
    ap.add_argument("--group_mode", type=str, default="matched", choices=["matched", "unmatched"])
    ap.add_argument("--num_groups", type=int, default=-1, help="number of groups to use; -1 means all")
    ap.add_argument("--samples_per_group", type=int, default=1, help="for random strategy: samples per group; for fixed strategy ignored")
    ap.add_argument("--offset_strategy", type=str, default="fixed", choices=["fixed", "random"])
    ap.add_argument("--offset", type=str, default="2h", help="used when offset_strategy=fixed")
    ap.add_argument("--nearest_ok", action="store_true", default=False)

    # feature form
    ap.add_argument("--feature_mode", type=str, default="point", choices=["point", "window"])
    ap.add_argument("--window_steps", type=int, default=36)

    # explicit split or ratios
    ap.add_argument("--train_groups", type=int, default=None, help="explicit train group count; use -1 to consume all remaining eligible train groups")
    ap.add_argument("--val_groups", type=int, default=None, help="explicit validation group count")
    ap.add_argument("--test_groups", type=int, default=None, help="explicit test group count")
    ap.add_argument("--train_ratio", type=float, default=0.6)
    ap.add_argument("--val_ratio", type=float, default=0.2)

    # stratification
    ap.add_argument("--tier_values", type=int, nargs="*", default=None,
                    help="keep only groups whose tier is in this list, e.g. --tier_values 0 1")
    ap.add_argument("--flow_stat", type=str, default="mean_active", choices=["first_active", "max_active", "mean_active"])
    ap.add_argument("--flow_reduce", type=str, default="mean", choices=["mean", "min", "max"],
                    help="how to reduce pipe_a/pipe_b member flow stats to one group-level flow")
    ap.add_argument("--flow_min", type=float, default=None)
    ap.add_argument("--flow_max", type=float, default=None)
    ap.add_argument("--train_flow_min", type=float, default=None,
                    help="optional train-pool lower flow bound; defaults to legacy --flow_min when unset")
    ap.add_argument("--train_flow_max", type=float, default=None,
                    help="optional train-pool upper flow bound; defaults to legacy --flow_max when unset")
    ap.add_argument("--val_flow_min", type=float, default=None,
                    help="optional validation-pool lower flow bound")
    ap.add_argument("--val_flow_max", type=float, default=None,
                    help="optional validation-pool upper flow bound")
    ap.add_argument("--test_flow_min", type=float, default=None,
                    help="optional test-pool lower flow bound")
    ap.add_argument("--test_flow_max", type=float, default=None,
                    help="optional test-pool upper flow bound")
    ap.add_argument("--val_follow_train", action="store_true", default=False,
                    help="make validation pool follow the train pool bounds unless val-specific bounds are provided")
    ap.add_argument("--use_all_available_if_insufficient", action="store_true", default=False,
                    help="if a split requests more groups than remain after pool filters, warn and use all available groups instead of raising an error")
    ap.add_argument("--print_group_stats", action="store_true", default=False)
    ap.add_argument("--diagnose_scores", action="store_true", default=False,
                    help="print score/threshold diagnostics on the final test split")
    ap.add_argument("--diag_grid_size", type=int, default=201,
                    help="number of thresholds used in score diagnosis")

    # model selection
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kernel", type=str, default="linear", choices=["linear", "rbf"])
    ap.add_argument("--gamma", type=str, default="scale")
    ap.add_argument("--C_list", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])

    args = ap.parse_args()

    data_root = Path(args.data_root)
    manifest_path = data_root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.jsonl not found under {data_root}")

    grouped = parse_manifest(manifest_path)
    all_group_ids = sorted(grouped.keys())
    if len(all_group_ids) == 0:
        raise ValueError("No valid pair_probe groups found.")

    # First choose the overall group pool (used by val/test). Stratification only applies to training candidates.
    rng = np.random.default_rng(args.seed)
    if args.num_groups is not None and int(args.num_groups) > 0:
        if int(args.num_groups) > len(all_group_ids):
            raise ValueError(
                f"Requested num_groups={args.num_groups}, but only {len(all_group_ids)} groups exist."
            )
        chosen = rng.choice(np.asarray(all_group_ids, dtype=np.int64), size=int(args.num_groups), replace=False)
        selected_group_ids = sorted(int(x) for x in chosen.tolist())
    else:
        selected_group_ids = all_group_ids

    # Build metadata for the selected overall pool once; then derive split-specific pools as needed.
    _, group_meta = filter_group_ids_by_strata(
        grouped,
        selected_group_ids,
        tier_values=args.tier_values,
        flow_stat=args.flow_stat,
        flow_reduce=args.flow_reduce,
        flow_min=None,
        flow_max=None,
    )

    train_flow_min = args.train_flow_min if args.train_flow_min is not None else args.flow_min
    train_flow_max = args.train_flow_max if args.train_flow_max is not None else args.flow_max

    use_split_specific_flow_pools = any(v is not None for v in [
        args.train_flow_min, args.train_flow_max,
        args.val_flow_min, args.val_flow_max,
        args.test_flow_min, args.test_flow_max,
    ]) or bool(args.val_follow_train)

    filtered_train_group_ids, _ = filter_group_ids_by_strata(
        grouped,
        selected_group_ids,
        tier_values=args.tier_values,
        flow_stat=args.flow_stat,
        flow_reduce=args.flow_reduce,
        flow_min=train_flow_min,
        flow_max=train_flow_max,
    )
    if len(filtered_train_group_ids) == 0:
        raise ValueError("No groups remain in the training candidate pool after tier/flow filtering.")

    if use_split_specific_flow_pools:
        if args.val_follow_train:
            val_flow_min = args.val_flow_min if args.val_flow_min is not None else train_flow_min
            val_flow_max = args.val_flow_max if args.val_flow_max is not None else train_flow_max
        else:
            val_flow_min = args.val_flow_min
            val_flow_max = args.val_flow_max

        filtered_val_group_ids, _ = filter_group_ids_by_strata(
            grouped,
            selected_group_ids,
            tier_values=args.tier_values,
            flow_stat=args.flow_stat,
            flow_reduce=args.flow_reduce,
            flow_min=val_flow_min,
            flow_max=val_flow_max,
        )
        filtered_test_group_ids, _ = filter_group_ids_by_strata(
            grouped,
            selected_group_ids,
            tier_values=args.tier_values,
            flow_stat=args.flow_stat,
            flow_reduce=args.flow_reduce,
            flow_min=args.test_flow_min,
            flow_max=args.test_flow_max,
        )

        if len(filtered_val_group_ids) == 0 and ((args.val_groups or 0) > 0 or args.val_ratio > 0):
            raise ValueError("No groups remain in the validation candidate pool after split-specific filtering.")
        if len(filtered_test_group_ids) == 0:
            raise ValueError("No groups remain in the test candidate pool after split-specific filtering.")

        train_ids, val_ids, test_ids = split_group_ids_multi_pool(
            selected_group_ids,
            filtered_train_group_ids,
            filtered_val_group_ids,
            filtered_test_group_ids,
            args.train_ratio,
            args.val_ratio,
            args.seed,
            train_groups=args.train_groups,
            val_groups=args.val_groups,
            test_groups=args.test_groups,
            use_all_available_if_insufficient=args.use_all_available_if_insufficient,
        )
    else:
        filtered_val_group_ids = selected_group_ids
        filtered_test_group_ids = selected_group_ids
        train_ids, val_ids, test_ids = split_group_ids(
            selected_group_ids,
            filtered_train_group_ids,
            args.train_ratio,
            args.val_ratio,
            args.seed,
            train_groups=args.train_groups,
            val_groups=args.val_groups,
            test_groups=args.test_groups,
        )

    if args.print_group_stats:
        def _print_pool_stats(tag: str, gids: List[int]) -> None:
            if len(gids) == 0:
                print(f"[group_stats/{tag}] groups=0")
                return
            tiers = [int(group_meta[g]["tier"]) for g in gids]
            flows = [float(group_meta[g]["flow"]) for g in gids]
            print(f"[group_stats/{tag}] groups={len(gids)}  "
                  f"tier_hist={dict(pd.Series(tiers).value_counts().sort_index())}  "
                  f"flow_min={np.min(flows):.6f}  flow_p25={np.percentile(flows,25):.6f}  "
                  f"flow_median={np.median(flows):.6f}  flow_p75={np.percentile(flows,75):.6f}  flow_max={np.max(flows):.6f}")

        _print_pool_stats("all", selected_group_ids)
        _print_pool_stats("train_pool", filtered_train_group_ids)
        _print_pool_stats("val_pool", filtered_val_group_ids)
        _print_pool_stats("test_pool", filtered_test_group_ids)

    use_noisy = not args.use_clean
    predictor = None
    stdzr = None
    device = None
    if args.use_pred:
        if args.pred_l is None or args.pred_ckpt_path is None:
            raise ValueError("--use_pred requires --pred_l and --pred_ckpt_path")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        predictor, pred_ckpt = load_predictor(args.pred_ckpt_path, device)
        std_mean = pred_ckpt.get("standardizer_mean", None)
        std_std = pred_ckpt.get("standardizer_std", None)
        if std_mean is None or std_std is None:
            raise ValueError("Predictor checkpoint missing standardizer_mean / standardizer_std")
        stdzr = SensorStandardizer(
            mean=np.asarray(std_mean, dtype=np.float32),
            std=np.asarray(std_std, dtype=np.float32),
        )

    fixed_offset = pd.to_timedelta(args.offset)
    builder = build_samples_matched if args.group_mode == "matched" else build_samples_unmatched

    train_samples = builder(
        grouped, train_ids,
        use_noisy=use_noisy,
        nearest_ok=args.nearest_ok,
        use_pred=args.use_pred,
        pred_l=args.pred_l,
        predictor=predictor,
        device=device,
        stdzr=stdzr,
        offset_strategy=args.offset_strategy,
        fixed_offset=fixed_offset,
        samples_per_group=args.samples_per_group,
        feature_mode=args.feature_mode,
        window_steps=args.window_steps,
        seed=args.seed + 101,
    )

    val_samples = builder(
        grouped, val_ids,
        use_noisy=use_noisy,
        nearest_ok=args.nearest_ok,
        use_pred=args.use_pred,
        pred_l=args.pred_l,
        predictor=predictor,
        device=device,
        stdzr=stdzr,
        offset_strategy=args.offset_strategy,
        fixed_offset=fixed_offset,
        samples_per_group=args.samples_per_group,
        feature_mode=args.feature_mode,
        window_steps=args.window_steps,
        seed=args.seed + 202,
    )

    test_samples = builder(
        grouped, test_ids,
        use_noisy=use_noisy,
        nearest_ok=args.nearest_ok,
        use_pred=args.use_pred,
        pred_l=args.pred_l,
        predictor=predictor,
        device=device,
        stdzr=stdzr,
        offset_strategy=args.offset_strategy,
        fixed_offset=fixed_offset,
        samples_per_group=args.samples_per_group,
        feature_mode=args.feature_mode,
        window_steps=args.window_steps,
        seed=args.seed + 303,
    )

    X_train, y_train = stack_samples(train_samples)
    has_val = len(val_samples) > 0
    if has_val:
        X_val, y_val = stack_samples(val_samples)
    X_test, y_test = stack_samples(test_samples)

    best_C = None
    best_score = -1.0
    best_clf = None
    val_table = []

    for C in args.C_list:
        clf = fit_one_svm(X_train, y_train, kernel=args.kernel, C=float(C), gamma=args.gamma)
        if has_val:
            val_metrics_tmp = eval_classifier(clf, X_val, y_val)
            score = val_metrics_tmp.get("balanced_accuracy", np.nan)
            score = -1e9 if np.isnan(score) else float(score)
            val_table.append((float(C), val_metrics_tmp))
        else:
            train_metrics_tmp = eval_classifier(clf, X_train, y_train)
            score = train_metrics_tmp.get("balanced_accuracy", np.nan)
            score = -1e9 if np.isnan(score) else float(score)

        if score > best_score:
            best_score = score
            best_C = float(C)
            best_clf = clf

    assert best_clf is not None
    train_metrics = eval_classifier(best_clf, X_train, y_train)
    test_metrics = eval_classifier(best_clf, X_test, y_test)

    print("=== Pair-Probe Diagnostic V2 ===")
    print(f"group_mode={args.group_mode}")
    print(
        f"num_groups_total={len(selected_group_ids)}  "
        f"train/val/test_candidate_groups={len(filtered_train_group_ids)}/{len(filtered_val_group_ids)}/{len(filtered_test_group_ids)}  "
        f"split(train/val/test)={len(train_ids)}/{len(val_ids)}/{len(test_ids)}"
    )
    if args.use_all_available_if_insufficient:
        print(f"[Info] Actual split sizes after fallback handling: train={len(train_ids)}  val={len(val_ids)}  test={len(test_ids)}")
    print(f"offset_strategy={args.offset_strategy}  offset={args.offset}  samples_per_group={args.samples_per_group}")
    print(f"feature_mode={args.feature_mode}" + (f"  window_steps={args.window_steps}" if args.feature_mode == "window" else ""))
    print(f"use_pred={args.use_pred}  use_clean={args.use_clean}")

    tier_msg = "all" if args.tier_values is None or len(args.tier_values) == 0 else ",".join(str(x) for x in args.tier_values)
    print(
        f"train_pool_filter: tier_values={tier_msg}  flow_stat={args.flow_stat}/{args.flow_reduce}  "
        f"flow_min={train_flow_min}  flow_max={train_flow_max}"
    )
    print(
        f"val_pool_filter: tier_values={tier_msg}  flow_stat={args.flow_stat}/{args.flow_reduce}  "
        f"flow_min={(args.val_flow_min if not args.val_follow_train else (args.val_flow_min if args.val_flow_min is not None else train_flow_min))}  "
        f"flow_max={(args.val_flow_max if not args.val_follow_train else (args.val_flow_max if args.val_flow_max is not None else train_flow_max))}  "
        f"follow_train={args.val_follow_train}"
    )
    print(
        f"test_pool_filter: tier_values={tier_msg}  flow_stat={args.flow_stat}/{args.flow_reduce}  "
        f"flow_min={args.test_flow_min}  flow_max={args.test_flow_max}"
    )

    print(f"train/val/test samples={len(train_samples)}/{len(val_samples)}/{len(test_samples)}")
    print(f"feature_dim={X_train.shape[1]}")
    print(f"best_C={best_C}")
    print_metrics("train", train_metrics)
    if has_val:
        val_metrics = eval_classifier(best_clf, X_val, y_val)
        print_metrics("val", val_metrics)
    else:
        print("[val] skipped (no validation groups)")
    print_metrics("test", test_metrics)

    if args.diagnose_scores:
        try:
            test_scores = best_clf.decision_function(X_test)
            diagnose_binary_scores(y_test, test_scores, tag="test_diag", grid_size=args.diag_grid_size)
        except Exception as e:
            print(f"[test_diag] skipped: failed to compute decision_function ({e})")

    if has_val:
        print("[val_C_scan]")
        for C, m in val_table:
            acc = m.get("accuracy", np.nan)
            bacc = m.get("balanced_accuracy", np.nan)
            f1 = m.get("f1", np.nan)
            def _fmt(x):
                return "nan" if np.isnan(x) else f"{x:.4f}"
            print(f"  C={C:g}  acc={_fmt(acc)}  bacc={_fmt(bacc)}  f1={_fmt(f1)}")


if __name__ == "__main__":
    main()