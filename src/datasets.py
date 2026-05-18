from __future__ import annotations
import json
import math
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset


# ----------------------------
# Utils
# ----------------------------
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
    out = []
    for r in rows:
        if str(r.get("status", "ok")).lower() == "ok":
            out.append(r)
    return out


def _ensure_sensor_order(df: pd.DataFrame, sensor_ids: Sequence[str]) -> pd.DataFrame:
    missing = [c for c in sensor_ids if c not in df.columns]
    if missing:
        raise ValueError(f"Missing sensors in csv: {missing[:10]} (and {len(missing)-10} more)")
    return df.loc[:, list(sensor_ids)]


def make_time_features(dt_index: pd.DatetimeIndex) -> np.ndarray:
    """Return (N, 9) time features: hour_sin, hour_cos, day_of_week one-hot (7)."""
    hour = dt_index.hour.astype(np.float32) + (dt_index.minute.astype(np.float32) / 60.0) + (dt_index.second.astype(np.float32) / 3600.0)
    hour = np.asarray(hour, dtype=np.float32)
    angle = (2.0 * np.pi) * (hour / 24.0)
    hour_sin = np.sin(angle).astype(np.float32)
    hour_cos = np.cos(angle).astype(np.float32)
    dow = dt_index.dayofweek.to_numpy() # 0=Mon
    dow_oh = np.eye(7, dtype=np.float32)[dow]
    feats = np.concatenate([hour_sin[:, None], hour_cos[:, None], dow_oh], axis=1)
    return feats.astype(np.float32)


@dataclass(frozen=True)
class SensorStandardizer:
    mean: np.ndarray  # (S,)
    std: np.ndarray   # (S,)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return (x * self.std) + self.mean

def compute_sensor_stats_from_normal(
    normal_root: str | Path,
    sensor_ids: Optional[Sequence[str]] = None,
    use_gt: bool = True,
    max_scenes: Optional[int] = None,
) -> SensorStandardizer:
    """Compute per-sensor mean/std from NO-LEAK data (sensors_gt.csv)"""
    
    normal_root = Path(normal_root)
    manifest = _filter_ok(_read_manifest_jsonl(normal_root / "manifest.jsonl"))
    if max_scenes is not None:
        manifest = manifest[:max_scenes]

    # Determine sensor order
    if sensor_ids is None:
        first_id = manifest[0]["window_id"]
        df0 = pd.read_csv(normal_root / first_id / ("sensors_gt.csv" if use_gt else "sensors.csv"), index_col=0, parse_dates=True)
        sensor_ids = list(df0.columns)

    s = len(sensor_ids)
    sum_ = np.zeros((s,), dtype=np.float64)
    sumsq = np.zeros((s,), dtype=np.float64)
    count = 0

    for row in manifest:
        wid = row["window_id"]
        fpath = normal_root / wid / ("sensors_gt.csv" if use_gt else "sensors.csv")
        df = pd.read_csv(fpath, index_col=0, parse_dates=True)
        df = _ensure_sensor_order(df, sensor_ids)
        x = df.to_numpy(dtype=np.float64)
        sum_ += x.sum(axis=0)
        sumsq += (x * x).sum(axis=0)
        count += x.shape[0]

    mean = (sum_ / max(count, 1)).astype(np.float32)
    var = (sumsq / max(count, 1) - mean.astype(np.float64) ** 2).clip(min=1e-12)
    std = np.sqrt(var).astype(np.float32)
    std = np.maximum(std, 1e-3).astype(np.float32)  # avoid zero
    return SensorStandardizer(mean=mean, std=std)


# ----------------------------
# IO helpers
# ----------------------------

def _require_scene_uid(row: Dict[str, Any]) -> str:
    if row.get("scene_uid") is not None:
        return str(row["scene_uid"])
    if row.get("group_uid") is not None:
        return str(row["group_uid"])
    raise ValueError("Each scene row must include 'scene_uid' or 'group_uid'")


def _require_h5_full_path(row: Dict[str, Any]) -> Path:
    if row.get("h5_full_path") is not None:
        return Path(str(row["h5_full_path"]))
    if row.get("h5_path") is not None and row.get("data_root") is not None:
        return Path(str(row["data_root"])) / str(row["h5_path"])
    raise ValueError("Each scene row must include 'h5_full_path', or both 'data_root' and 'h5_path'")


def _require_single_pipe_id(row: Dict[str, Any]) -> str:
    if row.get("pipe_id") is None:
        raise ValueError(f"Each single-leak scene row must include 'pipe_id'; got keys={list(row.keys())}")
    return str(row["pipe_id"])


# -----------------------------------------------------------------------------
# In-memory single-leak corpus
# -----------------------------------------------------------------------------
class LeakScenarioCorpus:
    """In-memory paired single-leak corpus loaded from flat HDF5 shards.

    Expected scene row format follows ``leak_generation.py``:
      - one row describes one matched baseline/leak group;
      - ``pipe_id`` identifies the only leaking pipe;
      - ``h5_full_path`` or ``data_root`` + ``h5_path`` points to the shard;
      - ``h5_group_index`` selects the group inside that shard.
    """

    def __init__(
        self,
        scene_rows: Sequence[Dict[str, Any]],
        *,
        sensor_ids: Sequence[str],
        pipe_ids_in_order: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        step_min: int = 5,
        early_hours: float = 6.0,
        q0: float = 1e-6,
    ) -> None:
        self.sensor_ids = [str(s) for s in sensor_ids]
        self.standardizer = standardizer
        self.step_min = int(step_min)
        self.early_hours = float(early_hours)
        self.q0 = float(q0)

        if pipe_ids_in_order is None:
            pipe_ids = sorted({_require_single_pipe_id(r) for r in scene_rows})
        else:
            pipe_ids = [str(x) for x in pipe_ids_in_order]
        self.pipe_ids_in_order = pipe_ids
        self.pipe_to_idx = {pid: i for i, pid in enumerate(self.pipe_ids_in_order)}
        self.num_pipes = len(self.pipe_ids_in_order)

        self.scene_ids: List[str] = []
        self.scene_uid_list: List[str] = []
        self.scene_uid_to_idx: Dict[str, int] = {}
        self.scene_data_root: List[str] = []
        self.scene_split: List[str] = []
        self.scene_baseline_ids: List[str] = []
        self.scene_timestamps: List[pd.Index] = []

        self.leak_noisy_list: List[np.ndarray] = []
        self.baseline_noisy_list: List[np.ndarray] = []
        self.leak_gt_list: List[np.ndarray] = []
        self.baseline_gt_list: List[np.ndarray] = []
        self.time_feat_list: List[np.ndarray] = []
        self.leak_flow_list: List[np.ndarray] = []

        self.scene_pipe_ids: List[str] = []
        self.scene_pipe_indices: List[int] = []
        self.scene_leak_types: List[str] = []
        self.scene_pre: List[str] = []
        self.scene_growth: List[str] = []
        self.scene_post: List[str] = []
        self.scene_duration: List[str] = []
        self.scene_tier: List[Optional[int]] = []
        self.scene_leak_diameter_m: List[Optional[float]] = []
        self.scene_replicate_idx: List[Optional[int]] = []

        self.scene_active_mask: List[np.ndarray] = []
        self.scene_active_idx: List[np.ndarray] = []
        self.scene_early_idx: List[np.ndarray] = []
        self.scene_late_idx: List[np.ndarray] = []
        self.scene_first_activation: List[int] = []
        self.scene_early_end: List[int] = []

        steps_per_hour = 60.0 / self.step_min
        early_steps = int(round(self.early_hours * steps_per_hour))
        if early_steps <= 0:
            raise ValueError(f"Invalid early_steps={early_steps}")

        def _decode_str(x: Any) -> str:
            if isinstance(x, bytes):
                return x.decode("utf-8")
            if isinstance(x, np.bytes_):
                return x.astype(str)
            return str(x)

        def _load_timeseries_from_h5(h5: Any, prefix: str, group_idx: int) -> Optional[Dict[str, Any]]:
            off_key = f"{prefix}_offsets"
            len_key = f"{prefix}_lengths"
            if off_key not in h5 or len_key not in h5:
                return None
            offset = int(h5[off_key][group_idx])
            length = int(h5[len_key][group_idx])
            cols_json = _decode_str(h5[f"{prefix}_columns_json"][group_idx]) if f"{prefix}_columns_json" in h5 else ""
            meta_json = _decode_str(h5[f"{prefix}_meta_json"][group_idx]) if f"{prefix}_meta_json" in h5 else ""
            if offset < 0 or length <= 0:
                return None
            ts = np.asarray(h5[f"{prefix}_timestamps"][offset: offset + length], dtype=np.int64)
            vals = np.asarray(h5[f"{prefix}_values"][offset: offset + length], dtype=np.float32)
            cols = json.loads(cols_json) if cols_json else []
            meta_obj = json.loads(meta_json) if meta_json else {}
            return {
                "timestamps_ns": ts,
                "values": vals,
                "columns": [str(c) for c in cols],
                "meta": meta_obj,
            }

        def _reorder_matrix_columns(values: np.ndarray, cols: Sequence[str], expected_cols: Sequence[str], *, what: str) -> np.ndarray:
            col_to_idx = {str(c): i for i, c in enumerate(cols)}
            missing = [str(c) for c in expected_cols if str(c) not in col_to_idx]
            if missing:
                raise ValueError(f"Missing columns in {what}: {missing[:10]} (and {max(0, len(missing)-10)} more)")
            order = [col_to_idx[str(c)] for c in expected_cols]
            return np.asarray(values[:, order], dtype=np.float32)

        def _extract_single_leak_flow(leak_flow: Dict[str, Any], pipe_id: str) -> np.ndarray:
            cols = [str(c) for c in leak_flow["columns"]]
            values = np.asarray(leak_flow["values"], dtype=np.float32)
            if values.ndim != 2:
                raise ValueError(f"leak_flow_m3h must be 2D, got shape={tuple(values.shape)}")
            if pipe_id in cols:
                q = values[:, cols.index(pipe_id)]
            elif len(cols) == 1:
                q = values[:, 0]
            else:
                raise ValueError(
                    f"Cannot identify single leak-flow column for pipe_id={pipe_id}. "
                    f"Available columns={cols[:10]}"
                )
            return np.asarray(q, dtype=np.float32)

        def _build_scene_payload_from_h5(row: Dict[str, Any], h5: Any, early_steps: int) -> Dict[str, Any]:
            group_idx = int(row["h5_group_index"])
            pipe_id = _require_single_pipe_id(row)
            leak_noisy = _load_timeseries_from_h5(h5, "leak_sensors", group_idx)
            baseline_noisy = _load_timeseries_from_h5(h5, "baseline_sensors", group_idx)
            leak_gt = _load_timeseries_from_h5(h5, "leak_sensors_gt", group_idx)
            baseline_gt = _load_timeseries_from_h5(h5, "baseline_sensors_gt", group_idx)
            leak_flow = _load_timeseries_from_h5(h5, "leak_flow_m3h", group_idx)
            required = {
                "leak_sensors": leak_noisy,
                "baseline_sensors": baseline_noisy,
                "leak_sensors_gt": leak_gt,
                "baseline_sensors_gt": baseline_gt,
                "leak_flow_m3h": leak_flow,
            }
            missing = [k for k, v in required.items() if v is None]
            if missing:
                raise ValueError(f"Missing required HDF5 entries for group_idx={group_idx}: {missing}")

            T = int(leak_noisy["values"].shape[0])
            for name, ent in required.items():
                if int(ent["values"].shape[0]) != T:
                    raise ValueError(f"Length mismatch for group_idx={group_idx}: {name}={ent['values'].shape[0]} vs leak_sensors={T}")
                if not np.array_equal(ent["timestamps_ns"], leak_noisy["timestamps_ns"]):
                    raise ValueError(f"Timestamp mismatch for group_idx={group_idx}: {name} vs leak_sensors")

            leak_noisy_arr = _reorder_matrix_columns(leak_noisy["values"], leak_noisy["columns"], self.sensor_ids, what="leak_sensors")
            baseline_noisy_arr = _reorder_matrix_columns(baseline_noisy["values"], baseline_noisy["columns"], self.sensor_ids, what="baseline_sensors")
            leak_gt_arr = _reorder_matrix_columns(leak_gt["values"], leak_gt["columns"], self.sensor_ids, what="leak_sensors_gt")
            baseline_gt_arr = _reorder_matrix_columns(baseline_gt["values"], baseline_gt["columns"], self.sensor_ids, what="baseline_sensors_gt")
            q = _extract_single_leak_flow(leak_flow, pipe_id)

            active_mask = q > self.q0
            if not np.any(active_mask):
                raise ValueError(f"Leak scene {row.get('group_uid', group_idx)} has no active leak samples over q0={self.q0}")
            first_activation = int(np.argmax(active_mask))
            active_idx = np.flatnonzero(active_mask).astype(np.int64)
            early_end = int(min(first_activation + early_steps, T))
            early_idx = np.asarray([int(t) for t in active_idx.tolist() if int(t) < early_end], dtype=np.int64)
            late_idx = np.asarray([int(t) for t in active_idx.tolist() if int(t) >= early_end], dtype=np.int64)

            timestamps = pd.to_datetime(np.asarray(leak_noisy["timestamps_ns"], dtype=np.int64))
            time_feat = make_time_features(pd.DatetimeIndex(timestamps)).astype(np.float32)
            scene_uid = _require_scene_uid(row)
            leak_scenario_id = str(row.get("leak_scenario_id", row.get("scenario_id", scene_uid)))
            baseline_scenario_id = str(row.get("baseline_scenario_id", ""))
            return {
                "scene_id": leak_scenario_id,
                "baseline_scenario_id": baseline_scenario_id,
                "scene_uid": scene_uid,
                "pipe_id": pipe_id,
                "timestamps": pd.DatetimeIndex(timestamps),
                "leak_noisy": leak_noisy_arr,
                "baseline_noisy": baseline_noisy_arr,
                "leak_gt": leak_gt_arr,
                "baseline_gt": baseline_gt_arr,
                "time_feat": time_feat,
                "leak_flow": q,
                "active_mask": active_mask.astype(np.bool_, copy=False),
                "active_idx": active_idx,
                "early_idx": early_idx,
                "late_idx": late_idx,
                "first_activation": first_activation,
                "early_end": early_end,
            }

        seen_scene_keys: set[str] = set()
        h5_handles: Dict[str, Any] = {}
        try:
            for r in scene_rows:
                scene_uid = _require_scene_uid(r)
                if scene_uid in seen_scene_keys:
                    continue
                seen_scene_keys.add(scene_uid)

                root = str(r.get("data_root", ""))
                split = str(r.get("split", ""))
                pipe_id = _require_single_pipe_id(r)
                if pipe_id not in self.pipe_to_idx:
                    raise ValueError(f"Unknown pipe_id={pipe_id} for scene {scene_uid}")
                pipe_idx = int(self.pipe_to_idx[pipe_id])

                h5_path = _require_h5_full_path(r)
                h5_key = str(h5_path)
                if h5_key not in h5_handles:
                    h5_handles[h5_key] = h5py.File(str(h5_path), "r")
                payload = _build_scene_payload_from_h5(r, h5_handles[h5_key], early_steps)

                leak_noisy_arr = payload["leak_noisy"]
                base_noisy_arr = payload["baseline_noisy"]
                leak_gt_arr = payload["leak_gt"]
                base_gt_arr = payload["baseline_gt"]
                if self.standardizer is not None:
                    leak_noisy_arr = self.standardizer.transform(leak_noisy_arr).astype(np.float32, copy=False)
                    base_noisy_arr = self.standardizer.transform(base_noisy_arr).astype(np.float32, copy=False)
                    leak_gt_arr = self.standardizer.transform(leak_gt_arr).astype(np.float32, copy=False)
                    base_gt_arr = self.standardizer.transform(base_gt_arr).astype(np.float32, copy=False)

                scene_idx = len(self.scene_ids)
                self.scene_ids.append(str(payload["scene_id"]))
                self.scene_uid_list.append(str(payload["scene_uid"]))
                self.scene_uid_to_idx[str(payload["scene_uid"])] = scene_idx
                self.scene_data_root.append(root)
                self.scene_split.append(split)
                self.scene_baseline_ids.append(str(payload["baseline_scenario_id"]))
                self.scene_timestamps.append(payload["timestamps"])
                self.leak_noisy_list.append(np.ascontiguousarray(leak_noisy_arr))
                self.baseline_noisy_list.append(np.ascontiguousarray(base_noisy_arr))
                self.leak_gt_list.append(np.ascontiguousarray(leak_gt_arr))
                self.baseline_gt_list.append(np.ascontiguousarray(base_gt_arr))
                self.time_feat_list.append(np.ascontiguousarray(payload["time_feat"]))
                self.leak_flow_list.append(np.ascontiguousarray(payload["leak_flow"].astype(np.float32)))
                self.scene_pipe_ids.append(pipe_id)
                self.scene_pipe_indices.append(pipe_idx)
                self.scene_leak_types.append(str(r.get("leak_type", "")))
                self.scene_pre.append(str(r.get("pre", "")))
                self.scene_growth.append(str(r.get("growth", "")))
                self.scene_post.append(str(r.get("post", "")))
                self.scene_duration.append(str(r.get("duration", "")))
                self.scene_tier.append(None if r.get("tier") is None else int(r["tier"]))
                self.scene_leak_diameter_m.append(None if r.get("leak_diameter_m") is None else float(r["leak_diameter_m"]))
                self.scene_replicate_idx.append(None if r.get("replicate_idx") is None else int(r["replicate_idx"]))
                self.scene_active_mask.append(np.ascontiguousarray(payload["active_mask"].astype(np.bool_)))
                self.scene_active_idx.append(np.ascontiguousarray(payload["active_idx"].astype(np.int64)))
                self.scene_early_idx.append(np.ascontiguousarray(payload["early_idx"].astype(np.int64)))
                self.scene_late_idx.append(np.ascontiguousarray(payload["late_idx"].astype(np.int64)))
                self.scene_first_activation.append(int(payload["first_activation"]))
                self.scene_early_end.append(int(payload["early_end"]))
        finally:
            for h5 in h5_handles.values():
                try:
                    h5.close()
                except Exception:
                    pass

    def get_sensor_node_ids(self) -> List[str]:
        return list(self.sensor_ids)

    def get_pipe_ids_in_order(self) -> List[str]:
        return list(self.pipe_ids_in_order)

    def scene_idx_from_rows(self, rows: Sequence[Dict[str, Any]]) -> List[int]:
        out: List[int] = []
        for r in rows:
            key = _require_scene_uid(r)
            if key not in self.scene_uid_to_idx:
                raise KeyError(f"scene row not found in corpus: scene_uid={key}")
            out.append(int(self.scene_uid_to_idx[key]))
        return out

    def get_scene_arrays(self, scene_idx: int) -> Dict[str, Any]:
        return {
            "scenario_id": self.scene_ids[scene_idx],
            "leak_scenario_id": self.scene_ids[scene_idx],
            "baseline_scenario_id": self.scene_baseline_ids[scene_idx],
            "scene_uid": self.scene_uid_list[scene_idx],
            "data_root": self.scene_data_root[scene_idx],
            "split": self.scene_split[scene_idx],
            "timestamps": self.scene_timestamps[scene_idx],
            "leak_noisy": self.leak_noisy_list[scene_idx],
            "baseline_noisy": self.baseline_noisy_list[scene_idx],
            "leak_gt": self.leak_gt_list[scene_idx],
            "baseline_gt": self.baseline_gt_list[scene_idx],
            "time_feat": self.time_feat_list[scene_idx],
            "leak_flow": self.leak_flow_list[scene_idx],
            "pipe_id": self.scene_pipe_ids[scene_idx],
            "pipe_idx": int(self.scene_pipe_indices[scene_idx]),
            "leak_type": self.scene_leak_types[scene_idx],
            "pre": self.scene_pre[scene_idx],
            "growth": self.scene_growth[scene_idx],
            "post": self.scene_post[scene_idx],
            "duration": self.scene_duration[scene_idx],
            "tier": self.scene_tier[scene_idx],
            "leak_diameter_m": self.scene_leak_diameter_m[scene_idx],
            "replicate_idx": self.scene_replicate_idx[scene_idx],
            "active_mask": self.scene_active_mask[scene_idx],
            "active_idx": self.scene_active_idx[scene_idx],
            "early_idx": self.scene_early_idx[scene_idx],
            "late_idx": self.scene_late_idx[scene_idx],
            "first_activation": int(self.scene_first_activation[scene_idx]),
            "early_end": int(self.scene_early_end[scene_idx]),
        }


# -----------------------------------------------------------------------------
# Window dataset
# -----------------------------------------------------------------------------
class LeakWindowDataset(Dataset):
    """Window-level dataset for single-leak detection and localization."""

    def __init__(
        self,
        corpus: LeakScenarioCorpus,
        scene_indices: Sequence[int],
        *,
        l_pred_steps: int = 36,
        l_det_steps: int = 36,
        train_mode: bool = True,
        leak_samples_per_scene: int = 1,
        noleak_samples_per_scene: int = 0,
        severity_scale: float = 32.0,
        eval_source: str = "all",
        eval_stride: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.corpus = corpus
        self.l_pred = int(l_pred_steps)
        self.l_det = int(l_det_steps)
        self.seg_len = self.l_pred + self.l_det
        self.train_mode = bool(train_mode)
        self.leak_samples_per_scene = int(leak_samples_per_scene)
        self.noleak_samples_per_scene = int(noleak_samples_per_scene)
        self.severity_scale = float(severity_scale)
        if self.leak_samples_per_scene < 0:
            raise ValueError("leak_samples_per_scene must be >= 0")
        if self.noleak_samples_per_scene < 0:
            raise ValueError("noleak_samples_per_scene must be >= 0")
        if self.severity_scale <= 0:
            raise ValueError("severity_scale must be > 0")
        if self.train_mode and (self.leak_samples_per_scene + self.noleak_samples_per_scene) <= 0:
            raise ValueError("At least one training sample per scene is required")
        self.eval_source = str(eval_source).lower()
        if self.eval_source not in {"all", "early", "late"}:
            raise ValueError(f"Unknown eval_source={self.eval_source}")
        self.eval_stride = int(eval_stride)
        if self.eval_stride <= 0:
            raise ValueError("eval_stride must be >= 1")
        self.seed = int(seed)

        self.scene_indices = [int(x) for x in scene_indices]
        self.plan_scene_idx: np.ndarray
        self.plan_t: np.ndarray
        self.plan_bucket: np.ndarray
        self.plan_is_leak: np.ndarray

        if self.train_mode:
            self.resample_epoch(self.seed)
        else:
            self._build_eval_plan()

    def get_sensor_node_ids(self) -> List[str]:
        return self.corpus.get_sensor_node_ids()

    def get_pipe_ids_in_order(self) -> List[str]:
        return self.corpus.get_pipe_ids_in_order()

    def _valid_leak_candidate_times(self, meta: Dict[str, Any], source: str) -> np.ndarray:
        min_t = self.seg_len - 1
        if source == "all":
            cand = np.asarray(meta["active_idx"], dtype=np.int64)
        elif source == "early":
            cand = np.asarray(meta["early_idx"], dtype=np.int64)
        elif source == "late":
            cand = np.asarray(meta["late_idx"], dtype=np.int64)
        else:
            raise ValueError(f"Unknown source={source}")
        cand = cand[cand >= min_t]
        return cand.astype(np.int64, copy=False)

    def _valid_noleak_candidate_times(self, meta: Dict[str, Any]) -> np.ndarray:
        min_t = self.seg_len - 1
        first_activation = int(meta["first_activation"])
        if first_activation <= min_t:
            return np.asarray([], dtype=np.int64)
        return np.arange(min_t, first_activation, dtype=np.int64)

    def _append_items(
        self,
        *,
        items_scene: List[int],
        items_t: List[int],
        items_bucket: List[int],
        items_is_leak: List[int],
        scene_idx: int,
        times: Sequence[int],
        is_leak: bool,
        meta: Dict[str, Any],
    ) -> None:
        for t in times:
            tt = int(t)
            if is_leak:
                bucket = 1 if tt < int(meta["early_end"]) else 2
            else:
                bucket = 0
            items_scene.append(int(scene_idx))
            items_t.append(tt)
            items_bucket.append(bucket)
            items_is_leak.append(1 if is_leak else 0)

    def resample_epoch(self, seed: Optional[int] = None) -> None:
        if not self.train_mode:
            return
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []
        items_is_leak: List[int] = []

        scene_ids = list(self.scene_indices)
        rng.shuffle(scene_ids)
        for scene_idx in scene_ids:
            meta = self.corpus.get_scene_arrays(scene_idx)

            if self.leak_samples_per_scene > 0:
                leak_cand = self._valid_leak_candidate_times(meta, "all")
                if leak_cand.size > 0:
                    replace = bool(leak_cand.size < self.leak_samples_per_scene)
                    leak_sel = rng.choice(leak_cand, size=self.leak_samples_per_scene, replace=replace)
                    self._append_items(
                        items_scene=items_scene,
                        items_t=items_t,
                        items_bucket=items_bucket,
                        items_is_leak=items_is_leak,
                        scene_idx=int(scene_idx),
                        times=np.sort(leak_sel).tolist(),
                        is_leak=True,
                        meta=meta,
                    )

            if self.noleak_samples_per_scene > 0:
                noleak_cand = self._valid_noleak_candidate_times(meta)
                if noleak_cand.size > 0:
                    replace = bool(noleak_cand.size < self.noleak_samples_per_scene)
                    noleak_sel = rng.choice(noleak_cand, size=self.noleak_samples_per_scene, replace=replace)
                    self._append_items(
                        items_scene=items_scene,
                        items_t=items_t,
                        items_bucket=items_bucket,
                        items_is_leak=items_is_leak,
                        scene_idx=int(scene_idx),
                        times=np.sort(noleak_sel).tolist(),
                        is_leak=False,
                        meta=meta,
                    )

        self.plan_scene_idx = np.asarray(items_scene, dtype=np.int32)
        self.plan_t = np.asarray(items_t, dtype=np.int32)
        self.plan_bucket = np.asarray(items_bucket, dtype=np.int8)
        self.plan_is_leak = np.asarray(items_is_leak, dtype=np.int8)

    def _build_eval_plan(self) -> None:
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []
        items_is_leak: List[int] = []
        for scene_idx in self.scene_indices:
            meta = self.corpus.get_scene_arrays(scene_idx)

            leak_cand = self._valid_leak_candidate_times(meta, self.eval_source)
            leak_sel = leak_cand[:: self.eval_stride]
            self._append_items(
                items_scene=items_scene,
                items_t=items_t,
                items_bucket=items_bucket,
                items_is_leak=items_is_leak,
                scene_idx=int(scene_idx),
                times=leak_sel.tolist(),
                is_leak=True,
                meta=meta,
            )

            noleak_cand = self._valid_noleak_candidate_times(meta)
            noleak_sel = noleak_cand[:: self.eval_stride]
            self._append_items(
                items_scene=items_scene,
                items_t=items_t,
                items_bucket=items_bucket,
                items_is_leak=items_is_leak,
                scene_idx=int(scene_idx),
                times=noleak_sel.tolist(),
                is_leak=False,
                meta=meta,
            )

        self.plan_scene_idx = np.asarray(items_scene, dtype=np.int32)
        self.plan_t = np.asarray(items_t, dtype=np.int32)
        self.plan_bucket = np.asarray(items_bucket, dtype=np.int8)
        self.plan_is_leak = np.asarray(items_is_leak, dtype=np.int8)

    def __len__(self) -> int:
        return int(self.plan_scene_idx.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_idx = int(self.plan_scene_idx[idx])
        t = int(self.plan_t[idx])
        is_leak = bool(int(self.plan_is_leak[idx]))
        bucket_code = int(self.plan_bucket[idx])
        if is_leak:
            bucket = "early" if bucket_code == 1 else "late"
        else:
            bucket = "noleak"
        meta = self.corpus.get_scene_arrays(scene_idx)

        sl = slice(t - self.seg_len + 1, t + 1)
        leak_noisy_seg = meta["leak_noisy"][sl]
        baseline_noisy_seg = meta["baseline_noisy"][sl]
        leak_gt_seg = meta["leak_gt"][sl]
        baseline_gt_seg = meta["baseline_gt"][sl]
        time_seg = meta["time_feat"][sl]
        if leak_noisy_seg.shape[0] != self.seg_len:
            raise ValueError(f"Segment length mismatch for scene_idx={scene_idx}, t={t}: got {leak_noisy_seg.shape[0]}, expect {self.seg_len}")

        active_t = bool(meta["active_mask"][t])
        if is_leak and not active_t:
            raise ValueError(f"Selected non-active leak sample for scene_idx={scene_idx}, t={t}")
        if (not is_leak) and (active_t or t >= int(meta["first_activation"])):
            raise ValueError(f"Selected active/non-pre-onset noleak sample for scene_idx={scene_idx}, t={t}")

        true_pipe_idx = int(meta["pipe_idx"])
        pipe_label = true_pipe_idx if is_leak else -1
        det_target = 1.0 if is_leak else 0.0
        sample_type = "leak" if is_leak else "noleak"
        if is_leak:
            severity_flow_m3h = float(meta["leak_flow"][t])
            severity_target = float(np.clip(severity_flow_m3h / self.severity_scale, 0.0, 1.0))
        else:
            severity_flow_m3h = 0.0
            severity_target = 0.0
        return {
            "scenario_id": meta["scenario_id"],
            "leak_scenario_id": meta["leak_scenario_id"],
            "baseline_scenario_id": meta["baseline_scenario_id"],
            "scene_uid": meta["scene_uid"],
            "split": str(meta["split"]),
            "sample_type": sample_type,
            "bucket": bucket,
            "t": str(meta["timestamps"][t]),
            "first_activation_t": str(meta["timestamps"][int(meta["first_activation"])]),
            "pipe_id": str(meta["pipe_id"]),
            "pipe_idx": true_pipe_idx,
            "leak_type": str(meta["leak_type"]),
            "leak_noisy_seg": torch.from_numpy(leak_noisy_seg),
            "baseline_noisy_seg": torch.from_numpy(baseline_noisy_seg),
            "leak_gt_seg": torch.from_numpy(leak_gt_seg),
            "baseline_gt_seg": torch.from_numpy(baseline_gt_seg),
            "time_seg": torch.from_numpy(time_seg),
            "pipe_label": torch.tensor(pipe_label, dtype=torch.long),
            "det_target": torch.tensor(det_target, dtype=torch.float32),
            "severity_target": torch.tensor(severity_target, dtype=torch.float32),
            "severity_flow_m3h": torch.tensor(severity_flow_m3h, dtype=torch.float32),
            "severity_scale": torch.tensor(self.severity_scale, dtype=torch.float32),
            "l_pred": int(self.l_pred),
            "l_det": int(self.l_det),
        }


# ----------------------------
# Caching loader
# ----------------------------
@dataclass
class _LoadedSeries:
    noisy: np.ndarray # (T, S) float32
    gt: np.ndarray # (T, S) float32
    time_feat: np.ndarray # (T, 9) float32
    timestamps: pd.DatetimeIndex
    sensor_ids: List[str]


class ScenarioStore:
    """Lazy loader with small in-memory cache. Keeps arrays in float32."""
    def __init__(
        self,
        root: Path,
        sensor_ids: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        cache_size: int = 32,
    ) -> None:
        self.root = Path(root)
        self.sensor_ids = list(sensor_ids) if sensor_ids is not None else None
        self.standardizer = standardizer
        self.cache_size = int(cache_size)
        self._cache: Dict[str, _LoadedSeries] = {}
        self._lru: List[str] = []

    def _cache_put(self, key: str, val: _LoadedSeries) -> None:
        if key in self._cache:
            return
        self._cache[key] = val
        self._lru.append(key)
        if len(self._lru) > self.cache_size:
            old = self._lru.pop(0)
            self._cache.pop(old, None)

    def get(self, scene_id: str) -> _LoadedSeries:
        if scene_id in self._cache:
            # refresh LRU
            try:
                self._lru.remove(scene_id)
            except ValueError:
                pass
            self._lru.append(scene_id)
            return self._cache[scene_id]

        noisy_path = self.root / scene_id / "sensors.csv"
        gt_path = self.root / scene_id / "sensors_gt.csv"
        df_noisy = pd.read_csv(noisy_path, index_col=0, parse_dates=True)
        df_gt = pd.read_csv(gt_path, index_col=0, parse_dates=True)

        if self.sensor_ids is None:
            self.sensor_ids = list(df_noisy.columns)

        df_noisy = _ensure_sensor_order(df_noisy, self.sensor_ids)
        df_gt = _ensure_sensor_order(df_gt, self.sensor_ids)

        ts = df_noisy.index
        if not ts.equals(df_gt.index):
            raise ValueError(f"Timestamps mismatch between sensors.csv and sensors_gt.csv in {scene_id}")

        x_noisy = df_noisy.to_numpy(dtype=np.float32)
        x_gt = df_gt.to_numpy(dtype=np.float32)

        if self.standardizer is not None:
            x_noisy = self.standardizer.transform(x_noisy)
            x_gt = self.standardizer.transform(x_gt)

        tf = make_time_features(ts)

        loaded = _LoadedSeries(
            noisy=x_noisy,
            gt=x_gt,
            time_feat=tf,
            timestamps=ts,
            sensor_ids=list(self.sensor_ids),
        )
        self._cache_put(scene_id, loaded)
        return loaded


# ----------------------------
# Old-fashion Dataset: Normal predictor
# ----------------------------
class NormalPredictorDataset(Dataset):
    """
    Samples (X, Y) windows from NO-LEAK scenarios, with no constraint on the temporal interval between adjacent samples.
    - X uses sensors.csv (noisy) + time features
    - Y uses sensors_gt.csv (true) at t+1 (or horizon H)
    """
    def __init__(
        self,
        normal_root: str | Path,
        l_in_steps: int = 36,
        horizon_steps: int = 1,
        steps_per_epoch: int = 50000,
        seed: int = 42,
        sensor_ids: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        cache_size: int = 32,
    ) -> None:
        super().__init__()
        self.normal_root = Path(normal_root)
        self.l_in = int(l_in_steps)
        self.h = int(horizon_steps)
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)

        manifest = _filter_ok(_read_manifest_jsonl(self.normal_root / "manifest.jsonl"))
        self.scene_ids = [r["window_id"] for r in manifest]
        self.store = ScenarioStore(self.normal_root, sensor_ids=sensor_ids, standardizer=standardizer, cache_size=cache_size)
        
        self._sensor_ids = self.store.get(self.scene_ids[0]).sensor_ids # Preload first scene to obtain sensor_ids

    def get_sensor_node_ids(self):
        return self._sensor_ids

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx)

        scene_id = rng.choice(self.scene_ids)
        data = self.store.get(scene_id)
        T = data.noisy.shape[0]

        # choose t such that input uses [t-l_in+1..t] and target uses [t+1..t+h]
        t_min = self.l_in - 1
        t_max = T - self.h - 1
        if t_max < t_min:
            raise ValueError(f"Scene too short for l_in={self.l_in}, h={self.h}: {scene_id} (T={T})")

        t = int(rng.integers(t_min, t_max + 1))

        x = data.noisy[t - self.l_in + 1 : t + 1] # (L, S)
        x_tf = data.time_feat[t - self.l_in + 1 : t + 1] # (L, 9)
        y = data.gt[t + 1 : t + 1 + self.h] # (H, S)

        sample = {
            "scene_id": scene_id,
            "t": str(data.timestamps[t]),
            "x": torch.from_numpy(x),
            "x_time": torch.from_numpy(x_tf),
            "y": torch.from_numpy(y),
        }
        return sample

    