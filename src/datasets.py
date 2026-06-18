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

def compute_sensor_stats(
    data_root: str | Path,
    sensor_ids: Optional[Sequence[str]] = None,
    *,
    manifest_name: str = "manifest.jsonl",
    source: str = "observed_gt",
    fallback_source: str = "observed",
    max_scenes: Optional[int] = None,
) -> SensorStandardizer:
    """Compute per-sensor mean/std from predictor HDF5 shards."""

    data_root = Path(data_root)
    rows = _load_manifest_with_root(data_root, manifest_name=manifest_name)
    if max_scenes is not None:
        rows = rows[: int(max_scenes)]
    if not rows:
        raise ValueError(f"No valid rows found in {data_root / manifest_name}")

    prefix_map = {
        "observed_gt": "observed_sensors_gt",
        "observed": "observed_sensors",
    }
    if source not in prefix_map:
        raise ValueError(f"Unknown source={source}; valid={sorted(prefix_map)}")
    if fallback_source not in prefix_map:
        raise ValueError(f"Unknown fallback_source={fallback_source}; valid={sorted(prefix_map)}")

    preferred_prefix = prefix_map[source]
    fallback_prefix = prefix_map[fallback_source]

    if sensor_ids is None:
        sensor_ids = _infer_sensor_ids_from_predictor_rows(rows)
    sensor_ids = [str(s) for s in sensor_ids]

    s = len(sensor_ids)
    sum_ = np.zeros((s,), dtype=np.float64)
    sumsq = np.zeros((s,), dtype=np.float64)
    count = 0
    h5_handles: Dict[str, Any] = {}
    try:
        for r in rows:
            h5_path = _require_h5_full_path(r)
            h5_key = str(h5_path)
            if h5_key not in h5_handles:
                h5_handles[h5_key] = h5py.File(str(h5_path), "r")
            h5 = h5_handles[h5_key]
            group_idx = int(r["h5_group_index"])

            ent = _load_flat_timeseries_from_h5(h5, preferred_prefix, group_idx)
            if ent is None:
                ent = _load_flat_timeseries_from_h5(h5, fallback_prefix, group_idx)
            if ent is None:
                raise ValueError(f"Neither {preferred_prefix} nor {fallback_prefix} is available for h5={h5_path}, group_idx={group_idx}")
            x = _reorder_matrix_columns_np(ent["values"], ent["columns"], sensor_ids, what=f"stats:{preferred_prefix}").astype(np.float64, copy=False)
            sum_ += x.sum(axis=0)
            sumsq += (x * x).sum(axis=0)
            count += int(x.shape[0])
    finally:
        for h5 in h5_handles.values():
            try:
                h5.close()
            except Exception:
                pass

    if count <= 0:
        raise ValueError(f"No samples found for computing predictor sensor stats under {data_root}")

    mean = (sum_ / count).astype(np.float32)
    var = (sumsq / count - mean.astype(np.float64) ** 2).clip(min=1e-12)
    std = np.sqrt(var).astype(np.float32)
    std = np.maximum(std, 1e-3).astype(np.float32)
    return mean, std, sensor_ids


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
        pipe_region_map: Optional[Dict[str, Any]] = None,
        region_names: Optional[Sequence[str]] = None,
        region_ignore_index: int = -1,
    ) -> None:
        self.sensor_ids = [str(s) for s in sensor_ids]
        self.standardizer = standardizer
        self.step_min = int(step_min)
        self.early_hours = float(early_hours)
        self.q0 = float(q0)

        # Region metadata is optional and is only needed by region-proposal detector training.
        self.region_names: List[str] = []
        self.region_to_idx: Dict[str, int] = {}
        self.pipe_region_label_map: Optional[Dict[str, int]] = None
        self.region_ignore_index = int(region_ignore_index)

        region_names_list: Optional[List[str]]
        if region_names is None:
            region_names_list = None
        else:
            region_names_list = [str(r) for r in region_names]
        if pipe_region_map is None:
            if region_names_list:
                raise ValueError("region_names should not be provided without pipe_region_map")
        else:
            if not region_names_list:
                raise ValueError("region_names must be explicitly provided when pipe_region_map is used")

            self.region_names = region_names_list
            if any(name == "" for name in self.region_names):
                raise ValueError(f"region_names must not contain empty names: {self.region_names}")
            duplicate_names = sorted({name for name in self.region_names if self.region_names.count(name) > 1})
            if duplicate_names:
                raise ValueError(f"region_names contains duplicates: {duplicate_names}")
            self.region_to_idx = {name: i for i, name in enumerate(self.region_names)}

            normalized: Dict[str, int] = {}
            for raw_pid, raw_region in dict(pipe_region_map).items():
                pid = str(raw_pid)
                if raw_region is None:
                    raise ValueError(f"pipe_region_map[{pid!r}] is None")
                if isinstance(raw_region, (int, np.integer)):
                    label = int(raw_region)
                    if label < 0 or label >= len(self.region_names):
                        raise ValueError(f"pipe_region_map[{pid!r}]={label} is outside valid range [0, {len(self.region_names) - 1}]")
                else:
                    name = str(raw_region)
                    if name not in self.region_to_idx:
                        raise ValueError(f"pipe_region_map[{pid!r}] has unknown region {name!r}; region_names={self.region_names}")
                    label = int(self.region_to_idx[name])
                normalized[pid] = label
            self.pipe_region_label_map = normalized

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
        self.predictor_pred_list: List[Optional[np.ndarray]] = []

        self.scene_pipe_ids: List[str] = []
        self.scene_pipe_indices: List[int] = []
        self.scene_is_target_pipe: List[bool] = []
        self.scene_region_labels: List[int] = []
        self.scene_region_names: List[str] = []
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

        def _resolve_region(pipe_id: str) -> Tuple[int, str]:
            if self.pipe_region_label_map is None:
                return self.region_ignore_index, ""
            if pipe_id not in self.pipe_region_label_map:
                raise ValueError(f"pipe_id={pipe_id!r} is missing from pipe_region_map")
            label = int(self.pipe_region_label_map[pipe_id])
            return label, self.region_names[label]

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
                pipe_idx = int(self.pipe_to_idx[pipe_id]) if pipe_id in self.pipe_to_idx else -1
                is_target_pipe = bool(pipe_idx >= 0)
                region_label, region_name = _resolve_region(pipe_id)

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
                self.predictor_pred_list.append(None)
                self.scene_pipe_ids.append(pipe_id)
                self.scene_pipe_indices.append(pipe_idx)
                self.scene_is_target_pipe.append(is_target_pipe)
                self.scene_region_labels.append(int(region_label))
                self.scene_region_names.append(str(region_name))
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

    def get_region_names(self) -> List[str]:
        return list(self.region_names)

    def get_pipe_region_index(self) -> List[int]:
        if self.pipe_region_label_map is None:
            raise ValueError("pipe_region_map is required to build pipe_region_index")
        out: List[int] = []
        missing: List[str] = []
        for pid in self.pipe_ids_in_order:
            if pid not in self.pipe_region_label_map:
                missing.append(pid)
            else:
                out.append(int(self.pipe_region_label_map[pid]))
        if missing:
            raise ValueError("All pipes in pipe_ids_in_order must have a region label; missing={missing[:10]} (and {max(0, len(missing) - 10)} more)")
        return out

    def set_predictor_prediction(self, scene_idx: int, pred: np.ndarray) -> None:
        scene_idx = int(scene_idx)
        if scene_idx < 0 or scene_idx >= len(self.scene_ids):
            raise IndexError(f"scene_idx out of range: {scene_idx}")
        arr = np.asarray(pred, dtype=np.float32)
        expected_shape = self.leak_noisy_list[scene_idx].shape
        if arr.shape != expected_shape:
            raise ValueError(f"predictor prediction shape mismatch for scene_idx={scene_idx}: got {arr.shape}, expected {expected_shape}")
        self.predictor_pred_list[scene_idx] = np.ascontiguousarray(arr)

    def clear_predictor_predictions(self) -> None:
        self.predictor_pred_list = [None for _ in self.scene_ids]

    def has_predictor_prediction(self, scene_idx: int) -> bool:
        return self.predictor_pred_list[int(scene_idx)] is not None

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
            "predictor_pred": self.predictor_pred_list[scene_idx],
            "pipe_id": self.scene_pipe_ids[scene_idx],
            "pipe_idx": int(self.scene_pipe_indices[scene_idx]),
            "target_pipe_idx": int(self.scene_pipe_indices[scene_idx]),
            "is_target_pipe": bool(self.scene_is_target_pipe[scene_idx]),
            "region_label": int(self.scene_region_labels[scene_idx]),
            "region_name": str(self.scene_region_names[scene_idx]),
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
    """Unified pipe-supervised window dataset for leak detection/localization. """

    _KIND_CLEAN = 0
    _KIND_LEAK = 1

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
        use_precomputed_predictor: bool = False,
        seed: int = 42,
        pipe_ignore_index: int = -1,
        region_ignore_index: int = -1,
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
        self.pipe_ignore_index = int(pipe_ignore_index)
        self.region_ignore_index = int(region_ignore_index)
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
        self.use_precomputed_predictor = bool(use_precomputed_predictor)

        self.scene_indices = [int(x) for x in scene_indices]
        self.plan_scene_idx: np.ndarray
        self.plan_t: np.ndarray
        self.plan_bucket: np.ndarray
        self.plan_is_leak: np.ndarray
        self.plan_sample_kind: np.ndarray

        if self.train_mode:
            self.resample_epoch(self.seed)
        else:
            self._build_eval_plan()

    def get_sensor_node_ids(self) -> List[str]:
        return self.corpus.get_sensor_node_ids()

    def get_pipe_ids_in_order(self) -> List[str]:
        return self.corpus.get_pipe_ids_in_order()

    def get_region_names(self) -> List[str]:
        return self.corpus.get_region_names()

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

    def _include_scene(self, meta: Dict[str, Any]) -> bool:
        return int(meta.get("pipe_idx", self.pipe_ignore_index)) >= 0

    def _append_items(
        self,
        *,
        items_scene: List[int],
        items_t: List[int],
        items_bucket: List[int],
        items_is_leak: List[int],
        items_sample_kind: List[int],
        scene_idx: int,
        times: Sequence[int],
        sample_kind: int,
        meta: Dict[str, Any],
    ) -> None:
        is_leak_window = int(sample_kind) == self._KIND_LEAK
        for t in times:
            tt = int(t)
            if is_leak_window:
                bucket = 1 if tt < int(meta["early_end"]) else 2
            else:
                bucket = 0
            items_scene.append(int(scene_idx))
            items_t.append(tt)
            items_bucket.append(bucket)
            items_is_leak.append(1 if is_leak_window else 0)
            items_sample_kind.append(int(sample_kind))

    def _finalize_plan(
        self,
        items_scene: List[int],
        items_t: List[int],
        items_bucket: List[int],
        items_is_leak: List[int],
        items_sample_kind: List[int],
    ) -> None:
        self.plan_scene_idx = np.asarray(items_scene, dtype=np.int32)
        self.plan_t = np.asarray(items_t, dtype=np.int32)
        self.plan_bucket = np.asarray(items_bucket, dtype=np.int8)
        self.plan_is_leak = np.asarray(items_is_leak, dtype=np.int8)
        self.plan_sample_kind = np.asarray(items_sample_kind, dtype=np.int8)

    def resample_epoch(self, seed: Optional[int] = None) -> None:
        if not self.train_mode:
            return
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []
        items_is_leak: List[int] = []
        items_sample_kind: List[int] = []

        scene_ids = list(self.scene_indices)
        rng.shuffle(scene_ids)
        for scene_idx in scene_ids:
            meta = self.corpus.get_scene_arrays(scene_idx)
            if not self._include_scene(meta):
                continue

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
                        items_sample_kind=items_sample_kind,
                        scene_idx=int(scene_idx),
                        times=np.sort(leak_sel).tolist(),
                        sample_kind=self._KIND_LEAK,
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
                        items_sample_kind=items_sample_kind,
                        scene_idx=int(scene_idx),
                        times=np.sort(noleak_sel).tolist(),
                        sample_kind=self._KIND_CLEAN,
                        meta=meta,
                    )

        self._finalize_plan(items_scene, items_t, items_bucket, items_is_leak, items_sample_kind)

    def _build_eval_plan(self) -> None:
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []
        items_is_leak: List[int] = []
        items_sample_kind: List[int] = []
        for scene_idx in self.scene_indices:
            meta = self.corpus.get_scene_arrays(scene_idx)
            if not self._include_scene(meta):
                continue

            leak_cand = self._valid_leak_candidate_times(meta, self.eval_source)
            leak_sel = leak_cand[:: self.eval_stride]
            self._append_items(
                items_scene=items_scene,
                items_t=items_t,
                items_bucket=items_bucket,
                items_is_leak=items_is_leak,
                items_sample_kind=items_sample_kind,
                scene_idx=int(scene_idx),
                times=leak_sel.tolist(),
                sample_kind=self._KIND_LEAK,
                meta=meta,
            )

            noleak_cand = self._valid_noleak_candidate_times(meta)
            noleak_sel = noleak_cand[:: self.eval_stride]
            self._append_items(
                items_scene=items_scene,
                items_t=items_t,
                items_bucket=items_bucket,
                items_is_leak=items_is_leak,
                items_sample_kind=items_sample_kind,
                scene_idx=int(scene_idx),
                times=noleak_sel.tolist(),
                sample_kind=self._KIND_CLEAN,
                meta=meta,
            )

        self._finalize_plan(items_scene, items_t, items_bucket, items_is_leak, items_sample_kind)

    def __len__(self) -> int:
        return int(self.plan_scene_idx.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_idx = int(self.plan_scene_idx[idx])
        t = int(self.plan_t[idx])
        is_leak_window = bool(int(self.plan_is_leak[idx]))
        sample_kind = int(self.plan_sample_kind[idx])
        bucket_code = int(self.plan_bucket[idx])
        if sample_kind == self._KIND_LEAK:
            sample_type = "leak"
            bucket = "early" if bucket_code == 1 else "late"
        elif sample_kind == self._KIND_CLEAN:
            sample_type = "clean_noleak"
            bucket = "noleak"
        else:
            raise ValueError(f"Unknown sample kind={sample_kind}")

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
        if is_leak_window and not active_t:
            raise ValueError(f"Selected non-active leak sample for scene_idx={scene_idx}, t={t}")
        if (not is_leak_window) and (active_t or t >= int(meta["first_activation"])):
            raise ValueError(f"Selected active/non-pre-onset noleak sample for scene_idx={scene_idx}, t={t}")

        pipe_idx = int(meta.get("pipe_idx", self.pipe_ignore_index))
        true_pipe_id = str(meta["pipe_id"])
        region_label = int(meta.get("region_label", self.region_ignore_index))
        region_name = str(meta.get("region_name", ""))
        severity_flow_true = float(meta["leak_flow"][t]) if is_leak_window else 0.0

        event_target = 1.0 if is_leak_window else 0.0
        det_target = event_target
        if is_leak_window:
            if pipe_idx < 0:
                raise ValueError(f"Leak sample has no valid pipe index: scene_idx={scene_idx}, pipe_id={true_pipe_id}")
            pipe_label = int(pipe_idx)
            severity_flow_m3h = severity_flow_true
            severity_target = float(np.clip(severity_flow_m3h / self.severity_scale, 0.0, 1.0))
            region_label_out = int(region_label)
        else:
            pipe_label = self.pipe_ignore_index
            severity_flow_m3h = 0.0
            severity_target = 0.0
            region_label_out = self.region_ignore_index

        sample = {
            "scenario_id": meta["scenario_id"],
            "leak_scenario_id": meta["leak_scenario_id"],
            "baseline_scenario_id": meta["baseline_scenario_id"],
            "scene_uid": meta["scene_uid"],
            "split": str(meta["split"]),
            "sample_type": sample_type,
            "bucket": bucket,
            "t": str(meta["timestamps"][t]),
            "first_activation_t": str(meta["timestamps"][int(meta["first_activation"])]),
            "pipe_id": true_pipe_id,
            "pipe_idx": pipe_idx,
            "target_pipe_idx": pipe_idx,
            "is_target_pipe": bool(pipe_idx >= 0),
            "region_label": torch.tensor(region_label_out, dtype=torch.long),
            "region_name": region_name,
            "event_target": torch.tensor(event_target, dtype=torch.float32),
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
        if self.use_precomputed_predictor:
            predictor_pred = meta.get("predictor_pred")
            if predictor_pred is None:
                raise ValueError(f"Precomputed predictor prediction is missing for scene_idx={scene_idx}")
            predictor_pred_seg = np.asarray(predictor_pred, dtype=np.float32)[sl]
            if predictor_pred_seg.shape != leak_noisy_seg.shape:
                raise ValueError(f"predictor_pred segment shape mismatch for scene_idx={scene_idx}, t={t}: got {predictor_pred_seg.shape}, expected {leak_noisy_seg.shape}")
            sample["predictor_pred_seg"] = torch.from_numpy(np.ascontiguousarray(predictor_pred_seg))
        return sample

    

# -----------------------------------------------------------------------------
# Predictor corpus and window dataset
# -----------------------------------------------------------------------------


_PREDICTOR_BUCKET_TO_CODE = {"clean": 0, "cross_onset": 1, "post_onset": 2, "stable": 3}
_PREDICTOR_CODE_TO_BUCKET = {v: k for k, v in _PREDICTOR_BUCKET_TO_CODE.items()}
_PREDICTOR_SAMPLING_BUCKETS = set(_PREDICTOR_BUCKET_TO_CODE.keys()) | {"onset"}


def _decode_h5_str(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.bytes_):
        return x.astype(str)
    return str(x)


def _load_flat_timeseries_from_h5(h5: Any, prefix: str, group_idx: int) -> Optional[Dict[str, Any]]:
    """Load one variable-length timeseries entry written by predictor_generation.py.

    The flat HDF5 format stores per-group offsets/lengths and shared value arrays:
      {prefix}_offsets, {prefix}_lengths, {prefix}_timestamps, {prefix}_values,
      {prefix}_columns_json, {prefix}_meta_json.
    """
    off_key = f"{prefix}_offsets"
    len_key = f"{prefix}_lengths"
    if off_key not in h5 or len_key not in h5:
        return None
    offset = int(h5[off_key][group_idx])
    length = int(h5[len_key][group_idx])
    cols_json = _decode_h5_str(h5[f"{prefix}_columns_json"][group_idx]) if f"{prefix}_columns_json" in h5 else ""
    meta_json = _decode_h5_str(h5[f"{prefix}_meta_json"][group_idx]) if f"{prefix}_meta_json" in h5 else ""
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


def _reorder_matrix_columns_np(values: np.ndarray, cols: Sequence[str], expected_cols: Sequence[str], *, what: str) -> np.ndarray:
    col_to_idx = {str(c): i for i, c in enumerate(cols)}
    missing = [str(c) for c in expected_cols if str(c) not in col_to_idx]
    if missing:
        raise ValueError(f"Missing columns in {what}: {missing[:10]} (and {max(0, len(missing)-10)} more)")
    order = [col_to_idx[str(c)] for c in expected_cols]
    return np.asarray(values[:, order], dtype=np.float32)


def _load_manifest_with_root(data_root: str | Path, manifest_name: str = "manifest.jsonl") -> List[Dict[str, Any]]:
    data_root = Path(data_root)
    rows = _filter_ok(_read_manifest_jsonl(data_root / manifest_name))
    for r in rows:
        r.setdefault("data_root", str(data_root))
    return rows


def _infer_sensor_ids_from_predictor_rows(scene_rows: Sequence[Dict[str, Any]]) -> List[str]:
    if not scene_rows:
        raise ValueError("Cannot infer sensor_ids from empty predictor scene rows")
    row = scene_rows[0]
    h5_path = _require_h5_full_path(row)
    group_idx = int(row["h5_group_index"])
    with h5py.File(str(h5_path), "r") as h5:
        for prefix in ("observed_sensors", "observed_sensors_gt"):
            ent = _load_flat_timeseries_from_h5(h5, prefix, group_idx)
            if ent is not None and ent.get("columns"):
                return [str(c) for c in ent["columns"]]
    raise ValueError(f"Unable to infer sensor_ids from {h5_path}, group_idx={group_idx}")


def _parse_optional_intervals(stable_intervals: Optional[Sequence[Tuple[Any, Any]]]) -> Optional[List[Tuple[pd.Timestamp, pd.Timestamp]]]:
    if stable_intervals is None:
        return None
    out: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    for item in stable_intervals:
        if isinstance(item, dict):
            st = item.get("start") or item.get("start_datetime")
            ed = item.get("end") or item.get("end_datetime")
        else:
            st, ed = item
        st_ts = pd.Timestamp(st)
        ed_ts = pd.Timestamp(ed)
        if ed_ts <= st_ts:
            raise ValueError(f"Invalid stable interval: start={st_ts}, end={ed_ts}")
        out.append((st_ts, ed_ts))
    return out


def _build_stable_mask(timestamps: pd.DatetimeIndex, stable_intervals: Optional[Sequence[Tuple[Any, Any]]]) -> np.ndarray:
    mask = np.ones((len(timestamps),), dtype=np.bool_)
    intervals = _parse_optional_intervals(stable_intervals)
    if intervals is None:
        return mask
    mask[:] = False
    for st, ed in intervals:
        mask |= np.asarray((timestamps >= st) & (timestamps <= ed), dtype=np.bool_)
    return mask


class PredictorScenarioCorpus:
    """In-memory corpus for lightweight Predictor training."""

    def __init__(
        self,
        scene_rows: Sequence[Dict[str, Any]],
        *,
        sensor_ids: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        step_min: int = 5,
        q0: float = 1e-6,
    ) -> None:
        if sensor_ids is None:
            sensor_ids = _infer_sensor_ids_from_predictor_rows(scene_rows)
        self._init_empty(sensor_ids=sensor_ids, standardizer=standardizer, step_min=step_min, q0=q0)
        self._load_simulation_rows(scene_rows)

    @classmethod
    def from_manifest(
        cls,
        data_root: str | Path,
        *,
        manifest_name: str = "manifest.jsonl",
        sensor_ids: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        step_min: int = 5,
        q0: float = 1e-6,
        max_scenes: Optional[int] = None,
    ) -> "PredictorScenarioCorpus":
        rows = _load_manifest_with_root(data_root, manifest_name=manifest_name)
        if max_scenes is not None:
            rows = rows[: int(max_scenes)]
        return cls(rows, sensor_ids=sensor_ids, standardizer=standardizer, step_min=step_min, q0=q0)

    @classmethod
    def from_observation_csv(
        cls,
        csv_path: str | Path,
        *,
        sensor_ids: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        step_min: int = 5,
        target_mode: str = "raw",
        smooth_window_steps: int = 5,
        stable_intervals: Optional[Sequence[Tuple[Any, Any]]] = None,
        scene_uid: Optional[str] = None,
        scenario_id: Optional[str] = None,
    ) -> "PredictorScenarioCorpus":
        """Build a corpus from one historical observation CSV.

        Args:
            target_mode: "raw" uses the same observation as target. "smooth" uses a centered rolling mean as target to reduce sensor noise during calibration.
            stable_intervals: optional list of (start, end) timestamps. Dataset sampling
                will only draw stable samples whose target time and input window are inside these intervals.
        """
        csv_path = Path(csv_path)
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        if sensor_ids is None:
            sensor_ids = [str(c) for c in df.columns]
        df = _ensure_sensor_order(df, sensor_ids)
        timestamps = pd.DatetimeIndex(df.index)
        observed = df.to_numpy(dtype=np.float32, copy=True)
        mode = str(target_mode).lower()
        if mode == "raw":
            target = observed.copy()
        elif mode == "smooth":
            win = max(1, int(smooth_window_steps))
            target_df = df.rolling(window=win, center=True, min_periods=1).mean()
            target = target_df.to_numpy(dtype=np.float32, copy=True)
        else:
            raise ValueError(f"Unknown target_mode={target_mode}; expected raw or smooth")

        obj = cls.__new__(cls)
        obj._init_empty(sensor_ids=sensor_ids, standardizer=standardizer, step_min=step_min, q0=1e-6)
        if standardizer is not None:
            observed = standardizer.transform(observed).astype(np.float32, copy=False)
            target = standardizer.transform(target).astype(np.float32, copy=False)
        stable_mask = _build_stable_mask(timestamps, stable_intervals)
        uid = str(scene_uid or csv_path.stem)
        sid = str(scenario_id or uid)
        obj._add_scene(
            scenario_id=sid,
            observed_scenario_id=sid,
            scene_uid=uid,
            source="observation",
            split="",
            data_root=str(csv_path.parent),
            timestamps=timestamps,
            observed=observed,
            observed_gt=target,
            observed_leak_flow=None,
            first_activation=None,
            onset_pipe_id=None,
            known_pipe_ids=[],
            state_id="observation",
            meta={
                "csv_path": str(csv_path),
                "target_mode": mode,
                "smooth_window_steps": int(smooth_window_steps),
                "stable_intervals": stable_intervals,
            },
            stable_mask=stable_mask,
        )
        return obj

    def _init_empty(
        self,
        *,
        sensor_ids: Sequence[str],
        standardizer: Optional[SensorStandardizer],
        step_min: int,
        q0: float,
    ) -> None:
        self.sensor_ids = [str(s) for s in sensor_ids]
        self.standardizer = standardizer
        self.step_min = int(step_min)
        self.q0 = float(q0)

        self.scene_ids: List[str] = []
        self.scene_uid_list: List[str] = []
        self.scene_uid_to_idx: Dict[str, int] = {}
        self.scene_source: List[str] = []
        self.scene_split: List[str] = []
        self.scene_data_root: List[str] = []
        self.observed_scenario_ids: List[str] = []
        self.scene_timestamps: List[pd.DatetimeIndex] = []
        self.time_feat_list: List[np.ndarray] = []

        self.observed_list: List[np.ndarray] = []
        self.observed_gt_list: List[Optional[np.ndarray]] = []
        self.observed_leak_flow_list: List[Optional[np.ndarray]] = []
        self.stable_mask_list: List[Optional[np.ndarray]] = []

        self.scene_first_activation: List[Optional[int]] = []
        self.scene_onset_pipe_ids: List[Optional[str]] = []
        self.scene_known_pipe_ids: List[List[str]] = []
        self.scene_state_ids: List[str] = []
        self.scene_meta: List[Dict[str, Any]] = []

    def _load_simulation_rows(self, scene_rows: Sequence[Dict[str, Any]]) -> None:
        seen_scene_keys: set[str] = set()
        h5_handles: Dict[str, Any] = {}
        try:
            for r in scene_rows:
                scene_uid = _require_scene_uid(r)
                if scene_uid in seen_scene_keys:
                    continue
                seen_scene_keys.add(scene_uid)

                h5_path = _require_h5_full_path(r)
                h5_key = str(h5_path)
                if h5_key not in h5_handles:
                    h5_handles[h5_key] = h5py.File(str(h5_path), "r")
                h5 = h5_handles[h5_key]
                group_idx = int(r["h5_group_index"])

                observed = _load_flat_timeseries_from_h5(h5, "observed_sensors", group_idx)
                observed_gt = _load_flat_timeseries_from_h5(h5, "observed_sensors_gt", group_idx)
                observed_flow = _load_flat_timeseries_from_h5(h5, "observed_leak_flow_m3h", group_idx)
                required = {"observed_sensors": observed}
                missing = [k for k, v in required.items() if v is None]
                if missing:
                    raise ValueError(f"Missing required predictor HDF5 entries for group_idx={group_idx}: {missing}")

                T = int(observed["values"].shape[0])
                for name, ent in {"observed_sensors_gt": observed_gt, "observed_leak_flow_m3h": observed_flow}.items():
                    if ent is None:
                        continue
                    if int(ent["values"].shape[0]) != T:
                        raise ValueError(f"Length mismatch for group_idx={group_idx}: {name}={ent['values'].shape[0]} vs observed_sensors={T}")
                    if not np.array_equal(ent["timestamps_ns"], observed["timestamps_ns"]):
                        raise ValueError(f"Timestamp mismatch for group_idx={group_idx}: {name} vs observed_sensors")

                obs_arr = _reorder_matrix_columns_np(observed["values"], observed["columns"], self.sensor_ids, what="observed_sensors")
                obs_gt_arr = None if observed_gt is None else _reorder_matrix_columns_np(observed_gt["values"], observed_gt["columns"], self.sensor_ids, what="observed_sensors_gt")

                if self.standardizer is not None:
                    obs_arr = self.standardizer.transform(obs_arr).astype(np.float32, copy=False)
                    if obs_gt_arr is not None:
                        obs_gt_arr = self.standardizer.transform(obs_gt_arr).astype(np.float32, copy=False)

                obs_flow_arr = None if observed_flow is None else np.asarray(observed_flow["values"], dtype=np.float32)

                onset_pipe_id = None if r.get("onset_pipe_id") is None else str(r.get("onset_pipe_id"))
                first_activation: Optional[int] = None
                if onset_pipe_id is not None and obs_flow_arr is not None and observed_flow is not None:
                    flow_cols = [str(c) for c in observed_flow.get("columns", [])]
                    if onset_pipe_id in flow_cols:
                        q = obs_flow_arr[:, flow_cols.index(onset_pipe_id)]
                        active = np.asarray(q > self.q0, dtype=np.bool_)
                        if np.any(active):
                            first_activation = int(np.argmax(active))

                timestamps = pd.to_datetime(np.asarray(observed["timestamps_ns"], dtype=np.int64))
                meta_obj: Dict[str, Any] = {}
                # Prefer generation-time group metadata if present in HDF5, otherwise use manifest row.
                if "group_meta_json" in h5:
                    try:
                        meta_obj = json.loads(_decode_h5_str(h5["group_meta_json"][group_idx]))
                    except Exception:
                        meta_obj = {}
                if not meta_obj:
                    meta_obj = dict(r)

                self._add_scene(
                    scenario_id=str(r.get("observed_scenario_id", scene_uid)),
                    observed_scenario_id=str(r.get("observed_scenario_id", scene_uid)),
                    scene_uid=scene_uid,
                    source="simulation",
                    split=str(r.get("split", "")),
                    data_root=str(r.get("data_root", "")),
                    timestamps=pd.DatetimeIndex(timestamps),
                    observed=obs_arr,
                    observed_gt=obs_gt_arr,
                    observed_leak_flow=obs_flow_arr,
                    first_activation=first_activation,
                    onset_pipe_id=onset_pipe_id,
                    known_pipe_ids=[str(x) for x in r.get("known_pipe_ids", [])],
                    state_id=str(r.get("state_id", meta_obj.get("state_id", ""))),
                    meta=meta_obj,
                    stable_mask=None,
                )
        finally:
            for h5 in h5_handles.values():
                try:
                    h5.close()
                except Exception:
                    pass

    def _add_scene(
        self,
        *,
        scenario_id: str,
        observed_scenario_id: str,
        scene_uid: str,
        source: str,
        split: str,
        data_root: str,
        timestamps: pd.DatetimeIndex,
        observed: np.ndarray,
        observed_gt: Optional[np.ndarray],
        observed_leak_flow: Optional[np.ndarray],
        first_activation: Optional[int],
        onset_pipe_id: Optional[str],
        known_pipe_ids: Sequence[str],
        state_id: str,
        meta: Dict[str, Any],
        stable_mask: Optional[np.ndarray],
    ) -> None:
        if observed.ndim != 2:
            raise ValueError(f"observed must be 2D [T,N], got shape={observed.shape}")
        T = int(observed.shape[0])
        if len(timestamps) != T:
            raise ValueError(f"Timestamp length mismatch: len={len(timestamps)}, T={T}")
        if stable_mask is not None and int(stable_mask.shape[0]) != T:
            raise ValueError(f"stable_mask length mismatch: {stable_mask.shape[0]} vs T={T}")
        if observed_gt is not None and observed_gt.shape != observed.shape:
            raise ValueError(f"observed_gt shape mismatch: {observed_gt.shape} vs {observed.shape}")

        idx = len(self.scene_ids)
        self.scene_ids.append(str(scenario_id))
        self.scene_uid_list.append(str(scene_uid))
        self.scene_uid_to_idx[str(scene_uid)] = idx
        self.scene_source.append(str(source))
        self.scene_split.append(str(split))
        self.scene_data_root.append(str(data_root))
        self.observed_scenario_ids.append(str(observed_scenario_id))
        self.scene_timestamps.append(pd.DatetimeIndex(timestamps))
        self.time_feat_list.append(np.ascontiguousarray(make_time_features(pd.DatetimeIndex(timestamps))))
        self.observed_list.append(np.ascontiguousarray(observed.astype(np.float32, copy=False)))
        self.observed_gt_list.append(None if observed_gt is None else np.ascontiguousarray(observed_gt.astype(np.float32, copy=False)))
        self.observed_leak_flow_list.append(None if observed_leak_flow is None else np.ascontiguousarray(observed_leak_flow.astype(np.float32, copy=False)))
        self.stable_mask_list.append(None if stable_mask is None else np.ascontiguousarray(stable_mask.astype(np.bool_, copy=False)))
        self.scene_first_activation.append(None if first_activation is None else int(first_activation))
        self.scene_onset_pipe_ids.append(None if onset_pipe_id is None else str(onset_pipe_id))
        self.scene_known_pipe_ids.append([str(x) for x in known_pipe_ids])
        self.scene_state_ids.append(str(state_id))
        self.scene_meta.append(dict(meta))

    def get_sensor_node_ids(self) -> List[str]:
        return list(self.sensor_ids)

    def scene_idx_from_rows(self, rows: Sequence[Dict[str, Any]]) -> List[int]:
        out: List[int] = []
        for r in rows:
            key = _require_scene_uid(r)
            if key not in self.scene_uid_to_idx:
                raise KeyError(f"scene row not found in predictor corpus: scene_uid={key}")
            out.append(int(self.scene_uid_to_idx[key]))
        return out

    def get_scene_arrays(self, scene_idx: int) -> Dict[str, Any]:
        return {
            "scenario_id": self.scene_ids[scene_idx],
            "observed_scenario_id": self.observed_scenario_ids[scene_idx],
            "scene_uid": self.scene_uid_list[scene_idx],
            "source": self.scene_source[scene_idx],
            "split": self.scene_split[scene_idx],
            "data_root": self.scene_data_root[scene_idx],
            "timestamps": self.scene_timestamps[scene_idx],
            "time_feat": self.time_feat_list[scene_idx],
            "observed": self.observed_list[scene_idx],
            "observed_gt": self.observed_gt_list[scene_idx],
            "observed_leak_flow": self.observed_leak_flow_list[scene_idx],
            "first_activation": self.scene_first_activation[scene_idx],
            "onset_pipe_id": self.scene_onset_pipe_ids[scene_idx],
            "known_pipe_ids": list(self.scene_known_pipe_ids[scene_idx]),
            "state_id": self.scene_state_ids[scene_idx],
            "stable_mask": self.stable_mask_list[scene_idx],
            "meta": dict(self.scene_meta[scene_idx]),
        }


class PredictorWindowDataset(Dataset):
    """Window dataset for lightweight Predictor training.

    The target time index ``t`` uses:
        x_hist = input_source[t-window_steps:t]
        y      = target_source[t]

    Training supports two pre-sampled modes:
      - ``scene_balanced``: each scene contributes ``samples_per_scene`` windows;
      - ``epoch_random``: each epoch contains ``samples_per_epoch`` windows, each sampled by ``seed + idx`` style random scene/time selection.

    Evaluation/test mode ignores ``sampling_mode`` and enumerates clean windows with ``eval_stride``.
    """

    _VALID_SAMPLING_MODES = {"scene_balanced", "epoch_random"}

    def __init__(
        self,
        corpus: PredictorScenarioCorpus,
        scene_indices: Sequence[int],
        *,
        window_steps: int = 36,
        train_mode: bool = True,
        sampling_mode: str = "scene_balanced",
        samples_per_scene: int = 1,
        samples_per_epoch: int = 100000,
        eval_stride: int = 1,
        input_source: str = "observed",
        target_source: str = "observed_gt",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.corpus = corpus
        self.scene_indices = [int(x) for x in scene_indices]
        self.window_steps = int(window_steps)
        if self.window_steps <= 0:
            raise ValueError("window_steps must be positive")

        self.train_mode = bool(train_mode)
        self.sampling_mode = str(sampling_mode).lower()
        if self.sampling_mode not in self._VALID_SAMPLING_MODES:
            raise ValueError(f"Unknown sampling_mode={self.sampling_mode}; valid={sorted(self._VALID_SAMPLING_MODES)}")

        self.samples_per_scene = int(samples_per_scene)
        self.samples_per_epoch = int(samples_per_epoch)
        if self.train_mode:
            if self.sampling_mode == "scene_balanced" and self.samples_per_scene <= 0:
                raise ValueError("samples_per_scene must be > 0 when sampling_mode='scene_balanced'")
            if self.sampling_mode == "epoch_random" and self.samples_per_epoch <= 0:
                raise ValueError("samples_per_epoch must be > 0 when sampling_mode='epoch_random'")

        self.eval_stride = int(eval_stride)
        if self.eval_stride <= 0:
            raise ValueError("eval_stride must be >= 1")
        self.input_source = str(input_source)
        self.target_source = str(target_source)
        self.seed = int(seed)

        allowed_sources = {"observed", "observed_gt"}
        if self.input_source not in allowed_sources:
            raise ValueError(f"Unknown input_source={self.input_source}; valid={sorted(allowed_sources)}")
        if self.target_source not in allowed_sources:
            raise ValueError(f"Unknown target_source={self.target_source}; valid={sorted(allowed_sources)}")

        self.plan_scene_idx: np.ndarray
        self.plan_t: np.ndarray
        self.plan_bucket: np.ndarray
        if self.train_mode:
            self.resample_epoch(self.seed)
        else:
            self._build_eval_plan()

    def get_sensor_node_ids(self) -> List[str]:
        return self.corpus.get_sensor_node_ids()

    def _get_array(self, meta: Dict[str, Any], key: str) -> np.ndarray:
        arr = meta.get(key)
        if arr is None:
            raise ValueError(f"Requested {key}, but it is not available for scene_uid={meta.get('scene_uid')}")
        return np.asarray(arr, dtype=np.float32)

    def _valid_clean_candidate_times(self, meta: Dict[str, Any]) -> np.ndarray:
        """Return target indices whose input window and target are clean.

        The model uses x[t-window_steps:t] -> y[t].  Therefore the minimum target index is ``window_steps``.
        For onset scenes, require ``t`` to be strictly before first_activation so the target itself is also clean.
        Observation scenes optionally respect stable intervals.
        """
        T = int(meta["observed"].shape[0])
        min_t = int(self.window_steps)
        if T <= min_t:
            return np.asarray([], dtype=np.int64)

        all_t = np.arange(min_t, T, dtype=np.int64)
        source = str(meta.get("source", "simulation"))

        if source == "observation":
            stable_mask = meta.get("stable_mask")
            if stable_mask is None:
                return all_t
            stable_mask = np.asarray(stable_mask, dtype=np.bool_)
            keep: List[int] = []
            for t in all_t.tolist():
                # Require the whole input window and target time to lie in stable intervals.
                if bool(np.all(stable_mask[int(t) - self.window_steps: int(t) + 1])):
                    keep.append(int(t))
            return np.asarray(keep, dtype=np.int64)

        first_activation = meta.get("first_activation")
        if first_activation is None:
            return all_t

        tau = int(first_activation)
        return all_t[all_t < tau].astype(np.int64, copy=False)

    def _append_clean_items(self, items_scene: List[int], items_t: List[int], scene_idx: int, times: Sequence[int]) -> None:
        code = int(_PREDICTOR_BUCKET_TO_CODE["clean"])
        for t in times:
            items_scene.append(int(scene_idx))
            items_t.append(int(t))

    def _finalize_plan(self, items_scene: List[int], items_t: List[int]) -> None:
        self.plan_scene_idx = np.asarray(items_scene, dtype=np.int32)
        self.plan_t = np.asarray(items_t, dtype=np.int32)
        self.plan_bucket = np.full((len(items_scene),), int(_PREDICTOR_BUCKET_TO_CODE["clean"]), dtype=np.int8)

    def resample_epoch(self, seed: Optional[int] = None) -> None:
        if not self.train_mode:
            return

        base_seed = self.seed if seed is None else int(seed)
        items_scene: List[int] = []
        items_t: List[int] = []

        valid_scenes: List[Tuple[int, np.ndarray]] = []
        for scene_idx in self.scene_indices:
            meta = self.corpus.get_scene_arrays(int(scene_idx))
            cand = self._valid_clean_candidate_times(meta)
            if cand.size > 0:
                valid_scenes.append((int(scene_idx), cand))
        if not valid_scenes:
            raise RuntimeError("No clean predictor windows are available for the selected scenes")

        if self.sampling_mode == "epoch_random":
            scene_only = [x[0] for x in valid_scenes]
            cand_by_scene = {int(s): c for s, c in valid_scenes}
            for idx in range(int(self.samples_per_epoch)):
                rng = np.random.default_rng(int(base_seed) + int(idx))
                scene_idx = int(rng.choice(scene_only))
                cand = cand_by_scene[scene_idx]
                t = int(rng.choice(cand))
                items_scene.append(scene_idx)
                items_t.append(t)
        elif self.sampling_mode == "scene_balanced":
            rng = np.random.default_rng(base_seed)
            scene_order = [x[0] for x in valid_scenes]
            rng.shuffle(scene_order)
            cand_by_scene = {int(s): c for s, c in valid_scenes}
            for scene_idx in scene_order:
                cand = cand_by_scene[int(scene_idx)]
                replace = bool(cand.size < int(self.samples_per_scene))
                sel = rng.choice(cand, size=int(self.samples_per_scene), replace=replace)
                for t in np.sort(sel).tolist():
                    items_scene.append(int(scene_idx))
                    items_t.append(int(t))
        else:
            raise ValueError(f"Unknown sampling_mode={self.sampling_mode}")

        self._finalize_plan(items_scene, items_t)

    def _build_eval_plan(self) -> None:
        items_scene: List[int] = []
        items_t: List[int] = []
        for scene_idx in self.scene_indices:
            meta = self.corpus.get_scene_arrays(int(scene_idx))
            cand = self._valid_clean_candidate_times(meta)
            sel = cand[:: self.eval_stride]
            for t in sel.tolist():
                items_scene.append(int(scene_idx))
                items_t.append(int(t))
        self._finalize_plan(items_scene, items_t)

    def __len__(self) -> int:
        return int(self.plan_scene_idx.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_idx = int(self.plan_scene_idx[idx])
        t = int(self.plan_t[idx])
        bucket_code = int(self.plan_bucket[idx])
        bucket = _PREDICTOR_CODE_TO_BUCKET[bucket_code]
        meta = self.corpus.get_scene_arrays(scene_idx)

        x_arr = self._get_array(meta, self.input_source)
        y_arr = self._get_array(meta, self.target_source)
        sl = slice(t - self.window_steps, t)
        x_hist = x_arr[sl]
        if int(x_hist.shape[0]) != int(self.window_steps):
            raise ValueError(f"Window length mismatch for scene_idx={scene_idx}, t={t}: got {x_hist.shape[0]}, expect {self.window_steps}")
        y = y_arr[t]
        time_feat = np.asarray(meta["time_feat"], dtype=np.float32)
        time_hist = time_feat[sl]
        time_target = time_feat[t]

        first_activation = meta.get("first_activation")
        first_activation_t = "" if first_activation is None else str(meta["timestamps"][int(first_activation)])
        if first_activation is not None and int(t) >= int(first_activation):
            raise ValueError(f"Selected non-clean predictor sample for scene_idx={scene_idx}, t={t}, first_activation={first_activation}")

        sample = {
            "scene_uid": str(meta["scene_uid"]),
            "bucket": bucket,
            "t_idx": torch.tensor(t, dtype=torch.long),
            "x_hist": torch.from_numpy(np.ascontiguousarray(x_hist.astype(np.float32, copy=False))),
            "y": torch.from_numpy(np.ascontiguousarray(y.astype(np.float32, copy=False))),
            "time_hist": torch.from_numpy(np.ascontiguousarray(time_hist.astype(np.float32, copy=False))),
            "time_target": torch.from_numpy(np.ascontiguousarray(time_target.astype(np.float32, copy=False))),
        }

        # Optional diagnostics for analysis. They are present only when available.
        obs_flow = meta.get("observed_leak_flow")
        if obs_flow is not None:
            obs_flow_arr = np.asarray(obs_flow, dtype=np.float32)
            if obs_flow_arr.ndim == 2 and 0 <= t < obs_flow_arr.shape[0]:
                sample["observed_leak_flow_t"] = torch.from_numpy(np.ascontiguousarray(obs_flow_arr[t].astype(np.float32, copy=False)))
        return sample
