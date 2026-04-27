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
    if row.get("scene_uid") is None:
        raise ValueError("Each scene row must include 'scene_uid'")
    return str(row["scene_uid"])


def _require_h5_full_path(row: Dict[str, Any]) -> Path:
    if row.get("h5_full_path") is None:
        raise ValueError("Each scene row must include absolute 'h5_full_path'")
    return Path(str(row["h5_full_path"]))


def _normalize_pipe_list(row: Dict[str, Any]) -> List[str]:
    vals = row.get("leak_pipe_ids", None)
    if vals is None:
        if row.get("pipe_id") is None:
            raise ValueError(f"Cannot infer leak_pipe_ids from row keys={list(row.keys())}")
        return [str(row["pipe_id"])]
    if isinstance(vals, str):
        try:
            vals = json.loads(vals)
        except Exception:
            vals = [x.strip() for x in vals.split(",") if x.strip()]
    return [str(x) for x in vals]


# -----------------------------------------------------------------------------
# In-memory multi-leak corpus
# -----------------------------------------------------------------------------
class MultiLeakScenarioCorpus:
    "In-memory paired leak/baseline corpus supporting 1/2/3-leak scenes loaded from flat HDF5 shards."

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
            pid_set = set()
            for r in scene_rows:
                pid_set.update(_normalize_pipe_list(r))
            pipe_ids = sorted(str(x) for x in pid_set)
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
        self.scene_cardinality: List[int] = []
        self.scene_combo_key: List[str] = []
        self.scene_timestamps: List[pd.Index] = []

        self.leak_noisy_list: List[np.ndarray] = []
        self.baseline_noisy_list: List[np.ndarray] = []
        self.leak_gt_list: List[np.ndarray] = []
        self.baseline_gt_list: List[np.ndarray] = []
        self.time_feat_list: List[np.ndarray] = []

        self.scene_leak_pipe_ids: List[List[str]] = []
        self.scene_leak_pipe_indices: List[np.ndarray] = []
        self.scene_active_member_mask: List[np.ndarray] = []
        self.scene_any_active_idx: List[np.ndarray] = []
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
                return x.decode('utf-8')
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
            cols_json = _decode_str(h5[f"{prefix}_columns_json"][group_idx]) if f"{prefix}_columns_json" in h5 else ''
            meta_json = _decode_str(h5[f"{prefix}_meta_json"][group_idx]) if f"{prefix}_meta_json" in h5 else ''
            if offset < 0 or length <= 0:
                return None
            ts = np.asarray(h5[f"{prefix}_timestamps"][offset: offset + length], dtype=np.int64)
            vals = np.asarray(h5[f"{prefix}_values"][offset: offset + length], dtype=np.float32)
            cols = json.loads(cols_json) if cols_json else []
            meta_obj = json.loads(meta_json) if meta_json else {}
            return {
                'timestamps_ns': ts,
                'values': vals,
                'columns': [str(c) for c in cols],
                'meta': meta_obj,
            }

        def _reorder_matrix_columns(values: np.ndarray, cols: Sequence[str], expected_cols: Sequence[str], *, what: str) -> np.ndarray:
            col_to_idx = {str(c): i for i, c in enumerate(cols)}
            missing = [str(c) for c in expected_cols if str(c) not in col_to_idx]
            if missing:
                raise ValueError(f"Missing columns in {what}: {missing[:10]} (and {max(0, len(missing)-10)} more)")
            order = [col_to_idx[str(c)] for c in expected_cols]
            return np.asarray(values[:, order], dtype=np.float32)

        def _build_scene_payload_from_h5(row: Dict[str, Any], h5: Any, early_steps: int) -> Dict[str, Any]:
            group_idx = int(row['h5_group_index'])
            leak_pipe_ids = [str(x) for x in _normalize_pipe_list(row)]
            leak_noisy = _load_timeseries_from_h5(h5, 'leak_sensors', group_idx)
            baseline_noisy = _load_timeseries_from_h5(h5, 'baseline_sensors', group_idx)
            leak_gt = _load_timeseries_from_h5(h5, 'leak_sensors_gt', group_idx)
            baseline_gt = _load_timeseries_from_h5(h5, 'baseline_sensors_gt', group_idx)
            leak_flow = _load_timeseries_from_h5(h5, 'leak_flow_m3h', group_idx)
            required = {
                'leak_sensors': leak_noisy,
                'baseline_sensors': baseline_noisy,
                'leak_sensors_gt': leak_gt,
                'baseline_sensors_gt': baseline_gt,
                'leak_flow_m3h': leak_flow,
            }
            missing = [k for k, v in required.items() if v is None]
            if missing:
                raise ValueError(f"Missing required HDF5 entries for group_idx={group_idx}: {missing}")

            T = int(leak_noisy['values'].shape[0])
            for name, ent in required.items():
                if int(ent['values'].shape[0]) != T:
                    raise ValueError(f"Length mismatch for group_idx={group_idx}: {name}={ent['values'].shape[0]} vs leak_sensors={T}")
                if not np.array_equal(ent['timestamps_ns'], leak_noisy['timestamps_ns']):
                    raise ValueError(f"Timestamp mismatch for group_idx={group_idx}: {name} vs leak_sensors")

            leak_noisy_arr = _reorder_matrix_columns(leak_noisy['values'], leak_noisy['columns'], self.sensor_ids, what='leak_sensors')
            baseline_noisy_arr = _reorder_matrix_columns(baseline_noisy['values'], baseline_noisy['columns'], self.sensor_ids, what='baseline_sensors')
            leak_gt_arr = _reorder_matrix_columns(leak_gt['values'], leak_gt['columns'], self.sensor_ids, what='leak_sensors_gt')
            baseline_gt_arr = _reorder_matrix_columns(baseline_gt['values'], baseline_gt['columns'], self.sensor_ids, what='baseline_sensors_gt')
            q_mat = _reorder_matrix_columns(leak_flow['values'], leak_flow['columns'], leak_pipe_ids, what='leak_flow_m3h')

            active_member_mask = q_mat > self.q0
            any_active = np.any(active_member_mask, axis=1)
            if not np.any(any_active):
                raise ValueError(f"Leak scene {row.get('group_uid', group_idx)} has no active leak samples over q0={self.q0}")
            tau_any = int(np.argmax(any_active))
            any_active_idx = np.flatnonzero(any_active).astype(np.int64)
            early_end = int(min(tau_any + early_steps, T))
            early_idx = np.asarray([int(t) for t in any_active_idx.tolist() if int(t) < early_end], dtype=np.int64)
            late_idx = np.asarray([int(t) for t in any_active_idx.tolist() if int(t) >= early_end], dtype=np.int64)

            timestamps = pd.to_datetime(np.asarray(leak_noisy['timestamps_ns'], dtype=np.int64))
            time_feat = make_time_features(pd.DatetimeIndex(timestamps)).astype(np.float32)
            scene_uid = _require_scene_uid(row)
            source_id = str(row.get('leak_scenario_id', row.get('scenario_id', scene_uid)))
            return {
                'scene_id': source_id,
                'scene_uid': scene_uid,
                'leak_pipe_ids': leak_pipe_ids,
                'timestamps': pd.DatetimeIndex(timestamps),
                'leak_noisy': leak_noisy_arr,
                'baseline_noisy': baseline_noisy_arr,
                'leak_gt': leak_gt_arr,
                'baseline_gt': baseline_gt_arr,
                'time_feat': time_feat,
                'active_member_mask': active_member_mask.astype(np.bool_, copy=False),
                'any_active_idx': any_active_idx,
                'early_idx': early_idx,
                'late_idx': late_idx,
                'first_activation': tau_any,
                'early_end': early_end,
            }

        seen_scene_keys: set[str] = set()
        h5_handles: Dict[str, Any] = {}
        try:
            for r in scene_rows:
                scene_uid = _require_scene_uid(r)
                if scene_uid in seen_scene_keys:
                    continue
                seen_scene_keys.add(scene_uid)

                root = str(r['data_root'])
                split = str(r.get('split', ''))
                combo_key = str(r.get('combo_key', scene_uid))
                leak_pipe_ids = _normalize_pipe_list(r)
                if any(pid not in self.pipe_to_idx for pid in leak_pipe_ids):
                    bad = [pid for pid in leak_pipe_ids if pid not in self.pipe_to_idx]
                    raise ValueError(f"Unknown leak pipe ids {bad} for scene {scene_uid}")
                leak_pipe_indices = np.asarray([self.pipe_to_idx[pid] for pid in leak_pipe_ids], dtype=np.int64)
                card = int(r.get('cardinality', r.get('n_leaks', len(leak_pipe_ids))))

                h5_path = _require_h5_full_path(r)
                h5_key = str(h5_path)
                if h5_key not in h5_handles:
                    h5_handles[h5_key] = h5py.File(str(h5_path), 'r')
                payload = _build_scene_payload_from_h5(r, h5_handles[h5_key], early_steps)

                leak_noisy_arr = payload['leak_noisy']
                base_noisy_arr = payload['baseline_noisy']
                leak_gt_arr = payload['leak_gt']
                base_gt_arr = payload['baseline_gt']
                if self.standardizer is not None:
                    leak_noisy_arr = self.standardizer.transform(leak_noisy_arr).astype(np.float32, copy=False)
                    base_noisy_arr = self.standardizer.transform(base_noisy_arr).astype(np.float32, copy=False)
                    leak_gt_arr = self.standardizer.transform(leak_gt_arr).astype(np.float32, copy=False)
                    base_gt_arr = self.standardizer.transform(base_gt_arr).astype(np.float32, copy=False)

                scene_idx = len(self.scene_ids)
                self.scene_ids.append(str(payload['scene_id']))
                self.scene_uid_list.append(str(payload['scene_uid']))
                self.scene_uid_to_idx[str(payload['scene_uid'])] = scene_idx
                self.scene_data_root.append(root)
                self.scene_split.append(split)
                self.scene_cardinality.append(card)
                self.scene_combo_key.append(combo_key)
                self.scene_timestamps.append(payload['timestamps'])
                self.leak_noisy_list.append(np.ascontiguousarray(leak_noisy_arr))
                self.baseline_noisy_list.append(np.ascontiguousarray(base_noisy_arr))
                self.leak_gt_list.append(np.ascontiguousarray(leak_gt_arr))
                self.baseline_gt_list.append(np.ascontiguousarray(base_gt_arr))
                self.time_feat_list.append(np.ascontiguousarray(payload['time_feat']))
                self.scene_leak_pipe_ids.append(list(payload['leak_pipe_ids']))
                self.scene_leak_pipe_indices.append(leak_pipe_indices)
                self.scene_active_member_mask.append(np.ascontiguousarray(payload['active_member_mask'].astype(np.bool_)))
                self.scene_any_active_idx.append(np.ascontiguousarray(payload['any_active_idx'].astype(np.int64)))
                self.scene_early_idx.append(np.ascontiguousarray(payload['early_idx'].astype(np.int64)))
                self.scene_late_idx.append(np.ascontiguousarray(payload['late_idx'].astype(np.int64)))
                self.scene_first_activation.append(int(payload['first_activation']))
                self.scene_early_end.append(int(payload['early_end']))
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
            'scenario_id': self.scene_ids[scene_idx],
            'scene_uid': self.scene_uid_list[scene_idx],
            'data_root': self.scene_data_root[scene_idx],
            'split': self.scene_split[scene_idx],
            'combo_key': self.scene_combo_key[scene_idx],
            'scene_cardinality': int(self.scene_cardinality[scene_idx]),
            'timestamps': self.scene_timestamps[scene_idx],
            'leak_noisy': self.leak_noisy_list[scene_idx],
            'baseline_noisy': self.baseline_noisy_list[scene_idx],
            'leak_gt': self.leak_gt_list[scene_idx],
            'baseline_gt': self.baseline_gt_list[scene_idx],
            'time_feat': self.time_feat_list[scene_idx],
            'leak_pipe_ids': self.scene_leak_pipe_ids[scene_idx],
            'leak_pipe_indices': self.scene_leak_pipe_indices[scene_idx],
            'active_member_mask': self.scene_active_member_mask[scene_idx],
            'any_active_idx': self.scene_any_active_idx[scene_idx],
            'early_idx': self.scene_early_idx[scene_idx],
            'late_idx': self.scene_late_idx[scene_idx],
            'first_activation': int(self.scene_first_activation[scene_idx]),
            'early_end': int(self.scene_early_end[scene_idx]),
        }

# -----------------------------------------------------------------------------
# Window dataset
# -----------------------------------------------------------------------------
class MultiLeakWindowDataset(Dataset):
    "Window-level dataset over a multi-leak scene corpus. Current implementation samples from leak-active windows only."

    def __init__(
        self,
        corpus: MultiLeakScenarioCorpus,
        scene_indices: Sequence[int],
        *,
        l_pred_steps: int = 36,
        l_det_steps: int = 36,
        train_mode: bool = True,
        train_samples_per_scene: int = 1,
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
        self.train_samples_per_scene = int(train_samples_per_scene)
        if self.train_samples_per_scene <= 0:
            raise ValueError("train_samples_per_scene must be > 0")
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

        if self.train_mode:
            self.resample_epoch(self.seed)
        else:
            self._build_eval_plan()

    def get_sensor_node_ids(self) -> List[str]:
        return self.corpus.get_sensor_node_ids()

    def get_pipe_ids_in_order(self) -> List[str]:
        return self.corpus.get_pipe_ids_in_order()

    def _valid_candidate_times(self, meta: Dict[str, Any], source: str) -> np.ndarray:
        min_t = self.seg_len - 1
        if source == "all":
            cand = np.asarray(meta["any_active_idx"], dtype=np.int64)
        elif source == "early":
            cand = np.asarray(meta["early_idx"], dtype=np.int64)
        elif source == "late":
            cand = np.asarray(meta["late_idx"], dtype=np.int64)
        else:
            raise ValueError(f"Unknown source={source}")
        cand = cand[cand >= min_t]
        return cand.astype(np.int64, copy=False)

    def resample_epoch(self, seed: Optional[int] = None) -> None:
        if not self.train_mode:
            return
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []

        scene_ids = list(self.scene_indices)
        rng.shuffle(scene_ids)
        for scene_idx in scene_ids:
            meta = self.corpus.get_scene_arrays(scene_idx)
            cand = self._valid_candidate_times(meta, "all")
            if cand.size == 0:
                continue
            replace = bool(cand.size < self.train_samples_per_scene)
            sel = rng.choice(cand, size=self.train_samples_per_scene, replace=replace)
            for t in np.sort(sel).tolist():
                tt = int(t)
                bucket = 0 if tt < int(meta["early_end"]) else 1
                items_scene.append(int(scene_idx))
                items_t.append(tt)
                items_bucket.append(bucket)

        self.plan_scene_idx = np.asarray(items_scene, dtype=np.int32)
        self.plan_t = np.asarray(items_t, dtype=np.int32)
        self.plan_bucket = np.asarray(items_bucket, dtype=np.int8)

    def _build_eval_plan(self) -> None:
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []
        for scene_idx in self.scene_indices:
            meta = self.corpus.get_scene_arrays(scene_idx)
            cand = self._valid_candidate_times(meta, self.eval_source)
            if cand.size == 0:
                continue
            sel = cand[:: self.eval_stride]
            if sel.size == 0:
                sel = cand[:1]
            for t in sel.tolist():
                tt = int(t)
                bucket = 0 if tt < int(meta["early_end"]) else 1
                items_scene.append(int(scene_idx))
                items_t.append(tt)
                items_bucket.append(bucket)
        self.plan_scene_idx = np.asarray(items_scene, dtype=np.int32)
        self.plan_t = np.asarray(items_t, dtype=np.int32)
        self.plan_bucket = np.asarray(items_bucket, dtype=np.int8)

    def __len__(self) -> int:
        return int(self.plan_scene_idx.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_idx = int(self.plan_scene_idx[idx])
        t = int(self.plan_t[idx])
        bucket = "early" if int(self.plan_bucket[idx]) == 0 else "late"
        meta = self.corpus.get_scene_arrays(scene_idx)

        sl = slice(t - self.seg_len + 1, t + 1)
        leak_noisy_seg = meta["leak_noisy"][sl]
        baseline_noisy_seg = meta["baseline_noisy"][sl]
        leak_gt_seg = meta["leak_gt"][sl]
        baseline_gt_seg = meta["baseline_gt"][sl]
        time_seg = meta["time_feat"][sl]
        if leak_noisy_seg.shape[0] != self.seg_len:
            raise ValueError(f"Segment length mismatch for scene_idx={scene_idx}, t={t}: got {leak_noisy_seg.shape[0]}, expect {self.seg_len}")

        # Current active set at time t.
        member_mask_t = np.asarray(meta["active_member_mask"][t], dtype=np.bool_)
        leak_pipe_indices = np.asarray(meta["leak_pipe_indices"], dtype=np.int64)
        active_pipe_indices = leak_pipe_indices[member_mask_t]
        pipe_target = np.zeros((self.corpus.num_pipes,), dtype=np.float32)
        if active_pipe_indices.size > 0:
            pipe_target[active_pipe_indices] = 1.0
        det_target = np.float32(1.0 if active_pipe_indices.size > 0 else 0.0)
        current_cardinality = int(active_pipe_indices.size)

        return {
            "scenario_id": meta["scenario_id"],
            "scene_uid": meta["scene_uid"],
            "split": str(meta["split"]),
            "combo_key": str(meta["combo_key"]),
            "bucket": bucket,
            "t": str(meta["timestamps"][t]),
            "leak_noisy_seg": torch.from_numpy(leak_noisy_seg),
            "baseline_noisy_seg": torch.from_numpy(baseline_noisy_seg),
            "leak_gt_seg": torch.from_numpy(leak_gt_seg),
            "baseline_gt_seg": torch.from_numpy(baseline_gt_seg),
            "time_seg": torch.from_numpy(time_seg),
            "pipe_target": torch.from_numpy(pipe_target),
            "det_target": torch.tensor(det_target, dtype=torch.float32),
            "cardinality": current_cardinality,
            "scene_cardinality": int(meta["scene_cardinality"]),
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
# Old-fashion Dataset 1: Normal predictor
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


# ----------------------------
# Old-fashion Dataset 2: Leak detector (abrupt only)
# ----------------------------
@dataclass(frozen=True)
class DetectorSamplingConfig:
    # bucket probs (must sum to 1.0)
    p_early: float = 0.30
    p_late: float = 0.30
    p_pre: float = 0.20
    p_noleak: float = 0.20

    early_hours: float = 6.0
    pre_hours: float = 2.0

    q0: float = 1e-6  # leak flow threshold (m3/h) to define onset

    def validate(self) -> None:
        s = self.p_early + self.p_late + self.p_pre + self.p_noleak
        if abs(s - 1.0) > 1e-6:
            raise ValueError(f"Bucket probs must sum to 1.0, got {s}")


class AbruptLeakDetectorDataset(Dataset):
    """
    Returns a contiguous sensor segment ending at time t for training a leak detector.

    Key idea for residual sequence (L_det steps) using a 1-step predictor with window L_pred:
    - we return segment of length (L_pred + L_det), covering times [t-(L_pred+L_det)+1 .. t].

    Your training loop can compute residuals by sliding the predictor over this segment.

    Label:
    - softmax multi-class: (num_pipes + 1)
      - class in [0..num_pipes-1] = leaking pipe
      - class == num_pipes        = no-leak
    Buckets (as requested):
    - Early positive:    t in [tau, tau+6h)
    - Late positive:     t >= tau+6h
    - Pre-leak negative: t in [tau-2h, tau)
    - No-leak negative:  any t from no-leak scenarios
    """
    def __init__(
        self,
        leak_root: str | Path,
        l_pred_steps: int = 36,
        l_det_steps: int = 36,
        steps_per_epoch: int = 80000,
        seed: int = 123,
        sensor_ids: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        step_min: int = 5, # default report time step in dataset
        sampling: DetectorSamplingConfig = DetectorSamplingConfig(),
        cache_size: int = 32,
        include_leak_types: Tuple[str, ...] = ("abrupt",),
    ) -> None:
        super().__init__()
        self.leak_root = Path(leak_root)
        self.l_pred = int(l_pred_steps)
        self.l_det = int(l_det_steps)
        self.seg_len = self.l_pred + self.l_det
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)
        self.include_leak_types = tuple(include_leak_types)

        sampling.validate()
        self.sampling = sampling

        manifest = _filter_ok(_read_manifest_jsonl(self.leak_root / "manifest.jsonl"))

        # Split scenarios into leak vs no-leak
        leak_rows: List[Dict[str, Any]] = []
        noleak_rows: List[Dict[str, Any]] = []
        for r in manifest:
            kind = str(r.get("kind", "")).lower()
            leak_type = str(r.get("leak_type", None)).lower()
            pipe_id = r.get("pipe_id", None)

            if kind == "leak" and leak_type is not None and pipe_id is not None:
                if leak_type in self.include_leak_types:
                    leak_rows.append(r)
                else:
                    continue
            else:
                noleak_rows.append(r)

        self.leak_scene_ids = [r["scenario_id"] for r in leak_rows]
        self.noleak_scene_ids = [r["scenario_id"] for r in noleak_rows]

        # Build pipe_id -> class index mapping from leak rows
        pipe_ids = sorted({str(r["pipe_id"]) for r in leak_rows})
        self.pipe_ids_in_order = pipe_ids
        self.pipe_to_idx = {pid: i for i, pid in enumerate(pipe_ids)}
        self.num_pipes = len(pipe_ids)
        self.no_leak_class = self.num_pipes

        self.store = ScenarioStore(self.leak_root, sensor_ids=sensor_ids, standardizer=standardizer, cache_size=cache_size)
        
        # Precompute eligible time indices for each bucket per scenario
        self._bucket_times: Dict[str, Dict[str, np.ndarray]] = {}
        self._pipe_idx: Dict[str, int] = {}

        # step per hour
        self.step_min = step_min
        steps_per_hour = 60.0 / self.step_min
        early_steps = int(round(self.sampling.early_hours * steps_per_hour))
        pre_steps = int(round(self.sampling.pre_hours * steps_per_hour))
        if early_steps <= 0 or pre_steps <= 0:
            raise ValueError(f"Unreasonable values of early_steps ({early_steps}) or pre_steps ({pre_steps}).")

        for r in leak_rows:
            sid = r["scenario_id"]
            pid = str(r["pipe_id"])
            self._pipe_idx[sid] = self.pipe_to_idx[pid]

            data = self.store.get(sid)
            T = data.noisy.shape[0]

            # find onset tau using leak_flow_m3h.csv
            flow_path = self.leak_root / sid / "leak_flow_m3h.csv"
            df_q = pd.read_csv(flow_path, index_col=0, parse_dates=True)
            q = df_q[pid].to_numpy(dtype=np.float32)
            if len(q) != T:
                raise ValueError(f"Length mismatch leak_flow vs sensors in {sid}: {len(q)} vs {T}")

            active = q > float(self.sampling.q0)
            if not np.any(active):
                # should not happen for leak scenario; fallback to treat as no-leak
                tau = T  # no active region
            else:
                tau = int(np.argmax(active))  # first True

            # eligible t must have enough history to form segment of length seg_len ending at t
            t_min = self.seg_len - 1
            t_max = T - 1
            if t_max < t_min:
                # scene too short, skip by leaving empty buckets
                self._bucket_times[sid] = {"early": np.array([], dtype=np.int64), "late": np.array([], dtype=np.int64), "pre": np.array([], dtype=np.int64)}
                continue

            # buckets (inclusive/exclusive ranges on indices)
            early_start = tau
            early_end = min(tau + early_steps, T)  # exclusive
            pre_start = max(tau - pre_steps, 0)
            pre_end = tau
            late_start = min(tau + early_steps, T)
            late_end = T

            def _range_to_idx(a: int, b: int) -> np.ndarray:
                # [a, b) intersect [t_min, t_max+1)
                a2 = max(a, t_min)
                b2 = min(b, t_max + 1)
                if b2 <= a2:
                    return np.array([], dtype=np.int64)
                return np.arange(a2, b2, dtype=np.int64)

            early_idx = _range_to_idx(early_start, early_end)
            late_idx = _range_to_idx(late_start, late_end)
            pre_idx = _range_to_idx(pre_start, pre_end)

            self._bucket_times[sid] = {"early": early_idx, "late": late_idx, "pre": pre_idx}

        # precompute eligible indices for no-leak scenarios
        self._noleak_times: Dict[str, np.ndarray] = {}
        for sid in self.noleak_scene_ids:
            data = self.store.get(sid)
            T = data.noisy.shape[0]
            t_min = self.seg_len - 1
            t_max = T - 1
            if t_max < t_min:
                self._noleak_times[sid] = np.array([], dtype=np.int64)
            else:
                self._noleak_times[sid] = np.arange(t_min, t_max + 1, dtype=np.int64)

        # Filter out leak scenarios that have no usable bucket times at all
        usable_leak = []
        for sid in self.leak_scene_ids:
            bt = self._bucket_times.get(sid, {})
            if bt and (bt["early"].size + bt["late"].size + bt["pre"].size) > 0:
                usable_leak.append(sid)
        self.leak_scene_ids = usable_leak

        usable_noleak = [sid for sid in self.noleak_scene_ids if self._noleak_times.get(sid, np.array([], dtype=np.int64)).size > 0]
        self.noleak_scene_ids = usable_noleak

        if not self.leak_scene_ids:
            raise RuntimeError("No usable abrupt leak scenarios found. Check manifest filters and scene lengths.")
        if not self.noleak_scene_ids:
            raise RuntimeError("No usable no-leak scenarios found. Check manifest or scene lengths.")

        # cumulative probs for bucket choice
        self._cum = np.array(
            [
                self.sampling.p_early,
                self.sampling.p_early + self.sampling.p_late,
                self.sampling.p_early + self.sampling.p_late + self.sampling.p_pre,
                1.0
            ],
            dtype=np.float64
        )
        
        # Preload first scene to obtain sensor_ids
        self._sensor_ids = self.store.get(self.leak_scene_ids[0]).sensor_ids

    def get_sensor_node_ids(self):
        return self._sensor_ids
    
    def get_pipe_ids_in_order(self):
        return list(self.pipe_ids_in_order)

    def get_pipe_to_idx(self):
        return dict(self.pipe_to_idx)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def _choose_bucket(self, rng: np.random.Generator) -> str:
        u = float(rng.random())
        if u < self._cum[0]:
            return "early"
        if u < self._cum[1]:
            return "late"
        if u < self._cum[2]:
            return "pre"
        return "noleak"

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx)

        # Try a few times in case a bucket has no eligible indices (edge cases)
        for _ in range(10):
            bucket = self._choose_bucket(rng)

            if bucket == "noleak":
                sid = rng.choice(self.noleak_scene_ids)
                times = self._noleak_times[sid]
                if times.size == 0:
                    continue
                t = int(rng.choice(times))
                label = self.no_leak_class
                pipe_idx = -1
                pipe_id = None
            else:
                sid = rng.choice(self.leak_scene_ids)
                times = self._bucket_times[sid][bucket]
                if times.size == 0:
                    continue
                t = int(rng.choice(times))
                if bucket in ("early", "late"):
                    pipe_idx = int(self._pipe_idx[sid])
                    label = pipe_idx
                    # recover pipe_id if needed
                    pipe_id = next((pid for pid, j in self.pipe_to_idx.items() if j == pipe_idx), None)
                else:
                    # pre-leak negative
                    label = self.no_leak_class
                    pipe_idx = int(self._pipe_idx[sid])
                    pipe_id = next((pid for pid, j in self.pipe_to_idx.items() if j == pipe_idx), None)

            data = self.store.get(sid)
            # segment ending at t (inclusive): [t-seg_len+1 .. t]
            seg_noisy = data.noisy[t - self.seg_len + 1 : t + 1] # (seg_len, S)
            seg_time = data.time_feat[t - self.seg_len + 1 : t + 1] # (seg_len, 9)
            assert seg_noisy.shape[0] == self.seg_len

            sample = {
                "scenario_id": sid,
                "bucket": bucket,
                "t": str(data.timestamps[t]),
                "noisy_seg": torch.from_numpy(seg_noisy),
                "time_seg": torch.from_numpy(seg_time),
                "label": int(label),               # softmax class in [0..num_pipes]
                "pipe_index": int(pipe_idx),       # -1 for noleak scenario; else underlying leak pipe
                "pipe_id": (str(pipe_id) if pipe_id is not None else "NOLEAK"), # may be None
                "num_classes": int(self.num_pipes + 1),
                "l_pred": int(self.l_pred),
                "l_det": int(self.l_det),
            }
            return sample

        raise RuntimeError("Failed to sample a valid (scenario, time) after multiple attempts. Check data lengths/buckets.")


if __name__ == "__main__":
    import time
    start = time.perf_counter()
    
    normal_root = "data/simulate/L-TOWN-A/normal/dataset_v1"
    leak_root = "data/simulate/L-TOWN-A/leakage/dataset_v1"
    
    stdzr = compute_sensor_stats_from_normal(normal_root)
    sampling = DetectorSamplingConfig(
        p_early=0.30, p_late=0.30, p_pre=0.20, p_noleak=0.20,
        early_hours=6.0, pre_hours=2.0, q0=1e-6
    )
    
    ds_norm = NormalPredictorDataset(normal_root,standardizer=stdzr)

    ds_det = AbruptLeakDetectorDataset(
        leak_root=leak_root,
        l_pred_steps=36,
        l_det_steps=36,
        steps_per_epoch=1000,
        sampling=sampling,
        standardizer=stdzr,
        cache_size = 1024
    )
    
    # n, warmup, seed = 20000, 2000, 0
    # rng = np.random.default_rng(0)
    # L = len(ds_det)
    # idxs = rng.integers(0, L, size=n)

    # for i in idxs[:warmup]:
    #     _ = ds_det[int(i)]

    # t0 = time.perf_counter()
    # for i in idxs[warmup:]:
    #     _ = ds_det[int(i)]
    # t1 = time.perf_counter()

    # m = n - warmup
    # avg_ms = (t1 - t0) / m * 1000
    # it_s = m / (t1 - t0)
    # print(f"dataset __getitem__: {avg_ms:.3f} ms/sample, {it_s:.1f} samples/s")
    
    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.2f}s.")

    