from __future__ import annotations
import os, sys
import argparse
import json
import math
import random
import heapq
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import SensorStandardizer, make_time_features
from src.models.predictor import NormalPredictorTCN, NormalPredictorGRU
from src.models.detector_v1 import LeakDetector
from src.models.detector_v2 import LeakDetectorV2, LeakDetectorLoss
from src.eval.window_evaluator import PipeDistanceOracle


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


def load_sensor_frame(csv_path: Path, expected_sensor_ids: Optional[Sequence[str]] = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "datetime" not in df.columns:
        raise ValueError(f"CSV missing datetime column: {csv_path}")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")
    if expected_sensor_ids is not None:
        got = list(df.columns)
        exp = list(expected_sensor_ids)
        if got != exp:
            raise ValueError(f"Sensor IDs mismatch in {csv_path}: got={got[:5]}... expected={exp[:5]}...")
    return df.astype(np.float32)


def load_predictor(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "tcn")
    sensor_ids = ckpt["sensor_ids"]
    s = len(sensor_ids)
    if arch == "gru":
        model = NormalPredictorGRU(num_sensors=s, time_dim=9)
    else:
        model = NormalPredictorTCN(num_sensors=s, time_dim=9)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


def build_residual_sequence_from_segment(
    predictor: nn.Module,
    noisy_seg: torch.Tensor,
    time_seg: torch.Tensor,
    l_pred: int,
    l_det: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute predictor residual sequence from a (l_pred + l_det) segment.

    residual[k] = y_noisy(k) - predictor(history ending at k-1)
    Shape:
      input  noisy_seg/time_seg: (B, l_pred+l_det, ...)
      output residual:           (B, l_det, S)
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
    targets = []
    for kk in range(l_det):
        k = l_pred + kk
        xs.append(noisy_seg[:, k - l_pred : k, :])
        xt.append(time_seg[:, k - l_pred : k, :])
        targets.append(noisy_seg[:, k, :])

    x = torch.cat(xs, dim=0)
    tfeat = torch.cat(xt, dim=0)
    y_noisy = torch.cat(targets, dim=0)

    y_hat = predictor(x, tfeat)
    if y_hat.dim() == 3:
        y_hat = y_hat[:, -1, :]

    residual = y_noisy - y_hat
    residual = residual.view(l_det, bsz, s).transpose(0, 1).contiguous()

    if squeeze_back:
        residual = residual.squeeze(0)
    return residual


def build_oracle_residual_from_segment(leak_seg: torch.Tensor, baseline_seg: torch.Tensor, l_pred: int) -> torch.Tensor:
    """Build oracle residual from matched noisy sequences, using the detector window only.

    input:
      leak_seg / baseline_seg: (B, l_pred+l_det, S)
    output:
      residual:                (B, l_det, S)
    """
    if leak_seg.shape != baseline_seg.shape:
        raise ValueError(f"Shape mismatch: leak_seg={tuple(leak_seg.shape)} baseline_seg={tuple(baseline_seg.shape)}")
    return leak_seg[:, l_pred:, :] - baseline_seg[:, l_pred:, :]


def split_leak_rows(
    leak_rows: List[Dict[str, Any]],
    seed: int,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    train_n: Optional[int] = None, val_n: Optional[int] = None, test_n: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    "Per-pipe split with two modes"
    rng = random.Random(seed)
    pipe2rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in leak_rows:
        pipe2rows[str(r["pipe_id"])].append(r)
    if len(pipe2rows) == 0:
        return [], [], []

    scene_counts = sorted(len(v) for v in pipe2rows.values())
    if len(set(scene_counts)) != 1:
        raise ValueError(
            f"Per-pipe split requires all pipes to have the same number of scenes, "
            f"but got counts like {scene_counts[:10]}..."
        )
    n_per_pipe = scene_counts[0]

    use_count_mode = any(v is not None for v in (train_n, val_n, test_n))
    if use_count_mode:
        if train_n is None or val_n is None or test_n is None:
            raise ValueError("Count mode requires train_n, val_n, and test_n to all be provided.")
        train_n = int(train_n)
        val_n = int(val_n)
        test_n = int(test_n)
        if min(train_n, val_n, test_n) < 0:
            raise ValueError("train_n, val_n, and test_n must be >= 0.")
        if train_n + val_n + test_n > n_per_pipe:
            raise ValueError(
                f"Requested per-pipe counts exceed available scenes: "
                f"train={train_n}, val={val_n}, test={test_n}, "
                f"sum={train_n + val_n + test_n}, n_per_pipe={n_per_pipe}"
            )
    else:
        r_train, r_val, r_test = ratios
        denom = float(r_train + r_val + r_test)
        raw = np.asarray([
            n_per_pipe * (r_train / denom),
            n_per_pipe * (r_val / denom),
            n_per_pipe * (r_test / denom),
        ], dtype=np.float64)
        base = np.floor(raw).astype(int)
        remain = int(n_per_pipe - int(base.sum()))
        frac = raw - base
        if remain > 0:
            order = np.argsort(-frac)
            for i in order[:remain]:
                base[int(i)] += 1
        elif remain < 0:
            order = np.argsort(frac)
            for i in order[:(-remain)]:
                if base[int(i)] > 0:
                    base[int(i)] -= 1
        train_n, val_n, test_n = map(int, base.tolist())
        if train_n + val_n + test_n != n_per_pipe:
            raise ValueError(
                f"Rounded per-pipe split mismatch: train={train_n}, val={val_n}, test={test_n}, "
                f"sum={train_n + val_n + test_n}, n_per_pipe={n_per_pipe}"
            )

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    for pid, rows in pipe2rows.items():
        rows = list(rows)
        rng.shuffle(rows)
        train_rows.extend(rows[:train_n])
        val_rows.extend(rows[train_n:train_n + val_n])
        test_rows.extend(rows[train_n + val_n:train_n + val_n + test_n])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return train_rows, val_rows, test_rows


# -----------------------------------------------------------------------------
# Dataset / in-memory corpus
# -----------------------------------------------------------------------------
class PairedScenarioCorpus:
    """In-memory paired leak/baseline corpus with one-time validation."""

    def __init__(
        self,
        data_root: str | Path,
        leak_rows: Sequence[Dict[str, Any]],
        *,
        sensor_ids: Sequence[str],
        pipe_ids_in_order: Optional[Sequence[str]] = None,
        standardizer: Optional[SensorStandardizer] = None,
        step_min: int = 5,
        early_hours: float = 6.0,
        q0: float = 1e-6,
    ) -> None:
        self.data_root = Path(data_root)
        self.sensor_ids = [str(s) for s in sensor_ids]
        self.standardizer = standardizer
        self.step_min = int(step_min)
        self.early_hours = float(early_hours)
        self.q0 = float(q0)

        manifest = _filter_ok(_read_manifest_jsonl(self.data_root / "manifest.jsonl"))
        baseline_rows = {str(r["scenario_id"]): r for r in manifest if str(r.get("kind", "")).lower() == "baseline"}

        if pipe_ids_in_order is None:
            pipe_ids = sorted({str(r["pipe_id"]) for r in leak_rows if str(r.get("kind", "")).lower() == "leak"})
        else:
            pipe_ids = [str(pid) for pid in pipe_ids_in_order]
        self.pipe_ids_in_order = pipe_ids
        self.pipe_to_idx = {pid: i for i, pid in enumerate(pipe_ids)}
        self.num_pipes = len(pipe_ids)

        self.scene_ids: List[str] = []
        self.scene_id_to_idx: Dict[str, int] = {}
        self.scene_pipe_idx: List[int] = []
        self.scene_pipe_id: List[str] = []
        self.scene_bucket_early_end: List[int] = []
        self.scene_baseline_id: List[str] = []
        self.scene_timestamps: List[pd.Index] = []
        self.leak_noisy_list: List[np.ndarray] = []
        self.baseline_noisy_list: List[np.ndarray] = []
        self.leak_gt_list: List[np.ndarray] = []
        self.baseline_gt_list: List[np.ndarray] = []
        self.time_feat_list: List[np.ndarray] = []
        self.early_idx_list: List[np.ndarray] = []
        self.late_idx_list: List[np.ndarray] = []
        self.active_idx_list: List[np.ndarray] = []
        self.scene_idx_by_pipe: Dict[int, List[int]] = defaultdict(list)

        steps_per_hour = 60.0 / self.step_min
        early_steps = int(round(self.early_hours * steps_per_hour))
        if early_steps <= 0:
            raise ValueError(f"Invalid early_steps={early_steps}")

        for r in leak_rows:
            sid = str(r["scenario_id"])
            if sid in self.scene_id_to_idx:
                continue
            if str(r.get("kind", "")).lower() != "leak":
                continue
            paired_id = str(r.get("paired_scenario_id", ""))
            if paired_id not in baseline_rows:
                raise ValueError(f"Leak scene {sid} has missing baseline paired_scenario_id={paired_id}")
            pipe_id = str(r["pipe_id"])
            if pipe_id not in self.pipe_to_idx:
                raise ValueError(f"pipe_id={pipe_id} not found in pipe_ids_in_order")

            leak_noisy_df = load_sensor_frame(self.data_root / sid / "sensors.csv", expected_sensor_ids=self.sensor_ids)
            leak_gt_df = load_sensor_frame(self.data_root / sid / "sensors_gt.csv", expected_sensor_ids=self.sensor_ids)
            base_noisy_df = load_sensor_frame(self.data_root / paired_id / "sensors.csv", expected_sensor_ids=self.sensor_ids)
            base_gt_df = load_sensor_frame(self.data_root / paired_id / "sensors_gt.csv", expected_sensor_ids=self.sensor_ids)

            if leak_noisy_df.shape != leak_gt_df.shape or base_noisy_df.shape != base_gt_df.shape:
                raise ValueError(f"Noisy/GT shape mismatch for leak={sid} or baseline={paired_id}")
            if leak_noisy_df.shape != base_noisy_df.shape:
                raise ValueError(f"Pair shape mismatch: leak={sid} {tuple(leak_noisy_df.shape)} vs baseline={paired_id} {tuple(base_noisy_df.shape)}")
            if not leak_noisy_df.index.equals(base_noisy_df.index):
                raise ValueError(f"Timestamp mismatch between leak={sid} and baseline={paired_id}")

            flow_path = self.data_root / sid / "leak_flow_m3h.csv"
            df_q = pd.read_csv(flow_path, index_col=0, parse_dates=True)
            if pipe_id not in df_q.columns:
                raise ValueError(f"pipe_id={pipe_id} not found in leak_flow_m3h.csv of {sid}")
            q = df_q[pipe_id].to_numpy(dtype=np.float32)
            T = leak_noisy_df.shape[0]
            if len(q) != T:
                raise ValueError(f"Length mismatch for {sid}: leak_flow={len(q)} sensors={T}")

            active = q > self.q0
            if not np.any(active):
                raise ValueError(f"Leak scene {sid} has no active leak samples over q0={self.q0}")
            tau = int(np.argmax(active))
            t_min = 0
            t_max = T - 1

            def _range_to_idx(a: int, b: int) -> np.ndarray:
                a2 = max(a, t_min)
                b2 = min(b, t_max + 1)
                if b2 <= a2:
                    return np.array([], dtype=np.int64)
                return np.arange(a2, b2, dtype=np.int64)

            early_idx = _range_to_idx(tau, min(tau + early_steps, T))
            late_idx = _range_to_idx(min(tau + early_steps, T), T)
            active_idx = _range_to_idx(tau, T)
            if active_idx.size == 0:
                raise ValueError(f"Leak scene {sid} has empty active_idx after processing")

            timestamps = leak_noisy_df.index
            time_feat = make_time_features(timestamps).astype(np.float32)

            leak_noisy_arr = leak_noisy_df.to_numpy(dtype=np.float32)
            base_noisy_arr = base_noisy_df.to_numpy(dtype=np.float32)
            leak_gt_arr = leak_gt_df.to_numpy(dtype=np.float32)
            base_gt_arr = base_gt_df.to_numpy(dtype=np.float32)
            if self.standardizer is not None:
                leak_noisy_arr = self.standardizer.transform(leak_noisy_arr).astype(np.float32, copy=False)
                base_noisy_arr = self.standardizer.transform(base_noisy_arr).astype(np.float32, copy=False)
                leak_gt_arr = self.standardizer.transform(leak_gt_arr).astype(np.float32, copy=False)
                base_gt_arr = self.standardizer.transform(base_gt_arr).astype(np.float32, copy=False)

            scene_idx = len(self.scene_ids)
            self.scene_ids.append(sid)
            self.scene_id_to_idx[sid] = scene_idx
            self.scene_pipe_idx.append(int(self.pipe_to_idx[pipe_id]))
            self.scene_pipe_id.append(pipe_id)
            self.scene_bucket_early_end.append(int(tau + early_steps))
            self.scene_baseline_id.append(paired_id)
            self.scene_timestamps.append(timestamps)
            self.leak_noisy_list.append(np.ascontiguousarray(leak_noisy_arr))
            self.baseline_noisy_list.append(np.ascontiguousarray(base_noisy_arr))
            self.leak_gt_list.append(np.ascontiguousarray(leak_gt_arr))
            self.baseline_gt_list.append(np.ascontiguousarray(base_gt_arr))
            self.time_feat_list.append(np.ascontiguousarray(time_feat))
            self.early_idx_list.append(early_idx.astype(np.int64, copy=False))
            self.late_idx_list.append(late_idx.astype(np.int64, copy=False))
            self.active_idx_list.append(active_idx.astype(np.int64, copy=False))
            self.scene_idx_by_pipe[int(self.pipe_to_idx[pipe_id])].append(scene_idx)

    def get_sensor_node_ids(self) -> List[str]:
        return list(self.sensor_ids)

    def get_pipe_ids_in_order(self) -> List[str]:
        return list(self.pipe_ids_in_order)

    def scene_idx_from_rows(self, rows: Sequence[Dict[str, Any]]) -> List[int]:
        out: List[int] = []
        for r in rows:
            sid = str(r["scenario_id"])
            if sid not in self.scene_id_to_idx:
                raise KeyError(f"scene_id={sid} not found in corpus")
            out.append(int(self.scene_id_to_idx[sid]))
        return out

    def get_scene_arrays(self, scene_idx: int) -> Dict[str, Any]:
        return {
            "scenario_id": self.scene_ids[scene_idx],
            "pipe_id": self.scene_pipe_id[scene_idx],
            "pipe_idx": int(self.scene_pipe_idx[scene_idx]),
            "early_end": int(self.scene_bucket_early_end[scene_idx]),
            "baseline_id": self.scene_baseline_id[scene_idx],
            "timestamps": self.scene_timestamps[scene_idx],
            "leak_noisy": self.leak_noisy_list[scene_idx],
            "baseline_noisy": self.baseline_noisy_list[scene_idx],
            "leak_gt": self.leak_gt_list[scene_idx],
            "baseline_gt": self.baseline_gt_list[scene_idx],
            "time_feat": self.time_feat_list[scene_idx],
            "early_idx": self.early_idx_list[scene_idx],
            "late_idx": self.late_idx_list[scene_idx],
            "active_idx": self.active_idx_list[scene_idx],
        }


class OraclePairedLeakDataset(Dataset):
    "Leak-only paired dataset view over an in-memory corpus."

    def __init__(
        self,
        corpus: PairedScenarioCorpus,
        scene_indices: Sequence[int],
        *,
        l_pred_steps: int = 36, l_det_steps: int = 36,
        train_mode: bool = True,
        seed: int = 42,
        p_early: float = 0.5,
        train_source: str = "all",
        train_scenes_per_pipe: int = 0,
        train_samples_per_scene: int = 1,
        eval_source: str = "all",
        eval_stride: int = 1,
    ) -> None:
        super().__init__()
        self.corpus = corpus
        self.l_pred = int(l_pred_steps)
        self.l_det = int(l_det_steps)
        self.seg_len = self.l_pred + self.l_det
        self.train_mode = bool(train_mode)
        self.seed = int(seed)
        self.p_early = float(p_early)
        self.train_source = str(train_source).lower()
        if self.train_source not in {"all", "early", "late", "mixed"}:
            raise ValueError(f"Unknown train_source={self.train_source}")
        self.train_scenes_per_pipe = int(train_scenes_per_pipe)
        self.train_samples_per_scene = int(train_samples_per_scene)
        if self.train_samples_per_scene <= 0:
            raise ValueError("train_samples_per_scene must be > 0")
        self.eval_source = str(eval_source).lower()
        if self.eval_source not in {"all", "early", "late"}:
            raise ValueError(f"Unknown eval_source={self.eval_source}")
        self.eval_stride = int(eval_stride)
        if self.eval_stride <= 0:
            raise ValueError("eval_stride must be >= 1")

        self.scene_indices = [int(x) for x in scene_indices]
        self.scene_indices_by_pipe: Dict[int, List[int]] = defaultdict(list)
        for sidx in self.scene_indices:
            pipe_idx = int(self.corpus.scene_pipe_idx[sidx])
            self.scene_indices_by_pipe[pipe_idx].append(sidx)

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

    def _sample_train_times_for_scene(self, scene_idx: int, rng: np.random.Generator) -> List[Tuple[int, str]]:
        meta = self.corpus.get_scene_arrays(scene_idx)
        k = int(self.train_samples_per_scene)
        early = np.asarray(meta["early_idx"], dtype=np.int64)
        late = np.asarray(meta["late_idx"], dtype=np.int64)
        active = np.asarray(meta["active_idx"], dtype=np.int64)

        def _sample_from(arr: np.ndarray, bucket_name: Optional[str]) -> List[Tuple[int, str]]:
            if arr.size == 0:
                return []
            replace = bool(arr.size < k)
            sel = rng.choice(arr, size=k, replace=replace)
            out: List[Tuple[int, str]] = []
            for t in sel.tolist():
                tt = int(t)
                if bucket_name is None:
                    bucket = "early" if tt < int(meta["early_end"]) else "late"
                else:
                    bucket = bucket_name
                out.append((tt, bucket))
            return out

        src = self.train_source
        if src == "all":
            return _sample_from(active, None)
        if src == "early":
            return _sample_from(early, "early")
        if src == "late":
            return _sample_from(late, "late")

        chosen: List[Tuple[int, str]] = []
        used: set[int] = set()
        n_early = int(rng.binomial(k, self.p_early))
        n_early = min(n_early, int(early.size))
        if n_early > 0:
            sel = rng.choice(early, size=n_early, replace=False)
            for t in np.sort(sel).tolist():
                tt = int(t)
                chosen.append((tt, "early"))
                used.add(tt)
        n_late = min(k - len(chosen), int(late.size))
        if n_late > 0:
            late_cand = np.asarray([int(t) for t in late.tolist() if int(t) not in used], dtype=np.int64)
            if late_cand.size > 0:
                take = min(n_late, int(late_cand.size))
                sel = rng.choice(late_cand, size=take, replace=False)
                for t in np.sort(sel).tolist():
                    tt = int(t)
                    chosen.append((tt, "late"))
                    used.add(tt)
        if len(chosen) < k:
            rem = np.asarray([int(t) for t in active.tolist() if int(t) not in used], dtype=np.int64)
            if rem.size > 0:
                take = min(k - len(chosen), int(rem.size))
                sel = rng.choice(rem, size=take, replace=False)
                for t in np.sort(sel).tolist():
                    tt = int(t)
                    bucket = "early" if tt < int(meta["early_end"]) else "late"
                    chosen.append((tt, bucket))
                    used.add(tt)
        if len(chosen) < k and active.size > 0:
            extra = rng.choice(active, size=(k - len(chosen)), replace=True)
            for t in extra.tolist():
                tt = int(t)
                bucket = "early" if tt < int(meta["early_end"]) else "late"
                chosen.append((tt, bucket))
        return chosen

    def resample_epoch(self, seed: Optional[int] = None) -> None:
        if not self.train_mode:
            return
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []
        pipe_keys = sorted(self.scene_indices_by_pipe.keys())
        rng.shuffle(pipe_keys)
        for pipe_idx in pipe_keys:
            pipe_scene_ids = list(self.scene_indices_by_pipe[pipe_idx])
            rng.shuffle(pipe_scene_ids)
            m = self.train_scenes_per_pipe
            if m > 0:
                if len(pipe_scene_ids) < m:
                    raise ValueError(f"pipe_idx={pipe_idx} has only {len(pipe_scene_ids)} train scenes, fewer than train_scenes_per_pipe={m}")
                selected = pipe_scene_ids[:m]
            else:
                selected = pipe_scene_ids
            rng.shuffle(selected)
            for scene_idx in selected:
                sampled = self._sample_train_times_for_scene(scene_idx, rng)
                for t, bucket in sampled:
                    items_scene.append(int(scene_idx))
                    items_t.append(int(t))
                    items_bucket.append(0 if bucket == "early" else 1)
        self.plan_scene_idx = np.asarray(items_scene, dtype=np.int32)
        self.plan_t = np.asarray(items_t, dtype=np.int32)
        self.plan_bucket = np.asarray(items_bucket, dtype=np.int8)

    def _build_eval_plan(self) -> None:
        items_scene: List[int] = []
        items_t: List[int] = []
        items_bucket: List[int] = []
        for scene_idx in self.scene_indices:
            meta = self.corpus.get_scene_arrays(scene_idx)
            if self.eval_source == "all":
                cand = np.asarray(meta["active_idx"], dtype=np.int64)
            elif self.eval_source == "early":
                cand = np.asarray(meta["early_idx"], dtype=np.int64)
            else:
                cand = np.asarray(meta["late_idx"], dtype=np.int64)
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
        assert leak_noisy_seg.shape[0] == self.seg_len
        assert baseline_noisy_seg.shape[0] == self.seg_len
        assert leak_gt_seg.shape[0] == self.seg_len
        assert baseline_gt_seg.shape[0] == self.seg_len

        return {
            "scenario_id": meta["scenario_id"],
            "paired_scenario_id": meta["baseline_id"],
            "bucket": bucket,
            "t": str(meta["timestamps"][t]),
            "leak_noisy_seg": torch.from_numpy(leak_noisy_seg),
            "baseline_noisy_seg": torch.from_numpy(baseline_noisy_seg),
            "leak_gt_seg": torch.from_numpy(leak_gt_seg),
            "baseline_gt_seg": torch.from_numpy(baseline_gt_seg),
            "time_seg": torch.from_numpy(time_seg),
            "label": int(meta["pipe_idx"]),
            "pipe_id": str(meta["pipe_id"]),
            "l_pred": int(self.l_pred),
            "l_det": int(self.l_det),
        }


# -----------------------------------------------------------------------------
# Metrics / evaluator (localization only)
# -----------------------------------------------------------------------------
def _multi_source_dijkstra(adj: List[List[Tuple[int, float]]], starts: Sequence[int]) -> np.ndarray:
    n = len(adj)
    dist = np.full(n, np.inf, dtype=np.float64)
    pq: List[Tuple[float, int]] = []
    for s in starts:
        s = int(s)
        dist[s] = 0.0
        heapq.heappush(pq, (0.0, s))
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + float(w)
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (float(nd), int(v)))
    return dist.astype(np.float32, copy=False)


def build_spatial_binning(oracle: PipeDistanceOracle, sensor_node_ids: Sequence[str], distance_bins: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    sensor_idx = [oracle.node_to_idx[s] for s in sensor_node_ids if s in oracle.node_to_idx]
    if len(sensor_idx) == 0:
        raise ValueError("No detector sensor nodes found in PipeDistanceOracle node set.")
    node_to_sensor = _multi_source_dijkstra(oracle.node_adj, sensor_idx)
    ends = oracle.pipe_ends
    plen = oracle.pipe_len
    pipe_to_sensor_dist_m = np.minimum(node_to_sensor[ends[:, 0]], node_to_sensor[ends[:, 1]]) + 0.5 * plen
    bins = np.asarray(distance_bins, dtype=np.float32)
    pipe_sensor_bin = np.digitize(pipe_to_sensor_dist_m, bins, right=False) - 1
    pipe_sensor_bin = np.clip(pipe_sensor_bin, 0, len(bins) - 2).astype(np.int32)
    return pipe_to_sensor_dist_m.astype(np.float32), pipe_sensor_bin


@torch.no_grad()
def evaluate_localization(
    detector: nn.Module,
    loader: Iterable[Dict[str, Any]],
    device: torch.device,
    *,
    dt_version: str,
    residual_source: str,
    predictor: Optional[nn.Module],
    l_pred: int,
    l_det: int,
    oracle: PipeDistanceOracle,
    topk_values: Sequence[int],
    success_radii_m: Sequence[float],
    distance_bins: Sequence[float],
    loss_fn: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    detector.eval()
    if predictor is not None:
        predictor.eval()

    topk_values = sorted(set(int(k) for k in topk_values if int(k) > 0))
    success_radii_m = [float(r) for r in success_radii_m]

    max_k = max(topk_values)
    total = 0
    loss_sum = 0.0
    correct1 = 0
    correctk = {k: 0 for k in topk_values}
    ar_ranks: List[int] = []
    atd_vals: List[float] = []
    success_hits = {r: 0 for r in success_radii_m}

    pipe_to_sensor_dist_m, pipe_sensor_bin = build_spatial_binning(oracle, getattr(detector, "sensor_node_ids"), distance_bins)
    bn = len(distance_bins) - 1
    sp_total = np.zeros(bn, dtype=np.int64)
    sp_ar_sum = np.zeros(bn, dtype=np.float64)
    sp_ar_n = np.zeros(bn, dtype=np.int64)
    sp_atd_sum = np.zeros(bn, dtype=np.float64)
    sp_atd_n = np.zeros(bn, dtype=np.int64)
    sp_success_hits = {r: np.zeros(bn, dtype=np.int64) for r in success_radii_m}

    for batch in loader:
        leak_noisy_seg, baseline_noisy_seg = batch["leak_noisy_seg"].to(device), batch["baseline_noisy_seg"].to(device)
        leak_gt_seg, baseline_gt_seg = batch["leak_gt_seg"].to(device), batch["baseline_gt_seg"].to(device)
        time_seg = batch["time_seg"].to(device)
        y = torch.as_tensor(batch["label"], dtype=torch.long, device=device)

        if residual_source == "predictor":
            if predictor is None:
                raise ValueError("predictor must not be None when residual_source='predictor'")
            residual = build_residual_sequence_from_segment(predictor, leak_noisy_seg, time_seg, l_pred=l_pred, l_det=l_det, device=device)
        elif residual_source == "oracle":
            residual = build_oracle_residual_from_segment(leak_gt_seg, baseline_gt_seg, l_pred=l_pred) 
        else:
            raise ValueError(f"Unknown residual_source={residual_source}")

        tfeat = time_seg[:, l_pred:, :]
        out = detector.forward(residual=residual, tfeat=tfeat)
        pipe_logits = out["pipe_logits"]
        if loss_fn is not None:
            if dt_version == "v1":
                loss_bch = loss_fn(pipe_logits, y)
            elif dt_version == "v2":
                loss_dict = loss_fn(out, pipe_target=y, det_target=None)
                loss_bch = loss_dict["loss"]
            loss_sum += float(loss_bch.item()) * int(y.numel())

        pred = pipe_logits.argmax(dim=-1)
        total += int(y.numel())
        correct1 += int((pred == y).sum().item())

        k = min(max_k, int(pipe_logits.size(-1)))
        topk_idx = pipe_logits.topk(k=k, dim=-1).indices
        for kk in topk_values:
            kk2 = min(kk, k)
            correctk[kk] += int((topk_idx[:, :kk2] == y.unsqueeze(1)).any(dim=1).sum().item())

        order = torch.argsort(pipe_logits, dim=1, descending=True)
        inv = torch.empty_like(order)
        inv.scatter_(1, order, torch.arange(order.size(1), device=device).unsqueeze(0).expand(order.size(0), -1))
        ranks_1based = inv.gather(1, y.unsqueeze(1)).squeeze(1) + 1
        ranks_np = ranks_1based.detach().cpu().numpy()
        y_np = y.detach().cpu().numpy()
        pred_np = pred.detach().cpu().numpy()
        ar_ranks.extend(ranks_np.astype(np.int32).tolist())

        for yi, pi, rr in zip(y_np, pred_np, ranks_np):
            d = float(oracle.pipe_distance(int(yi), int(pi)))
            atd_vals.append(d)
            for r in success_radii_m:
                if d <= r:
                    success_hits[r] += 1

            bb = int(pipe_sensor_bin[int(yi)])
            sp_total[bb] += 1
            sp_ar_sum[bb] += float(rr)
            sp_ar_n[bb] += 1
            sp_atd_sum[bb] += float(d)
            sp_atd_n[bb] += 1
            for r in success_radii_m:
                if d <= r:
                    sp_success_hits[r][bb] += 1

    out_metrics: Dict[str, Any] = {}
    out_metrics["num_samples"] = int(total)
    out_metrics["loss"] = float(loss_sum / max(total, 1)) if loss_fn is not None else None
    out_metrics["acc1"] = float(correct1 / max(total, 1))
    out_metrics["leak_ar"] = float(np.mean(ar_ranks)) if ar_ranks else float("nan")
    out_metrics["ATD"] = float(np.mean(atd_vals)) if atd_vals else float("nan")

    for kk in topk_values:
        out_metrics[f"accuracy_{kk}"] = float(correctk[kk] / max(total, 1))
        if kk == 5:
            out_metrics["leak_hit@5"] = float(correctk[kk] / max(total, 1))
    for r in success_radii_m:
        out_metrics[f"success_at_{int(r)}"] = float(success_hits[r] / max(total, 1))

    spatial_parts = []
    for bb in range(bn):
        lo = float(distance_bins[bb])
        hi = float(distance_bins[bb + 1])
        n = int(sp_total[bb])
        if n <= 0:
            spatial_parts.append(f"[{int(lo)},{int(hi)}) n=0")
            continue
        ar = float(sp_ar_sum[bb] / max(sp_ar_n[bb], 1)) if sp_ar_n[bb] > 0 else float("nan")
        atd = float(sp_atd_sum[bb] / max(sp_atd_n[bb], 1)) if sp_atd_n[bb] > 0 else float("nan")
        succ_txt = " ".join(
            [f"s{int(r)}={float(sp_success_hits[r][bb] / n):.3f}" for r in success_radii_m]
        )
        spatial_parts.append(f"[{int(lo)},{int(hi)}) n={n} ar={ar:.1f} atd={atd:.1f} {succ_txt}")
    out_metrics["spatial_summary"] = " | ".join(spatial_parts)
    return out_metrics


# -----------------------------------------------------------------------------
# Training / experiment runner
# -----------------------------------------------------------------------------
def train_one_epoch(
    detector: LeakDetector,
    loader: Iterable[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    dt_version: str,
    residual_source: str,
    predictor: Optional[nn.Module],
    l_pred: int,
    l_det: int,
    loss_fn: nn.Module,
    rank_weight_override: Optional[float] = None,
    grad_clip_max_norm: Optional[float] = None,
    log_every: int = 50,
    quiet: bool = False,
) -> float:
    detector.train()
    if predictor is not None:
        predictor.eval()

    total_loss = 0.0
    total_n = 0
    for it, batch in enumerate(loader, start=1):
        leak_noisy_seg, baseline_noisy_seg = batch["leak_noisy_seg"].to(device), batch["baseline_noisy_seg"].to(device)
        leak_gt_seg, baseline_gt_seg = batch["leak_gt_seg"].to(device), batch["baseline_gt_seg"].to(device)
        time_seg = batch["time_seg"].to(device)
        y = torch.as_tensor(batch["label"], dtype=torch.long, device=device)

        if residual_source == "predictor":
            if predictor is None:
                raise ValueError("predictor must not be None when residual_source='predictor'")
            with torch.no_grad():
                residual = build_residual_sequence_from_segment(predictor, leak_noisy_seg, time_seg, l_pred=l_pred, l_det=l_det, device=device)
        elif residual_source == "oracle":
            residual = build_oracle_residual_from_segment(leak_gt_seg, baseline_gt_seg, l_pred=l_pred)
        else:
            raise ValueError(f"Unknown residual_source={residual_source}")

        tfeat = time_seg[:, l_pred:, :]
        out = detector.forward(residual=residual, tfeat=tfeat)
        if dt_version == "v1":
            pipe_logits = out["pipe_logits"]
            loss = loss_fn(pipe_logits, y)
        elif dt_version == "v2":
            loss_dict = loss_fn(out, pipe_target=y, det_target=None)
            rank_weight = loss_fn.rank_weight if rank_weight_override is None else float(rank_weight_override)
            loss = (loss_fn.det_weight * loss_dict["loss_det"] + loss_fn.cls_weight * loss_dict["loss_cls"] + rank_weight * loss_dict["loss_rank"])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(detector.parameters(), max_norm=float(grad_clip_max_norm))
        optimizer.step()

        bsz = int(y.numel())
        total_loss += float(loss.item()) * bsz
        total_n += bsz
        if (not quiet) and (it % log_every == 0):
            print(f"{now()} [{residual_source}] train iter={it}", end=" ")
            if dt_version == "v1":
                print(f"loss={loss.item():.4f}")
            elif dt_version == "v2":
                print(f"loss={loss.item():.4f} cls={loss_dict['loss_cls'].item():.4f} rank={loss_dict['loss_rank'].item():.4f} rw={rank_weight:.3f}")

    return float(total_loss / max(total_n, 1))


def metric_better(new_v: float, best_v: Optional[float], metric_name: str) -> bool:
    if best_v is None:
        return True
    if metric_name.lower() in {"atd", "loss"}:
        return float(new_v) < float(best_v)
    return float(new_v) > float(best_v)


def format_test_line(tag: str, metrics: Dict[str, Any], success_radii_m: Sequence[float]) -> str:
    parts = [
        f"{tag} - TEST:",
        f"leak_ar={metrics.get('leak_ar', float('nan')):.4f}",
    ]
    if "leak_hit@5" in metrics:
        parts.append(f"leak_hit@5={metrics['leak_hit@5']:.4f}")
    parts.append(f"ATD={metrics.get('ATD', float('nan')):.4f}")
    for r in success_radii_m:
        key = f"success_at_{int(r)}"
        if key in metrics:
            parts.append(f"{key}={metrics[key]:.4f}")
    for key in ("accuracy_1", "accuracy_5", "accuracy_10", "accuracy_20"):
        if key in metrics:
            parts.append(f"{key}={metrics[key]:.4f}")
    if metrics.get("spatial_summary"):
        parts.append(f"SPATIAL {metrics['spatial_summary']}")
    return " ".join(parts)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Verify oracle residual vs predictor residual on leak-only localization")
    ap.add_argument("--data_root", type=str, required=True, help="oracle-paired dataset root (manifest + scene dirs)")
    ap.add_argument("--predictor_ckpt", type=str, required=True, help="predictor ckpt used both for stats and predictor residual")
    ap.add_argument("--inp_path", type=str, required=True, help="EPANET inp path")
    ap.add_argument("--out_dir", type=str, default="results/L-TOWN-A")
    ap.add_argument("--residual_sources", type=str, nargs="+", default=["predictor", "oracle"], choices=["predictor", "oracle"], help="one or more residual sources to run")
    ap.add_argument("--dt_version", type=str, default="v2", choices=["v1", "v2"])

    ap.add_argument("--l_pred", type=int, default=36)
    ap.add_argument("--l_det", type=int, default=36)
    ap.add_argument("--step_min", type=int, default=5)
    ap.add_argument("--q0", type=float, default=1e-6)
    ap.add_argument("--train_source", type=str, default="all", choices=["all", "early", "late", "mixed"])
    ap.add_argument("--early_hours", type=float, default=6.0)
    ap.add_argument("--train_p_early", type=float, default=0.5)

    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--train_scene_count", type=int, default=None, help="if set, use exact per-pipe train scene count")
    ap.add_argument("--val_scene_count", type=int, default=None, help="if set, use exact per-pipe val scene count")
    ap.add_argument("--test_scene_count", type=int, default=None, help="if set, use exact per-pipe test scene count")

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--train_scenes_per_pipe", type=int, default=0, help="0 means use all train scenes per pipe")
    ap.add_argument("--train_samples_per_scene", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip_warmup", type=int, default=1, help="apply gradient clipping for the first N epochs")
    ap.add_argument("--grad_clip_max_norm", type=float, default=5.0)
    ap.add_argument("--rank_loss_weight", type=float, default=0.0)                                               # v2 only
    ap.add_argument("--rank_loss_margin", type=float, default=0.5)                                               # v2 only
    ap.add_argument("--rank_loss_topk", type=int, default=10)                                                    # v2 only
    ap.add_argument("--rank_loss_warmup", type=int, default=0, help="disable rank loss for the first N epochs")  # v2 only


    ap.add_argument("--dt_sensor_hidden", type=int, default=128) 
    ap.add_argument("--dt_node_hidden", type=int, default=64)   # v1 only
    ap.add_argument("--dt_pipe_hidden", type=int, default=128)  # v2 only
    ap.add_argument("--dt_gnn_layers", type=int, default=6)     # v1 only
    ap.add_argument("--dt_refine_layers", type=int, default=2)  # v2 only
    ap.add_argument("--dt_head_hidden", type=int, default=384)
    ap.add_argument("--dt_dropout", type=float, default=0.1)

    ap.add_argument("--dt_use_node_static", action="store_true")                                                                       # v1 only
    ap.add_argument("--dt_use_pipe_static", action="store_true")                                                                       # v1 only
    ap.add_argument("--dt_use_jk", type=str, default="none", choices=["none", "concat"], help="Jumping Knowledge mode for detector.")  # v1 only
    ap.add_argument("--dt_num_heads", type=int, default=4)                                                                             # v2 only
    ap.add_argument("--dt_pe_dim", type=int, default=16)                                                                               # v2 only
    ap.add_argument("--dt_anchor_k", type=int, default=6)                                                                              # v2 only

    ap.add_argument("--select_metric", type=str, default="success_at_300", choices=["success_at_50", "success_at_100", "success_at_300", "ATD", "accuracy_1", "accuracy_5"]) 
    ap.add_argument("--topk_values", type=str, default="1,5,10,20")
    ap.add_argument("--success_radii_m", type=str, default="50,100,300")
    ap.add_argument("--dist_eval_bins_m", type=str, default="0,100,300,450")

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


def main() -> None:
    args = build_argparser().parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    set_seed(args.seed)

    dt_version = str(args.dt_version).lower()
    if dt_version == "v1":
        loss_fn = nn.CrossEntropyLoss()
    elif dt_version == "v2":
        loss_fn = LeakDetectorLoss(
            det_weight=1.0, cls_weight=1.0,
            rank_weight=args.rank_loss_weight, margin=args.rank_loss_margin, topk=args.rank_loss_topk
        )
    else:
        raise ValueError(f"Invalid detector version {args.dt_version}")

    if not args.quiet:
        print(f"{now()} device={device} seed={args.seed}")
        print(f"{now()} data_root={args.data_root}")
        print(f"{now()} predictor_ckpt={args.predictor_ckpt}")
        print(f"{now()} inp_path={args.inp_path}")
        print(f"{now()} detector_version={args.dt_version}")

    predictor, predictor_ckpt = load_predictor(args.predictor_ckpt, device)
    sensor_ids: List[str] = list(predictor_ckpt["sensor_ids"])
    std_mean = predictor_ckpt.get("standardizer_mean", None)
    std_std = predictor_ckpt.get("standardizer_std", None)
    if std_mean is None or std_std is None:
        raise ValueError("predictor ckpt missing standardizer_mean / standardizer_std")
    stdzr = SensorStandardizer(mean=np.asarray(std_mean, dtype=np.float32), std=np.asarray(std_std, dtype=np.float32))

    manifest = _filter_ok(_read_manifest_jsonl(Path(args.data_root) / "manifest.jsonl"))
    leak_rows = [r for r in manifest if str(r.get("kind", "")).lower() == "leak"]
    if not leak_rows:
        raise RuntimeError("No leak rows found in oracle paired manifest")
    pipe_ids_in_order = sorted({str(r["pipe_id"]) for r in leak_rows})

    train_rows, val_rows, test_rows = split_leak_rows(
        leak_rows, args.seed,
        ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        train_n=args.train_scene_count, val_n=args.val_scene_count, test_n=args.test_scene_count
    )
    if len(val_rows) == 0 or len(test_rows) == 0:
        raise RuntimeError("val/test split is empty. Need more than 1 replicate per pipe in the oracle pair dataset. Try regenerating with larger abrupt_per_pipe (e.g. >= 3).")
    if not args.quiet:
        def _num_pipes(rows: Sequence[Dict[str, Any]]) -> int:
            return len({str(r['pipe_id']) for r in rows})
        print(f"{now()} split: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} leak scenes")
        print(f"{now()} unique pipes: train={_num_pipes(train_rows)} val={_num_pipes(val_rows)} test={_num_pipes(test_rows)}")

    corpus = PairedScenarioCorpus(
        args.data_root, (train_rows + val_rows + test_rows),
        sensor_ids=sensor_ids, pipe_ids_in_order=pipe_ids_in_order, standardizer=stdzr,
        step_min=args.step_min, early_hours=args.early_hours, q0=args.q0,
    )
    if sensor_ids != corpus.get_sensor_node_ids():
        raise ValueError("Sensor IDs do not match between predictor ckpt and oracle pair dataset.")
    pipe_ids_in_order = corpus.get_pipe_ids_in_order()
    oracle = PipeDistanceOracle.build(args.inp_path, pipe_ids_in_order)
    oracle.ensure_pipe_matrix()

    train_scene_indices = corpus.scene_idx_from_rows(train_rows)
    val_scene_indices = corpus.scene_idx_from_rows(val_rows)
    test_scene_indices = corpus.scene_idx_from_rows(test_rows)

    train_ds = OraclePairedLeakDataset(
        corpus, train_scene_indices, train_mode=True,
        l_pred_steps=args.l_pred, l_det_steps=args.l_det,
        train_source=args.train_source, p_early=args.train_p_early,
        train_scenes_per_pipe=args.train_scenes_per_pipe, train_samples_per_scene=args.train_samples_per_scene,
        seed=args.seed
    )
    val_ds = OraclePairedLeakDataset(
        corpus, val_scene_indices, train_mode=False,
        l_pred_steps=args.l_pred, l_det_steps=args.l_det,
        eval_source=args.eval_source, eval_stride=args.eval_stride,
        seed=args.seed + 1,
    )
    test_ds = OraclePairedLeakDataset(
        corpus, test_scene_indices, train_mode=False,
        l_pred_steps=args.l_pred, l_det_steps=args.l_det,
        eval_source=args.test_source, eval_stride=args.test_stride,
        seed=args.seed + 2,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    topk_values = [int(x.strip()) for x in args.topk_values.split(",") if x.strip()]
    success_radii_m = [float(x.strip()) for x in args.success_radii_m.split(",") if x.strip()]
    distance_bins = [float(x.strip()) for x in args.dist_eval_bins_m.split(",") if x.strip()]

    summary: Dict[str, Any] = {
        "args": vars(args),
        "split": {
            "train": [str(r["scenario_id"]) for r in train_rows],
            "val": [str(r["scenario_id"]) for r in val_rows],
            "test": [str(r["scenario_id"]) for r in test_rows],
        },
        "results": {},
    }

    for residual_source in args.residual_sources:
        if not args.quiet:
            print(f"\n{now()} ===== residual_source={residual_source} =====")

        # keep initialization fair across sources
        set_seed(args.seed)
        if dt_version == "v1":
            detector = LeakDetector(
                inp_path=args.inp_path, sensor_node_ids=sensor_ids, pipe_ids_in_order=pipe_ids_in_order,
                sensor_hidden=args.dt_sensor_hidden,
                node_hidden=args.dt_node_hidden,
                gnn_layers=args.dt_gnn_layers,
                head_hidden=args.dt_head_hidden,
                dropout=args.dt_dropout,
                use_node_static=args.dt_use_node_static, use_pipe_static=args.dt_use_pipe_static, use_jk=args.dt_use_jk,
            )
        elif dt_version == "v2":
            detector = LeakDetectorV2(
                inp_path=args.inp_path, sensor_node_ids=sensor_ids, pipe_ids_in_order=pipe_ids_in_order,
                sensor_hidden=args.dt_sensor_hidden,
                pipe_hidden=args.dt_pipe_hidden,
                refine_layers=args.dt_refine_layers,
                head_hidden=args.dt_head_hidden,
                dropout=args.dt_dropout,
                num_heads=args.dt_num_heads, pe_dim=args.dt_pe_dim, anchor_k=args.dt_anchor_k,
            )
        detector.to(device)
        optimizer = torch.optim.AdamW(detector.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_metric: Optional[float] = None
        best_epoch = -1
        best_path = out_dir / f"best_{residual_source}.ckpt"
        last_path = out_dir / f"last_{residual_source}.ckpt"
        epoch_logs: List[Dict[str, Any]] = []

        predictor_used = predictor if residual_source == "predictor" else None

        for epoch in range(1, args.epochs + 1):
            train_ds.resample_epoch(args.seed + epoch)
            current_rank_weight = 0.0 if epoch <= args.rank_loss_warmup else getattr(loss_fn, "rank_weight", None)
            current_grad_clip = args.grad_clip_max_norm if epoch <= args.grad_clip_warmup else None

            train_loss = train_one_epoch(
                detector, train_loader, optimizer, device,
                dt_version=dt_version,
                residual_source=residual_source,
                predictor=predictor_used,
                l_pred=args.l_pred,
                l_det=args.l_det,
                loss_fn=loss_fn,
                rank_weight_override=current_rank_weight,
                grad_clip_max_norm=current_grad_clip,
                log_every=args.log_every,
                quiet=args.quiet,
            )
            val_metrics = evaluate_localization(
                detector, val_loader, device,
                dt_version=dt_version,
                residual_source=residual_source,
                predictor=predictor_used,
                l_pred=args.l_pred,
                l_det=args.l_det,
                oracle=oracle,
                topk_values=topk_values,
                success_radii_m=success_radii_m,
                distance_bins=distance_bins,
                loss_fn=loss_fn,
            )
            sel_v = float(val_metrics[args.select_metric])
            row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
            epoch_logs.append(row)

            if not args.quiet:
                print(
                    f"{now()} [{residual_source}] epoch={epoch:03d} train_loss={train_loss:.4f} "
                    f"val_{args.select_metric}={sel_v:.4f} val_ATD={val_metrics['ATD']:.2f} val_acc1={val_metrics['acc1']:.4f}"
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

        test_metrics = evaluate_localization(
            detector, test_loader, device,
            dt_version=dt_version,
            residual_source=residual_source,
            predictor=predictor_used,
            l_pred=args.l_pred,
            l_det=args.l_det,
            oracle=oracle,
            topk_values=topk_values,
            success_radii_m=success_radii_m,
            distance_bins=distance_bins,
            loss_fn=loss_fn,
        )
        print(format_test_line(residual_source, test_metrics, success_radii_m))

        summary["results"][residual_source] = {
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "val_history": epoch_logs,
            "test_metrics": test_metrics,
            "best_ckpt": str(best_path),
            "last_ckpt": str(last_path),
        }

    # simple gap summary when both are run
    if set(args.residual_sources) >= {"predictor", "oracle"}:
        p = summary["results"]["predictor"]["test_metrics"]
        o = summary["results"]["oracle"]["test_metrics"]
        gap = {}
        for key in ["ATD", "success_at_50", "success_at_100", "success_at_300", "accuracy_1", "accuracy_5", "accuracy_10", "accuracy_20", "leak_ar"]:
            if key in p and key in o and p[key] is not None and o[key] is not None:
                gap[key] = float(o[key]) - float(p[key])
        summary["oracle_minus_predictor"] = gap

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if not args.quiet:
        print(f"{now()} summary saved to {summary_path}")


if __name__ == "__main__":
    main()
