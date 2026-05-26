"""
predictor_generation.py

Generate paired pressure-curve scenarios for the state-adaptive Predictor.
For each generated group, this script creates two matched hydraulic simulations:

1) known_state scenario:
   - current known leak state S is active for the whole scenario.
   - output pressure is P_S, used as the predictor target curve.

2) observed scenario:
   - the same known state S is active for the whole scenario.
   - an optional extra abrupt onset leak B starts at onset_datetime.
   - output pressure is P_{S + B_onset}, used as the predictor input curve.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import random
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import h5py
import networkx as nx
import numpy as np
import pandas as pd
import wntr

from config_io import SimConfig
from leak_simulator import LeakSimExecutor, LeakScenario, LeakRecord

H5_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


# -------------------------- generic utils --------------------------

def parse_duration(s: str) -> pd.Timedelta:
    s = str(s).strip().lower()
    if s.endswith("h"):
        return pd.Timedelta(hours=float(s[:-1]))
    if s.endswith("d"):
        return pd.Timedelta(days=float(s[:-1]))
    if s.endswith("m") and s[:-1].replace(".", "", 1).isdigit():
        return pd.Timedelta(minutes=float(s[:-1]))
    if s.endswith("min"):
        return pd.Timedelta(minutes=float(s[:-3]))
    return pd.Timedelta(s)


def sanitize_id(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def load_all_pipe_ids(inp_path: str) -> List[str]:
    wn = wntr.network.WaterNetworkModel(inp_path)
    return list(wn.pipe_name_list)


def random_scenario_start(anchor: pd.Timestamp, jitter_days: int, step_min: int, rng: np.random.Generator) -> pd.Timestamp:
    d = int(rng.integers(0, max(1, jitter_days + 1)))
    steps_per_day = int(24 * 60 // step_min)
    k = int(rng.integers(0, max(1, steps_per_day)))
    return pd.Timestamp(anchor) + pd.Timedelta(days=d, minutes=k * step_min)


def parse_tiers(tiers_str: List[str]) -> List[Tuple[float, float]]:
    tiers: List[Tuple[float, float]] = []
    for t in tiers_str:
        lo, hi = str(t).split(",")
        lo_f, hi_f = float(lo), float(hi)
        if hi_f <= lo_f:
            raise ValueError(f"Invalid tier {t}: hi must be larger than lo")
        tiers.append((lo_f, hi_f))
    return tiers


def build_balanced_tier_sequence(num_groups: int, num_tiers: int, rng: np.random.Generator) -> List[int]:
    if num_tiers <= 0:
        raise ValueError("num_tiers must be positive")
    seq = [i % num_tiers for i in range(int(num_groups))]
    rng.shuffle(seq)
    return seq


def sample_diameter_from_tier(tiers: Sequence[Tuple[float, float]], tier_idx: int, rng: np.random.Generator) -> float:
    lo, hi = tiers[int(tier_idx)]
    return float(rng.uniform(lo, hi))


def ensure_removed(path: Path) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def append_manifest_line(manifest_path: Path, obj: Dict[str, Any]) -> None:
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _extract_sid(name: str) -> int:
    m = re.match(r"^(\d{6})", str(name))
    return int(m.group(1)) if m else 0


def find_next_sid(out_root: Path, manifest_path: Path) -> int:
    max_sid = 0
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                for key in ("scenario_id", "known_state_scenario_id", "observed_scenario_id"):
                    sid = _extract_sid(str(obj.get(key, "")))
                    max_sid = max(max_sid, sid)
    if out_root.exists():
        for p in out_root.iterdir():
            sid = _extract_sid(p.name)
            max_sid = max(max_sid, sid)
    return max_sid


def count_existing_groups(manifest_path: Path) -> int:
    if not manifest_path.exists():
        return 0
    n = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def area_to_diameter_m(area_m2: float) -> float:
    area = float(area_m2)
    if area <= 0:
        raise ValueError("leak_area_m2 must be positive")
    return math.sqrt(4.0 * area / math.pi)


def diameter_to_area_m2(diameter_m: float) -> float:
    d = float(diameter_m)
    if d <= 0:
        raise ValueError("leak_diameter_m must be positive")
    return math.pi * (d / 2.0) ** 2


# -------------------------- known-state handling --------------------------

def load_known_state(path: Optional[str]) -> Dict[str, Any]:
    if path is None or str(path).strip() == "":
        return {"state_id": "empty", "known_leaks": []}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"known_state_json not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if "known_leaks" not in obj:
        obj["known_leaks"] = []
    if obj.get("state_id") is None:
        obj["state_id"] = sanitize_id(p.stem) or "known_state"
    return obj


def normalize_known_leaks(state: Dict[str, Any], *, require_resolved: bool) -> List[Dict[str, Any]]:
    leaks_in = list(state.get("known_leaks", []) or [])
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for i, rec in enumerate(leaks_in, start=1):
        if "pipe_id" not in rec:
            raise ValueError(f"known_leaks[{i}] missing pipe_id")
        pipe_id = str(rec["pipe_id"])
        if pipe_id in seen:
            raise ValueError(f"Duplicate known leak pipe_id in S: {pipe_id}")
        seen.add(pipe_id)

        item = dict(rec)
        item["pipe_id"] = pipe_id
        if item.get("leak_diameter_m") is None and item.get("leak_area_m2") is not None:
            item["leak_diameter_m"] = area_to_diameter_m(float(item["leak_area_m2"]))
        if item.get("leak_area_m2") is None and item.get("leak_diameter_m") is not None:
            item["leak_area_m2"] = diameter_to_area_m2(float(item["leak_diameter_m"]))

        if require_resolved and item.get("leak_diameter_m") is None:
            raise ValueError(
                "Non-empty known state must be resolved before predictor_generation.py. "
                f"Known leak pipe_id={pipe_id} has neither leak_diameter_m nor leak_area_m2. "
                "Run leak_state_resolver.py first, or provide leak_diameter_m/leak_area_m2 in S.json."
            )
        if item.get("leak_diameter_m") is not None:
            item["leak_diameter_m"] = float(item["leak_diameter_m"])
        if item.get("leak_area_m2") is not None:
            item["leak_area_m2"] = float(item["leak_area_m2"])
        out.append(item)
    return out


def known_pipe_set(known_leaks: Sequence[Dict[str, Any]]) -> set[str]:
    return {str(x["pipe_id"]) for x in known_leaks}


# -------------------------- onset pipe sampling --------------------------

def _build_pipe_line_graph(inp_path: str, pipe_ids: Optional[Sequence[str]] = None) -> nx.Graph:
    wn = wntr.network.WaterNetworkModel(inp_path)
    allowed = set(pipe_ids) if pipe_ids is not None else set(wn.pipe_name_list)
    G = nx.Graph()
    node_to_pipes: Dict[str, List[str]] = {}
    for name, pipe in wn.pipes():
        if name not in allowed:
            continue
        G.add_node(str(name))
        # WNTR pipes expose start_node_name / end_node_name in recent versions.
        u = getattr(pipe, "start_node_name", None)
        v = getattr(pipe, "end_node_name", None)
        if u is None:
            try:
                u = pipe.start_node.name
            except Exception:
                u = None
        if v is None:
            try:
                v = pipe.end_node.name
            except Exception:
                v = None
        for n in (u, v):
            if n is not None:
                node_to_pipes.setdefault(str(n), []).append(str(name))
    for pipes in node_to_pipes.values():
        for i in range(len(pipes)):
            for j in range(i + 1, len(pipes)):
                G.add_edge(pipes[i], pipes[j])
    return G


def topology_uniform_sample(
    inp_path: str,
    candidates: Sequence[str],
    n: int,
    *,
    mode: str,
    rng: np.random.Generator,
) -> List[str]:
    n = int(n)
    cand = list(dict.fromkeys([str(x) for x in candidates]))
    if n <= 0 or not cand:
        return []
    mode = str(mode).lower().strip()
    if mode not in {"random", "farthest_line_graph"}:
        raise ValueError(f"Unknown onset_pipe_sample_mode={mode}")
    if n >= len(cand):
        return cand
    
    if mode == "random":
        idx = rng.choice(len(cand), size=n, replace=False)
        return [cand[int(i)] for i in idx]
    if mode != "farthest_line_graph":
        raise ValueError(f"Unknown onset_pipe_sample_mode={mode}")

    G = _build_pipe_line_graph(inp_path)
    remaining = set(cand)
    selected: List[str] = []
    # Start from a random candidate to avoid deterministic corner bias.
    first = cand[int(rng.integers(0, len(cand)))]
    selected.append(first)
    remaining.remove(first)

    # min distance to selected set; disconnected candidates keep inf and are preferred.
    min_dist: Dict[str, float] = {p: math.inf for p in remaining}
    while len(selected) < n and remaining:
        last = selected[-1]
        if last in G:
            lengths = nx.single_source_shortest_path_length(G, last)
            for p in list(remaining):
                d = lengths.get(p, math.inf)
                if d < min_dist[p]:
                    min_dist[p] = float(d)
        best_val = max(min_dist[p] for p in remaining)
        best = [p for p in remaining if min_dist[p] == best_val]
        chosen = best[int(rng.integers(0, len(best)))]
        selected.append(chosen)
        remaining.remove(chosen)
        min_dist.pop(chosen, None)
    return selected


def repeat_and_shuffle(items: Sequence[str], n: int, rng: np.random.Generator) -> List[str]:
    items = list(items)
    if n <= 0:
        return []
    if not items:
        raise ValueError("Cannot repeat_and_shuffle empty items")
    reps = int(math.ceil(float(n) / float(len(items))))
    seq = (items * reps)[: int(n)]
    rng.shuffle(seq)
    return seq


# -------------------------- scenario builders --------------------------

def _make_known_leak_records(
    known_leaks: Sequence[Dict[str, Any]],
    *,
    scenario_start: pd.Timestamp,
    scenario_end: pd.Timestamp,
    leak_end: Optional[pd.Timestamp] = None,
) -> List[LeakRecord]:
    if leak_end is None:
        leak_end = scenario_end
    records: List[LeakRecord] = []
    for i, rec in enumerate(known_leaks, start=1):
        d = rec.get("leak_diameter_m")
        if d is None:
            raise ValueError(f"Known leak {rec.get('pipe_id')} has no leak_diameter_m")
        records.append(
            LeakRecord(
                leak_id=f"known_{i:02d}",
                pipe_id=str(rec["pipe_id"]),
                leak_type="abrupt",
                start_datetime=scenario_start,
                peak_datetime=None,
                end_datetime=leak_end,
                leak_diameter_m=float(d),
                discharge_coeff=rec.get("discharge_coeff", None),
            )
        )
    return records


def build_known_state_scenario(
    *,
    scenario_id: str,
    scenario_start: pd.Timestamp,
    duration: pd.Timedelta,
    known_leaks: Sequence[Dict[str, Any]],
    step_min: int,
) -> LeakScenario:
    scenario_start = pd.Timestamp(scenario_start)
    scenario_end = scenario_start + pd.Timedelta(duration)
    leak_end = scenario_end + pd.Timedelta(minutes=int(step_min))
    records = _make_known_leak_records(
        known_leaks,
        scenario_start=scenario_start,
        scenario_end=scenario_end,
        leak_end=leak_end,
    )
    return LeakScenario(
        scenario_id=scenario_id,
        start_datetime=scenario_start,
        duration_seconds=int(round(pd.Timedelta(duration).total_seconds())),
        leak_records=records,
    )


def build_observed_scenario(
    *,
    scenario_id: str,
    scenario_start: pd.Timestamp,
    pre: pd.Timedelta,
    post: pd.Timedelta,
    known_leaks: Sequence[Dict[str, Any]],
    onset_pipe_id: Optional[str],
    onset_leak_diameter_m: Optional[float],
    step_min: int,
) -> LeakScenario:
    scenario_start = pd.Timestamp(scenario_start)
    pre = pd.Timedelta(pre)
    post = pd.Timedelta(post)
    duration = pre + post
    scenario_end = scenario_start + duration
    leak_end = scenario_end + pd.Timedelta(minutes=int(step_min))
    records = _make_known_leak_records(known_leaks, scenario_start=scenario_start, scenario_end=scenario_end, leak_end=leak_end)

    if onset_pipe_id is not None:
        if onset_leak_diameter_m is None:
            raise ValueError("onset_leak_diameter_m is required when onset_pipe_id is not None")
        onset_start = scenario_start + pre
        records.append(
            LeakRecord(
                leak_id="onset_01",
                pipe_id=str(onset_pipe_id),
                leak_type="abrupt",
                start_datetime=onset_start,
                peak_datetime=None,
                end_datetime=leak_end,
                leak_diameter_m=float(onset_leak_diameter_m),
                discharge_coeff=None,
            )
        )

    return LeakScenario(
        scenario_id=scenario_id,
        start_datetime=scenario_start,
        duration_seconds=int(round(duration.total_seconds())),
        leak_records=records,
    )


# -------------------------- worker execution --------------------------

def _load_worker_cfg(config_path: str, output_root: Optional[str], warmup_days: int) -> SimConfig:
    cfg = SimConfig.from_yaml(config_path)
    try:
        cfg.simulation.warmup_days = int(warmup_days)
    except Exception:
        pass
    if output_root is not None:
        try:
            cfg.paths.output_dir = str(output_root)
        except Exception:
            pass
    return cfg


def _run_scenario_in_worker(
    *,
    cfg: SimConfig,
    scen: LeakScenario,
    group_seed: int,
    ramp_update_minutes: int,
    ramp_shape: str,
    default_discharge_coeff: float,
) -> Dict[str, str]:
    np.random.seed(int(group_seed))
    random.seed(int(group_seed))
    try:
        cfg.meta.random_seed = int(group_seed)
    except Exception:
        pass
    ex = LeakSimExecutor(cfg)
    return ex.run_scenario(
        scen,
        ramp_update_minutes=int(ramp_update_minutes),
        ramp_shape=str(ramp_shape),
        default_discharge_coeff=float(default_discharge_coeff),
    )


def run_one_group(task: Dict[str, Any]) -> Dict[str, Any]:
    cfg = _load_worker_cfg(config_path=task["config_path"], output_root=task.get("output_root"), warmup_days=int(task["warmup_days"]))
    produced: Dict[str, Dict[str, Any]] = {}
    failed_entries: List[Dict[str, Any]] = []

    for job in task["jobs"]:
        scen = job["scenario"]
        kind = str(job["kind"])
        try:
            res = _run_scenario_in_worker(
                cfg=cfg,
                scen=scen,
                group_seed=int(task["group_seed"]),
                ramp_update_minutes=int(task["ramp_update_minutes"]),
                ramp_shape=str(task["ramp_shape"]),
                default_discharge_coeff=float(task["default_discharge_coeff"]),
            )
            produced[kind] = {
                "scenario_id": scen.scenario_id,
                "scenario_dir": res.get("scenario_dir"),
                "sensors_csv": res.get("sensors_path"),
                "sensors_gt_csv": res.get("sensors_gt_path"),
                "leak_flow_m3h_csv": res.get("leak_path"),
                "meta_json": res.get("meta_path"),
                "scenario_seed": int(task["group_seed"]),
                "kind": kind,
            }
        except Exception as e:
            failed_entries.append({
                "group_id": int(task["group_id"]),
                "group_uid": str(task["group_uid"]),
                "scenario_id": scen.scenario_id,
                "kind": kind,
                "error": repr(e),
            })
            if not bool(task["continue_on_error"]):
                raise

    ok_group = None
    if not failed_entries and {"known_state", "observed"}.issubset(set(produced.keys())):
        ok_group = {
            "group_id": int(task["group_id"]),
            "group_uid": str(task["group_uid"]),
            "group_seed": int(task["group_seed"]),
            "group_meta": dict(task["group_meta"]),
            "known_state": produced["known_state"],
            "observed": produced["observed"],
        }

    return {
        "group_id": int(task["group_id"]),
        "group_uid": str(task["group_uid"]),
        "ok_group": ok_group,
        "failed_entries": failed_entries,
        "partial_results": produced,
    }


# -------------------------- HDF5 packing --------------------------

def read_timeseries_csv(path: str | Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"timeseries csv must contain timestamp + >=1 value columns: {path}")
    ts = pd.to_datetime(df.iloc[:, 0], utc=False, errors="raise")
    ts_i64 = ts.to_numpy(dtype="datetime64[ns]").view("int64").copy()
    values = df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
    cols = [str(c) for c in df.columns[1:]]
    return ts_i64, values, cols


def safe_load_json(path: Optional[str | Path]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _chunk_shape_1d(n: int, *, target: int = 8192) -> Tuple[int]:
    return (max(1, min(int(n), int(target))),)


def _chunk_shape_2d(nrow: int, ncol: int, *, target_rows: int = 2048) -> Tuple[int, int]:
    return (max(1, min(int(nrow), int(target_rows))), int(ncol))


def _require_1d_dataset(h5: h5py.File, name: str, *, dtype: Any, chunk_len: int) -> h5py.Dataset:
    if name in h5:
        return h5[name]
    return h5.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=_chunk_shape_1d(chunk_len))


def _require_2d_dataset(h5: h5py.File, name: str, *, dtype: Any, ncol: int, chunk_rows: int) -> h5py.Dataset:
    if name in h5:
        ds = h5[name]
        if ds.ndim != 2 or int(ds.shape[1]) != int(ncol):
            raise ValueError(f"Dataset {name} exists with incompatible shape {tuple(ds.shape)} for ncol={ncol}")
        return ds
    return h5.create_dataset(
        name,
        shape=(0, int(ncol)),
        maxshape=(None, int(ncol)),
        dtype=dtype,
        chunks=_chunk_shape_2d(chunk_rows, ncol),
    )


def _append_1d(ds: h5py.Dataset, arr: np.ndarray) -> Tuple[int, int]:
    arr = np.asarray(arr, dtype=ds.dtype)
    start = int(ds.shape[0])
    n = int(arr.shape[0])
    ds.resize((start + n,))
    ds[start:start + n] = arr
    return start, n


def _append_2d(ds: h5py.Dataset, arr: np.ndarray) -> Tuple[int, int]:
    arr = np.asarray(arr, dtype=ds.dtype)
    if arr.ndim != 2 or int(arr.shape[1]) != int(ds.shape[1]):
        raise ValueError(f"Append array shape mismatch for {ds.name}: got {tuple(arr.shape)}, expect (_, {int(ds.shape[1])})")
    start = int(ds.shape[0])
    n = int(arr.shape[0])
    ds.resize((start + n, int(ds.shape[1])))
    ds[start:start + n, :] = arr
    return start, n


def _append_scalar(h5: h5py.File, name: str, value: Any, *, dtype: Any) -> int:
    ds = _require_1d_dataset(h5, name, dtype=dtype, chunk_len=1024)
    idx = int(ds.shape[0])
    ds.resize((idx + 1,))
    ds[idx] = value
    return idx


def _append_str(h5: h5py.File, name: str, value: str) -> int:
    return _append_scalar(h5, name, str(value), dtype=H5_STR_DTYPE)


def _append_int(h5: h5py.File, name: str, value: int) -> int:
    return _append_scalar(h5, name, int(value), dtype=np.int64)


def read_timeseries_entry(csv_path: Optional[str | Path], meta_json_path: Optional[str | Path] = None) -> Optional[Dict[str, Any]]:
    if not csv_path:
        return None
    p = Path(csv_path)
    if not p.exists():
        return None
    ts_i64, values, cols = read_timeseries_csv(p)
    meta_obj = safe_load_json(meta_json_path)
    return {
        "timestamps": np.asarray(ts_i64, dtype=np.int64),
        "values": np.asarray(values, dtype=np.float32),
        "columns_json": json.dumps(cols, ensure_ascii=False),
        "meta_json": json.dumps(meta_obj, ensure_ascii=False) if meta_obj else "",
    }


def append_timeseries_to_h5(h5: h5py.File, prefix: str, entry: Optional[Dict[str, Any]]) -> Tuple[int, int]:
    if entry is None:
        _append_int(h5, f"{prefix}_offsets", -1)
        _append_int(h5, f"{prefix}_lengths", 0)
        _append_str(h5, f"{prefix}_columns_json", "")
        _append_str(h5, f"{prefix}_meta_json", "")
        return -1, 0

    ts = np.asarray(entry["timestamps"], dtype=np.int64)
    values = np.asarray(entry["values"], dtype=np.float32)
    cols_json = str(entry.get("columns_json", ""))
    meta_json = str(entry.get("meta_json", ""))

    ds_ts = _require_1d_dataset(h5, f"{prefix}_timestamps", dtype=np.int64, chunk_len=max(1, len(ts)))
    ds_val = _require_2d_dataset(h5, f"{prefix}_values", dtype=np.float32, ncol=int(values.shape[1]), chunk_rows=max(1, values.shape[0]))

    offset_ts, len_ts = _append_1d(ds_ts, ts)
    offset_val, len_val = _append_2d(ds_val, values)
    if offset_ts != offset_val or len_ts != len_val:
        raise RuntimeError(f"timestamp/value append mismatch for prefix={prefix}")

    _append_int(h5, f"{prefix}_offsets", int(offset_ts))
    _append_int(h5, f"{prefix}_lengths", int(len_ts))
    _append_str(h5, f"{prefix}_columns_json", cols_json)
    _append_str(h5, f"{prefix}_meta_json", meta_json)
    return int(offset_ts), int(len_ts)


def cleanup_group_raw_paths(ok_group: Optional[Dict[str, Any]]) -> None:
    if not ok_group:
        return
    for side in ("known_state", "observed"):
        info = ok_group.get(side)
        if not info:
            continue
        p = info.get("scenario_dir")
        if p:
            ensure_removed(Path(p))


def build_group_manifest_entry(*, ok_group: Dict[str, Any], shard_relpath: str, h5_group_index: int) -> Dict[str, Any]:
    meta = dict(ok_group["group_meta"])
    known_state = dict(ok_group["known_state"])
    observed = dict(ok_group["observed"])
    return {
        "group_uid": str(meta["group_uid"]),
        "status": "ok",
        "group_id": int(meta["group_id"]),
        "group_seed": int(meta["group_seed"]),
        "state_id": str(meta.get("state_id", "")),
        "state_mode": str(meta.get("state_mode", "")),
        "disable_onset": bool(meta.get("disable_onset", False)),
        "known_pipe_ids": list(meta.get("known_pipe_ids", [])),
        "onset_pipe_id": None if meta.get("onset_pipe_id") is None else str(meta.get("onset_pipe_id")),
        "onset_leak_diameter_m": None if meta.get("onset_leak_diameter_m") is None else float(meta.get("onset_leak_diameter_m")),
        "pre": str(meta.get("pre", "")),
        "post": str(meta.get("post", "")),
        "duration": str(meta.get("duration", "")),
        "known_state_scenario_id": str(known_state["scenario_id"]),
        "observed_scenario_id": str(observed["scenario_id"]),
        "h5_path": shard_relpath,
        "h5_group_index": int(h5_group_index),
    }


def pack_group_to_hdf5(*, out_root: Path, group_write_index: int, groups_per_shard: int, ok_group: Dict[str, Any]) -> Dict[str, Any]:
    shard_idx = int(group_write_index) // int(groups_per_shard)
    shard_relpath = f"shard_{shard_idx:05d}.h5"
    shard_path = out_root / shard_relpath

    known_state = ok_group["known_state"]
    observed = ok_group["observed"]
    group_uid = str(ok_group["group_meta"]["group_uid"])
    group_meta_json = json.dumps(ok_group["group_meta"], ensure_ascii=False)

    known_sensors = read_timeseries_entry(known_state["sensors_csv"], known_state.get("meta_json"))
    known_sensors_gt = read_timeseries_entry(known_state["sensors_gt_csv"], None)
    known_leak_flow = read_timeseries_entry(known_state.get("leak_flow_m3h_csv"), None)
    obs_sensors = read_timeseries_entry(observed["sensors_csv"], observed.get("meta_json"))
    obs_sensors_gt = read_timeseries_entry(observed["sensors_gt_csv"], None)
    obs_leak_flow = read_timeseries_entry(observed.get("leak_flow_m3h_csv"), None)

    with h5py.File(str(shard_path), mode="a") as h5:
        h5.attrs.setdefault("format", "predictor_flat_group_hdf5_v1")
        local_idx = int(h5["group_uid"].shape[0]) if "group_uid" in h5 else 0

        _append_str(h5, "group_uid", group_uid)
        _append_str(h5, "group_meta_json", group_meta_json)
        _append_str(h5, "known_state_scenario_id", str(known_state["scenario_id"]))
        _append_str(h5, "observed_scenario_id", str(observed["scenario_id"]))

        append_timeseries_to_h5(h5, "known_state_sensors", known_sensors)
        append_timeseries_to_h5(h5, "known_state_sensors_gt", known_sensors_gt)
        append_timeseries_to_h5(h5, "known_state_leak_flow_m3h", known_leak_flow)
        append_timeseries_to_h5(h5, "observed_sensors", obs_sensors)
        append_timeseries_to_h5(h5, "observed_sensors_gt", obs_sensors_gt)
        append_timeseries_to_h5(h5, "observed_leak_flow_m3h", obs_leak_flow)

    return build_group_manifest_entry(ok_group=ok_group, shard_relpath=shard_relpath, h5_group_index=local_idx)


def write_raw_predictor_view(*, out_root: Path, ok_group: Dict[str, Any]) -> None:
    """Create a readable raw view with predictor-specific filenames.

    This is only used when --keep_raw_dirs is set. The original LeakSimExecutor raw
    directories are kept under _raw_tmp; this function adds a compact meta.json at
    the output root raw_view directory for easier inspection.
    """
    view_root = out_root / "raw_predictor_view"
    group_dir = view_root / str(ok_group["group_uid"])
    group_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(ok_group["group_meta"])
    meta["known_state_raw_dir"] = ok_group["known_state"].get("scenario_dir")
    meta["observed_raw_dir"] = ok_group["observed"].get("scenario_dir")
    meta["files"] = {
        "known_state_pressure_csv": ok_group["known_state"].get("sensors_csv"),
        "known_state_pressure_gt_csv": ok_group["known_state"].get("sensors_gt_csv"),
        "known_state_leak_flow_m3h_csv": ok_group["known_state"].get("leak_flow_m3h_csv"),
        "observed_pressure_csv": ok_group["observed"].get("sensors_csv"),
        "observed_pressure_gt_csv": ok_group["observed"].get("sensors_gt_csv"),
        "observed_leak_flow_m3h_csv": ok_group["observed"].get("leak_flow_m3h_csv"),
    }
    with open(group_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


# -------------------------- main --------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=("Generate paired known_state/observed pressure curves for state-adaptive Predictor training."))
    ap.add_argument("--config", type=str, required=True, help="simulation config YAML")
    ap.add_argument("--output_root", type=str, required=True, help="output dir, overrides cfg.paths.output_dir")
    ap.add_argument("--known_state_json", type=str, default=None, help="resolved known state S JSON. Empty or omitted means S=empty")
    ap.add_argument("--seed", type=int, default=42, help="base seed")

    # group count and onset behavior
    ap.add_argument("--n_scenarios", type=int, default=200, help="number of predictor scenario groups to generate")
    ap.add_argument("--disable_onset", action="store_true", default=False, help="do not add B; observed curve equals known-state scenario semantics")
    ap.add_argument("--onset_pipe_coverage_ratio", type=float, default=0.2, help="fraction of candidate pipes used as onset-B pool")
    ap.add_argument("--onset_pipe_sample_mode", type=str, default="farthest_line_graph", choices=["random", "farthest_line_graph"], help="how to select onset-B pool")
    ap.add_argument("--max_onset_pipes", type=int, default=None, help="optional cap for onset-B pool size")

    # time configuration
    ap.add_argument("--pre_list", type=str, nargs="+", default=["1d","7d"], help="candidate pre-onset durations")
    ap.add_argument("--post_list", type=str, nargs="+", default=["3h"], help="candidate post-onset durations")

    # onset B diameter tiers; only used when onset is enabled
    ap.add_argument("--tiers", type=str, nargs="+", default=["0.008,0.012", "0.012,0.017", "0.017,0.023"], help="onset B diameter tiers in meters, format 'lo,hi'")
    ap.add_argument("--tier_mode", type=str, default="balanced", choices=["balanced", "random", "fixed"], help="how to choose onset-B diameter tier across groups")
    ap.add_argument("--fixed_tier_idx", type=int, default=0, help="used only when --tier_mode=fixed")

    # simulation time anchor / warmup
    ap.add_argument("--fixed_start_datetime", type=str, default=None, help="optional fixed scenario start")
    ap.add_argument("--jitter_days", type=int, default=365 * 2, help="start jitter days when fixed_start_datetime is not set")
    ap.add_argument("--warmup_days", type=int, default=0, help="override cfg.simulation.warmup_days")

    # leak execution options
    ap.add_argument("--ramp_update_minutes", type=int, default=15)
    ap.add_argument("--ramp_shape", type=str, default="quadratic", choices=["linear", "quadratic"])
    ap.add_argument("--default_discharge_coeff", type=float, default=0.75)

    # parallelism and storage
    ap.add_argument("--num_workers", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="number of worker processes")
    ap.add_argument("--groups_per_shard", type=int, default=4096, help="number of groups per HDF5 shard")
    ap.add_argument("--keep_raw_dirs", action="store_true", default=False, help="keep raw LeakSimExecutor directories after packing to HDF5")

    # io behavior
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--continue_on_error", action="store_true", default=True)

    args = ap.parse_args()
    if int(args.n_scenarios) <= 0:
        raise ValueError("--n_scenarios must be positive")

    rng = np.random.default_rng(int(args.seed))
    cfg = SimConfig.from_yaml(args.config)
    try:
        cfg.simulation.warmup_days = int(args.warmup_days)
    except Exception:
        print("[WARN] cfg.simulation.warmup_days is not settable; please set it in yaml if needed.")
    try:
        cfg.paths.output_dir = str(args.output_root)
    except Exception:
        print("[WARN] cfg.paths.output_dir is not settable; please set output_dir in yaml.")

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"
    raw_root = out_root / "_raw_tmp"
    raw_root.mkdir(parents=True, exist_ok=True)

    state_obj = load_known_state(args.known_state_json)
    state_id = sanitize_id(str(state_obj.get("state_id", "empty"))) or "empty"
    is_empty_state = len(state_obj.get("known_leaks", []) or []) == 0
    known_leaks = normalize_known_leaks(state_obj, require_resolved=not is_empty_state)
    known_pipes = sorted(list(known_pipe_set(known_leaks)))
    state_mode = "normal_pretrain" if is_empty_state else "known_state_adaptation"

    pipe_ids_all = load_all_pipe_ids(cfg.paths.inp_path)
    candidate_onset = [p for p in pipe_ids_all if p not in set(known_pipes)]

    onset_pool: List[str] = []
    b_list: List[Optional[str]] = [None] * int(args.n_scenarios)
    tier_seq: List[Optional[int]] = [None] * int(args.n_scenarios)
    onset_diameters: List[Optional[float]] = [None] * int(args.n_scenarios)

    if not bool(args.disable_onset):
        if not candidate_onset:
            raise RuntimeError("No candidate onset pipes after excluding known pipes in S.")
        ratio = min(max(float(args.onset_pipe_coverage_ratio), 0.0), 1.0)
        if ratio <= 0.0:
            raise ValueError("--onset_pipe_coverage_ratio must be > 0 when onset is enabled. Use --disable_onset for pure known-state data.")
        y = max(1, int(round(ratio * len(candidate_onset))))
        y = min(y, int(args.n_scenarios), len(candidate_onset))
        if args.max_onset_pipes is not None:
            y = min(y, max(1, int(args.max_onset_pipes)))
        onset_pool = topology_uniform_sample(
            cfg.paths.inp_path,
            candidate_onset,
            y,
            mode=str(args.onset_pipe_sample_mode),
            rng=rng,
        )
        b_list = repeat_and_shuffle(onset_pool, int(args.n_scenarios), rng)

        tiers = parse_tiers(args.tiers)
        if args.tier_mode == "balanced":
            tier_seq = build_balanced_tier_sequence(int(args.n_scenarios), len(tiers), rng)
        elif args.tier_mode == "random":
            tier_seq = [int(rng.integers(0, len(tiers))) for _ in range(int(args.n_scenarios))]
        else:
            if not (0 <= int(args.fixed_tier_idx) < len(tiers)):
                raise ValueError(f"fixed_tier_idx must be in [0, {len(tiers)-1}]")
            tier_seq = [int(args.fixed_tier_idx)] * int(args.n_scenarios)
        onset_diameters = [sample_diameter_from_tier(tiers, int(tier_seq[i]), rng) for i in range(int(args.n_scenarios))]

    pre_list = [parse_duration(x) for x in args.pre_list]
    post_list = [parse_duration(x) for x in args.post_list]
    if not pre_list or not post_list:
        raise ValueError("pre_list and post_list must be non-empty")

    anchor = pd.Timestamp(cfg.simulation.start_datetime)
    fixed_start = pd.Timestamp(args.fixed_start_datetime) if args.fixed_start_datetime is not None else None
    step_min = int(cfg.simulation.timestep_min)

    if args.overwrite:
        sid = 0
        if manifest_path.exists():
            manifest_path.unlink()
        for p in out_root.iterdir():
            if p.is_file() and p.suffix == ".h5":
                p.unlink()
        ensure_removed(raw_root)
        ensure_removed(out_root / "raw_predictor_view")
        raw_root.mkdir(parents=True, exist_ok=True)
    else:
        sid = find_next_sid(raw_root, manifest_path)
        if sid > 0:
            print(f"[INFO] append mode: found existing max sid={sid:06d}; new scenarios start from {(sid + 1):06d}")

    print(f"[INFO] state_id = {state_id}")
    print(f"[INFO] state_mode = {state_mode}")
    print(f"[INFO] known leaks = {len(known_leaks)} | known pipes = {known_pipes}")
    print(f"[INFO] n_scenarios = {int(args.n_scenarios)}")
    print(f"[INFO] disable_onset = {bool(args.disable_onset)}")
    if not bool(args.disable_onset):
        print(f"[INFO] onset pool = {len(onset_pool)} / {len(candidate_onset)} candidates | mode={args.onset_pipe_sample_mode}")
    print(f"[INFO] output_root = {out_root}")
    print(f"[INFO] manifest = {manifest_path}")
    print(f"[INFO] num_workers = {max(1, int(args.num_workers))}")

    tasks: List[Dict[str, Any]] = []
    skipped = 0

    for i in range(1, int(args.n_scenarios) + 1):
        group_id = i
        group_seed = int(args.seed) * 1_000_000 + group_id
        pre = rng.choice(pre_list)
        post = rng.choice(post_list)
        duration = pre + post
        if fixed_start is not None:
            start = fixed_start
        else:
            start = random_scenario_start(anchor, int(args.jitter_days), step_min, rng)

        onset_pipe_id = b_list[i - 1]
        onset_d = onset_diameters[i - 1]
        tier_idx = tier_seq[i - 1]

        sid += 1
        sid_known = sid
        sid += 1
        sid_obs = sid
        base_tag = f"g{group_id:06d}_{state_id}"
        known_id = sanitize_id(f"{sid_known:06d}_{base_tag}_known_state")
        obs_suffix = "observed_clean" if bool(args.disable_onset) else f"observed_{onset_pipe_id}"
        observed_id = sanitize_id(f"{sid_obs:06d}_{base_tag}_{obs_suffix}")

        scen_known = build_known_state_scenario(
            scenario_id=known_id,
            scenario_start=start,
            duration=duration,
            known_leaks=known_leaks,
            step_min=step_min,
        )
        scen_obs = build_observed_scenario(
            scenario_id=observed_id,
            scenario_start=start,
            pre=pre,
            post=post,
            known_leaks=known_leaks,
            onset_pipe_id=None if bool(args.disable_onset) else str(onset_pipe_id),
            onset_leak_diameter_m=None if bool(args.disable_onset) else float(onset_d),
            step_min=step_min,
        )

        group_uid = sanitize_id(f"predictor_group_{group_id:06d}_{state_id}")
        common_meta: Dict[str, Any] = {
            "group_uid": group_uid,
            "group_id": group_id,
            "group_seed": group_seed,
            "state_id": state_id,
            "state_mode": state_mode,
            "known_state_json": None if args.known_state_json is None else str(args.known_state_json),
            "known_leaks": known_leaks,
            "known_pipe_ids": known_pipes,
            "disable_onset": bool(args.disable_onset),
            "onset_pipe_id": None if bool(args.disable_onset) else str(onset_pipe_id),
            "onset_leak_diameter_m": None if bool(args.disable_onset) else float(onset_d),
            "onset_leak_area_m2": None if bool(args.disable_onset) else diameter_to_area_m2(float(onset_d)),
            "onset_tier": None if tier_idx is None else int(tier_idx),
            "onset_pipe_coverage_ratio": float(args.onset_pipe_coverage_ratio),
            "onset_pipe_sample_mode": str(args.onset_pipe_sample_mode),
            "onset_pipe_pool_size": int(len(onset_pool)),
            "candidate_onset_pipe_count": int(len(candidate_onset)),
            "pre": str(pre),
            "post": str(post),
            "duration": str(duration),
            "scenario_start": str(pd.Timestamp(start)),
            "onset_datetime": None if bool(args.disable_onset) else str(pd.Timestamp(start) + pd.Timedelta(pre)),
            "timestep_min": int(step_min),
            "default_discharge_coeff": float(args.default_discharge_coeff),
        }

        jobs: List[Dict[str, Any]] = []
        for scen, kind in [(scen_known, "known_state"), (scen_obs, "observed")]:
            scen_dir = raw_root / scen.scenario_id
            if scen_dir.exists() and not args.overwrite:
                skipped += 1
                print(f"[INFO] scenario_id {scen.scenario_id} already exists in raw cache, skipped.")
                continue
            if scen_dir.exists() and args.overwrite:
                ensure_removed(scen_dir)
            jobs.append({"scenario": scen, "kind": kind})

        if jobs:
            tasks.append({
                "group_id": group_id,
                "group_uid": group_uid,
                "group_seed": group_seed,
                "group_meta": common_meta,
                "config_path": str(args.config),
                "output_root": str(raw_root),
                "warmup_days": int(args.warmup_days),
                "ramp_update_minutes": int(args.ramp_update_minutes),
                "ramp_shape": str(args.ramp_shape),
                "default_discharge_coeff": float(args.default_discharge_coeff),
                "continue_on_error": bool(args.continue_on_error),
                "jobs": jobs,
            })

    ok = 0
    failed = 0
    t0 = time.time()
    n_task_groups = len(tasks)
    next_group_write_index = count_existing_groups(manifest_path)

    def handle_group_result(group_result: Dict[str, Any]) -> None:
        nonlocal ok, failed, next_group_write_index
        ok_group = group_result.get("ok_group")
        if ok_group is not None:
            try:
                entry = pack_group_to_hdf5(
                    out_root=out_root,
                    group_write_index=next_group_write_index,
                    groups_per_shard=int(args.groups_per_shard),
                    ok_group=ok_group,
                )
            except Exception as e:
                failed += 1
                print(f"[ERROR] group={group_result['group_id']} pack-to-hdf5 failed: {repr(e)}")
            else:
                append_manifest_line(manifest_path, entry)
                ok += 1
                next_group_write_index += 1
                if bool(args.keep_raw_dirs):
                    write_raw_predictor_view(out_root=out_root, ok_group=ok_group)
            finally:
                if not bool(args.keep_raw_dirs):
                    cleanup_group_raw_paths(ok_group)

        for entry in group_result["failed_entries"]:
            failed += 1
            print(f"[ERROR] group={entry['group_id']} kind={entry.get('kind')} scenario={entry['scenario_id']} failed: {entry['error']}")

        if not bool(args.keep_raw_dirs):
            partial = group_result.get("partial_results", {})
            if group_result.get("ok_group") is None and partial:
                for info in partial.values():
                    p = info.get("scenario_dir")
                    if p:
                        ensure_removed(Path(p))

    if max(1, int(args.num_workers)) == 1:
        for done_groups, task in enumerate(tasks, start=1):
            group_result = run_one_group(task)
            handle_group_result(group_result)
            if done_groups == 1 or done_groups % 10 == 0 or done_groups == n_task_groups:
                elapsed = time.time() - t0
                rate = elapsed / max(1, done_groups)
                remain = rate * max(0, n_task_groups - done_groups)
                print(f"[PROGRESS] groups={done_groups}/{n_task_groups} ok={ok} failed={failed} skipped={skipped} | avg={rate:.2f}s/group ETA={remain / 60:.1f}min")
    else:
        with ProcessPoolExecutor(max_workers=max(1, int(args.num_workers))) as pool:
            futures = {pool.submit(run_one_group, task): task for task in tasks}
            done_groups = 0
            for fut in as_completed(futures):
                done_groups += 1
                try:
                    group_result = fut.result()
                except Exception as e:
                    task = futures[fut]
                    print(f"[ERROR] group={task['group_id']} failed with unhandled error: {repr(e)}")
                    failed += 1
                    if not args.continue_on_error:
                        raise
                else:
                    handle_group_result(group_result)
                if done_groups == 1 or done_groups % 10 == 0 or done_groups == n_task_groups:
                    elapsed = time.time() - t0
                    rate = elapsed / max(1, done_groups)
                    remain = rate * max(0, n_task_groups - done_groups)
                    print(f"[PROGRESS] groups={done_groups}/{n_task_groups} ok={ok} failed={failed} skipped={skipped} | avg={rate:.2f}s/group ETA={remain / 60:.1f}min")

    dt = time.time() - t0
    print(f"[DONE] ok={ok} failed={failed} skipped={skipped} elapsed={dt:.1f}s")


if __name__ == "__main__":
    main()
