from __future__ import annotations
import argparse
import copy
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
import wntr
import h5py
import numpy as np
import pandas as pd

from config_io import SimConfig
from leak_simulator import LeakSimExecutor, LeakScenario, LeakRecord
from ltown_simulator import LTownSimExecutor, prepare_ltown_inp_info

H5_STR_DTYPE = h5py.string_dtype(encoding="utf-8")
GENERATION_VERSION = "1.4.1"
LTOWN_YEAR_START = pd.Timestamp("2019-01-01 00:00:00")
LTOWN_NEXT_YEAR_START = pd.Timestamp("2020-01-01 00:00:00")
LTOWN_NON_TARGET_PIPES = frozenset({"p37", "p251", "p227", "p235"})

# -------------------------- utils--------------------------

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


def align_duration_to_step(total: pd.Timedelta, step_min: int) -> pd.Timedelta:
    "将场景总时长向下对齐到仿真步长"
    total = pd.Timedelta(total)
    step = pd.Timedelta(minutes=int(step_min))
    if step <= pd.Timedelta(0):
        raise ValueError("step_min must be positive")
    if total <= pd.Timedelta(0):
        raise ValueError("total duration must be positive")

    n_steps = int(total // step)
    if n_steps <= 0:
        return step
    aligned_steps = max(1, n_steps - 1)
    return aligned_steps * step


def sanitize_id(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def load_all_pipe_ids(inp_path: str) -> List[str]:
    wn = wntr.network.WaterNetworkModel(inp_path)
    return list(wn.pipe_name_list)


def pick_pipes(pipe_ids: List[str], ratio: float, max_pipes: Optional[int], rng: np.random.Generator) -> List[str]:
    ratio = float(ratio)
    ratio = min(max(ratio, 0.0), 1.0)
    if ratio <= 0 or not pipe_ids:
        return []
    n = max(1, int(round(len(pipe_ids) * ratio)))
    if max_pipes is not None:
        n = min(n, int(max_pipes))
    idx = rng.choice(len(pipe_ids), size=n, replace=False)
    return [pipe_ids[i] for i in idx]


def random_scenario_start(anchor: pd.Timestamp, jitter_days: int, step_min: int, rng: np.random.Generator) -> pd.Timestamp:
    d = int(rng.integers(0, max(1, jitter_days + 1)))
    steps_per_day = int(24 * 60 // step_min)
    k = int(rng.integers(0, max(1, steps_per_day)))
    return pd.Timestamp(anchor) + pd.Timedelta(days=d, minutes=k * step_min)


def _ltown_output_bounds(step_min: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    step = pd.Timedelta(minutes=int(step_min))
    if step <= pd.Timedelta(0):
        raise ValueError("step_min must be positive")
    return LTOWN_YEAR_START, LTOWN_NEXT_YEAR_START - step


def validate_ltown_scenario_start(
    start: pd.Timestamp,
    duration: pd.Timedelta,
    step_min: int,
) -> pd.Timestamp:
    """Validate that the complete retained output interval lies in 2019."""
    start = pd.Timestamp(start)
    duration_td = pd.Timedelta(duration)
    if duration_td <= pd.Timedelta(0):
        raise ValueError("scenario duration must be positive")

    year_start, year_last = _ltown_output_bounds(step_min)
    output_end = start + duration_td
    if start < year_start or output_end > year_last:
        raise ValueError(
            "L-Town scenario output must stay within 2019: "
            f"start={start}, end={output_end}, allowed=[{year_start}, {year_last}]"
        )
    return start


def random_ltown_scenario_start(
    anchor: pd.Timestamp,
    jitter_days: int,
    duration: pd.Timedelta,
    step_min: int,
    rng: np.random.Generator,
) -> pd.Timestamp:
    """Sample on the hydraulic grid while keeping the full output in 2019."""
    step = pd.Timedelta(minutes=int(step_min))
    duration_td = pd.Timedelta(duration)
    if duration_td <= pd.Timedelta(0):
        raise ValueError("scenario duration must be positive")

    year_start, year_last = _ltown_output_bounds(step_min)
    anchor = pd.Timestamp(anchor)
    earliest = max(anchor, year_start)
    jitter_last = anchor + pd.Timedelta(days=max(0, int(jitter_days)) + 1) - step
    latest = min(jitter_last, year_last - duration_td)

    if latest < earliest:
        raise ValueError(
            "No valid L-Town start time remains after intersecting the 2019 range "
            f"with anchor={anchor}, jitter_days={jitter_days}, duration={duration_td}."
        )

    span_steps = int((latest - earliest) // step)
    offset_steps = int(rng.integers(0, span_steps + 1))
    start = earliest + offset_steps * step
    return validate_ltown_scenario_start(start, duration_td, step_min)


def parse_tiers(tiers_str: List[str]) -> List[Tuple[float, float]]:
    tiers: List[Tuple[float, float]] = []
    for t in tiers_str:
        lo, hi = t.split(",")
        tiers.append((float(lo), float(hi)))
    return tiers


def build_balanced_tier_sequence(num_groups: int, num_tiers: int, rng: np.random.Generator) -> List[int]:
    if num_tiers <= 0:
        raise ValueError("num_tiers must be positive")
    seq = [i % num_tiers for i in range(num_groups)]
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


def append_manifest_line(manifest_path: Path, obj: Dict) -> None:
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")




# -------------------------- known-state handling --------------------------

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


def load_known_state(known_state: Optional[Any]) -> Dict[str, Any]:
    """Load a known-state object from None/empty, a JSON path, or a dict."""
    if known_state is None:
        return {"state_id": "empty", "known_leaks": []}
    if isinstance(known_state, str) and known_state.strip() == "":
        return {"state_id": "empty", "known_leaks": []}

    if isinstance(known_state, dict):
        obj = copy.deepcopy(known_state)
        default_state_id = "known_state"
    elif isinstance(known_state, (str, Path)):
        p = Path(known_state)
        if not p.exists():
            raise FileNotFoundError(f"known_state JSON not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        default_state_id = sanitize_id(p.stem) or "known_state"
    else:
        raise TypeError(f"known_state must be None, a JSON path, or a dict; got {type(known_state)}")

    if "known_leaks" not in obj:
        obj["known_leaks"] = []
    if obj.get("state_id") is None:
        obj["state_id"] = default_state_id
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
                "Non-empty known state must be resolved before incremental_leak_generation.py. "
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


def _make_known_leak_records(
    known_leaks: Sequence[Dict[str, Any]],
    *,
    scenario_start: pd.Timestamp,
    leak_end: pd.Timestamp,
) -> List[LeakRecord]:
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
                start_datetime=pd.Timestamp(scenario_start),
                peak_datetime=None,
                end_datetime=pd.Timestamp(leak_end),
                leak_diameter_m=float(d),
                discharge_coeff=rec.get("discharge_coeff", None),
            )
        )
    return records


# -------------------------- scenario builders --------------------------

def build_known_state_scenario(
    *,
    scenario_id: str,
    scenario_start: pd.Timestamp,
    duration: pd.Timedelta,
    known_leaks: Sequence[Dict[str, Any]],
    step_min: int,
    warmup_days: int,
) -> LeakScenario:
    scenario_start = pd.Timestamp(scenario_start)
    duration_td = align_duration_to_step(duration, step_min)
    scenario_end = scenario_start + duration_td
    leak_end = scenario_end + pd.Timedelta(minutes=int(step_min))
    known_state_start = scenario_start - pd.Timedelta(days=int(warmup_days))
    records = _make_known_leak_records(
        known_leaks,
        scenario_start=known_state_start,
        leak_end=leak_end,
    )
    return LeakScenario(
        scenario_id=scenario_id,
        start_datetime=scenario_start,
        duration_seconds=int(duration_td.total_seconds()),
        leak_records=records,
    )


def build_incremental_leak_scenario(
    *,
    scenario_id: str,
    scenario_start: pd.Timestamp,
    pre: pd.Timedelta,
    post: pd.Timedelta,
    known_leaks: Sequence[Dict[str, Any]],
    new_pipe_id: str,
    new_leak_diameter_m: float,
    step_min: int,
    warmup_days: int,
) -> LeakScenario:
    scenario_start = pd.Timestamp(scenario_start)
    pre = pd.Timedelta(pre)
    post = pd.Timedelta(post)
    total = pre + post
    duration_td = align_duration_to_step(total, step_min)
    scenario_end = scenario_start + duration_td
    leak_end = scenario_end + pd.Timedelta(minutes=int(step_min))

    known_state_start = scenario_start - pd.Timedelta(days=int(warmup_days))
    records = _make_known_leak_records(
        known_leaks,
        scenario_start=known_state_start,
        leak_end=leak_end,
    )
    records.append(
        LeakRecord(
            # Use the pipe id as leak_id so leak_flow_m3h columns remain directly
            # compatible with LeakScenarioCorpus, which indexes severity by manifest pipe_id.
            leak_id=str(new_pipe_id),
            pipe_id=str(new_pipe_id),
            leak_type="abrupt",
            start_datetime=scenario_start + pre,
            peak_datetime=None,
            end_datetime=leak_end,
            leak_diameter_m=float(new_leak_diameter_m),
            discharge_coeff=None,
        )
    )
    return LeakScenario(
        scenario_id=scenario_id,
        start_datetime=scenario_start,
        duration_seconds=int(duration_td.total_seconds()),
        leak_records=records,
    )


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
                for key in ("scenario_id", "baseline_scenario_id", "leak_scenario_id"):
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


def _create_executor(
    *,
    cfg: SimConfig,
    simulator_backend: str,
    inp_info_dir: Optional[str],
) -> Any:
    backend = str(simulator_backend).strip().lower()
    if backend == "default":
        return LeakSimExecutor(cfg)
    if backend == "ltown":
        if not inp_info_dir:
            raise ValueError("inp_info_dir is required when simulator_backend=ltown")
        return LTownSimExecutor(cfg, inp_info_dir=inp_info_dir)
    raise ValueError(f"Unknown simulator_backend={simulator_backend!r}")


def _run_scenario_in_worker(
    *,
    executor: Any,
    cfg: SimConfig,
    scen: LeakScenario,
    group_seed: int,
    ramp_update_minutes: int,
    ramp_shape: str,
) -> Dict[str, str]:
    # Reset the paired seed before each side so S and S+B share the same noise.
    np.random.seed(group_seed)
    random.seed(group_seed)
    try:
        cfg.meta.random_seed = int(group_seed)
    except Exception:
        pass
    return executor.run_scenario(
        scen,
        ramp_update_minutes=int(ramp_update_minutes),
        ramp_shape=str(ramp_shape),
    )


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


def read_timeseries_entry(csv_path: str | Path, meta_json_path: Optional[str | Path] = None) -> Dict[str, Any]:
    ts_i64, values, cols = read_timeseries_csv(csv_path)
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


def append_optional_timeseries_aligned(
    h5: h5py.File,
    prefix: str,
    entry: Optional[Dict[str, Any]],
    *,
    group_index: int,
) -> Tuple[int, int]:
    """
    Append an optional timeseries while keeping per-group metadata aligned,
    including append-mode shards created by older versions.
    """
    offsets_name = f"{prefix}_offsets"
    current_count = int(h5[offsets_name].shape[0]) if offsets_name in h5 else 0
    if current_count > int(group_index):
        raise RuntimeError(
            f"optional timeseries {prefix} already has {current_count} groups, "
            f"but current group index is {group_index}"
        )

    while current_count < int(group_index):
        append_timeseries_to_h5(h5, prefix, None)
        current_count += 1

    return append_timeseries_to_h5(h5, prefix, entry)


def cleanup_group_raw_paths(ok_group: Optional[Dict[str, Any]]) -> None:
    if not ok_group:
        return
    for side in ("baseline", "leak"):
        info = ok_group.get(side)
        if not info:
            continue
        p = info.get("scenario_dir")
        if p:
            ensure_removed(Path(p))


def build_group_manifest_entry(*, ok_group: Dict[str, Any], shard_relpath: str, h5_group_index: int) -> Dict[str, Any]:
    meta = dict(ok_group["group_meta"])
    baseline = dict(ok_group["baseline"])
    leak = dict(ok_group["leak"])
    return {
        "group_uid": str(meta["group_uid"]),
        "status": "ok",
        "group_id": int(meta["group_id"]),
        "group_seed": int(meta["group_seed"]),
        "generation_version": str(meta.get("generation_version", GENERATION_VERSION)),
        "simulator_backend": str(meta.get("simulator_backend", "default")),
        "has_link_flows_m3h": str(meta.get("simulator_backend", "default")) == "ltown",
        "state_id": str(meta.get("state_id", "")),
        "state_mode": str(meta.get("state_mode", "")),
        "known_state": meta.get("known_state", None),
        "known_leaks": list(meta.get("known_leaks", [])),
        "known_pipe_ids": list(meta.get("known_pipe_ids", [])),
        "pipe_id": str(meta["pipe_id"]),
        "new_pipe_id": str(meta.get("new_pipe_id", meta["pipe_id"])),
        "leak_type": str(meta["leak_type"]),
        "pre": str(meta["pre"]),
        "growth": str(meta["growth"]),
        "post": str(meta["post"]),
        "duration": str(meta["duration"]),
        "tier": int(meta["tier"]),
        "leak_diameter_m": None if meta.get("leak_diameter_m") is None else float(meta["leak_diameter_m"]),
        "new_leak_diameter_m": None if meta.get("new_leak_diameter_m") is None else float(meta["new_leak_diameter_m"]),
        "new_leak_area_m2": None if meta.get("new_leak_area_m2") is None else float(meta["new_leak_area_m2"]),
        "replicate_idx": int(meta["replicate_idx"]),
        "scenario_start": str(meta.get("scenario_start", "")),
        "onset_datetime": str(meta.get("onset_datetime", "")),
        "baseline_scenario_id": str(baseline["scenario_id"]),
        "leak_scenario_id": str(leak["scenario_id"]),
        "h5_path": shard_relpath,
        "h5_group_index": int(h5_group_index),
    }


def pack_group_to_hdf5(*, out_root: Path, group_write_index: int, groups_per_shard: int, ok_group: Dict[str, Any]) -> Dict[str, Any]:
    shard_idx = int(group_write_index) // int(groups_per_shard)
    shard_relpath = f"shard_{shard_idx:05d}.h5"
    shard_path = out_root / shard_relpath

    baseline = ok_group["baseline"]
    leak = ok_group["leak"]
    group_uid = str(ok_group["group_meta"]["group_uid"])
    group_meta_json = json.dumps(ok_group["group_meta"], ensure_ascii=False)

    baseline_sensors = read_timeseries_entry(baseline["sensors_csv"], baseline.get("meta_json"))
    baseline_sensors_gt = read_timeseries_entry(baseline["sensors_gt_csv"], None)
    leak_sensors = read_timeseries_entry(leak["sensors_csv"], leak.get("meta_json"))
    leak_sensors_gt = read_timeseries_entry(leak["sensors_gt_csv"], None)
    leak_flow = read_timeseries_entry(leak["leak_flow_m3h_csv"], None) if leak.get("leak_flow_m3h_csv") else None

    simulator_backend = str(ok_group["group_meta"].get("simulator_backend", "default"))
    baseline_link_flows = None
    leak_link_flows = None
    if simulator_backend == "ltown":
        baseline_link_flows_path = baseline.get("link_flows_m3h_csv")
        leak_link_flows_path = leak.get("link_flows_m3h_csv")
        if not baseline_link_flows_path or not leak_link_flows_path:
            raise ValueError(
                "L-Town incremental group is missing link_flows_m3h.csv "
                "for baseline or leak scenario"
            )
        baseline_link_flows = read_timeseries_entry(baseline_link_flows_path, None)
        leak_link_flows = read_timeseries_entry(leak_link_flows_path, None)

    with h5py.File(str(shard_path), mode="a") as h5:
        h5.attrs.setdefault("format", "flat_group_hdf5_v1")
        local_idx = int(h5["group_uid"].shape[0]) if "group_uid" in h5 else 0

        _append_str(h5, "group_uid", group_uid)
        _append_str(h5, "group_meta_json", group_meta_json)
        _append_str(h5, "baseline_scenario_id", str(baseline["scenario_id"]))
        _append_str(h5, "leak_scenario_id", str(leak["scenario_id"]))

        append_timeseries_to_h5(h5, "baseline_sensors", baseline_sensors)
        append_timeseries_to_h5(h5, "baseline_sensors_gt", baseline_sensors_gt)
        append_timeseries_to_h5(h5, "leak_sensors", leak_sensors)
        append_timeseries_to_h5(h5, "leak_sensors_gt", leak_sensors_gt)
        append_timeseries_to_h5(h5, "leak_flow_m3h", leak_flow)

        optional_flow_prefixes_exist = any(
            f"{prefix}_offsets" in h5
            for prefix in (
                "baseline_link_flows_m3h",
                "leak_link_flows_m3h",
            )
        )
        if simulator_backend == "ltown" or optional_flow_prefixes_exist:
            append_optional_timeseries_aligned(
                h5,
                "baseline_link_flows_m3h",
                baseline_link_flows,
                group_index=local_idx,
            )
            append_optional_timeseries_aligned(
                h5,
                "leak_link_flows_m3h",
                leak_link_flows,
                group_index=local_idx,
            )

    return build_group_manifest_entry(ok_group=ok_group, shard_relpath=shard_relpath, h5_group_index=local_idx)


def run_one_group(task: Dict) -> Dict:
    cfg = _load_worker_cfg(
        config_path=task["config_path"],
        output_root=task.get("output_root"),
        warmup_days=int(task["warmup_days"]),
    )
    produced: Dict[str, Dict[str, Any]] = {}
    failed_entries: List[Dict] = []
    executor = _create_executor(
        cfg=cfg,
        simulator_backend=str(task["simulator_backend"]),
        inp_info_dir=task.get("inp_info_dir"),
    )

    try:
        for job in task["jobs"]:
            scen = job["scenario"]
            kind = str(job["kind"])
            try:
                res = _run_scenario_in_worker(
                    executor=executor,
                    cfg=cfg,
                    scen=scen,
                    group_seed=int(task["group_seed"]),
                    ramp_update_minutes=int(task["ramp_update_minutes"]),
                    ramp_shape=str(task["ramp_shape"]),
                )
                if (
                    str(task["simulator_backend"]) == "ltown"
                    and not res.get("link_flows_path")
                ):
                    raise RuntimeError(
                        "LTownSimExecutor did not return link_flows_path; "
                        "ltown_simulator_v1_4 or later is required"
                    )

                produced[kind] = {
                    "scenario_id": scen.scenario_id,
                    "scenario_dir": res.get("scenario_dir"),
                    "sensors_csv": res.get("sensors_path"),
                    "sensors_gt_csv": res.get("sensors_gt_path"),
                    "leak_flow_m3h_csv": res.get("leak_path"),
                    "link_flows_m3h_csv": res.get("link_flows_path"),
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
    finally:
        close = getattr(executor, "close", None)
        if callable(close):
            close()

    ok_group = None
    if not failed_entries and {"baseline", "leak"}.issubset(set(produced.keys())):
        ok_group = {
            "group_id": int(task["group_id"]),
            "group_uid": str(task["group_uid"]),
            "group_seed": int(task["group_seed"]),
            "group_meta": dict(task["group_meta"]),
            "baseline": produced["baseline"],
            "leak": produced["leak"],
        }

    return {
        "group_id": int(task["group_id"]),
        "group_uid": str(task["group_uid"]),
        "ok_group": ok_group,
        "failed_entries": failed_entries,
        "partial_results": produced,
    }


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Generate matched incremental-leak Detector data. "
            "Each group contains a known-state baseline S and a leak scenario S + new abrupt leak B."
        )
    )
    ap.add_argument("--config", type=str, required=True, help="simulation config yaml")
    ap.add_argument("--output_root", type=str, required=True, help="output dir, overrides cfg.paths.output_dir")
    ap.add_argument("--known_state", type=str, default="", help="known-state JSON path. Empty or omitted means S=empty")
    ap.add_argument("--seed", type=int, default=42, help="base seed")
    ap.add_argument("--simulator_backend", type=str, default="default", choices=["default", "ltown"])
    ap.add_argument("--inp_info_dir", type=str, default=None, help="shared pre-parsed Real-INP directory; required for simulator_backend=ltown")

    # new-leak pipe sampling
    ap.add_argument("--new_pipe_sample_ratio", type=float, default=1.0, help="ratio of candidate pipes used as new leak B")
    ap.add_argument("--new_per_pipe", type=int, default=1, help="number of incremental matched groups per new leak pipe")
    ap.add_argument("--max_new_pipes", type=int, default=None, help="maximum number of sampled new leak pipes")

    # time configuration
    ap.add_argument("--pre_list", type=str, nargs="+", default=["6h"], help="candidate pre-new-leak durations")
    ap.add_argument("--post_list", type=str, nargs="+", default=["24h"], help="candidate post-new-leak durations")

    # new-leak diameter tiers
    ap.add_argument("--tiers", type=str, nargs="+", default=["0.008,0.012", "0.012,0.017", "0.017,0.023"], help="new leak diameter tiers in meters, format 'lo,hi'")
    ap.add_argument("--tier_mode", type=str, default="balanced", choices=["balanced", "random", "fixed"], help="how to choose new leak tier across groups")
    ap.add_argument("--fixed_tier_idx", type=int, default=0, help="used only when --tier_mode=fixed")

    # simulation time anchor / warmup
    ap.add_argument("--fixed_start_datetime", type=str, default=None, help="optional fixed scenario start")
    ap.add_argument("--jitter_days", type=int, default=365 * 2, help="start jitter days when fixed_start_datetime is not set")
    ap.add_argument("--warmup_days", type=int, default=0, help="override cfg.simulation.warmup_days")

    # leak execution options
    ap.add_argument("--ramp_update_minutes", type=int, default=15)
    ap.add_argument("--ramp_shape", type=str, default="quadratic", choices=["linear", "quadratic"])

    # parallelism
    ap.add_argument("--num_workers", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="number of worker processes")

    # storage
    ap.add_argument("--groups_per_shard", type=int, default=4096, help="number of baseline/leak groups per HDF5 shard")
    ap.add_argument("--keep_raw_dirs", action="store_true", default=False, help="keep raw scenario directories after packing to HDF5")

    # io behavior
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--continue_on_error", action="store_true", default=True)

    args = ap.parse_args()
    rng = np.random.default_rng(int(args.seed))

    cfg = SimConfig.from_yaml(args.config)
    try:
        cfg.simulation.warmup_days = int(args.warmup_days)
    except Exception:
        print("[WARN] cfg.simulation.warmup_days is not settable; please set it in yaml if needed.")

    if args.output_root is not None:
        try:
            cfg.paths.output_dir = str(args.output_root)
        except Exception:
            print("[WARN] cfg.paths.output_dir is not settable; please set output_dir in yaml.")

    simulator_backend = str(args.simulator_backend).strip().lower()
    prepared_inp_info_dir: Optional[str] = None
    if simulator_backend == "ltown":
        if not args.inp_info_dir:
            raise ValueError("--inp_info_dir is required when --simulator_backend=ltown")
        prepared_dir = prepare_ltown_inp_info(source_inp=cfg.paths.inp_path, output_dir=args.inp_info_dir, overwrite=False)
        prepared_inp_info_dir = str(prepared_dir)

    out_root = Path(cfg.paths.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"
    raw_root = out_root / "_raw_tmp"
    raw_root.mkdir(parents=True, exist_ok=True)

    state_obj = load_known_state(args.known_state)
    state_id = sanitize_id(str(state_obj.get("state_id", "empty"))) or "empty"
    is_empty_state = len(state_obj.get("known_leaks", []) or []) == 0
    known_leaks = normalize_known_leaks(state_obj, require_resolved=not is_empty_state)
    known_pipes = sorted(list(known_pipe_set(known_leaks)))
    state_mode = "incremental_from_normal" if is_empty_state else "incremental_from_known_state"

    pipe_ids_all = load_all_pipe_ids(cfg.paths.inp_path)
    known_pipe_ids = set(known_pipes)
    excluded_target_pipes = LTOWN_NON_TARGET_PIPES if simulator_backend == "ltown" else frozenset()
    candidate_new_pipes = [
        pipe_id
        for pipe_id in pipe_ids_all
        if pipe_id not in known_pipe_ids and pipe_id not in excluded_target_pipes
    ]
    pipe_ids = pick_pipes(candidate_new_pipes, args.new_pipe_sample_ratio, args.max_new_pipes, rng)
    if not pipe_ids:
        raise RuntimeError(
            "No new leak pipes selected after known-state and "
            "backend-specific target filtering. Check new_pipe_sample_ratio / max_new_pipes / known_pipe_ids."
        )

    pre_list = [parse_duration(x) for x in args.pre_list]
    post_list = [parse_duration(x) for x in args.post_list]
    tiers = parse_tiers(args.tiers)
    if not tiers:
        raise ValueError("No tiers parsed from --tiers")

    num_groups = len(pipe_ids) * int(args.new_per_pipe)
    if args.tier_mode == "balanced":
        tier_seq = build_balanced_tier_sequence(num_groups, len(tiers), rng)
    elif args.tier_mode == "random":
        tier_seq = [int(rng.integers(0, len(tiers))) for _ in range(num_groups)]
    else:
        if not (0 <= int(args.fixed_tier_idx) < len(tiers)):
            raise ValueError(f"fixed_tier_idx must be in [0, {len(tiers)-1}]")
        tier_seq = [int(args.fixed_tier_idx)] * num_groups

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
        raw_root.mkdir(parents=True, exist_ok=True)
    else:
        sid = find_next_sid(raw_root, manifest_path)
        if sid > 0:
            print(f"[INFO] append mode: found existing max sid={sid:06d}; new scenarios start from {(sid+1):06d}")

    print(f"[INFO] generation_version = {GENERATION_VERSION}")
    print(f"[INFO] simulator_backend = {simulator_backend}")
    if prepared_inp_info_dir is not None:
        print(f"[INFO] inp_info_dir = {prepared_inp_info_dir}")
    print(f"[INFO] state_id = {state_id}")
    print(f"[INFO] state_mode = {state_mode}")
    print(f"[INFO] known leaks = {len(known_leaks)} | known pipes = {known_pipes}")
    if simulator_backend == "ltown":
        effective_excluded = sorted(
            set(pipe_ids_all).intersection(LTOWN_NON_TARGET_PIPES)
        )
        print(f"[INFO] L-Town non-target pipes = {effective_excluded}")
    print(
        f"[INFO] selected new pipes = {len(pipe_ids)} / "
        f"{len(candidate_new_pipes)} candidates / {len(pipe_ids_all)} total"
    )
    print(f"[INFO] new_per_pipe = {int(args.new_per_pipe)}")
    print(f"[INFO] total incremental groups = {num_groups}")
    print(f"[INFO] output_root = {out_root}")
    print(f"[INFO] manifest = {manifest_path}")
    print(f"[INFO] num_workers = {max(1, int(args.num_workers))}")

    tasks: List[Dict] = []
    skipped = 0
    group_idx = 0

    known_state_ref = None if str(args.known_state).strip() == "" else str(args.known_state)

    for pipe_id in pipe_ids:
        for rep in range(1, int(args.new_per_pipe) + 1):
            group_idx += 1
            group_id = group_idx
            group_seed = int(args.seed) * 1_000_000 + group_id

            tier_idx = int(tier_seq[group_idx - 1])
            leak_d = sample_diameter_from_tier(tiers, tier_idx, rng)

            pre = rng.choice(pre_list)
            post = rng.choice(post_list)
            duration = pre + post
            if fixed_start is not None:
                start = fixed_start
                if simulator_backend == "ltown":
                    start = validate_ltown_scenario_start(start, duration, step_min)
            elif simulator_backend == "ltown":
                start = random_ltown_scenario_start(
                    anchor=anchor,
                    jitter_days=int(args.jitter_days),
                    duration=duration,
                    step_min=step_min,
                    rng=rng,
                )
            else:
                start = random_scenario_start(anchor, int(args.jitter_days), step_min, rng)

            sid += 1
            sid_base = sid
            sid += 1
            sid_leak = sid
            base_id = sanitize_id(f"{sid_base:06d}_g{group_id:04d}_{state_id}_{pipe_id}_baselineS")
            leak_id = sanitize_id(f"{sid_leak:06d}_g{group_id:04d}_{state_id}_{pipe_id}_incremental")

            scen_base = build_known_state_scenario(
                scenario_id=base_id,
                scenario_start=start,
                duration=duration,
                known_leaks=known_leaks,
                step_min=step_min,
                warmup_days=int(args.warmup_days),
            )
            scen_leak = build_incremental_leak_scenario(
                scenario_id=leak_id,
                scenario_start=start,
                pre=pre,
                post=post,
                known_leaks=known_leaks,
                new_pipe_id=pipe_id,
                new_leak_diameter_m=leak_d,
                step_min=step_min,
                warmup_days=int(args.warmup_days),
            )

            group_uid = sanitize_id(f"incremental_group_{group_id:06d}_{state_id}_{pipe_id}_rep{rep}")
            common_meta = {
                "group_uid": group_uid,
                "group_id": group_id,
                "group_seed": group_seed,
                "generation_version": GENERATION_VERSION,
                "simulator_backend": simulator_backend,
                "state_id": state_id,
                "state_mode": state_mode,
                "known_state": known_state_ref,
                "known_leaks": known_leaks,
                "known_pipe_ids": known_pipes,
                "pipe_id": pipe_id,
                "new_pipe_id": pipe_id,
                "leak_type": "abrupt",
                "pre": str(pre),
                "growth": "0s",
                "post": str(post),
                "duration": str(duration),
                "tier": tier_idx,
                "leak_diameter_m": leak_d,
                "new_leak_diameter_m": leak_d,
                "new_leak_area_m2": diameter_to_area_m2(leak_d),
                "replicate_idx": rep,
                "scenario_start": str(pd.Timestamp(start)),
                "onset_datetime": str(pd.Timestamp(start) + pd.Timedelta(pre)),
            }

            jobs: List[Dict] = []
            for scen, kind in [(scen_base, "baseline"), (scen_leak, "leak")]:
                scen_dir = raw_root / scen.scenario_id
                if scen_dir.exists() and not args.overwrite:
                    skipped += 1
                    print(f"[INFO] scenario_id {scen.scenario_id} already exists in raw cache, skipped.")
                    continue
                if scen_dir.exists() and args.overwrite:
                    ensure_removed(scen_dir)
                jobs.append({"scenario": scen, "kind": kind})

            if jobs:
                tasks.append(
                    {
                        "group_id": group_id,
                        "group_uid": group_uid,
                        "group_seed": group_seed,
                        "group_meta": common_meta,
                        "config_path": str(args.config),
                        "output_root": str(raw_root),
                        "simulator_backend": simulator_backend,
                        "inp_info_dir": prepared_inp_info_dir,
                        "warmup_days": int(args.warmup_days),
                        "ramp_update_minutes": int(args.ramp_update_minutes),
                        "ramp_shape": str(args.ramp_shape),
                        "continue_on_error": bool(args.continue_on_error),
                        "jobs": jobs,
                    }
                )

    ok = 0
    failed = 0
    t0 = time.time()
    n_task_groups = len(tasks)
    next_group_write_index = count_existing_groups(manifest_path)

    def handle_group_result(group_result: Dict) -> None:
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
            finally:
                if not bool(args.keep_raw_dirs):
                    cleanup_group_raw_paths(ok_group)

        for entry in group_result["failed_entries"]:
            failed += 1
            print(f"[ERROR] group={entry['group_id']} scenario={entry['scenario_id']} failed: {entry['error']}")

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
                print(f"[PROGRESS] groups={done_groups}/{n_task_groups} ok={ok} failed={failed} skipped={skipped} | avg={rate:.2f}s/group ETA={remain/60:.1f}min")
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
                    print(f"[PROGRESS] groups={done_groups}/{n_task_groups} ok={ok} failed={failed} skipped={skipped} | avg={rate:.2f}s/group ETA={remain/60:.1f}min")

    dt = time.time() - t0
    print(f"[DONE] ok={ok} failed={failed} skipped={skipped} elapsed={dt:.1f}s")


if __name__ == "__main__":
    main()
