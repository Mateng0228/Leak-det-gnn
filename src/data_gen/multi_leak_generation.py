from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import wntr
import h5py
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from config_io import SimConfig
from leak_simulator import LeakRecord, LeakScenario, LeakSimExecutor

try:
    from ortools.sat.python import cp_model  # type: ignore
    HAS_CP_SAT = True
except Exception:
    cp_model = None
    HAS_CP_SAT = False


# -------------------- small utils --------------------
def parse_duration(x: str | pd.Timedelta) -> pd.Timedelta:
    if isinstance(x, pd.Timedelta):
        return x
    return pd.to_timedelta(str(x))


def sanitize_id(x: str) -> str:
    x = str(x).strip().replace(" ", "_")
    x = re.sub(r"[^0-9A-Za-z_\-\.]+", "_", x)
    x = re.sub(r"_+", "_", x)
    return x.strip("_")


def ensure_removed(path: Path) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def ensure_removed_by_suffix(path: Path, suffix: str) -> None:
    if path.exists():
        if path.is_dir():
            for p in path.iterdir():
                if p.is_file() and p.suffix == suffix:
                    p.unlink()
        elif path.is_file() and path.suffix == suffix:
            path.unlink()


def append_manifest_line(manifest_path: Path, obj: Dict) -> None:
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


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


def _extract_sid(name: str) -> int:
    m = re.match(r"^(\d{6})", str(name))
    return int(m.group(1)) if m else 0


def count_existing_groups(manifest_path: Path) -> int:
    if not manifest_path.exists():
        return 0
    n = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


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


H5_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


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


def _append_json_str(h5: h5py.File, name: str, obj: Any) -> int:
    return _append_str(h5, name, json.dumps(obj, ensure_ascii=False))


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
        "split": str(meta["split"]),
        "seen_status": str(meta["seen_status"]),
        "group_id": int(meta["group_id"]),
        "group_seed": int(meta["group_seed"]),
        "n_leaks": int(meta["n_leaks"]),
        "leak_type": str(meta["leak_type"]),
        "combo_key": str(meta["combo_key"]),
        "combo_bin": str(meta["combo_bin"]),
        "replicate_idx": int(meta["replicate_idx"]),
        "replicate_total_for_combo": int(meta["replicate_total_for_combo"]),
        "leak_pipe_ids": list(meta["leak_pipe_ids"]),
        "time_pattern": str(meta["time_pattern"]),
        "magnitude_pattern": str(meta["magnitude_pattern"]),
        "pre": str(meta["pre"]),
        "post": str(meta["post"]),
        "duration": str(meta["duration"]),
        "leak_specs": meta["leak_specs"],
        "baseline_scenario_id": str(baseline["scenario_id"]),
        "leak_scenario_id": str(leak["scenario_id"]),
        "h5_path": shard_relpath,
        "h5_group_index": int(h5_group_index),
    }


def pack_group_to_hdf5(*, shards_root: Path, group_write_index: int, groups_per_shard: int, ok_group: Dict[str, Any]) -> Dict[str, Any]:
    shard_idx = int(group_write_index) // int(groups_per_shard)
    shard_relpath = f"shard_{shard_idx:05d}.h5"
    shard_path = shards_root / f"shard_{shard_idx:05d}.h5"

    baseline = ok_group["baseline"]
    leak = ok_group["leak"]
    group_uid = str(ok_group["group_meta"]["group_uid"])
    group_meta_json = json.dumps(ok_group["group_meta"], ensure_ascii=False)

    baseline_sensors = read_timeseries_entry(baseline["sensors_csv"], baseline.get("meta_json"))
    baseline_sensors_gt = read_timeseries_entry(baseline["sensors_gt_csv"], None)
    leak_sensors = read_timeseries_entry(leak["sensors_csv"], leak.get("meta_json"))
    leak_sensors_gt = read_timeseries_entry(leak["sensors_gt_csv"], None)
    leak_flow = read_timeseries_entry(leak["leak_flow_m3h_csv"], None) if leak.get("leak_flow_m3h_csv") else None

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

    return build_group_manifest_entry(ok_group=ok_group, shard_relpath=shard_relpath, h5_group_index=local_idx)


def parse_index_list(x: Optional[str], max_n: int) -> Optional[List[int]]:
    if x is None:
        return None
    vals = []
    for item in str(x).split(","):
        item = item.strip()
        if not item:
            continue
        v = int(item)
        if not (0 <= v < int(max_n)):
            raise ValueError(f"tier index {v} out of range [0, {int(max_n)-1}]")
        vals.append(v)
    vals = sorted(set(vals))
    return vals if vals else None


def default_low_high_tier_indices(num_tiers: int) -> Tuple[List[int], List[int]]:
    if int(num_tiers) < 2:
        raise ValueError("At least two tiers are required for high/low magnitude patterns")
    split = max(1, int(num_tiers) // 2)
    low = list(range(0, split))
    high = list(range(split, int(num_tiers)))
    if not high:
        high = [int(num_tiers) - 1]
        low = list(range(0, int(num_tiers) - 1)) or [0]
    return low, high


def enumerate_magnitude_patterns(n_leaks: int) -> List[str]:
    return ["".join(bits) for bits in itertools.product(["L", "H"], repeat=int(n_leaks))]


def choose_tier_from_pool(pool: Sequence[int], *, mode: str, fixed_tier_idx: int, rng: np.random.Generator, tier_usage: Dict[int, int]) -> int:
    pool = list(pool)
    if not pool:
        raise ValueError("empty tier pool")
    mode = str(mode)
    if mode == "fixed":
        if int(fixed_tier_idx) not in pool:
            raise ValueError(f"fixed_tier_idx={fixed_tier_idx} is incompatible with requested magnitude pool {pool}")
        choice = int(fixed_tier_idx)
    elif mode == "balanced":
        min_used = min(tier_usage.get(int(t), 0) for t in pool)
        cand = [int(t) for t in pool if tier_usage.get(int(t), 0) == min_used]
        choice = int(rng.choice(np.asarray(cand)))
    else:
        choice = int(rng.choice(np.asarray(pool)))
    tier_usage[choice] = tier_usage.get(choice, 0) + 1
    return choice


def build_pattern_targets(total_items: int, patterns: Sequence[str], weights: Optional[Sequence[float]]) -> Dict[str, int]:
    if int(total_items) <= 0:
        return {str(p): 0 for p in patterns}
    if weights is None:
        w = np.ones(len(patterns), dtype=float)
    else:
        if len(weights) != len(patterns):
            raise ValueError(f"pattern weights length mismatch: got {len(weights)}, expect {len(patterns)}")
        w = np.asarray(weights, dtype=float)
    ratios = {str(p): float(v) for p, v in zip(patterns, w.tolist())}
    return make_target_counts(int(total_items), ratios)


def assign_patterns_to_combos(*, selected: Sequence[Dict[str, object]], reps_per_combo: int, n_leaks: int, rng: np.random.Generator, pattern_weights: Optional[Sequence[float]]) -> Dict[Tuple[str, int], str]:
    "Assign H/L magnitude patterns per combo, not globally per split."

    patterns = enumerate_magnitude_patterns(int(n_leaks))
    plan: Dict[Tuple[str, int], str] = {}
    reps_per_combo = int(reps_per_combo)
    if reps_per_combo <= 0:
        return plan

    for cand in selected:
        combo_key = str(cand["combo_key"])
        local_targets = build_pattern_targets(reps_per_combo, patterns, pattern_weights)
        used_local: Set[str] = set()
        for rep_idx in range(1, reps_per_combo + 1):
            ordered = list(patterns)
            rng.shuffle(ordered)
            # Prioritize patterns that still need quota; within those, prefer unseen patterns
            # for this combo so that when rep < 2**n_leaks we maximize local diversity.
            ordered.sort(
                key=lambda p: (int(local_targets.get(p, 0) > 0), 1 if p not in used_local else 0, local_targets.get(p, 0)),
                reverse=True,
            )
            picked = None
            for p in ordered:
                if local_targets.get(p, 0) > 0:
                    picked = p
                    break
            if picked is None:
                # Should only happen due to rounding / bookkeeping edge cases; keep local diversity.
                unseen = [p for p in ordered if p not in used_local]
                picked = unseen[0] if unseen else ordered[0]
            local_targets[picked] = max(0, int(local_targets.get(picked, 0)) - 1)
            used_local.add(picked)
            plan[(combo_key, int(rep_idx))] = str(picked)
    return plan


def parse_tiers(tier_args: Sequence[str]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for s in tier_args:
        lo, hi = str(s).split(",")
        out.append((float(lo), float(hi)))
    return out


def sample_diameter_from_tier(tiers: Sequence[Tuple[float, float]], tier_idx: int, rng: np.random.Generator) -> float:
    lo, hi = tiers[int(tier_idx)]
    return float(rng.uniform(lo, hi))


def build_balanced_tier_sequence(num_items: int, num_tiers: int, rng: np.random.Generator) -> List[int]:
    seq = [i % num_tiers for i in range(num_items)]
    rng.shuffle(seq)
    return seq


def random_scenario_start(anchor: pd.Timestamp, jitter_days: int, step_min: int, rng: np.random.Generator) -> pd.Timestamp:
    max_step = max(1, int(jitter_days) * 24 * 60 // int(step_min))
    offset_steps = int(rng.integers(0, max_step + 1))
    return pd.Timestamp(anchor) + pd.Timedelta(minutes=int(step_min) * offset_steps)


def load_all_pipe_ids(inp_path: str | Path) -> List[str]:
    wn = wntr.network.WaterNetworkModel(str(inp_path))
    return list(wn.pipe_name_list)


def pick_pipes(pipe_ids: Sequence[str], ratio: float, max_pipes: Optional[int], rng: np.random.Generator) -> List[str]:
    arr = list(pipe_ids)
    rng.shuffle(arr)
    if ratio < 1.0:
        k = max(1, int(round(len(arr) * float(ratio))))
        arr = arr[:k]
    if max_pipes is not None:
        arr = arr[: int(max_pipes)]
    return sorted(arr)


def build_no_leak_scenario(*, scenario_id: str, scenario_start: pd.Timestamp, duration: pd.Timedelta, step_min: int) -> LeakScenario:
    _ = step_min
    return LeakScenario(
        scenario_id=scenario_id,
        start_datetime=pd.Timestamp(scenario_start),
        duration_seconds=int(pd.Timedelta(duration).total_seconds()),
        leak_records=[],
    )


def combo_key_from_pipes(pipes: Sequence[str]) -> str:
    return "|".join(sorted(map(str, pipes)))


def load_excluded_combo_keys(path: Optional[str]) -> Set[str]:
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"exclude combo file not found: {p}")
    out: Set[str] = set()
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                out.add(line)
                continue
            ck = obj.get("combo_key")
            if ck is not None:
                out.add(str(ck))
    return out


def make_target_counts(total_groups: int, ratios: Dict[str, float]) -> Dict[str, int]:
    keys = list(ratios.keys())
    vals = np.asarray([float(ratios[k]) for k in keys], dtype=float)
    vals = vals / vals.sum()
    raw = vals * int(total_groups)
    base = np.floor(raw).astype(int)
    remain = int(total_groups - base.sum())
    frac_order = np.argsort(-(raw - base))
    for i in range(remain):
        base[frac_order[i]] += 1
    return {k: int(v) for k, v in zip(keys, base.tolist())}


# -------------------- graph helpers --------------------
def build_pipe_line_graph(inp_path: str | Path) -> Tuple[nx.Graph, Dict[str, Dict[str, object]]]:
    wn = wntr.network.WaterNetworkModel(str(inp_path))
    G = nx.Graph()
    pipe_info: Dict[str, Dict[str, object]] = {}
    node_to_pipes: Dict[str, List[str]] = defaultdict(list)

    for pid in wn.pipe_name_list:
        p = wn.get_link(pid)
        n1 = p.start_node_name
        n2 = p.end_node_name
        length = float(getattr(p, "length", 1.0))
        pipe_info[pid] = {"endpoints": (n1, n2), "length": length}
        G.add_node(pid)
        node_to_pipes[n1].append(pid)
        node_to_pipes[n2].append(pid)

    for _, plist in node_to_pipes.items():
        if len(plist) < 2:
            continue
        for a, b in itertools.combinations(plist, 2):
            if a != b:
                G.add_edge(a, b)

    return G, pipe_info


def compute_shortest_hops(G: nx.Graph, pipe_ids: Sequence[str]) -> Dict[str, Dict[str, int]]:
    keep = [str(x) for x in pipe_ids]
    keep_set = set(keep)
    out: Dict[str, Dict[str, int]] = {}

    for src in keep:
        dd = nx.single_source_shortest_path_length(G, src)
        out[src] = {str(k): int(v) for k, v in dd.items() if k in keep_set}

    return out


def pair_distance_bin(hops: Optional[int], near_hops_max: int, mid_hops_max: int) -> str:
    if hops is None:
        return "far"
    if hops <= int(near_hops_max):
        return "near"
    if hops <= int(mid_hops_max):
        return "mid"
    return "far"


def triple_structure_bin(pair_hops: List[int], near_hops_max: int, mid_hops_max: int) -> str:
    hs = sorted(int(x) for x in pair_hops)
    if hs[-1] <= int(near_hops_max):
        return "cluster"
    if hs[0] <= int(near_hops_max) and hs[-1] > int(mid_hops_max):
        return "two_close_one_far"
    return "dispersed"


# -------------------- candidate pools --------------------
def build_pair_candidate_pool(
    *,
    pipe_ids: Sequence[str],
    hops: Dict[str, Dict[str, int]],
    excluded_keys: Set[str],
    near_hops_max: int,
    mid_hops_max: int,
    candidates_per_pipe_bin: int,
    rng: np.random.Generator,
) -> List[Dict[str, object]]:
    bins = ["near", "mid", "far"]
    pool: Set[Tuple[str, str, str]] = set()
    ordered = list(sorted(pipe_ids))
    for anchor in ordered:
        partners_by_bin: Dict[str, List[str]] = {b: [] for b in bins}
        for other in ordered:
            if other == anchor:
                continue
            a, b = sorted((anchor, other))
            ck = combo_key_from_pipes((a, b))
            if ck in excluded_keys:
                continue
            h = hops.get(a, {}).get(b, None)
            pbin = pair_distance_bin(h, near_hops_max, mid_hops_max)
            partners_by_bin[pbin].append(other)
        for pbin in bins:
            partners = partners_by_bin[pbin]
            if not partners:
                continue
            rng.shuffle(partners)
            for other in partners[: int(candidates_per_pipe_bin)]:
                a, b = sorted((anchor, other))
                pool.add((a, b, pbin))
    out: List[Dict[str, object]] = []
    for a, b, pbin in sorted(pool):
        out.append({"pipes": (a, b), "bin": pbin, "combo_key": combo_key_from_pipes((a, b))})
    return out


def build_triple_candidate_pool(
    *,
    pipe_ids: Sequence[str],
    hops: Dict[str, Dict[str, int]],
    excluded_keys: Set[str],
    near_hops_max: int,
    mid_hops_max: int,
    candidates_per_anchor_bin: int,
    rng: np.random.Generator,
    tries_multiplier: int = 40,
) -> List[Dict[str, object]]:
    struct_bins = ["cluster", "two_close_one_far", "dispersed"]
    ordered = list(sorted(pipe_ids))
    pool: Dict[str, Dict[str, object]] = {}

    for anchor in ordered:
        others = [p for p in ordered if p != anchor]
        if len(others) < 2:
            continue
        need = {b: int(candidates_per_anchor_bin) for b in struct_bins}
        if sum(need.values()) <= 0:
            continue
        trials = 0
        max_trials = max(200, int(candidates_per_anchor_bin) * int(tries_multiplier))
        while any(v > 0 for v in need.values()) and trials < max_trials:
            trials += 1
            b, c = rng.choice(others, size=2, replace=False).tolist()
            pipes = tuple(sorted((anchor, b, c)))
            ck = combo_key_from_pipes(pipes)
            if ck in excluded_keys or ck in pool:
                continue
            hs = [
                hops.get(pipes[0], {}).get(pipes[1], mid_hops_max + 10),
                hops.get(pipes[0], {}).get(pipes[2], mid_hops_max + 10),
                hops.get(pipes[1], {}).get(pipes[2], mid_hops_max + 10),
            ]
            sbin = triple_structure_bin(hs, near_hops_max=near_hops_max, mid_hops_max=mid_hops_max)
            if need.get(sbin, 0) <= 0:
                continue
            pool[ck] = {"pipes": pipes, "bin": sbin, "combo_key": ck}
            need[sbin] -= 1

    return sorted(pool.values(), key=lambda x: str(x["combo_key"]))


# -------------------- optimization solver --------------------
def _objective_weights() -> Dict[str, float]:
    return {
        "pipe_under": 2000.0,
        "pipe_over": 250.0,
        "bin_under": 80.0,
        "bin_over": 80.0,
        "total_under": 100.0,
        "total_over": 100.0,
        "extra_rep": 5.0,
    }


def solve_combo_replicates_cp_sat(
    *,
    candidates: List[Dict[str, object]],
    pipe_ids: Sequence[str],
    target_groups: int,
    pipe_target_participation: int,
    bin_targets: Dict[str, int],
    max_combo_replicates: int,
    solver_time_limit_s: float,
) -> List[int]:
    if not HAS_CP_SAT:
        raise RuntimeError("CP-SAT requested but ortools is not installed")
    model = cp_model.CpModel()
    n = len(candidates)
    bins = list(bin_targets.keys())
    weights = _objective_weights()

    x = [model.NewIntVar(0, int(max_combo_replicates), f"x_{i}") for i in range(n)]
    extra = [model.NewIntVar(0, max(0, int(max_combo_replicates) - 1), f"extra_{i}") for i in range(n)]
    for i in range(n):
        model.Add(extra[i] >= x[i] - 1)
        model.Add(extra[i] >= 0)

    pipe_under = {p: model.NewIntVar(0, int(target_groups), f"pu_{p}") for p in pipe_ids}
    pipe_over = {p: model.NewIntVar(0, int(target_groups), f"po_{p}") for p in pipe_ids}
    bin_under = {b: model.NewIntVar(0, int(target_groups), f"bu_{b}") for b in bins}
    bin_over = {b: model.NewIntVar(0, int(target_groups), f"bo_{b}") for b in bins}
    total_under = model.NewIntVar(0, int(target_groups), "total_under")
    total_over = model.NewIntVar(0, int(target_groups), "total_over")

    for p in pipe_ids:
        idxs = [i for i, c in enumerate(candidates) if p in c["pipes"]]
        model.Add(sum(x[i] for i in idxs) + pipe_under[p] - pipe_over[p] == int(pipe_target_participation))

    for b in bins:
        idxs = [i for i, c in enumerate(candidates) if c["bin"] == b]
        model.Add(sum(x[i] for i in idxs) + bin_under[b] - bin_over[b] == int(bin_targets[b]))

    model.Add(sum(x) + total_under - total_over == int(target_groups))

    model.Minimize(
        sum(int(weights["pipe_under"]) * pipe_under[p] + int(weights["pipe_over"]) * pipe_over[p] for p in pipe_ids)
        + sum(int(weights["bin_under"]) * bin_under[b] + int(weights["bin_over"]) * bin_over[b] for b in bins)
        + int(weights["total_under"]) * total_under + int(weights["total_over"]) * total_over
        + int(weights["extra_rep"]) * sum(extra)
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(solver_time_limit_s)
    solver.parameters.num_search_workers = max(1, min(8, os.cpu_count() or 1))
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT failed with status={status}")
    return [int(solver.Value(v)) for v in x]


def solve_combo_replicates_milp(
    *,
    candidates: List[Dict[str, object]],
    pipe_ids: Sequence[str],
    target_groups: int,
    pipe_target_participation: int,
    bin_targets: Dict[str, int],
    max_combo_replicates: int,
) -> List[int]:
    n = len(candidates)
    bins = list(bin_targets.keys())
    weights = _objective_weights()

    # variable layout
    ix_x = 0
    ix_pipe_under = ix_x + n
    ix_pipe_over = ix_pipe_under + len(pipe_ids)
    ix_bin_under = ix_pipe_over + len(pipe_ids)
    ix_bin_over = ix_bin_under + len(bins)
    ix_total_under = ix_bin_over + len(bins)
    ix_total_over = ix_total_under + 1
    ix_extra = ix_total_over + 1
    num_vars = ix_extra + n

    c = np.zeros(num_vars, dtype=float)
    lb = np.zeros(num_vars, dtype=float)
    ub = np.full(num_vars, np.inf, dtype=float)
    integrality = np.zeros(num_vars, dtype=int)

    # x vars integer
    ub[ix_x:ix_x + n] = int(max_combo_replicates)
    integrality[ix_x:ix_x + n] = 1

    # pipe/bin/total slacks continuous nonnegative
    # extra vars continuous nonnegative
    ub[ix_pipe_under:ix_pipe_over + len(pipe_ids)] = float(target_groups)
    ub[ix_bin_under:ix_bin_over + len(bins)] = float(target_groups)
    ub[ix_total_under] = float(target_groups)
    ub[ix_total_over] = float(target_groups)
    ub[ix_extra:ix_extra + n] = max(0, int(max_combo_replicates) - 1)

    pipe_index = {p: i for i, p in enumerate(pipe_ids)}
    bin_index = {b: i for i, b in enumerate(bins)}

    # objective
    for p, i in pipe_index.items():
        c[ix_pipe_under + i] = weights["pipe_under"]
        c[ix_pipe_over + i] = weights["pipe_over"]
    for b, i in bin_index.items():
        c[ix_bin_under + i] = weights["bin_under"]
        c[ix_bin_over + i] = weights["bin_over"]
    c[ix_total_under] = weights["total_under"]
    c[ix_total_over] = weights["total_over"]
    c[ix_extra:ix_extra + n] = weights["extra_rep"]

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    b_eq: List[float] = []
    row_id = 0

    # per-pipe equality
    for p, pi in pipe_index.items():
        for j, cand in enumerate(candidates):
            if p in cand["pipes"]:
                rows.append(row_id); cols.append(ix_x + j); data.append(1.0)
        rows.append(row_id); cols.append(ix_pipe_under + pi); data.append(1.0)
        rows.append(row_id); cols.append(ix_pipe_over + pi); data.append(-1.0)
        b_eq.append(float(pipe_target_participation))
        row_id += 1

    # per-bin equality
    for b, bi in bin_index.items():
        for j, cand in enumerate(candidates):
            if cand["bin"] == b:
                rows.append(row_id); cols.append(ix_x + j); data.append(1.0)
        rows.append(row_id); cols.append(ix_bin_under + bi); data.append(1.0)
        rows.append(row_id); cols.append(ix_bin_over + bi); data.append(-1.0)
        b_eq.append(float(bin_targets[b]))
        row_id += 1

    # total groups equality
    for j in range(n):
        rows.append(row_id); cols.append(ix_x + j); data.append(1.0)
    rows.append(row_id); cols.append(ix_total_under); data.append(1.0)
    rows.append(row_id); cols.append(ix_total_over); data.append(-1.0)
    b_eq.append(float(target_groups))
    row_id += 1

    # extra_j >= x_j - 1  => x_j - extra_j <= 1
    b_ub: List[float] = []
    for j in range(n):
        rows.append(row_id); cols.append(ix_x + j); data.append(1.0)
        rows.append(row_id); cols.append(ix_extra + j); data.append(-1.0)
        b_ub.append(1.0)
        row_id += 1

    A = csr_matrix((data, (rows, cols)), shape=(row_id, num_vars))
    n_eq = len(b_eq)
    A_eq = A[:n_eq, :]
    A_ub = A[n_eq:, :] if row_id > n_eq else csr_matrix((0, num_vars))

    constraints = [LinearConstraint(A_eq, np.asarray(b_eq), np.asarray(b_eq))]
    if A_ub.shape[0] > 0:
        constraints.append(LinearConstraint(A_ub, -np.inf * np.ones(len(b_ub)), np.asarray(b_ub)))

    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints)
    if not bool(res.success):
        raise RuntimeError(f"MILP failed: {res.message}")
    x = np.rint(np.asarray(res.x[ix_x:ix_x + n], dtype=float)).astype(int)
    return x.tolist()


def solve_combo_replicates(
    *,
    solver_name: str,
    candidates: List[Dict[str, object]],
    pipe_ids: Sequence[str],
    target_groups: int,
    pipe_target_participation: int,
    bin_targets: Dict[str, int],
    max_combo_replicates: int,
    solver_time_limit_s: float,
) -> List[int]:
    solver_name = str(solver_name).lower()
    if solver_name in {"cp-sat", "cp_sat", "cpsat"}:
        return solve_combo_replicates_cp_sat(
            candidates=candidates,
            pipe_ids=pipe_ids,
            target_groups=target_groups,
            pipe_target_participation=pipe_target_participation,
            bin_targets=bin_targets,
            max_combo_replicates=max_combo_replicates,
            solver_time_limit_s=solver_time_limit_s,
        )
    if solver_name == "milp":
        return solve_combo_replicates_milp(
            candidates=candidates,
            pipe_ids=pipe_ids,
            target_groups=target_groups,
            pipe_target_participation=pipe_target_participation,
            bin_targets=bin_targets,
            max_combo_replicates=max_combo_replicates,
        )
    # auto
    if HAS_CP_SAT:
        return solve_combo_replicates_cp_sat(
            candidates=candidates,
            pipe_ids=pipe_ids,
            target_groups=target_groups,
            pipe_target_participation=pipe_target_participation,
            bin_targets=bin_targets,
            max_combo_replicates=max_combo_replicates,
            solver_time_limit_s=solver_time_limit_s,
        )
    print("[WARN] ortools CP-SAT not installed; falling back to scipy.optimize.milp")
    return solve_combo_replicates_milp(
        candidates=candidates,
        pipe_ids=pipe_ids,
        target_groups=target_groups,
        pipe_target_participation=pipe_target_participation,
        bin_targets=bin_targets,
        max_combo_replicates=max_combo_replicates,
    )


# -------------------- leak scenario builders --------------------
def choose_offsets_for_pattern(
    n_leaks: int,
    time_pattern: str,
    rng: np.random.Generator,
    *,
    strong_offsets: Sequence[pd.Timedelta],
    stagger_offsets: Sequence[pd.Timedelta],
) -> List[pd.Timedelta]:
    time_pattern = str(time_pattern)
    if time_pattern == "sync":
        return [pd.Timedelta(0)] * int(n_leaks)

    if time_pattern == "strong_overlap":
        nonzero_pool = [pd.Timedelta(x) for x in strong_offsets if pd.Timedelta(x) > pd.Timedelta(0)]
    elif time_pattern == "moderate_stagger":
        nonzero_pool = [pd.Timedelta(x) for x in stagger_offsets if pd.Timedelta(x) > pd.Timedelta(0)]
    else:
        raise ValueError(f"Unknown time_pattern={time_pattern}")

    if not nonzero_pool:
        raise ValueError(f"time_pattern={time_pattern} requires at least one positive offset")

    if int(n_leaks) == 2:
        off = pd.Timedelta(rng.choice(np.asarray(nonzero_pool, dtype=object)))
        return [pd.Timedelta(0), off]

    # n_leaks == 3
    pool_sorted = sorted(set(nonzero_pool))
    if len(pool_sorted) == 1:
        a = pool_sorted[0]
        choices = [
            [pd.Timedelta(0), a, a],
            [pd.Timedelta(0), pd.Timedelta(0), a],
        ]
    else:
        sampled = sorted(rng.choice(np.asarray(pool_sorted, dtype=object), size=2, replace=False).tolist())
        a, b = pd.Timedelta(sampled[0]), pd.Timedelta(sampled[1])
        choices = [
            [pd.Timedelta(0), a, b],
            [pd.Timedelta(0), pd.Timedelta(0), a],
            [pd.Timedelta(0), a, a],
        ]
    return list(choices[int(rng.integers(0, len(choices)))])


def build_multi_leak_scenario(
    *,
    scenario_id: str,
    scenario_start: pd.Timestamp,
    pre: pd.Timedelta,
    post: pd.Timedelta,
    pipe_ids: Sequence[str],
    leak_diameters_m: Sequence[float],
    step_min: int,
    time_pattern: str,
    leak_type: str = "abrupt",
    peak_offsets: Optional[Sequence[pd.Timedelta]] = None,
    leak_ids_prefix: str = "L",
) -> LeakScenario:
    _ = step_min
    n_leaks = len(pipe_ids)
    offsets = choose_offsets_for_pattern(n_leaks, time_pattern, np.random.default_rng()) if peak_offsets is None else list(peak_offsets)
    leak_records: List[LeakRecord] = []
    latest_end = pd.Timestamp(scenario_start)
    for i, (pid, d_m, offset) in enumerate(zip(pipe_ids, leak_diameters_m, offsets), start=1):
        start_dt = pd.Timestamp(scenario_start) + pd.Timedelta(pre) + pd.Timedelta(offset)
        end_dt = start_dt + pd.Timedelta(post)
        latest_end = max(latest_end, end_dt)
        leak_records.append(
            LeakRecord(
                leak_id=f"{leak_ids_prefix}{i}",
                pipe_id=str(pid),
                leak_type=str(leak_type),
                start_datetime=start_dt,
                peak_datetime=start_dt,
                end_datetime=end_dt,
                leak_diameter_m=float(d_m),
            )
        )
    duration = latest_end - pd.Timestamp(scenario_start)
    return LeakScenario(
        scenario_id=scenario_id,
        start_datetime=pd.Timestamp(scenario_start),
        duration_seconds=int(duration.total_seconds()),
        leak_records=leak_records,
    )


# -------------------- worker logic --------------------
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


def _run_scenario_in_worker(*, cfg: SimConfig, scen: LeakScenario, group_seed: int, ramp_update_minutes: int, ramp_shape: str) -> Dict[str, str]:
    np.random.seed(group_seed)
    random.seed(group_seed)
    try:
        cfg.meta.random_seed = int(group_seed)
    except Exception:
        pass
    ex = LeakSimExecutor(cfg)
    return ex.run_scenario(scen, ramp_update_minutes=int(ramp_update_minutes), ramp_shape=str(ramp_shape))


def run_one_group(task: Dict) -> Dict:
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
            failed_entries.append({"group_id": int(task["group_id"]), "group_uid": str(task["group_uid"]), "scenario_id": scen.scenario_id, "error": repr(e)})
            if not bool(task["continue_on_error"]):
                raise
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
    return {"group_id": int(task["group_id"]), "group_uid": str(task["group_uid"]), "ok_group": ok_group, "failed_entries": failed_entries, "partial_results": produced}


# -------------------- split planning helpers --------------------
def _compute_target_groups(n_pipes: int, coverage: int, n_leaks: int) -> int:
    if int(coverage) <= 0:
        return 0
    return int(math.ceil(int(n_pipes) * int(coverage) / int(n_leaks)))


def _filter_candidates_by_keys(candidates: Sequence[Dict[str, object]], excluded_keys: Set[str]) -> List[Dict[str, object]]:
    if not excluded_keys:
        return list(candidates)
    return [c for c in candidates if str(c["combo_key"]) not in excluded_keys]


def _select_unique_combos(
    *,
    split_name: str,
    candidates: Sequence[Dict[str, object]],
    pipe_ids: Sequence[str],
    n_leaks: int,
    coverage: int,
    bin_targets: Dict[str, int],
    solver_name: str,
    solver_time_limit_s: float,
) -> List[Dict[str, object]]:
    coverage = int(coverage)
    if coverage <= 0:
        print(f"[INFO] split={split_name} coverage<=0, skip unique combo selection")
        return []
    if len(candidates) == 0:
        print(f"[WARN] split={split_name} has empty candidate pool")
        return []

    target_groups = _compute_target_groups(len(pipe_ids), coverage, n_leaks)
    reps = solve_combo_replicates(
        solver_name=solver_name,
        candidates=list(candidates),
        pipe_ids=pipe_ids,
        target_groups=target_groups,
        pipe_target_participation=int(coverage),
        bin_targets=bin_targets,
        max_combo_replicates=1,
        solver_time_limit_s=float(solver_time_limit_s),
    )
    selected = [dict(c) for c, r in zip(candidates, reps) if int(r) > 0]
    part = Counter()
    bins = Counter()
    for c in selected:
        bins[str(c["bin"])] += 1
        for p in c["pipes"]:
            part[str(p)] += 1
    if selected:
        print(
            f"[INFO] split={split_name} unique_combos={len(selected)} "
            f"participation min/mean/max="
            f"{min(part.values()) if part else 0}/"
            f"{(np.mean(list(part.values())) if part else 0):.2f}/"
            f"{max(part.values()) if part else 0} bins={dict(bins)}"
        )
    else:
        print(f"[WARN] split={split_name} selected zero unique combos")
    return selected


def _normalize_weights(vals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("weights must be a non-empty 1-D sequence")
    if np.any(arr < 0):
        raise ValueError("weights must be non-negative")
    s = float(arr.sum())
    if s <= 0:
        raise ValueError("weights sum must be positive")
    return arr / s


def _parse_split_list(splits: Sequence[str]) -> List[str]:
    valid = ["train", "val_seen", "val_unseen", "test_seen", "test_unseen"]
    out = []
    seen = set()
    for x in splits:
        sx = str(x)
        if sx not in valid:
            raise ValueError(f"Unknown split={sx}; valid={valid}")
        if sx not in seen:
            out.append(sx)
            seen.add(sx)
    return out


# -------------------- main --------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Generate oracle-paired multi-leak abrupt dataset with optimizer-based combo selection and unified split planning.")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--output_root", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--n_leaks", type=int, default=2, choices=[2, 3], help="number of simultaneous abrupt leaks per scenario")
    ap.add_argument("--splits", type=str, nargs="+", default=["train", "val_seen", "val_unseen", "test_seen", "test_unseen"])
    ap.add_argument("--pipe_sample_ratio", type=float, default=1.0)
    ap.add_argument("--max_pipes", type=int, default=None)
    ap.add_argument("--exclude_combo_keys_path", type=str, default=None, help="optional external combo_key registry to exclude globally")

    # split-aware coverage: all are per-pipe UNIQUE combo coverage
    ap.add_argument("--train_coverage", type=int, required=True)
    ap.add_argument("--val_seen_coverage", type=int, default=0)
    ap.add_argument("--val_unseen_coverage", type=int, default=0)
    ap.add_argument("--test_seen_coverage", type=int, default=0)
    ap.add_argument("--test_unseen_coverage", type=int, default=0)

    # split-aware replicate counts: explicit number of scenario replicates per selected combo
    ap.add_argument("--train_rep", type=int, default=1)
    ap.add_argument("--val_seen_rep", type=int, default=1)
    ap.add_argument("--val_unseen_rep", type=int, default=1)
    ap.add_argument("--test_seen_rep", type=int, default=1)
    ap.add_argument("--test_unseen_rep", type=int, default=1)

    ap.add_argument("--groups_per_shard", type=int, default=256, help="number of baseline/leak groups per HDF5 shard")
    ap.add_argument("--keep_raw_dirs", action="store_true", default=False, help="keep raw scenario directories after packing to zarr")
    ap.add_argument("--low_tier_indices", type=str, default=None, help="comma-separated low-tier indices; default uses lower half")
    ap.add_argument("--high_tier_indices", type=str, default=None, help="comma-separated high-tier indices; default uses upper half")
    ap.add_argument("--magnitude_pattern_weights", type=float, nargs="+", default=None, help="optional per-combo weights for H/L magnitude patterns; length must equal 2**n_leaks")

    ap.add_argument("--pre_list", type=str, nargs="+", default=["6h"])
    ap.add_argument("--post_list", type=str, nargs="+", default=["24h"])
    ap.add_argument("--time_patterns", type=str, nargs="+", default=["sync", "strong_overlap", "moderate_stagger"], choices=["sync", "strong_overlap", "moderate_stagger"])
    ap.add_argument("--time_pattern_weights", type=float, nargs="+", default=[2.0, 1.0, 1.0])
    ap.add_argument("--strong_offsets", type=str, nargs="+", default=["1h", "2h"])
    ap.add_argument("--stagger_offsets", type=str, nargs="+", default=["3h", "4h"])

    ap.add_argument("--tiers", type=str, nargs="+", default=["0.008,0.016", "0.016,0.023"])
    ap.add_argument("--tier_mode", type=str, default="balanced", choices=["balanced", "random", "fixed"])
    ap.add_argument("--fixed_tier_idx", type=int, default=0)

    ap.add_argument("--near_hops_max", type=int, default=3)
    ap.add_argument("--mid_hops_max", type=int, default=6)
    ap.add_argument("--distance_ratios", type=float, nargs=3, default=[1.0, 1.0, 1.0], help="for pairs: near mid far")
    ap.add_argument("--triple_structure_ratios", type=float, nargs=3, default=[1.0, 2.0, 1.0], help="for triples: cluster two_close_one_far dispersed")

    ap.add_argument("--solver", type=str, default="auto", choices=["auto", "cp-sat", "milp"], help="combo selection solver")
    ap.add_argument("--solver_time_limit_s", type=float, default=120.0)
    ap.add_argument("--pair_candidates_per_pipe_bin", type=int, default=24)
    ap.add_argument("--triple_candidates_per_anchor_bin", type=int, default=12)

    ap.add_argument("--fixed_start_datetime", type=str, default=None)
    ap.add_argument("--jitter_days", type=int, default=365 * 2)
    ap.add_argument("--warmup_days", type=int, default=0)

    ap.add_argument("--ramp_update_minutes", type=int, default=15)
    ap.add_argument("--ramp_shape", type=str, default="quadratic", choices=["linear", "quadratic"])
    ap.add_argument("--num_workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--continue_on_error", action="store_true", default=True)
    args = ap.parse_args()

    splits = _parse_split_list(args.splits)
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

    out_root = Path(cfg.paths.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"
    raw_root = out_root / "_raw_tmp"
    raw_root.mkdir(parents=True, exist_ok=True)

    pipe_ids_all = load_all_pipe_ids(cfg.paths.inp_path)
    pipe_ids = pick_pipes(pipe_ids_all, args.pipe_sample_ratio, args.max_pipes, rng)
    if not pipe_ids:
        raise RuntimeError("No pipes selected. Check pipe_sample_ratio / max_pipes.")

    G, _ = build_pipe_line_graph(cfg.paths.inp_path)
    hops = compute_shortest_hops(G, pipe_ids)
    globally_excluded_keys = load_excluded_combo_keys(args.exclude_combo_keys_path)

    if int(args.n_leaks) == 2:
        base_candidates = build_pair_candidate_pool(
            pipe_ids=pipe_ids,
            hops=hops,
            excluded_keys=globally_excluded_keys,
            near_hops_max=int(args.near_hops_max),
            mid_hops_max=int(args.mid_hops_max),
            candidates_per_pipe_bin=int(args.pair_candidates_per_pipe_bin),
            rng=rng,
        )
        if not base_candidates:
            raise RuntimeError("No pair candidates generated. Relax constraints or increase sampled pipes.")
        bin_targets_train = make_target_counts(
            _compute_target_groups(len(pipe_ids), int(args.train_coverage), int(args.n_leaks)),
            {"near": args.distance_ratios[0], "mid": args.distance_ratios[1], "far": args.distance_ratios[2]},
        )
        def _make_bin_targets(cov: int) -> Dict[str, int]:
            return make_target_counts(
                _compute_target_groups(len(pipe_ids), int(cov), int(args.n_leaks)),
                {"near": args.distance_ratios[0], "mid": args.distance_ratios[1], "far": args.distance_ratios[2]},
            )
    else:
        base_candidates = build_triple_candidate_pool(
            pipe_ids=pipe_ids,
            hops=hops,
            excluded_keys=globally_excluded_keys,
            near_hops_max=int(args.near_hops_max),
            mid_hops_max=int(args.mid_hops_max),
            candidates_per_anchor_bin=int(args.triple_candidates_per_anchor_bin),
            rng=rng,
        )
        if not base_candidates:
            raise RuntimeError("No triple candidates generated. Relax constraints or increase sampled pipes.")
        bin_targets_train = make_target_counts(
            _compute_target_groups(len(pipe_ids), int(args.train_coverage), int(args.n_leaks)),
            {
                "cluster": args.triple_structure_ratios[0],
                "two_close_one_far": args.triple_structure_ratios[1],
                "dispersed": args.triple_structure_ratios[2],
            },
        )
        def _make_bin_targets(cov: int) -> Dict[str, int]:
            return make_target_counts(
                _compute_target_groups(len(pipe_ids), int(cov), int(args.n_leaks)),
                {
                    "cluster": args.triple_structure_ratios[0],
                    "two_close_one_far": args.triple_structure_ratios[1],
                    "dispersed": args.triple_structure_ratios[2],
                },
            )

    print(f"[INFO] selected pipes = {len(pipe_ids)} / {len(pipe_ids_all)}")
    print(f"[INFO] n_leaks = {int(args.n_leaks)}")
    print(f"[INFO] splits = {splits}")
    print(f"[INFO] train_coverage = {int(args.train_coverage)}")
    print(f"[INFO] external_excluded_combo_keys = {len(globally_excluded_keys)}")
    print(f"[INFO] candidate_pool_size = {len(base_candidates)}")
    print(f"[INFO] solver = {args.solver}{' (ortools available)' if HAS_CP_SAT else ' (ortools unavailable in env)'}")

    # 1) select train unique combos
    train_selected = _select_unique_combos(
        split_name="train",
        candidates=base_candidates,
        pipe_ids=pipe_ids,
        n_leaks=int(args.n_leaks),
        coverage=int(args.train_coverage),
        bin_targets=bin_targets_train,
        solver_name=args.solver,
        solver_time_limit_s=float(args.solver_time_limit_s),
    )
    train_keys = {str(c["combo_key"]) for c in train_selected}

    # 2) seen subsets come from train unique combos; keep val_seen/test_seen disjoint when possible
    train_seen_pool = list(train_selected)
    val_seen_selected: List[Dict[str, object]] = []
    if "val_seen" in splits and int(args.val_seen_coverage) > 0:
        val_seen_selected = _select_unique_combos(
            split_name="val_seen",
            candidates=train_seen_pool,
            pipe_ids=pipe_ids,
            n_leaks=int(args.n_leaks),
            coverage=int(args.val_seen_coverage),
            bin_targets=_make_bin_targets(int(args.val_seen_coverage)),
            solver_name=args.solver,
            solver_time_limit_s=float(args.solver_time_limit_s),
        )
    val_seen_keys = {str(c["combo_key"]) for c in val_seen_selected}

    test_seen_selected: List[Dict[str, object]] = []
    if "test_seen" in splits and int(args.test_seen_coverage) > 0:
        test_seen_pool = _filter_candidates_by_keys(train_seen_pool, val_seen_keys)
        test_seen_selected = _select_unique_combos(
            split_name="test_seen",
            candidates=test_seen_pool,
            pipe_ids=pipe_ids,
            n_leaks=int(args.n_leaks),
            coverage=int(args.test_seen_coverage),
            bin_targets=_make_bin_targets(int(args.test_seen_coverage)),
            solver_name=args.solver,
            solver_time_limit_s=float(args.solver_time_limit_s),
        )
    test_seen_keys = {str(c["combo_key"]) for c in test_seen_selected}

    # 3) unseen subsets exclude train keys, then val_unseen and test_unseen remain disjoint
    unseen_base_pool = _filter_candidates_by_keys(base_candidates, train_keys)
    val_unseen_selected: List[Dict[str, object]] = []
    if "val_unseen" in splits and int(args.val_unseen_coverage) > 0:
        val_unseen_selected = _select_unique_combos(
            split_name="val_unseen",
            candidates=unseen_base_pool,
            pipe_ids=pipe_ids,
            n_leaks=int(args.n_leaks),
            coverage=int(args.val_unseen_coverage),
            bin_targets=_make_bin_targets(int(args.val_unseen_coverage)),
            solver_name=args.solver,
            solver_time_limit_s=float(args.solver_time_limit_s),
        )
    val_unseen_keys = {str(c["combo_key"]) for c in val_unseen_selected}

    test_unseen_selected: List[Dict[str, object]] = []
    if "test_unseen" in splits and int(args.test_unseen_coverage) > 0:
        test_unseen_pool = _filter_candidates_by_keys(unseen_base_pool, val_unseen_keys)
        test_unseen_selected = _select_unique_combos(
            split_name="test_unseen",
            candidates=test_unseen_pool,
            pipe_ids=pipe_ids,
            n_leaks=int(args.n_leaks),
            coverage=int(args.test_unseen_coverage),
            bin_targets=_make_bin_targets(int(args.test_unseen_coverage)),
            solver_name=args.solver,
            solver_time_limit_s=float(args.solver_time_limit_s),
        )

    split_to_selected: Dict[str, List[Dict[str, object]]] = {
        "train": train_selected if "train" in splits else [],
        "val_seen": val_seen_selected if "val_seen" in splits else [],
        "val_unseen": val_unseen_selected if "val_unseen" in splits else [],
        "test_seen": test_seen_selected if "test_seen" in splits else [],
        "test_unseen": test_unseen_selected if "test_unseen" in splits else [],
    }
    split_to_rep: Dict[str, int] = {
        "train": int(args.train_rep),
        "val_seen": int(args.val_seen_rep),
        "val_unseen": int(args.val_unseen_rep),
        "test_seen": int(args.test_seen_rep),
        "test_unseen": int(args.test_unseen_rep),
    }

    # print split summary
    for sname in splits:
        part = Counter()
        bins = Counter()
        sel = split_to_selected.get(sname, [])
        for c in sel:
            bins[str(c["bin"])] += 1
            for p in c["pipes"]:
                part[str(p)] += 1
        print(
            f"[INFO] split={sname} unique={len(sel)} rep={split_to_rep.get(sname, 0)} "
            f"participation min/mean/max="
            f"{min(part.values()) if part else 0}/"
            f"{(np.mean(list(part.values())) if part else 0):.2f}/"
            f"{max(part.values()) if part else 0} bins={dict(bins)}"
        )

    pre_list = [parse_duration(x) for x in args.pre_list]
    post_list = [parse_duration(x) for x in args.post_list]
    strong_offsets = [parse_duration(x) for x in args.strong_offsets]
    stagger_offsets = [parse_duration(x) for x in args.stagger_offsets]
    tiers = parse_tiers(args.tiers)
    if not tiers:
        raise ValueError("No tiers parsed from --tiers")
    low_tier_indices = parse_index_list(args.low_tier_indices, len(tiers))
    high_tier_indices = parse_index_list(args.high_tier_indices, len(tiers))
    if low_tier_indices is None or high_tier_indices is None:
        d_low, d_high = default_low_high_tier_indices(len(tiers))
        low_tier_indices = d_low if low_tier_indices is None else low_tier_indices
        high_tier_indices = d_high if high_tier_indices is None else high_tier_indices
    if set(low_tier_indices).intersection(set(high_tier_indices)):
        print(f"[WARN] low/high tier pools overlap: low={low_tier_indices}, high={high_tier_indices}")
    if args.tier_mode == "fixed" and not (0 <= int(args.fixed_tier_idx) < len(tiers)):
        raise ValueError(f"fixed_tier_idx must be in [0, {len(tiers)-1}]")
    tier_usage: Dict[int, int] = defaultdict(int)

    anchor = pd.Timestamp(cfg.simulation.start_datetime)
    fixed_start = pd.Timestamp(args.fixed_start_datetime) if args.fixed_start_datetime is not None else None
    step_min = int(cfg.simulation.timestep_min)
    time_pattern_probs = _normalize_weights(args.time_pattern_weights)

    if args.overwrite:
        sid = 0
        if manifest_path.exists():
            manifest_path.unlink()
        ensure_removed_by_suffix(out_root, ".h5")
        ensure_removed(raw_root)
        raw_root.mkdir(parents=True, exist_ok=True)
    else:
        sid = find_next_sid(raw_root, manifest_path)
        if sid > 0:
            print(f"[INFO] append mode: found existing max sid={sid:06d}; new scenarios start from {(sid+1):06d}")

    tasks: List[Dict] = []
    skipped = 0
    group_idx = 0

    split_to_pattern_plan: Dict[str, Dict[Tuple[str, int], str]] = {}
    for split_name in splits:
        selected = split_to_selected.get(split_name, [])
        reps_per_combo = max(0, int(split_to_rep.get(split_name, 0)))
        if reps_per_combo <= 0 or not selected:
            split_to_pattern_plan[split_name] = {}
        else:
            split_to_pattern_plan[split_name] = assign_patterns_to_combos(
                selected=selected,
                reps_per_combo=reps_per_combo,
                n_leaks=int(args.n_leaks),
                rng=rng,
                pattern_weights=args.magnitude_pattern_weights,
            )

    for split_name in splits:
        selected = split_to_selected.get(split_name, [])
        reps_per_combo = max(0, int(split_to_rep.get(split_name, 0)))
        if reps_per_combo <= 0:
            continue
        for cand in selected:
            pipes = tuple(map(str, cand["pipes"]))
            combo_bin = str(cand["bin"])
            combo_key = str(cand["combo_key"])
            for rep_idx in range(1, reps_per_combo + 1):
                group_idx += 1
                group_id = group_idx
                group_seed = int(args.seed) * 1_000_000 + group_id

                magnitude_pattern = split_to_pattern_plan.get(split_name, {}).get((combo_key, rep_idx))
                if magnitude_pattern is None:
                    raise RuntimeError(f"Missing magnitude pattern for split={split_name} combo={combo_key} rep={rep_idx}")
                tier_indices: List[int] = []
                leak_ds: List[float] = []
                for mag in magnitude_pattern:
                    pool = high_tier_indices if str(mag).upper() == "H" else low_tier_indices
                    tier_idx = choose_tier_from_pool(pool, mode=args.tier_mode, fixed_tier_idx=int(args.fixed_tier_idx), rng=rng, tier_usage=tier_usage)
                    tier_indices.append(int(tier_idx))
                    leak_ds.append(sample_diameter_from_tier(tiers, int(tier_idx), rng))

                pre = pd.Timedelta(rng.choice(np.asarray(pre_list, dtype=object)))
                post = pd.Timedelta(rng.choice(np.asarray(post_list, dtype=object)))
                start = fixed_start if fixed_start is not None else random_scenario_start(anchor, int(args.jitter_days), step_min, rng)
                time_pattern = str(rng.choice(np.asarray(args.time_patterns, dtype=object), p=time_pattern_probs))
                offsets = choose_offsets_for_pattern(
                    int(args.n_leaks),
                    time_pattern,
                    rng,
                    strong_offsets=strong_offsets,
                    stagger_offsets=stagger_offsets,
                )

                sid += 1
                sid_base = sid
                sid += 1
                sid_leak = sid
                pipe_tag = "_".join(map(str, pipes))
                base_id = sanitize_id(f"{sid_base:06d}_{split_name}_g{group_id:05d}_{pipe_tag}_baseline")
                leak_id = sanitize_id(f"{sid_leak:06d}_{split_name}_g{group_id:05d}_{pipe_tag}_{int(args.n_leaks)}leak_abrupt")

                latest_offset = max(offsets) if offsets else pd.Timedelta(0)
                duration = pd.Timedelta(pre) + pd.Timedelta(post) + pd.Timedelta(latest_offset)
                scen_base = build_no_leak_scenario(scenario_id=base_id, scenario_start=start, duration=duration, step_min=step_min)
                scen_leak = build_multi_leak_scenario(
                    scenario_id=leak_id,
                    scenario_start=start,
                    pre=pre,
                    post=post,
                    pipe_ids=pipes,
                    leak_diameters_m=leak_ds,
                    step_min=step_min,
                    time_pattern=time_pattern,
                    leak_type="abrupt",
                    peak_offsets=offsets,
                )

                leak_specs = []
                for pid, d_m, tier_idx, off in zip(pipes, leak_ds, tier_indices, offsets):
                    leak_specs.append({
                        "pipe_id": str(pid),
                        "tier": int(tier_idx),
                        "leak_diameter_m": float(d_m),
                        "offset": str(pd.Timedelta(off)),
                    })

                group_uid = sanitize_id(f"group_{group_id:06d}_{split_name}_{combo_key}_rep{rep_idx}")
                common_meta = {
                    "group_uid": group_uid,
                    "split": split_name,
                    "group_id": group_id,
                    "group_seed": group_seed,
                    "n_leaks": int(args.n_leaks),
                    "leak_type": "abrupt",
                    "combo_key": combo_key,
                    "combo_bin": combo_bin,
                    "replicate_idx": rep_idx,
                    "replicate_total_for_combo": reps_per_combo,
                    "leak_pipe_ids": list(map(str, pipes)),
                    "time_pattern": time_pattern,
                    "magnitude_pattern": magnitude_pattern,
                    "pre": str(pre),
                    "post": str(post),
                    "duration": str(duration),
                    "leak_specs": leak_specs,
                    "seen_status": "seen" if "seen" in split_name and "unseen" not in split_name else ("unseen" if "unseen" in split_name else "train"),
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
                        "continue_on_error": bool(args.continue_on_error),
                        "jobs": jobs,
                    })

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
                    shards_root=out_root,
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

    if not bool(args.keep_raw_dirs):
        ensure_removed(raw_root)

    dt = time.time() - t0
    print(f"[DONE] ok={ok} failed={failed} skipped={skipped} elapsed={dt:.1f}s")


if __name__ == "__main__":
    main()
