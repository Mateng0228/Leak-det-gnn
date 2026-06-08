"""
pipeline_generation.py

Generate one continuous BattleDIM-style pipeline test scenario for the WDS closed-loop experiments.
Output directory layout:
  <output_dir>/
    sensors.csv
    sensors_gt.csv
    leak_flow_m3h.csv
    events.json
    meta.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from config_io import SimConfig
from leak_simulator import LeakRecord, LeakScenario, LeakSimExecutor


# -------------------------- basic utils --------------------------

def parse_duration(s: str) -> pd.Timedelta:
    s = str(s).strip().lower()
    if s.endswith("min"):
        return pd.Timedelta(minutes=float(s[:-3]))
    if s.endswith("h"):
        return pd.Timedelta(hours=float(s[:-1]))
    if s.endswith("d"):
        return pd.Timedelta(days=float(s[:-1]))
    if s.endswith("m") and s[:-1].replace(".", "", 1).isdigit():
        return pd.Timedelta(minutes=float(s[:-1]))
    return pd.Timedelta(s)


def sanitize_id(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def clone_cfg(cfg: SimConfig) -> SimConfig:
    if hasattr(cfg, "model_copy"):
        return cfg.model_copy(deep=True)
    if hasattr(cfg, "copy"):
        try:
            return cfg.copy(deep=True)
        except TypeError:
            pass
    return copy.deepcopy(cfg)


def ensure_removed(path: Path) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def save_json(path: str | Path, obj: Dict[str, Any], *, overwrite: bool = True) -> None:
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json_if_exists(path: str | Path) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else None


def diameter_to_area_m2(diameter_m: float) -> float:
    d = float(diameter_m)
    if d <= 0:
        raise ValueError("leak_diameter_m must be positive")
    return math.pi * (d / 2.0) ** 2


# -------------------------- EPANET / sampling utils --------------------------

def parse_epanet_pipes(inp_path: str | Path) -> List[str]:
    """Read pipe IDs from the [PIPES] section of an EPANET INP file."""
    inp_path = Path(inp_path)
    if not inp_path.exists():
        raise FileNotFoundError(f"INP file not found: {inp_path}")
    pipe_ids: List[str] = []
    current_section: Optional[str] = None
    with inp_path.open("r", encoding="utf-8", errors="ignore") as f:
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
        raise ValueError(f"No pipe IDs found in [PIPES] section: {inp_path}")
    return pipe_ids


def parse_csv_list(s: str | None) -> List[str]:
    if s is None:
        return []
    out: List[str] = []
    for part in str(s).split(","):
        v = part.strip()
        if v:
            out.append(v)
    return out


def parse_tiers(tiers_str: Sequence[str]) -> List[Tuple[float, float]]:
    tiers: List[Tuple[float, float]] = []
    for t in tiers_str:
        parts = [x.strip() for x in str(t).split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid tier {t!r}; expected 'lo,hi'")
        lo, hi = float(parts[0]), float(parts[1])
        if lo <= 0 or hi <= 0 or hi <= lo:
            raise ValueError(f"Invalid tier {t!r}; require 0 < lo < hi")
        tiers.append((lo, hi))
    if not tiers:
        raise ValueError("No tiers parsed from --tiers")
    return tiers


def build_balanced_tier_sequence(num_events: int, num_tiers: int, rng: np.random.Generator) -> List[int]:
    if num_tiers <= 0:
        raise ValueError("num_tiers must be positive")
    seq = [i % num_tiers for i in range(int(num_events))]
    rng.shuffle(seq)
    return [int(x) for x in seq]


def sample_diameter_from_tier(tiers: Sequence[Tuple[float, float]], tier_idx: int, rng: np.random.Generator) -> float:
    lo, hi = tiers[int(tier_idx)]
    return float(rng.uniform(float(lo), float(hi)))


def choose_pipe_ids(
    *,
    all_pipe_ids: Sequence[str],
    num_leaks: int,
    mode: str,
    pipe_ids_arg: Optional[str],
    rng: np.random.Generator,
) -> List[str]:
    num_leaks = int(num_leaks)
    if num_leaks <= 0:
        raise ValueError("num_leaks must be positive")

    mode = str(mode).lower().strip()
    if mode == "list":
        pipe_ids = parse_csv_list(pipe_ids_arg)
        if len(pipe_ids) != num_leaks:
            raise ValueError(f"--pipe_sampling_mode=list requires exactly num_leaks pipe_ids; got {len(pipe_ids)} vs {num_leaks}")
        missing = [p for p in pipe_ids if str(p) not in set(map(str, all_pipe_ids))]
        if missing:
            raise ValueError(f"Some pipe_ids are not in INP [PIPES]: {missing[:10]}")
        if len(set(pipe_ids)) != len(pipe_ids):
            raise ValueError("Duplicate pipe_ids are not supported in v1")
        return [str(p) for p in pipe_ids]

    if mode == "random":
        if num_leaks > len(all_pipe_ids):
            raise ValueError(f"num_leaks={num_leaks} exceeds number of available pipes={len(all_pipe_ids)}")
        idx = rng.choice(len(all_pipe_ids), size=num_leaks, replace=False)
        return [str(all_pipe_ids[int(i)]) for i in idx.tolist()]

    raise ValueError(f"Unknown pipe_sampling_mode={mode!r}; expected random or list")


def choose_tier_indices(
    *,
    num_leaks: int,
    num_tiers: int,
    tier_mode: str,
    fixed_tier_idx: int,
    rng: np.random.Generator,
) -> List[int]:
    mode = str(tier_mode).lower().strip()
    if mode == "balanced":
        return build_balanced_tier_sequence(int(num_leaks), int(num_tiers), rng)
    if mode == "random":
        return [int(rng.integers(0, int(num_tiers))) for _ in range(int(num_leaks))]
    if mode == "fixed":
        idx = int(fixed_tier_idx)
        if not (0 <= idx < int(num_tiers)):
            raise ValueError(f"fixed_tier_idx must be in [0, {int(num_tiers) - 1}]")
        return [idx for _ in range(int(num_leaks))]
    raise ValueError(f"Unknown tier_mode={tier_mode!r}; expected balanced, random, or fixed")


# -------------------------- scenario construction --------------------------

def build_event_times(
    *,
    start_datetime: pd.Timestamp,
    num_leaks: int,
    event_interval: pd.Timedelta,
    clean_duration: pd.Timedelta,
    tail_duration: pd.Timedelta,
) -> Tuple[List[pd.Timestamp], pd.Timestamp]:
    if num_leaks <= 0:
        raise ValueError("num_leaks must be positive")
    if event_interval <= pd.Timedelta(0):
        raise ValueError("event_interval must be positive")
    if clean_duration < pd.Timedelta(0):
        raise ValueError("clean_duration must be non-negative")
    if tail_duration <= pd.Timedelta(0):
        raise ValueError("tail_duration must be positive")

    first_event = pd.Timestamp(start_datetime) + clean_duration
    event_times = [first_event + i * event_interval for i in range(int(num_leaks))]
    scenario_end = event_times[-1] + tail_duration
    return event_times, pd.Timestamp(scenario_end)


def build_records_and_events(
    *,
    pipe_ids: Sequence[str],
    tier_indices: Sequence[int],
    tiers: Sequence[Tuple[float, float]],
    event_times: Sequence[pd.Timestamp],
    scenario_end: pd.Timestamp,
    rng: np.random.Generator,
    default_discharge_coeff: float,
) -> Tuple[List[LeakRecord], List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[LeakRecord] = []
    events: List[Dict[str, Any]] = []
    sampling_meta: List[Dict[str, Any]] = []

    if not (len(pipe_ids) == len(tier_indices) == len(event_times)):
        raise ValueError("pipe_ids, tier_indices, and event_times must have same length")

    for i, (pipe_id, tier_idx, start_dt) in enumerate(zip(pipe_ids, tier_indices, event_times), start=1):
        leak_d = sample_diameter_from_tier(tiers, int(tier_idx), rng)
        event_id = f"E{i:03d}"
        records.append(
            LeakRecord(
                leak_id=event_id,
                pipe_id=str(pipe_id),
                leak_type="abrupt",
                start_datetime=pd.Timestamp(start_dt),
                peak_datetime=None,
                end_datetime=pd.Timestamp(scenario_end),
                leak_diameter_m=float(leak_d),
                discharge_coeff=float(default_discharge_coeff),
            )
        )
        events.append({
            "event_id": event_id,
            "pipe_id": str(pipe_id),
            "event_type": "abrupt",
            "start_datetime": str(pd.Timestamp(start_dt)),
            "end_datetime": str(pd.Timestamp(scenario_end)),
            "leak_diameter_m": float(leak_d),
            "discharge_coeff": float(default_discharge_coeff),
        })
        lo, hi = tiers[int(tier_idx)]
        sampling_meta.append({
            "event_id": event_id,
            "tier_idx": int(tier_idx),
            "tier_lo_m": float(lo),
            "tier_hi_m": float(hi),
            "leak_area_m2": float(diameter_to_area_m2(leak_d)),
        })
    return records, events, sampling_meta


def update_meta_json(meta_path: Path, *, pipeline_meta: Dict[str, Any]) -> None:
    meta = load_json_if_exists(meta_path) or {}
    meta["pipeline_generation"] = pipeline_meta
    save_json(meta_path, meta, overwrite=True)


# -------------------------- CLI --------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generate one continuous multi-leak pipeline test scenario.")
    ap.add_argument("--config", type=str, required=True, help="simulation config YAML")
    ap.add_argument("--output_dir", type=str, required=True, help="final output directory for this single pipeline test scenario")
    ap.add_argument("--scenario_id", type=str, default=None, help="optional scenario id for metadata; default is output_dir.name")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true", default=False)

    # Time configuration.
    ap.add_argument("--start_datetime", type=str, default=None, help="scenario start datetime; default cfg.simulation.start_datetime")
    ap.add_argument("--num_leaks", type=int, required=True)
    ap.add_argument("--event_interval", type=str, required=True, help="time gap between consecutive leak events, e.g., 1d or 12h")
    ap.add_argument("--clean_duration", type=str, default=None, help="clean duration before first leak; default=event_interval")
    ap.add_argument("--tail_duration", type=str, default=None, help="tail duration after last leak; default=event_interval")
    ap.add_argument("--warmup_days", type=int, default=None, help="optional override cfg.simulation.warmup_days")

    # Pipe sampling.
    ap.add_argument("--pipe_sampling_mode", type=str, default="random", choices=["random", "list"])
    ap.add_argument("--pipe_ids", type=str, default=None, help="comma-separated pipe ids, required when pipe_sampling_mode=list")

    # Diameter tiers.
    ap.add_argument("--tiers", type=str, nargs="+", default=["0.008,0.012", "0.012,0.017", "0.017,0.023"], help="diameter tiers in meters, format 'lo,hi'")
    ap.add_argument("--tier_mode", type=str, default="balanced", choices=["balanced", "random", "fixed"])
    ap.add_argument("--fixed_tier_idx", type=int, default=0, help="used only when tier_mode=fixed")

    # Leak execution options.
    ap.add_argument("--default_discharge_coeff", type=float, default=0.75)
    ap.add_argument("--ramp_update_minutes", type=int, default=15)
    ap.add_argument("--ramp_shape", type=str, default="quadratic", choices=["linear", "quadratic"])
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    t0 = time.time()

    rng = np.random.default_rng(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))

    output_dir = Path(args.output_dir)
    scenario_id = sanitize_id(args.scenario_id or output_dir.name)
    if not scenario_id:
        raise ValueError("scenario_id is empty after sanitization")

    if output_dir.exists():
        if not bool(args.overwrite):
            raise FileExistsError(f"output_dir already exists: {output_dir}. Use --overwrite to replace it.")
        ensure_removed(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    cfg = SimConfig.from_yaml(args.config)
    cfg = clone_cfg(cfg)
    try:
        cfg.paths.output_dir = str(output_dir.parent)
    except Exception as e:
        raise RuntimeError("cfg.paths.output_dir is not settable; cannot force output_dir layout") from e
    try:
        cfg.meta.random_seed = int(args.seed)
    except Exception:
        pass
    if args.warmup_days is not None:
        try:
            cfg.simulation.warmup_days = int(args.warmup_days)
        except Exception:
            print("[WARN] cfg.simulation.warmup_days is not settable; set it in yaml if needed.")

    if args.start_datetime is None:
        start_datetime = pd.Timestamp(cfg.simulation.start_datetime)
    else:
        start_datetime = pd.Timestamp(args.start_datetime)

    num_leaks = int(args.num_leaks)
    if num_leaks <= 0:
        raise ValueError("num_leaks must be positive")
    event_interval = parse_duration(args.event_interval)
    clean_duration = parse_duration(args.clean_duration) if args.clean_duration else event_interval
    tail_duration = parse_duration(args.tail_duration) if args.tail_duration else event_interval

    event_times, scenario_end = build_event_times(
        start_datetime=start_datetime,
        num_leaks=num_leaks,
        event_interval=event_interval,
        clean_duration=clean_duration,
        tail_duration=tail_duration,
    )
    duration_seconds = int(round((scenario_end - start_datetime).total_seconds()))
    if duration_seconds <= 0:
        raise ValueError("computed scenario duration must be positive")

    all_pipe_ids = parse_epanet_pipes(cfg.paths.inp_path)
    pipe_ids = choose_pipe_ids(
        all_pipe_ids=all_pipe_ids,
        num_leaks=num_leaks,
        mode=str(args.pipe_sampling_mode),
        pipe_ids_arg=args.pipe_ids,
        rng=rng,
    )

    tiers = parse_tiers(args.tiers)
    tier_indices = choose_tier_indices(
        num_leaks=num_leaks,
        num_tiers=len(tiers),
        tier_mode=str(args.tier_mode),
        fixed_tier_idx=int(args.fixed_tier_idx),
        rng=rng,
    )
    records, events, event_sampling_meta = build_records_and_events(
        pipe_ids=pipe_ids,
        tier_indices=tier_indices,
        tiers=tiers,
        event_times=event_times,
        scenario_end=scenario_end,
        rng=rng,
        default_discharge_coeff=float(args.default_discharge_coeff),
    )

    internal_scenario_id = sanitize_id(output_dir.name)
    scenario = LeakScenario(internal_scenario_id, start_datetime=start_datetime, duration_seconds=duration_seconds, leak_records=records)

    events_json = {
        "scenario_id": scenario_id,
        "start_datetime": str(start_datetime),
        "end_datetime": str(scenario_end),
        "num_leaks": int(num_leaks),
        "event_type": "abrupt",
        "events": events,
    }

    print("[INFO] pipeline_generation")
    print(f"  output_dir: {output_dir}")
    print(f"  scenario_id: {scenario_id}")
    print(f"  start_datetime: {start_datetime}")
    print(f"  scenario_end: {scenario_end}")
    print(f"  duration_seconds: {duration_seconds}")
    print(f"  num_leaks: {num_leaks}")
    for ev in events:
        print(
            f"  {ev['event_id']}: pipe={ev['pipe_id']} start={ev['start_datetime']} "
            f"end={ev['end_datetime']} diameter={float(ev['leak_diameter_m']):.6e}"
        )

    ex = LeakSimExecutor(cfg)
    res = ex.run_scenario(
        scenario,
        ramp_update_minutes=int(args.ramp_update_minutes),
        ramp_shape=str(args.ramp_shape),
        default_discharge_coeff=float(args.default_discharge_coeff),
    )

    scenario_dir = Path(res["scenario_dir"])
    if scenario_dir.resolve() != output_dir.resolve():
        raise RuntimeError(f"Unexpected scenario_dir={scenario_dir}, expected output_dir={output_dir}")

    save_json(output_dir / "events.json", events_json, overwrite=True)

    pipeline_meta = {
        "script": "pipeline_generation.py",
        "scenario_id": scenario_id,
        "internal_executor_scenario_id": internal_scenario_id,
        "config": str(args.config),
        "seed": int(args.seed),
        "start_datetime": str(start_datetime),
        "end_datetime": str(scenario_end),
        "duration_seconds": int(duration_seconds),
        "num_leaks": int(num_leaks),
        "event_interval": str(event_interval),
        "clean_duration": str(clean_duration),
        "tail_duration": str(tail_duration),
        "pipe_sampling": {
            "mode": str(args.pipe_sampling_mode),
            "pipe_ids": pipe_ids,
        },
        "diameter_sampling": {
            "tiers": [[float(lo), float(hi)] for lo, hi in tiers],
            "tier_mode": str(args.tier_mode),
            "fixed_tier_idx": int(args.fixed_tier_idx),
            "event_sampling_meta": event_sampling_meta,
        },
        "leak_execution": {
            "default_discharge_coeff": float(args.default_discharge_coeff),
            "ramp_update_minutes": int(args.ramp_update_minutes),
            "ramp_shape": str(args.ramp_shape),
        },
        "outputs": {
            "sensors_csv": str(output_dir / "sensors.csv"),
            "sensors_gt_csv": str(output_dir / "sensors_gt.csv"),
            "leak_flow_m3h_csv": str(output_dir / "leak_flow_m3h.csv"),
            "events_json": str(output_dir / "events.json"),
            "meta_json": str(output_dir / "meta.json"),
        },
    }
    update_meta_json(output_dir / "meta.json", pipeline_meta=pipeline_meta)

    dt = time.time() - t0
    print("[DONE]")
    print(f"  sensors.csv: {output_dir / 'sensors.csv'}")
    print(f"  sensors_gt.csv: {output_dir / 'sensors_gt.csv'}")
    print(f"  leak_flow_m3h.csv: {output_dir / 'leak_flow_m3h.csv'}")
    print(f"  events.json: {output_dir / 'events.json'}")
    print(f"  meta.json: {output_dir / 'meta.json'}")
    print(f"  elapsed: {dt:.1f}s")


if __name__ == "__main__":
    main()
