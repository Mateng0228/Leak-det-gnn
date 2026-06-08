"""
calibrate_known_state.py

Known-state calibration for the WDS two-stage loop.

Purpose
-------
Given the current resolved known leak state S,  a detector event containing Top-K candidate pipes + softmax values + one predicted leak flow, 
and a short post-event observed pressure window, find a calibrated new leak state B such that S+B best explains the observed pressure.

Expected detector_event_json format
-----------------------------------
{
  "event_datetime": "2018-01-03 12:00:00",
  "target_flow_m3h": 12.3,
  "candidates": [
    {"pipe_id": "p123", "rank": 1, "softmax": 0.31},
    {"pipe_id": "p456", "rank": 2, "softmax": 0.18}
  ]
}

The observed pressure CSV format:
  datetime,sensor_1,sensor_2,...

Outputs
-------
- calibrated known_state JSON with the selected new leak appended;
- candidate_scores.csv, one row per candidate pipe after best diameter selection;
- optional grid_scores.csv, one row per candidate pipe / diameter grid point;
- optional trace_json with run metadata.
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import wntr

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_gen.config_io import SimConfig
from src.data_gen.leak_simulator import (LeakRecord, LeakScenario, LeakSimExecutor, build_time_index, enable_wntr_leak_area_setter)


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


def load_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root must be an object: {p}")
    return obj


def save_json(path: str | Path, obj: Dict[str, Any], *, overwrite: bool = False) -> None:
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {p}. Use --overwrite to replace it.")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clone_cfg(cfg: SimConfig) -> SimConfig:
    if hasattr(cfg, "model_copy"):
        return cfg.model_copy(deep=True)
    if hasattr(cfg, "copy"):
        try:
            return cfg.copy(deep=True)
        except TypeError:
            pass
    return copy.deepcopy(cfg)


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


def initial_area_from_target_flow(
    target_flow_m3h: float,
    *,
    ref_head_m: float,
    discharge_coeff: float,
    gravity: float = 9.80665,
    min_head_m: float = 1.0,
) -> float:
    """Convert target flow to an initial leak area using the orifice equation."""
    q_m3s = float(target_flow_m3h) / 3600.0
    h = max(float(ref_head_m), float(min_head_m))
    cd = float(discharge_coeff)
    if q_m3s <= 0:
        raise ValueError("target_flow_m3h must be positive")
    if cd <= 0:
        raise ValueError("discharge_coeff must be positive")
    area = q_m3s / (cd * math.sqrt(2.0 * gravity * h))
    return max(float(area), 1e-12)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


# -------------------------- state / event parsing --------------------------

def normalize_resolved_leak(leak: Dict[str, Any], idx: int, default_discharge_coeff: float) -> Dict[str, Any]:
    if not isinstance(leak, dict):
        raise ValueError(f"known_leaks[{idx}] must be an object")
    if "pipe_id" not in leak:
        raise ValueError(f"known_leaks[{idx}] missing pipe_id")

    out = dict(leak)
    pipe_id = str(out["pipe_id"])
    diameter = out.get("leak_diameter_m", out.get("diameter_m", None))
    area = out.get("leak_area_m2", out.get("area_m2", None))
    if diameter is None and area is None:
        raise ValueError(f"known leak pipe_id={pipe_id} is not resolved: requires leak_diameter_m or leak_area_m2.")

    if diameter is None:
        area = float(area)
        diameter = area_to_diameter_m(area)
    elif area is None:
        diameter = float(diameter)
        area = diameter_to_area_m2(diameter)
    else:
        diameter = float(diameter)
        area = float(area)
        area_from_d = diameter_to_area_m2(diameter)
        if area > 0 and abs(area_from_d - area) / max(area, 1e-12) > 0.05:
            print(f"[WARN] known leak pipe_id={pipe_id}: leak_area_m2 and leak_diameter_m differ by > 5%; using leak_diameter_m.")
            area = area_from_d

    out["pipe_id"] = pipe_id
    out["leak_area_m2"] = float(area)
    out["leak_diameter_m"] = float(diameter)
    if out.get("discharge_coeff") is None:
        out["discharge_coeff"] = float(default_discharge_coeff)
    else:
        out["discharge_coeff"] = float(out["discharge_coeff"])
    out.setdefault("event_type", out.get("type", "abrupt"))
    out.setdefault("resolved", True)
    return out


def load_and_validate_state(state_json_path: Optional[str], *, default_discharge_coeff: float) -> Dict[str, Any]:
    if not state_json_path:
        return {"state_id": "empty", "known_leaks": []}

    state = load_json(state_json_path)
    leaks = state.get("known_leaks", [])
    if leaks is None:
        leaks = []
    if not isinstance(leaks, list):
        raise ValueError("state_json.known_leaks must be a list")

    norm_leaks = [normalize_resolved_leak(x, i, default_discharge_coeff) for i, x in enumerate(leaks)]
    out = dict(state)
    out["known_leaks"] = norm_leaks
    out.setdefault("state_id", "state")
    return out


def parse_detector_event(event_json_path: str, *, default_discharge_coeff: float) -> Dict[str, Any]:
    event = load_json(event_json_path)
    if "event_datetime" not in event:
        raise ValueError("detector_event_json missing event_datetime")

    severity = event.get("target_flow_m3h", event.get("flow_m3h", event.get("severity", None)))
    if severity is None:
        raise ValueError("detector_event_json requires target_flow_m3h, flow_m3h, or severity")
    target_flow = float(severity)
    if target_flow <= 0:
        raise ValueError("target_flow_m3h must be positive")

    candidates_in = event.get("candidates", None)
    if candidates_in is None:
        if event.get("pipe_id") is None:
            raise ValueError("detector_event_json requires candidates or pipe_id")
        candidates_in = [{
            "pipe_id": str(event["pipe_id"]),
            "rank": int(event.get("rank", 1)),
            "softmax": float(event.get("softmax", event.get("score", 1.0))),
        }]
    if not isinstance(candidates_in, list) or len(candidates_in) == 0:
        raise ValueError("detector_event_json.candidates must be a non-empty list")

    candidates: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for idx, c in enumerate(candidates_in, start=1):
        if not isinstance(c, dict):
            raise ValueError(f"candidates[{idx}] must be an object")
        if c.get("pipe_id") is None:
            raise ValueError(f"candidates[{idx}] missing pipe_id")
        pipe_id = str(c["pipe_id"])
        if pipe_id in seen:
            continue
        seen.add(pipe_id)
        rank = int(c.get("rank", idx))
        softmax = _safe_float(c.get("softmax", c.get("prob", c.get("score", 0.0))), default=0.0)
        candidates.append({"pipe_id": pipe_id, "rank": rank, "softmax": float(softmax)})

    candidates.sort(key=lambda x: int(x.get("rank", 10**9)))
    out = dict(event)
    out["event_datetime"] = str(pd.Timestamp(event["event_datetime"]))
    out["target_flow_m3h"] = float(target_flow)
    out["discharge_coeff"] = float(event.get("discharge_coeff", default_discharge_coeff))
    out["event_type"] = "abrupt"
    out["candidates"] = candidates
    return out


# -------------------------- scenario construction --------------------------

def make_record_from_resolved_leak(
    leak: Dict[str, Any],
    *,
    leak_id: str,
    start_datetime: pd.Timestamp,
    end_datetime: pd.Timestamp,
) -> LeakRecord:
    return LeakRecord(
        leak_id=str(leak_id),
        pipe_id=str(leak["pipe_id"]),
        leak_type="abrupt",
        start_datetime=pd.Timestamp(start_datetime),
        peak_datetime=None,
        end_datetime=pd.Timestamp(end_datetime),
        leak_diameter_m=float(leak["leak_diameter_m"]),
        discharge_coeff=float(leak.get("discharge_coeff")) if leak.get("discharge_coeff") is not None else None,
    )


def build_known_state_scenario(
    *,
    scenario_id: str,
    state_leaks: Sequence[Dict[str, Any]],
    probe_start: pd.Timestamp,
    probe_end: pd.Timestamp,
) -> LeakScenario:
    records: List[LeakRecord] = []
    for i, leak in enumerate(state_leaks):
        records.append(
            make_record_from_resolved_leak(
                leak,
                leak_id=f"known{i+1}",
                start_datetime=probe_start,
                end_datetime=probe_end,
            )
        )
    return LeakScenario(
        scenario_id=sanitize_id(scenario_id),
        start_datetime=pd.Timestamp(probe_start),
        duration_seconds=int(round((pd.Timestamp(probe_end) - pd.Timestamp(probe_start)).total_seconds())),
        leak_records=records,
    )


def build_candidate_scenario(
    *,
    scenario_id: str,
    state_leaks: Sequence[Dict[str, Any]],
    candidate_pipe_id: str,
    candidate_diameter_m: float,
    candidate_discharge_coeff: float,
    event_datetime: pd.Timestamp,
    probe_start: pd.Timestamp,
    probe_end: pd.Timestamp,
) -> LeakScenario:
    records: List[LeakRecord] = []
    for i, leak in enumerate(state_leaks):
        records.append(
            make_record_from_resolved_leak(
                leak,
                leak_id=f"known{i+1}",
                start_datetime=probe_start,
                end_datetime=probe_end,
            )
        )
    records.append(
        LeakRecord(
            leak_id=f"new_{sanitize_id(candidate_pipe_id)}",
            pipe_id=str(candidate_pipe_id),
            leak_type="abrupt",
            start_datetime=pd.Timestamp(event_datetime),
            peak_datetime=None,
            end_datetime=pd.Timestamp(probe_end),
            leak_diameter_m=float(candidate_diameter_m),
            discharge_coeff=float(candidate_discharge_coeff),
        )
    )
    return LeakScenario(
        scenario_id=sanitize_id(scenario_id),
        start_datetime=pd.Timestamp(probe_start),
        duration_seconds=int(round((pd.Timestamp(probe_end) - pd.Timestamp(probe_start)).total_seconds())),
        leak_records=records,
    )


# -------------------------- simulation helpers --------------------------

def _set_solver_options(wn: wntr.network.WaterNetworkModel, cfg: SimConfig, duration_seconds: int, step_min: int) -> None:
    step_seconds = int(step_min) * 60
    wn.options.time.duration = int(duration_seconds)
    wn.options.time.report_timestep = int(step_seconds)
    wn.options.time.hydraulic_timestep = int(step_seconds)

    headloss = cfg.simulation.solver.headloss
    if headloss == "Hazen-Williams":
        wn.options.hydraulic.headloss = "H-W"
    elif headloss == "Darcy-Weisbach":
        wn.options.hydraulic.headloss = "D-W"
    elif headloss == "Chezy-Manning":
        wn.options.hydraulic.headloss = "C-M"
    wn.options.hydraulic.accuracy = cfg.simulation.solver.accuracy
    wn.options.hydraulic.trials = cfg.simulation.solver.trials
    if hasattr(cfg.simulation.solver, "unbalanced") and cfg.simulation.solver.unbalanced is not None:
        wn.options.hydraulic.unbalanced = cfg.simulation.solver.unbalanced.mode
        wn.options.hydraulic.unbalanced_value = cfg.simulation.solver.unbalanced.trials


def _set_noise_switch(cfg: SimConfig, name: str, value: bool) -> None:
    switches = getattr(cfg, "noise_switches", None)
    if switches is None or not hasattr(switches, name):
        return
    try:
        setattr(switches, name, bool(value))
    except Exception:
        pass


def _apply_sim_noise_mode(cfg: SimConfig, sim_noise_mode: str) -> None:
    mode = str(sim_noise_mode).lower().strip()
    if mode == "config_noise":
        return
    if mode != "deterministic":
        raise ValueError(f"Unknown sim_noise_mode={sim_noise_mode!r}; expected deterministic or config_noise")
    # Keep the base INP and calendar-aligned base demand patterns, but disable
    # random structure / pattern-profile / demand / sensor perturbations.
    for name in ("structure", "pattern_profile", "demand", "sensors"):
        _set_noise_switch(cfg, name, False)


def run_pressure_simulation(
    *,
    base_cfg: SimConfig,
    scenario: LeakScenario,
    scenario_seed: int,
    ramp_update_minutes: int,
    ramp_shape: str,
    default_discharge_coeff: float,
    sim_noise_mode: str = "deterministic",
) -> Dict[str, Any]:
    """Run a WNTR simulation and return noiseless sensor pressure + all-node pressure."""
    np.random.seed(int(scenario_seed))
    random.seed(int(scenario_seed))

    cfg = clone_cfg(base_cfg)
    _apply_sim_noise_mode(cfg, sim_noise_mode)
    try:
        cfg.meta.random_seed = int(scenario_seed)
    except Exception:
        pass

    ex = LeakSimExecutor(cfg)
    wn = wntr.network.WaterNetworkModel(cfg.paths.inp_path)

    if cfg.noise_switches.structure:
        ex._apply_structure_noise(wn)

    duration_seconds = int(scenario.duration_seconds)
    start_dt = pd.Timestamp(scenario.start_datetime)
    step_min = int(cfg.simulation.timestep_min)
    warmup_days = int(cfg.simulation.warmup_days)

    _set_solver_options(wn, cfg, duration_seconds=duration_seconds, step_min=step_min)

    time_index_all = build_time_index(start_dt, duration_seconds=duration_seconds, step_min=step_min)
    ex._apply_pattern_and_demand_noise(wn, time_index=time_index_all, step_min=step_min)  # pylint: disable=protected-access

    enable_wntr_leak_area_setter()
    ex._inject_leaks_with_ramp(
        wn,
        scenario,
        ramp_update_minutes=int(ramp_update_minutes),
        ramp_shape=str(ramp_shape),
        default_discharge_coeff=float(default_discharge_coeff),
    )

    sim = wntr.sim.WNTRSimulator(wn)
    results = sim.run_sim()

    warmup_steps = warmup_days * 24 * 60 // step_min
    if warmup_steps >= len(time_index_all):
        raise ValueError("warmup_steps >= total steps; reduce warmup_days or increase probe duration")
    time_index = time_index_all[warmup_steps:]

    pressure_all = results.node["pressure"].iloc[warmup_steps:, :].copy()
    pressure_all.index = time_index

    sensor_nodes_all = list(cfg.sensors.pressure_node_ids)
    sensor_nodes = [str(nid) for nid in sensor_nodes_all if str(nid) in pressure_all.columns]
    if not sensor_nodes:
        raise ValueError("No valid pressure_node_ids found in pressure results")
    sensors_gt = pressure_all[sensor_nodes].copy()

    return {
        "pressure_all": pressure_all,
        "sensors_gt": sensors_gt,
        "time_index": pd.DatetimeIndex(time_index),
    }


def get_pipe_endpoints(inp_path: str, pipe_id: str) -> Tuple[str, str]:
    wn = wntr.network.WaterNetworkModel(inp_path)
    if str(pipe_id) not in wn.pipe_name_list:
        raise KeyError(f"pipe_id={pipe_id} not found in inp pipe list")
    pipe = wn.get_link(str(pipe_id))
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
    if u is None or v is None:
        raise RuntimeError(f"Cannot resolve endpoints for pipe_id={pipe_id}")
    return str(u), str(v)


# -------------------------- pressure IO / metrics --------------------------

def read_observed_pressure_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"observed pressure CSV not found: {p}")
    df = pd.read_csv(p)
    if df.shape[1] < 2:
        raise ValueError(f"observed pressure CSV must contain datetime + sensors: {p}")
    ts = pd.to_datetime(df.iloc[:, 0], utc=False, errors="raise")
    vals = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    vals.index = pd.DatetimeIndex(ts)
    vals.columns = [str(c) for c in df.columns[1:]]
    return vals.astype(float)


def select_window_frame(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, name: str) -> pd.DataFrame:
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if end <= start:
        raise ValueError(f"Invalid window for {name}: {start} -> {end}")
    idx = pd.DatetimeIndex(df.index)
    mask = (idx >= start) & (idx < end)
    sub = df.loc[mask].copy()
    if sub.empty:
        # Fallback to inclusive end, helpful when duration is one exact sampling step.
        mask = (idx >= start) & (idx <= end)
        sub = df.loc[mask].copy()
    if sub.empty:
        raise ValueError(f"No samples found for {name} window: {start} -> {end}")
    return sub


def rolling_mean_frame(df: pd.DataFrame, rolling_steps: int, *, name: str) -> pd.DataFrame:
    rolling_steps = int(rolling_steps)
    if rolling_steps <= 0:
        raise ValueError(f"rolling_steps must be positive for {name}")
    if df.empty:
        raise ValueError(f"Cannot smooth empty frame: {name}")
    if len(df) < rolling_steps:
        raise ValueError(
            f"Not enough samples for rolling mean of {name}: n={len(df)}, "
            f"rolling_steps={rolling_steps}"
        )
    out = df.sort_index().rolling(window=rolling_steps, min_periods=rolling_steps).mean().dropna(how="all")
    if out.empty:
        raise ValueError(f"Rolling mean produced no samples for {name}")
    return out


def prepare_metric_frame(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    rolling_steps: int,
    name: str,
) -> pd.DataFrame:
    sub = select_window_frame(df, start, end, name=name)
    return rolling_mean_frame(sub, rolling_steps, name=name)


def _aligned_frames(
    obs_frame: pd.DataFrame,
    sim_s_frame: pd.DataFrame,
    sim_sb_frame: pd.DataFrame,
    sensor_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], pd.DatetimeIndex]:
    missing_obs = [s for s in sensor_ids if s not in obs_frame.columns]
    missing_s = [s for s in sensor_ids if s not in sim_s_frame.columns]
    missing_sb = [s for s in sensor_ids if s not in sim_sb_frame.columns]
    if missing_obs or missing_s or missing_sb:
        raise ValueError(f"Missing sensors for calibration: obs={missing_obs[:5]}, simS={missing_s[:5]}, simSB={missing_sb[:5]}")

    common_idx = pd.DatetimeIndex(obs_frame.index).intersection(pd.DatetimeIndex(sim_s_frame.index)).intersection(pd.DatetimeIndex(sim_sb_frame.index))
    common_idx = common_idx.sort_values()
    if len(common_idx) == 0:
        raise ValueError("No common timestamps after rolling smoothing; check calibration window and simulation time range")

    cols = list(sensor_ids)
    obs = obs_frame.loc[common_idx, cols].to_numpy(dtype=np.float64)
    sim_s = sim_s_frame.loc[common_idx, cols].to_numpy(dtype=np.float64)
    sim_sb = sim_sb_frame.loc[common_idx, cols].to_numpy(dtype=np.float64)
    finite = np.isfinite(obs) & np.isfinite(sim_s) & np.isfinite(sim_sb)
    if int(finite.sum()) <= 0:
        raise ValueError("No finite pressure values after alignment")
    return obs, sim_s, sim_sb, cols, common_idx


def rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x)))


def mae(x: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(x, dtype=np.float64))))


def cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) <= 0:
        return 0.0
    a = a[mask]
    b = b[mask]
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= eps or nb <= eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_metrics(
    *,
    obs_frame: pd.DataFrame,
    sim_s_frame: pd.DataFrame,
    sim_sb_frame: pd.DataFrame,
    sensor_ids: Sequence[str],
) -> Dict[str, float]:
    obs, sim_s, sim_sb, _cols, common_idx = _aligned_frames(obs_frame, sim_s_frame, sim_sb_frame, sensor_ids)
    finite = np.isfinite(obs) & np.isfinite(sim_s) & np.isfinite(sim_sb)

    residual_baseline = obs - sim_s
    residual_candidate = obs - sim_sb
    r_obs = obs - sim_s
    r_sim = sim_sb - sim_s
    delta = r_obs - r_sim

    residual_baseline_valid = residual_baseline[finite]
    residual_candidate_valid = residual_candidate[finite]
    delta_valid = delta[finite]

    drop_obs_mat = np.where(finite, np.maximum(-r_obs, 0.0), np.nan)
    drop_sim_mat = np.where(finite, np.maximum(-r_sim, 0.0), np.nan)
    drop_obs = np.nanmean(drop_obs_mat, axis=0)
    drop_sim = np.nanmean(drop_sim_mat, axis=0)
    valid_drop = np.isfinite(drop_obs) & np.isfinite(drop_sim)
    norm_obs = float(np.linalg.norm(drop_obs[valid_drop])) if np.any(valid_drop) else 0.0
    norm_sim = float(np.linalg.norm(drop_sim[valid_drop])) if np.any(valid_drop) else 0.0

    return {
        "baseline_abs_rmse": rmse(residual_baseline_valid),
        "baseline_abs_mae": mae(residual_baseline_valid),
        "candidate_abs_rmse": rmse(residual_candidate_valid),
        "candidate_abs_mae": mae(residual_candidate_valid),
        "abs_rmse_improvement": rmse(residual_baseline_valid) - rmse(residual_candidate_valid),
        "delta_rmse": rmse(delta_valid),
        "delta_mae": mae(delta_valid),
        "drop_cos": cosine(drop_obs, drop_sim),
        "mean_abs_obs_drop": float(np.nanmean(drop_obs)) if np.any(np.isfinite(drop_obs)) else 0.0,
        "mean_abs_sim_drop": float(np.nanmean(drop_sim)) if np.any(np.isfinite(drop_sim)) else 0.0,
        "norm_obs_drop": norm_obs,
        "norm_sim_drop": norm_sim,
        "norm_ratio": float(norm_sim / max(norm_obs, 1e-12)),
        "n_sensors_used": int(np.any(finite, axis=0).sum()),
        "n_time_used": int(len(common_idx)),
        "n_values_used": int(finite.sum()),
    }


def estimate_candidate_local_head(
    *,
    baseline_pressure_all: pd.DataFrame,
    inp_path: str,
    pipe_id: str,
    calib_window_start: pd.Timestamp,
    calib_window_end: pd.Timestamp,
    fallback_head_m: float,
    min_head_m: float,
) -> Dict[str, Any]:
    try:
        u, v = get_pipe_endpoints(inp_path, pipe_id)
    except Exception as e:
        return {
            "local_head_m": float(max(fallback_head_m, min_head_m)),
            "local_head_source": "fallback_endpoint_error",
            "endpoint_u": "",
            "endpoint_v": "",
            "warning": repr(e),
        }

    idx = pd.DatetimeIndex(baseline_pressure_all.index)
    mask = (idx >= pd.Timestamp(calib_window_start)) & (idx < pd.Timestamp(calib_window_end))
    sub = baseline_pressure_all.loc[mask]
    if sub.empty:
        mask = (idx >= pd.Timestamp(calib_window_start)) & (idx <= pd.Timestamp(calib_window_end))
        sub = baseline_pressure_all.loc[mask]

    endpoint_cols = [x for x in (u, v) if x in baseline_pressure_all.columns]
    if sub.empty or not endpoint_cols:
        return {
            "local_head_m": float(max(fallback_head_m, min_head_m)),
            "local_head_source": "fallback_missing_endpoint_pressure",
            "endpoint_u": u,
            "endpoint_v": v,
            "warning": "endpoint pressure missing or empty calibration window",
        }

    h = float(sub[endpoint_cols].mean(axis=1).mean())
    if not np.isfinite(h) or h <= min_head_m:
        return {
            "local_head_m": float(max(fallback_head_m, min_head_m)),
            "local_head_source": "fallback_invalid_local_head",
            "endpoint_u": u,
            "endpoint_v": v,
            "warning": f"invalid local head={h}",
        }
    return {
        "local_head_m": float(max(h, min_head_m)),
        "local_head_source": "candidate_endpoint_pressure_mean",
        "endpoint_u": u,
        "endpoint_v": v,
        "warning": "",
    }



# -------------------------- parallel grid simulation --------------------------

def run_grid_simulation_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run one S+B candidate simulation and return one grid-score row.

    This function is intentionally top-level so it can be used by
    ProcessPoolExecutor under multiprocessing spawn/fork modes.
    """
    cfg = SimConfig.from_yaml(str(task["config"]))
    try:
        cfg.simulation.warmup_days = int(task["warmup_days"])
    except Exception:
        pass
    try:
        cfg.meta.random_seed = int(task["seed"])
    except Exception:
        pass

    pipe_id = str(task["pipe_id"])
    rank = int(task["detector_rank"])
    grid_idx = int(task["grid_idx"])
    d = float(task["diameter_m"])
    scenario_id = str(task["scenario_id"])

    scen_sb = build_candidate_scenario(
        scenario_id=scenario_id,
        state_leaks=task["state_leaks"],
        candidate_pipe_id=pipe_id,
        candidate_diameter_m=d,
        candidate_discharge_coeff=float(task["candidate_discharge_coeff"]),
        event_datetime=pd.Timestamp(task["event_datetime"]),
        probe_start=pd.Timestamp(task["probe_start"]),
        probe_end=pd.Timestamp(task["probe_end"]),
    )
    sim_sb = run_pressure_simulation(
        base_cfg=cfg,
        scenario=scen_sb,
        scenario_seed=int(task["seed"]),
        ramp_update_minutes=int(task["ramp_update_minutes"]),
        ramp_shape=str(task["ramp_shape"]),
        default_discharge_coeff=float(task["default_discharge_coeff"]),
        sim_noise_mode=str(task["sim_noise_mode"]),
    )
    sim_sb_metric = prepare_metric_frame(
        sim_sb["sensors_gt"],
        pd.Timestamp(task["calib_window_start"]),
        pd.Timestamp(task["calib_window_end"]),
        rolling_steps=int(task["rolling_steps"]),
        name=f"sim_SB_{pipe_id}",
    )
    metrics = compute_metrics(
        obs_frame=task["obs_metric"],
        sim_s_frame=task["sim_s_metric"],
        sim_sb_frame=sim_sb_metric,
        sensor_ids=task["sensor_ids"],
    )
    return {
        "pipe_id": pipe_id,
        "detector_rank": rank,
        "detector_softmax": float(task["detector_softmax"]),
        "grid_idx": grid_idx,
        "diameter_scale": float(task["diameter_scale"]),
        "diameter_m": d,
        "area_m2": diameter_to_area_m2(d),
        "initial_diameter_m": float(task["initial_diameter_m"]),
        "initial_area_m2": float(task["initial_area_m2"]),
        "local_head_m": float(task["local_head_m"]),
        "local_head_source": str(task.get("local_head_source", "")),
        "endpoint_u": str(task.get("endpoint_u", "")),
        "endpoint_v": str(task.get("endpoint_v", "")),
        "head_warning": str(task.get("head_warning", "")),
        **metrics,
    }


def execute_grid_tasks(tasks: List[Dict[str, Any]], *, num_workers: int) -> List[Dict[str, Any]]:
    total = len(tasks)
    if total == 0:
        return []

    rows: List[Dict[str, Any]] = []
    num_workers = int(num_workers)
    if num_workers <= 1:
        print(f"[GRID] running {total} grid simulations serially", flush=True)
        for i, task in enumerate(tasks, start=1):
            row = run_grid_simulation_task(task)
            rows.append(row)
            print(
                f"[GRID] done {i}/{total} rank={row['detector_rank']} pipe={row['pipe_id']} "
                f"grid={row['grid_idx']} rmse={row['candidate_abs_rmse']:.6f}",
                flush=True,
            )
        return rows

    worker_count = min(num_workers, total)
    print(f"[GRID] running {total} grid simulations with num_workers={worker_count}", flush=True)
    with ProcessPoolExecutor(max_workers=worker_count) as ex:
        future_to_task = {ex.submit(run_grid_simulation_task, task): task for task in tasks}
        for i, fut in enumerate(as_completed(future_to_task), start=1):
            task = future_to_task[fut]
            try:
                row = fut.result()
            except Exception as e:
                raise RuntimeError(
                    f"Grid simulation failed for pipe={task.get('pipe_id')} "
                    f"rank={task.get('detector_rank')} grid={task.get('grid_idx')} "
                    f"diameter={task.get('diameter_m')}: {e}"
                ) from e
            rows.append(row)
            print(
                f"[GRID] done {i}/{total} rank={row['detector_rank']} pipe={row['pipe_id']} "
                f"grid={row['grid_idx']} rmse={row['candidate_abs_rmse']:.6f}",
                flush=True,
            )
    return rows


# -------------------------- selection / output state --------------------------

def select_best_candidate(best_rows: List[Dict[str, Any]], *, tie_rel_tol: float) -> Tuple[Dict[str, Any], str]:
    if not best_rows:
        raise ValueError("No candidate rows to select from")
    rows = sorted(best_rows, key=lambda r: float(r["candidate_abs_rmse"]))
    best_rmse = float(rows[0]["candidate_abs_rmse"])
    eligible = [r for r in rows if float(r["candidate_abs_rmse"]) <= best_rmse * (1.0 + float(tie_rel_tol))]
    if len(eligible) == 1:
        return eligible[0], "unique_lowest_candidate_abs_rmse"

    # Transparent tie-break: drop pattern first, then magnitude closeness, then detector prior.
    def tie_key(r: Dict[str, Any]) -> Tuple[float, float, float, float]:
        nr = float(r.get("norm_ratio", 0.0))
        norm_closeness = -abs(math.log(max(nr, 1e-12)))
        return (
            float(r.get("drop_cos", 0.0)),
            norm_closeness,
            float(r.get("detector_softmax", 0.0)),
            -float(r.get("detector_rank", 10**9)),
        )

    chosen = sorted(eligible, key=tie_key, reverse=True)[0]
    return chosen, f"rmse_within_{tie_rel_tol:.3f}_tie_break_by_drop_cos_norm_ratio_softmax"


def append_calibrated_event(
    *,
    state: Dict[str, Any],
    detector_event: Dict[str, Any],
    selected: Dict[str, Any],
    output_state_id: Optional[str],
    candidate_scores_csv: str,
    calib_window_start: pd.Timestamp,
    calib_window_end: pd.Timestamp,
    selection_reason: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    out = copy.deepcopy(state)
    old_state_id = str(out.get("state_id", "state"))
    pipe_id = str(selected["pipe_id"])
    if output_state_id:
        state_id = str(output_state_id)
    else:
        state_id = sanitize_id(f"{old_state_id}_plus_{pipe_id}") or "calibrated_state"

    leak_d = float(selected["best_diameter_m"])
    leak_area = diameter_to_area_m2(leak_d)
    new_leak = {
        "pipe_id": pipe_id,
        "event_type": "abrupt",
        "event_datetime": str(pd.Timestamp(detector_event["event_datetime"])),
        "severity": float(detector_event["target_flow_m3h"]),
        "severity_unit": "m3_per_h",
        "target_flow_m3h": float(detector_event["target_flow_m3h"]),
        "leak_area_m2": float(leak_area),
        "leak_diameter_m": float(leak_d),
        "discharge_coeff": float(detector_event.get("discharge_coeff", args.default_discharge_coeff)),
        "resolved": True,
        "source": "calibrated_new_leak",
        "resolve_method": "topk_pressure_grid_search",
        "detector_rank": int(selected.get("detector_rank", 0)),
        "detector_softmax": float(selected.get("detector_softmax", 0.0)),
        "calibration": {
            "method": "topk_pressure_grid_search",
            "selection_reason": selection_reason,
            "candidate_scores_csv": str(candidate_scores_csv),
            "calib_window_start": str(calib_window_start),
            "calib_window_end": str(calib_window_end),
            "calib_offset": str(args.calib_offset),
            "calib_window_mode": str(args.calib_window_mode),
            "calib_duration": str(args.calib_duration),
            "calib_ratio": float(args.calib_ratio),
            "rolling_steps": int(args.rolling_steps),
            "sim_noise_mode": str(args.sim_noise_mode),
            "num_workers": int(args.num_workers),
            "target_flow_m3h": float(detector_event["target_flow_m3h"]),
            "local_head_m": float(selected.get("local_head_m", 0.0)),
            "local_head_source": str(selected.get("local_head_source", "")),
            "initial_diameter_m": float(selected.get("initial_diameter_m", 0.0)),
            "diameter_scale_min": float(args.diameter_scale_min),
            "diameter_scale_max": float(args.diameter_scale_max),
            "num_diameter_grid": int(args.num_diameter_grid),
            "candidate_abs_rmse": float(selected.get("candidate_abs_rmse", 0.0)),
            "baseline_abs_rmse": float(selected.get("baseline_abs_rmse", 0.0)),
            "abs_rmse_improvement": float(selected.get("abs_rmse_improvement", 0.0)),
            "drop_cos": float(selected.get("drop_cos", 0.0)),
            "norm_ratio": float(selected.get("norm_ratio", 0.0)),
            "seed": int(args.seed),
        },
    }

    leaks = list(out.get("known_leaks", []) or [])
    leaks.append(new_leak)
    out["state_id"] = state_id
    out["known_leaks"] = leaks
    out.setdefault("history", [])
    if isinstance(out["history"], list):
        out["history"].append({
            "action": "append_calibrated_leak",
            "pipe_id": pipe_id,
            "event_datetime": str(pd.Timestamp(detector_event["event_datetime"])),
            "target_flow_m3h": float(detector_event["target_flow_m3h"]),
            "leak_area_m2": float(leak_area),
            "leak_diameter_m": float(leak_d),
            "detector_rank": int(selected.get("detector_rank", 0)),
            "detector_softmax": float(selected.get("detector_softmax", 0.0)),
            "candidate_abs_rmse": float(selected.get("candidate_abs_rmse", 0.0)),
            "drop_cos": float(selected.get("drop_cos", 0.0)),
            "timestamp": pd.Timestamp.now().isoformat(),
        })
    return out


# -------------------------- main calibration --------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate a new leak state from Detector Top-K candidates and post-event observed pressure.")
    ap.add_argument("--config", type=str, required=True, help="simulation config YAML")
    ap.add_argument("--state_json", type=str, default=None, help="current resolved known state JSON; omitted means empty state")
    ap.add_argument("--detector_event_json", type=str, required=True, help="Detector event JSON with event_datetime, target_flow_m3h, candidates")
    ap.add_argument("--observed_pressure_csv", type=str, required=True, help="observed pressure CSV, same style as sensors.csv")
    ap.add_argument("--output_json", type=str, required=True, help="output calibrated known state JSON")
    ap.add_argument("--output_state_id", type=str, default=None, help="optional explicit state_id for output")
    ap.add_argument("--candidate_scores_csv", type=str, required=True, help="output candidate-level score CSV")
    ap.add_argument("--grid_scores_csv", type=str, default=None, help="optional output grid-level score CSV")
    ap.add_argument("--trace_json", type=str, default=None, help="optional output trace/meta JSON")
    ap.add_argument("--work_dir", type=str, default="data/temp/known_state_calibration", help="work dir for future extensions / trace files")
    ap.add_argument("--overwrite", action="store_true", default=False)

    # time configuration
    ap.add_argument("--probe_pre", type=str, default="3h", help="probe starts probe_pre before event_datetime")
    ap.add_argument("--calib_offset", type=str, default="30min", help="offset after event_datetime to start calibration")
    ap.add_argument("--calib_window_mode", type=str, default="duration", choices=["duration", "ratio"], help="how to choose calibration window after calib_offset")
    ap.add_argument("--calib_duration", type=str, default="60min", help="duration-mode calibration window length")
    ap.add_argument("--calib_ratio", type=float, default=0.5, help="ratio-mode fraction of available post-offset observed time to use")
    ap.add_argument("--rolling_steps", type=int, default=3, help="number of adjacent samples used by rolling mean before metric computation")
    ap.add_argument("--warmup_days", type=int, default=0, help="override cfg.simulation.warmup_days; default 0 for short probes")

    # diameter initialization / grid search
    ap.add_argument("--default_discharge_coeff", type=float, default=0.75)
    ap.add_argument("--severity_ref_head_m", type=float, default=40.0, help="fallback pressure head for diameter initialization")
    ap.add_argument("--min_head_m", type=float, default=1.0)
    ap.add_argument("--diameter_scale_min", type=float, default=0.5)
    ap.add_argument("--diameter_scale_max", type=float, default=1.5)
    ap.add_argument("--num_diameter_grid", type=int, default=11)
    ap.add_argument("--selection_tie_rel_tol", type=float, default=0.05, help="relative RMSE tolerance for drop_cos tie-break")

    # simulator options
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sim_noise_mode", type=str, default="deterministic", choices=["deterministic", "config_noise"], help="deterministic disables random structure/demand noise; config_noise follows config noise switches")
    ap.add_argument("--num_workers", type=int, default=1, help="number of worker processes for candidate grid simulations; 1 means serial execution")
    ap.add_argument("--ramp_update_minutes", type=int, default=15)
    ap.add_argument("--ramp_shape", type=str, default="quadratic", choices=["linear", "quadratic"])
    ap.add_argument("--allow_duplicate_pipe", action="store_true", default=False)
    args = ap.parse_args()

    if int(args.num_diameter_grid) <= 0:
        raise ValueError("--num_diameter_grid must be positive")
    if float(args.diameter_scale_min) <= 0 or float(args.diameter_scale_max) <= 0:
        raise ValueError("diameter scale bounds must be positive")
    if float(args.diameter_scale_max) < float(args.diameter_scale_min):
        raise ValueError("diameter_scale_max must be >= diameter_scale_min")

    t0 = time.time()
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)

    cfg = SimConfig.from_yaml(args.config)
    try:
        cfg.simulation.warmup_days = int(args.warmup_days)
    except Exception:
        print("[WARN] cfg.simulation.warmup_days is not settable; set it in yaml if needed.")
    try:
        cfg.meta.random_seed = int(args.seed)
    except Exception:
        pass

    state = load_and_validate_state(args.state_json, default_discharge_coeff=float(args.default_discharge_coeff))
    event = parse_detector_event(args.detector_event_json, default_discharge_coeff=float(args.default_discharge_coeff))
    known_pipe_ids = [str(x["pipe_id"]) for x in state.get("known_leaks", [])]
    known_pipe_set = set(known_pipe_ids)
    if not bool(args.allow_duplicate_pipe):
        before_n = len(event["candidates"])
        remains = [c for c in event["candidates"] if str(c["pipe_id"]) not in known_pipe_set]
        removed_n = before_n - len(remains)
        if removed_n > 0:
            removed_pipes = [str(c["pipe_id"]) for c in event["candidates"] if str(c["pipe_id"]) in known_pipe_set]
            print(f"[WARN] Detector candidates include {removed_n} already-known pipe(s); removed: {removed_pipes[:10]}")
        event["candidates"] = remains
        if len(event["candidates"]) == 0:
            raise ValueError("detector_event_json.candidates is empty after removing known pipes.")

    event_dt = pd.Timestamp(event["event_datetime"])
    probe_pre = parse_duration(args.probe_pre)
    calib_offset = parse_duration(args.calib_offset)
    calib_duration = parse_duration(args.calib_duration)
    if probe_pre < pd.Timedelta(0):
        raise ValueError("probe_pre must be >=0")
    if calib_offset < pd.Timedelta(0):
        raise ValueError("calib_offset must be >=0")
    if str(args.calib_window_mode).lower() == "duration" and calib_duration <= pd.Timedelta(0):
        raise ValueError("calib_duration must be >0 when calib_window_mode='duration'")
    if str(args.calib_window_mode).lower() == "ratio" and not (0.0 < float(args.calib_ratio) <= 1.0):
        raise ValueError("calib_ratio must be in (0, 1] when calib_window_mode='ratio'")
    if int(args.rolling_steps) <= 0:
        raise ValueError("rolling_steps must be >0")
    if int(args.num_workers) <= 0:
        raise ValueError("num_workers must be >0")

    probe_start = event_dt - probe_pre

    observed_df = read_observed_pressure_csv(args.observed_pressure_csv)
    sensor_ids = [str(c) for c in observed_df.columns]
    calib_window_start = event_dt + calib_offset
    obs_available = observed_df.loc[pd.DatetimeIndex(observed_df.index) >= calib_window_start]
    if obs_available.empty:
        raise ValueError(f"No observed samples at or after calibration start: {calib_window_start}")
    if str(args.calib_window_mode).lower() == "duration":
        calib_window_end = calib_window_start + calib_duration
    else:
        obs_available = obs_available.sort_index()
        n_available = int(len(obs_available))
        n_use = max(1, int(math.ceil(n_available * float(args.calib_ratio))))
        n_use = min(n_use, n_available)
        # Use the first n_use available observed samples after calib_offset. Add 1ns so
        # select_window_frame's half-open [start, end) interval includes the last selected timestamp.
        calib_window_end = pd.Timestamp(obs_available.index[n_use - 1]) + pd.Timedelta(nanoseconds=1)
    probe_end = calib_window_end

    obs_metric = prepare_metric_frame(
        observed_df,
        calib_window_start,
        calib_window_end,
        rolling_steps=int(args.rolling_steps),
        name="observed_pressure",
    )

    print(f"[INFO] state_id={state.get('state_id', 'state')} known_leaks={len(state.get('known_leaks', []))}")
    print(f"[INFO] event_datetime={event_dt} target_flow_m3h={event['target_flow_m3h']:.6f}")
    print(f"[INFO] candidates={len(event['candidates'])} sensor_count={len(sensor_ids)}")
    print(f"[INFO] probe range: {probe_start} -> {probe_end}")
    print(f"[INFO] calibration pressure window: {calib_window_start} -> {calib_window_end} mode={args.calib_window_mode}")
    print(f"[INFO] rolling_steps={args.rolling_steps} sim_noise_mode={args.sim_noise_mode} num_workers={args.num_workers}")

    # Baseline known-state simulation S.
    scen_s = build_known_state_scenario(
        scenario_id=f"calib_baseline_{sanitize_id(str(state.get('state_id', 'state')))}",
        state_leaks=state.get("known_leaks", []),
        probe_start=probe_start,
        probe_end=probe_end,
    )
    sim_s = run_pressure_simulation(
        base_cfg=cfg,
        scenario=scen_s,
        scenario_seed=int(args.seed),
        ramp_update_minutes=int(args.ramp_update_minutes),
        ramp_shape=str(args.ramp_shape),
        default_discharge_coeff=float(args.default_discharge_coeff),
        sim_noise_mode=str(args.sim_noise_mode),
    )
    sim_s_metric = prepare_metric_frame(
        sim_s["sensors_gt"],
        calib_window_start,
        calib_window_end,
        rolling_steps=int(args.rolling_steps),
        name="sim_S_sensors",
    )

    scales = np.linspace(float(args.diameter_scale_min), float(args.diameter_scale_max), int(args.num_diameter_grid))
    candidate_best_rows: List[Dict[str, Any]] = []
    grid_rows: List[Dict[str, Any]] = []
    grid_tasks: List[Dict[str, Any]] = []

    print(
        f"[GRID] preparing tasks for {len(event['candidates'])} candidate pipes × "
        f"{len(scales)} diameter scales = {len(event['candidates']) * len(scales)} simulations",
        flush=True,
    )
    for cand_idx, cand in enumerate(event["candidates"], start=1):
        pipe_id = str(cand["pipe_id"])
        rank = int(cand.get("rank", cand_idx))
        softmax = float(cand.get("softmax", 0.0))

        head_info = estimate_candidate_local_head(
            baseline_pressure_all=sim_s["pressure_all"],
            inp_path=str(cfg.paths.inp_path),
            pipe_id=pipe_id,
            calib_window_start=calib_window_start,
            calib_window_end=calib_window_end,
            fallback_head_m=float(args.severity_ref_head_m),
            min_head_m=float(args.min_head_m),
        )
        if head_info["warning"]:
            print(f"[WARN] {head_info['warning']} for pipe {pipe_id}. Falling back to head_m.")
        local_head = float(head_info["local_head_m"])
        area0 = initial_area_from_target_flow(
            float(event["target_flow_m3h"]),
            ref_head_m=local_head,
            discharge_coeff=float(event.get("discharge_coeff", args.default_discharge_coeff)),
            min_head_m=float(args.min_head_m),
        )
        d0 = area_to_diameter_m(area0)

        print(
            f"[CAND] {cand_idx}/{len(event['candidates'])} rank={rank} pipe={pipe_id} "
            f"softmax={softmax:.6f} local_head={local_head:.3f} d0={d0:.6e}",
            flush=True,
        )

        for grid_idx, scale in enumerate(scales, start=1):
            d = float(d0 * float(scale))
            scenario_id = f"calib_rank{rank:02d}_{sanitize_id(pipe_id)}_g{grid_idx:02d}_d{d:.6e}"
            grid_tasks.append({
                "config": str(args.config),
                "warmup_days": int(args.warmup_days),
                "state_leaks": state.get("known_leaks", []),
                "pipe_id": pipe_id,
                "detector_rank": rank,
                "detector_softmax": softmax,
                "grid_idx": int(grid_idx),
                "diameter_scale": float(scale),
                "diameter_m": d,
                "initial_diameter_m": float(d0),
                "initial_area_m2": float(area0),
                "local_head_m": local_head,
                "local_head_source": str(head_info.get("local_head_source", "")),
                "endpoint_u": str(head_info.get("endpoint_u", "")),
                "endpoint_v": str(head_info.get("endpoint_v", "")),
                "head_warning": str(head_info.get("warning", "")),
                "candidate_discharge_coeff": float(event.get("discharge_coeff", args.default_discharge_coeff)),
                "event_datetime": str(event_dt),
                "probe_start": str(probe_start),
                "probe_end": str(probe_end),
                "calib_window_start": str(calib_window_start),
                "calib_window_end": str(calib_window_end),
                "rolling_steps": int(args.rolling_steps),
                "seed": int(args.seed),
                "ramp_update_minutes": int(args.ramp_update_minutes),
                "ramp_shape": str(args.ramp_shape),
                "default_discharge_coeff": float(args.default_discharge_coeff),
                "sim_noise_mode": str(args.sim_noise_mode),
                "obs_metric": obs_metric,
                "sim_s_metric": sim_s_metric,
                "sensor_ids": sensor_ids,
                "scenario_id": scenario_id,
            })

    grid_rows = execute_grid_tasks(grid_tasks, num_workers=int(args.num_workers))

    by_pipe: Dict[str, List[Dict[str, Any]]] = {}
    for row in grid_rows:
        by_pipe.setdefault(str(row["pipe_id"]), []).append(row)

    for cand_idx, cand in enumerate(event["candidates"], start=1):
        pipe_id = str(cand["pipe_id"])
        rows_for_pipe = by_pipe.get(pipe_id, [])
        if not rows_for_pipe:
            raise RuntimeError(f"No grid results for candidate pipe={pipe_id}")
        best_row = min(rows_for_pipe, key=lambda r: float(r["candidate_abs_rmse"]))
        best_row = dict(best_row)
        best_row["best_diameter_m"] = float(best_row["diameter_m"])
        best_row["best_area_m2"] = float(best_row["area_m2"])
        candidate_best_rows.append(best_row)
        print(
            f"[BEST] {cand_idx}/{len(event['candidates'])} pipe={pipe_id} "
            f"d={best_row['best_diameter_m']:.6e} rmse={best_row['candidate_abs_rmse']:.6f} "
            f"drop_cos={best_row['drop_cos']:.4f} norm_ratio={best_row['norm_ratio']:.4f}",
            flush=True,
        )

    selected, selection_reason = select_best_candidate(candidate_best_rows, tie_rel_tol=float(args.selection_tie_rel_tol))

    # Add accepted flag and write CSVs.
    for r in candidate_best_rows:
        r["accepted"] = bool(str(r["pipe_id"]) == str(selected["pipe_id"]) and float(r["best_diameter_m"]) == float(selected["best_diameter_m"]))
    cand_df = pd.DataFrame(candidate_best_rows).sort_values(["candidate_abs_rmse", "detector_rank"])
    out_csv = Path(args.candidate_scores_csv)
    if out_csv.exists() and not bool(args.overwrite):
        raise FileExistsError(f"candidate_scores_csv exists: {out_csv}. Use --overwrite.")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cand_df.to_csv(out_csv, index=False)

    if args.grid_scores_csv:
        grid_df = pd.DataFrame(grid_rows).sort_values(["detector_rank", "diameter_scale"])
        grid_csv = Path(args.grid_scores_csv)
        if grid_csv.exists() and not bool(args.overwrite):
            raise FileExistsError(f"grid_scores_csv exists: {grid_csv}. Use --overwrite.")
        grid_csv.parent.mkdir(parents=True, exist_ok=True)
        grid_df.to_csv(grid_csv, index=False)

    next_state = append_calibrated_event(
        state=state,
        detector_event=event,
        selected=selected,
        output_state_id=args.output_state_id,
        candidate_scores_csv=str(out_csv),
        calib_window_start=calib_window_start,
        calib_window_end=calib_window_end,
        selection_reason=selection_reason,
        args=args,
    )
    save_json(args.output_json, next_state, overwrite=bool(args.overwrite))

    if args.trace_json:
        trace = {
            "input_state_id": state.get("state_id", "state"),
            "output_state_id": next_state.get("state_id", "state"),
            "detector_event": event,
            "selection_reason": selection_reason,
            "selected": selected,
            "probe": {
                "probe_start": str(probe_start),
                "probe_end": str(probe_end),
                "calib_window_start": str(calib_window_start),
                "calib_window_end": str(calib_window_end),
                "calib_window_mode": str(args.calib_window_mode),
                "rolling_steps": int(args.rolling_steps),
                "sim_noise_mode": str(args.sim_noise_mode),
                "num_workers": int(args.num_workers),
            },
            "args": vars(args),
        }
        save_json(args.trace_json, trace, overwrite=bool(args.overwrite))

    dt = time.time() - t0
    print("[DONE]")
    print(f"  output_json: {args.output_json}")
    print(f"  candidate_scores_csv: {args.candidate_scores_csv}")
    if args.grid_scores_csv:
        print(f"  grid_scores_csv: {args.grid_scores_csv}")
    print(f"  selected_pipe_id: {selected['pipe_id']}")
    print(f"  selected_rank: {int(selected['detector_rank'])}")
    print(f"  selected_softmax: {float(selected['detector_softmax']):.6f}")
    print(f"  leak_diameter_m: {float(selected['best_diameter_m']):.8e}")
    print(f"  candidate_abs_rmse: {float(selected['candidate_abs_rmse']):.6f}")
    print(f"  baseline_abs_rmse: {float(selected['baseline_abs_rmse']):.6f}")
    print(f"  abs_rmse_improvement: {float(selected['abs_rmse_improvement']):.6f}")
    print(f"  drop_cos: {float(selected['drop_cos']):.6f}")
    print(f"  norm_ratio: {float(selected['norm_ratio']):.6f}")
    print(f"  selection_reason: {selection_reason}")
    print(f"  elapsed: {dt:.1f}s")


if __name__ == "__main__":
    main()
