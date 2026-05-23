"""
resolve_leak_state.py

用途：
- 给定当前已解析的 known leak state（S_resolved）和 detector 新发现的一条泄漏事件；
- 在固定已有泄漏面积的前提下，只对新增泄漏做 probe-bisection 面积反求；
- 输出新的 resolved state JSON，供后续 predictor_generation.py / EPANET-assisted adaptation 使用。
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
from typing import Any, Dict, List, Optional, Tuple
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


def ensure_removed(path: Path) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def load_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root must be an object: {p}")
    return obj


def save_json(path: str | Path, obj: Dict[str, Any], *, overwrite: bool = False) -> None:
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {p}. Use --overwrite to replace it.")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clone_cfg(cfg: SimConfig) -> SimConfig:
    """兼容 pydantic v1/v2 或普通对象的深拷贝。"""
    if hasattr(cfg, "model_copy"):
        return cfg.model_copy(deep=True)
    if hasattr(cfg, "copy"):
        try:
            return cfg.copy(deep=True)
        except TypeError:
            pass
    return copy.deepcopy(cfg)


def area_to_diameter_m(area_m2: float) -> float:
    area_m2 = float(area_m2)
    if area_m2 < 0:
        raise ValueError("leak_area_m2 must be non-negative")
    return math.sqrt(4.0 * area_m2 / math.pi)


def diameter_to_area_m2(diameter_m: float) -> float:
    diameter_m = float(diameter_m)
    if diameter_m < 0:
        raise ValueError("leak_diameter_m must be non-negative")
    return math.pi * (diameter_m / 2.0) ** 2


def initial_area_from_target_flow(
    target_flow_m3h: float,
    *,
    ref_head_m: float,
    discharge_coeff: float,
    gravity: float = 9.80665,
    min_head_m: float = 1.0,
) -> float:
    """用固定参考压力公式给 bisection 初值，仅用于 bracket 初始化。"""
    q_m3s = float(target_flow_m3h) / 3600.0
    h = max(float(ref_head_m), float(min_head_m))
    cd = float(discharge_coeff)
    if q_m3s <= 0:
        raise ValueError("target_flow_m3h must be positive")
    if cd <= 0:
        raise ValueError("discharge_coeff must be positive")
    area = q_m3s / (cd * math.sqrt(2.0 * gravity * h))
    return max(float(area), 1e-12)


def normalize_unit(unit: Optional[str]) -> str:
    if unit is None:
        return "m3_per_h"
    u = str(unit).strip().lower().replace("/", "_per_").replace("^", "")
    u = u.replace(" ", "")
    aliases = {
        "m3_per_h": "m3_per_h",
        "m3h": "m3_per_h",
        "m3_per_hour": "m3_per_h",
        "m3hour": "m3_per_h",
        "m3/h": "m3_per_h",
        "cms": "m3_per_s",
        "m3_per_s": "m3_per_s",
    }
    return aliases.get(u, u)


# -------------------------- state/event parsing --------------------------

def normalize_resolved_leak(leak: Dict[str, Any], idx: int, default_discharge_coeff: float) -> Dict[str, Any]:
    """检查并补齐已有 known leak 的 leak_area_m2 / leak_diameter_m。"""
    if not isinstance(leak, dict):
        raise ValueError(f"known_leaks[{idx}] must be an object")
    if "pipe_id" not in leak:
        raise ValueError(f"known_leaks[{idx}] missing pipe_id")

    out = dict(leak)
    pipe_id = str(out["pipe_id"])
    diameter = out.get("leak_diameter_m", out.get("diameter_m", None))
    area = out.get("leak_area_m2", out.get("area_m2", None))
    if diameter is None and area is None:
        raise ValueError(f"known leak pipe_id={pipe_id} is not resolved: requires leak_diameter_m or leak_area_m2. ")

    if diameter is None:
        area = float(area)
        diameter = area_to_diameter_m(area)
    elif area is None:
        diameter = float(diameter)
        area = diameter_to_area_m2(diameter)
    else:
        diameter = float(diameter)
        area = float(area)
        # 保持 diameter 优先，但检查是否严重不一致
        area_from_d = diameter_to_area_m2(diameter)
        if area > 0 and abs(area_from_d - area) / max(area, 1e-12) > 0.05:
            print(f"[WARN] known leak pipe_id={pipe_id}: leak_area_m2 and leak_diameter_m differ by > 5%; using leak_diameter_m.")
            area = area_from_d

    out["pipe_id"] = pipe_id
    out["leak_area_m2"] = float(area)
    out["leak_diameter_m"] = float(diameter)
    out["discharge_coeff"] = None if out.get("discharge_coeff") is None else float(out.get("discharge_coeff"))
    if out["discharge_coeff"] is None:
        out["discharge_coeff"] = float(default_discharge_coeff)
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


def parse_new_event(event_json_path: str, *, default_discharge_coeff: float) -> Dict[str, Any]:
    event = load_json(event_json_path)
    if "pipe_id" not in event:
        raise ValueError("new_event_json missing pipe_id")
    if "event_datetime" not in event:
        raise ValueError("new_event_json missing event_datetime")

    severity = event.get("severity", event.get("target_flow_m3h", event.get("flow_m3h", None)))
    if severity is None:
        raise ValueError("new_event_json requires severity, target_flow_m3h, or flow_m3h")

    unit = normalize_unit(event.get("severity_unit", event.get("flow_unit", "m3_per_h")))
    if unit != "m3_per_h":
        raise ValueError(f"Only severity_unit=m3_per_h is supported in v1, got {unit!r}")

    event_type = str(event.get("event_type", event.get("type", "abrupt"))).lower().strip()
    if event_type != "abrupt":
        raise ValueError(f"Only abrupt new events are supported in v1, got event_type={event_type!r}")

    out = dict(event)
    out["pipe_id"] = str(out["pipe_id"])
    out["severity"] = float(severity)
    out["severity_unit"] = "m3_per_h"
    out["target_flow_m3h"] = float(severity)
    out["event_datetime"] = str(pd.Timestamp(out["event_datetime"]))
    out["event_type"] = "abrupt"
    out["discharge_coeff"] = float(out.get("discharge_coeff", default_discharge_coeff))
    return out


# -------------------------- scenario/probe construction --------------------------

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


def build_probe_scenario(
    *,
    scenario_id: str,
    state_leaks: List[Dict[str, Any]],
    new_event: Dict[str, Any],
    candidate_area_m2: float,
    probe_start: pd.Timestamp,
    probe_end: pd.Timestamp,
) -> LeakScenario:
    if probe_end <= probe_start:
        raise ValueError("probe_end must be after probe_start")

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

    event_dt = pd.Timestamp(new_event["event_datetime"])
    if not (probe_start <= event_dt < probe_end):
        raise ValueError("event_datetime must be within [probe_start, probe_end)")

    new_diameter = area_to_diameter_m(float(candidate_area_m2))
    records.append(
        LeakRecord(
            leak_id="new",
            pipe_id=str(new_event["pipe_id"]),
            leak_type="abrupt",
            start_datetime=event_dt,
            peak_datetime=None,
            end_datetime=probe_end,
            leak_diameter_m=float(new_diameter),
            discharge_coeff=float(new_event.get("discharge_coeff")) if new_event.get("discharge_coeff") is not None else None,
        )
    )

    duration_seconds = int(round((probe_end - probe_start).total_seconds()))
    return LeakScenario(
        scenario_id=sanitize_id(scenario_id),
        start_datetime=probe_start,
        duration_seconds=duration_seconds,
        leak_records=records,
    )


def read_probe_flow_m3h(
    leak_flow_csv: str | Path,
    *,
    pipe_id: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> Tuple[float, int]:
    df = pd.read_csv(leak_flow_csv, index_col=0, parse_dates=True)
    if pipe_id not in df.columns:
        raise RuntimeError(f"pipe_id={pipe_id} not found in leak_flow_m3h.csv columns={list(df.columns)}")
    vals = df[str(pipe_id)].astype(float)
    mask = (vals.index >= pd.Timestamp(window_start)) & (vals.index <= pd.Timestamp(window_end))
    sub = vals.loc[mask].dropna()
    if len(sub) == 0:
        raise RuntimeError(
            f"No leak-flow samples found for calibration window: {window_start} ~ {window_end}. "
            "Check event_post / calib_window settings and timestep."
        )
    return float(sub.mean()), int(len(sub))


def run_probe_flow(
    *,
    base_cfg: SimConfig,
    work_dir: Path,
    scenario: LeakScenario,
    scenario_seed: int,
    pipe_id: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    ramp_update_minutes: int,
    ramp_shape: str,
    default_discharge_coeff: float,
    keep_probe_dirs: bool,
) -> Dict[str, Any]:
    np.random.seed(int(scenario_seed))
    random.seed(int(scenario_seed))

    cfg = clone_cfg(base_cfg)
    cfg.paths.output_dir = str(work_dir)
    try:
        cfg.meta.random_seed = int(scenario_seed)
    except Exception:
        pass

    ex = LeakSimExecutor(cfg)
    res = ex.run_scenario(
        scenario,
        ramp_update_minutes=int(ramp_update_minutes),
        ramp_shape=str(ramp_shape),
        default_discharge_coeff=float(default_discharge_coeff),
    )
    flow_mean, n_samples = read_probe_flow_m3h(
        res["leak_path"],
        pipe_id=pipe_id,
        window_start=window_start,
        window_end=window_end,
    )

    if not keep_probe_dirs:
        try:
            ensure_removed(Path(res["scenario_dir"]))
        except Exception as e:
            print(f"[WARN] failed to remove probe dir {res.get('scenario_dir')}: {e}")

    return {
        "flow_m3h": float(flow_mean),
        "n_samples": int(n_samples),
        "scenario_dir": res.get("scenario_dir"),
        "leak_flow_m3h_csv": res.get("leak_path"),
    }


# -------------------------- calibration --------------------------

def calibrate_area_bisection(
    *,
    base_cfg: SimConfig,
    work_dir: Path,
    state_leaks: List[Dict[str, Any]],
    new_event: Dict[str, Any],
    probe_start: pd.Timestamp,
    probe_end: pd.Timestamp,
    calib_window_start: pd.Timestamp,
    calib_window_end: pd.Timestamp,
    scenario_seed: int,
    initial_area_m2: float,
    target_abs_tol_m3h: float,
    target_rel_tol: float,
    max_iter: int,
    max_bracket_expand: int,
    max_area_m2: float,
    ramp_update_minutes: int,
    ramp_shape: str,
    default_discharge_coeff: float,
    keep_probe_dirs: bool,
) -> Dict[str, Any]:
    target = float(new_event["target_flow_m3h"])
    pipe_id = str(new_event["pipe_id"])
    if target <= 0:
        raise ValueError("target_flow_m3h must be positive")

    work_dir.mkdir(parents=True, exist_ok=True)
    trace: List[Dict[str, Any]] = []

    def probe(area_m2: float, tag: str, iter_idx: int) -> float:
        area_m2 = float(area_m2)
        scenario_id = sanitize_id(f"probe_{tag}_{iter_idx:03d}_area_{area_m2:.6e}")
        scen = build_probe_scenario(
            scenario_id=scenario_id,
            state_leaks=state_leaks,
            new_event=new_event,
            candidate_area_m2=area_m2,
            probe_start=probe_start,
            probe_end=probe_end,
        )
        info = run_probe_flow(
            base_cfg=base_cfg,
            work_dir=work_dir,
            scenario=scen,
            scenario_seed=scenario_seed,
            pipe_id=pipe_id,
            window_start=calib_window_start,
            window_end=calib_window_end,
            ramp_update_minutes=ramp_update_minutes,
            ramp_shape=ramp_shape,
            default_discharge_coeff=default_discharge_coeff,
            keep_probe_dirs=keep_probe_dirs,
        )
        flow = float(info["flow_m3h"])
        err = flow - target
        trace.append({
            "tag": tag,
            "iter": int(iter_idx),
            "area_m2": float(area_m2),
            "diameter_m": float(area_to_diameter_m(area_m2)),
            "flow_m3h": flow,
            "error_m3h": float(err),
            "abs_error_m3h": float(abs(err)),
            "rel_error": float(abs(err) / max(abs(target), 1e-12)),
            "n_samples": int(info["n_samples"]),
            "scenario_dir": info.get("scenario_dir") if keep_probe_dirs else None,
        })
        return flow

    low = 0.0
    high = max(float(initial_area_m2), 1e-12)
    if high > max_area_m2:
        high = float(max_area_m2)

    print(f"[INFO] target_flow_m3h={target:.6f}, initial_area_m2={high:.8e}")

    # bracket expansion: find high such that q(high) >= target
    q_high = probe(high, "bracket", 0)
    expand_idx = 0
    while q_high < target and high < max_area_m2 and expand_idx < max_bracket_expand:
        expand_idx += 1
        high = min(float(max_area_m2), high * 2.0)
        q_high = probe(high, "bracket", expand_idx)
        print(f"[BRACKET] expand={expand_idx} high_area={high:.8e} q_high={q_high:.6f}")
        if high >= max_area_m2:
            break

    if q_high < target:
        raise RuntimeError(
            f"Failed to bracket target flow: q(high={high:.8e})={q_high:.6f} < target={target:.6f}. "
            "Increase --max_area_m2 or check event severity / network pressure."
        )

    best = min(trace, key=lambda x: x["abs_error_m3h"])
    # if bracket already good enough
    if best["abs_error_m3h"] <= target_abs_tol_m3h or best["rel_error"] <= target_rel_tol:
        return {
            "area_m2": float(best["area_m2"]),
            "diameter_m": float(best["diameter_m"]),
            "flow_m3h": float(best["flow_m3h"]),
            "abs_error_m3h": float(best["abs_error_m3h"]),
            "rel_error": float(best["rel_error"]),
            "iterations": len(trace),
            "converged": True,
            "trace": trace,
            "bracket": {"low_area_m2": float(low), "high_area_m2": float(high)},
        }

    # bisection
    converged = False
    for it in range(1, int(max_iter) + 1):
        mid = 0.5 * (low + high)
        q_mid = probe(mid, "bisect", it)
        err = q_mid - target
        print(f"[BISECT] iter={it:02d} area={mid:.8e} q={q_mid:.6f} err={err:.6f}")

        cur = trace[-1]
        if cur["abs_error_m3h"] < best["abs_error_m3h"]:
            best = cur
        if cur["abs_error_m3h"] <= target_abs_tol_m3h or cur["rel_error"] <= target_rel_tol:
            converged = True
            break

        if q_mid < target:
            low = mid
        else:
            high = mid

    return {
        "area_m2": float(best["area_m2"]),
        "diameter_m": float(best["diameter_m"]),
        "flow_m3h": float(best["flow_m3h"]),
        "abs_error_m3h": float(best["abs_error_m3h"]),
        "rel_error": float(best["rel_error"]),
        "iterations": len(trace),
        "converged": bool(converged),
        "trace": trace,
        "bracket": {"low_area_m2": float(low), "high_area_m2": float(high)},
    }


def append_resolved_event(
    *,
    state: Dict[str, Any],
    new_event: Dict[str, Any],
    calib: Dict[str, Any],
    args: argparse.Namespace,
    probe_start: pd.Timestamp,
    probe_end: pd.Timestamp,
    calib_window_start: pd.Timestamp,
    calib_window_end: pd.Timestamp,
) -> Dict[str, Any]:
    out = copy.deepcopy(state)
    old_state_id = str(out.get("state_id", "state"))
    if args.output_state_id:
        state_id = str(args.output_state_id)
    else:
        state_id = sanitize_id(f"{old_state_id}_plus_{new_event['pipe_id']}") or "resolved_state"

    resolved_new = dict(new_event)
    resolved_new.update({
        "pipe_id": str(new_event["pipe_id"]),
        "severity": float(new_event["target_flow_m3h"]),
        "severity_unit": "m3_per_h",
        "target_flow_m3h": float(new_event["target_flow_m3h"]),
        "leak_area_m2": float(calib["area_m2"]),
        "leak_diameter_m": float(calib["diameter_m"]),
        "discharge_coeff": float(new_event.get("discharge_coeff", args.default_discharge_coeff)),
        "event_type": "abrupt",
        "resolved": bool(calib.get("converged", False)),
        "resolve_method": "probe_bisection",
        "calibrated_flow_m3h": float(calib["flow_m3h"]),
        "abs_error_m3h": float(calib["abs_error_m3h"]),
        "rel_error": float(calib["rel_error"]),
        "resolved_at": pd.Timestamp.now().isoformat(),
        "calibration": {
            "method": "probe_bisection",
            "converged": bool(calib.get("converged", False)),
            "iterations": int(calib.get("iterations", 0)),
            "target_flow_m3h": float(new_event["target_flow_m3h"]),
            "final_flow_m3h": float(calib["flow_m3h"]),
            "abs_error_m3h": float(calib["abs_error_m3h"]),
            "rel_error": float(calib["rel_error"]),
            "bracket": calib.get("bracket", {}),
            "scenario_seed": int(args.seed),
            "probe_start": str(probe_start),
            "probe_end": str(probe_end),
            "event_pre": str(args.event_pre),
            "event_post": str(args.event_post),
            "calib_window_start": str(calib_window_start),
            "calib_window_end": str(calib_window_end),
            "calib_window_start_offset": str(args.calib_window_start),
            "calib_window_duration": str(args.calib_window_duration),
            "target_abs_tol_m3h": float(args.target_abs_tol_m3h),
            "target_rel_tol": float(args.target_rel_tol),
            "max_iter": int(args.max_iter),
            "max_bracket_expand": int(args.max_bracket_expand),
            "max_area_m2": float(args.max_area_m2),
            "severity_ref_head_m_for_init": float(args.severity_ref_head_m),
        },
    })

    leaks = list(out.get("known_leaks", []))
    leaks.append(resolved_new)
    out["state_id"] = state_id
    out["known_leaks"] = leaks
    out.setdefault("history", [])
    if isinstance(out["history"], list):
        out["history"].append({
            "action": "append_resolved_leak",
            "pipe_id": str(new_event["pipe_id"]),
            "event_datetime": str(new_event["event_datetime"]),
            "target_flow_m3h": float(new_event["target_flow_m3h"]),
            "leak_area_m2": float(calib["area_m2"]),
            "leak_diameter_m": float(calib["diameter_m"]),
            "converged": bool(calib.get("converged", False)),
            "timestamp": pd.Timestamp.now().isoformat(),
        })
    return out


# -------------------------- main --------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Resolve one newly detected leak event into fixed leak_area_m2 / leak_diameter_m "
            "using probe-bisection under the current resolved known state."
        )
    )
    ap.add_argument("--config", type=str, required=True, help="simulation config yaml")
    ap.add_argument("--state_json", type=str, default=None, help="current resolved state json; omitted means empty state")
    ap.add_argument("--new_event_json", type=str, required=True, help="new detected event json")
    ap.add_argument("--output_json", type=str, required=True, help="output next resolved state json")
    ap.add_argument("--output_state_id", type=str, default=None, help="optional explicit state_id for output")
    ap.add_argument("--trace_json", type=str, default=None, help="optional path to write full calibration trace")
    ap.add_argument("--work_dir", type=str, default="data/temp/resolve_probe", help="temporary probe simulation dir")
    ap.add_argument("--overwrite", action="store_true", default=False)

    # time configuration
    ap.add_argument("--event_pre", type=str, default="3h", help="probe starts event_pre before event_datetime")
    ap.add_argument("--event_post", type=str, default="1h", help="probe ends event_post after event_datetime")
    ap.add_argument("--calib_window_start", type=str, default="5min", help="offset after event_datetime to start averaging flow")
    ap.add_argument("--calib_window_duration", type=str, default="30min", help="duration of averaging window")
    ap.add_argument("--warmup_days", type=int, default=0, help="override cfg.simulation.warmup_days; default 0 for short probes")

    # calibration  
    ap.add_argument("--severity_ref_head_m", type=float, default=40.0, help="reference head only for initial area guess")
    ap.add_argument("--default_discharge_coeff", type=float, default=0.75)
    ap.add_argument("--initial_area_m2", type=float, default=None, help="optional initial area guess overriding fixed-head formula")
    ap.add_argument("--target_abs_tol_m3h", type=float, default=0.05)
    ap.add_argument("--target_rel_tol", type=float, default=0.01)
    ap.add_argument("--max_iter", type=int, default=20)
    ap.add_argument("--max_bracket_expand", type=int, default=12)
    ap.add_argument("--max_area_m2", type=float, default=1e-2)

    # simulator options
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ramp_update_minutes", type=int, default=15)
    ap.add_argument("--ramp_shape", type=str, default="quadratic", choices=["linear", "quadratic"])
    ap.add_argument("--keep_probe_dirs", action="store_true", default=False)
    ap.add_argument("--allow_duplicate_pipe", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    rng_seed = int(args.seed)
    np.random.seed(rng_seed)
    random.seed(rng_seed)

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
    new_event = parse_new_event(args.new_event_json, default_discharge_coeff=float(args.default_discharge_coeff))

    known_pipe_ids = [str(x["pipe_id"]) for x in state.get("known_leaks", [])]
    if str(new_event["pipe_id"]) in set(known_pipe_ids) and not bool(args.allow_duplicate_pipe):
        raise ValueError(
            f"new_event pipe_id={new_event['pipe_id']} already exists in known state. "
            "Duplicate-pipe resolving is disabled because leak_flow_m3h would aggregate same-pipe leaks."
        )

    event_dt = pd.Timestamp(new_event["event_datetime"])
    event_pre = parse_duration(args.event_pre)
    event_post = parse_duration(args.event_post)
    calib_start_offset = parse_duration(args.calib_window_start)
    calib_duration = parse_duration(args.calib_window_duration)

    if event_pre < pd.Timedelta(0) or event_post <= pd.Timedelta(0):
        raise ValueError("event_pre must be >=0 and event_post must be >0")
    if calib_start_offset < pd.Timedelta(0) or calib_duration <= pd.Timedelta(0):
        raise ValueError("calib_window_start must be >=0 and calib_window_duration must be >0")

    probe_start = event_dt - event_pre
    probe_end = event_dt + event_post
    calib_window_start = event_dt + calib_start_offset
    calib_window_end = calib_window_start + calib_duration
    if calib_window_end > probe_end:
        raise ValueError(f"calibration window ends after probe_end: {calib_window_end} > {probe_end}. Increase --event_post or reduce calib window." )

    target = float(new_event["target_flow_m3h"])
    if args.initial_area_m2 is not None:
        initial_area = float(args.initial_area_m2)
    else:
        initial_area = initial_area_from_target_flow(
            target,
            ref_head_m=float(args.severity_ref_head_m),
            discharge_coeff=float(new_event.get("discharge_coeff", args.default_discharge_coeff)),
        )

    print(f"[INFO] state_id={state.get('state_id', 'state')} known_leaks={len(state.get('known_leaks', []))}")
    print(f"[INFO] new_event pipe={new_event['pipe_id']} target={target:.6f} m3/h event_datetime={event_dt}")
    print(f"[INFO] probe range: {probe_start} -> {probe_end}")
    print(f"[INFO] calibration flow window: {calib_window_start} -> {calib_window_end}")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    calib = calibrate_area_bisection(
        base_cfg=cfg,
        work_dir=work_dir,
        state_leaks=state.get("known_leaks", []),
        new_event=new_event,
        probe_start=probe_start,
        probe_end=probe_end,
        calib_window_start=calib_window_start,
        calib_window_end=calib_window_end,
        scenario_seed=int(args.seed),
        initial_area_m2=float(initial_area),
        target_abs_tol_m3h=float(args.target_abs_tol_m3h),
        target_rel_tol=float(args.target_rel_tol),
        max_iter=int(args.max_iter),
        max_bracket_expand=int(args.max_bracket_expand),
        max_area_m2=float(args.max_area_m2),
        ramp_update_minutes=int(args.ramp_update_minutes),
        ramp_shape=str(args.ramp_shape),
        default_discharge_coeff=float(args.default_discharge_coeff),
        keep_probe_dirs=bool(args.keep_probe_dirs),
    )

    next_state = append_resolved_event(
        state=state,
        new_event=new_event,
        calib=calib,
        args=args,
        probe_start=probe_start,
        probe_end=probe_end,
        calib_window_start=calib_window_start,
        calib_window_end=calib_window_end,
    )

    save_json(args.output_json, next_state, overwrite=bool(args.overwrite))
    if args.trace_json:
        trace_obj = {
            "state_id_in": state.get("state_id", "state"),
            "state_id_out": next_state.get("state_id"),
            "new_event": new_event,
            "calibration": calib,
            "probe": {
                "probe_start": str(probe_start),
                "probe_end": str(probe_end),
                "calib_window_start": str(calib_window_start),
                "calib_window_end": str(calib_window_end),
            },
        }
        save_json(args.trace_json, trace_obj, overwrite=bool(args.overwrite))

    dt = time.time() - t0
    print("[DONE]")
    print(f"  output_json: {args.output_json}")
    print(f"  pipe_id: {new_event['pipe_id']}")
    print(f"  target_flow_m3h: {target:.6f}")
    print(f"  calibrated_flow_m3h: {calib['flow_m3h']:.6f}")
    print(f"  leak_area_m2: {calib['area_m2']:.8e}")
    print(f"  leak_diameter_m: {calib['diameter_m']:.8e}")
    print(f"  abs_error_m3h: {calib['abs_error_m3h']:.6f}")
    print(f"  rel_error: {calib['rel_error']:.6f}")
    print(f"  converged: {bool(calib.get('converged', False))}")
    print(f"  elapsed: {dt:.1f}s")


if __name__ == "__main__":
    main()
