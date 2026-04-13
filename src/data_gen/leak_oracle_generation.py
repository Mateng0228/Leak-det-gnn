from __future__ import annotations
import argparse
import json
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from config_io import SimConfig
from leak_generation import (
    parse_duration,
    sanitize_id,
    find_next_sid,
    load_all_pipe_ids,
    pick_pipes,
    random_scenario_start,
    parse_tiers,
    build_single_leak_scenario,
    build_no_leak_scenario,
)
from leak_simulator import LeakSimExecutor, LeakScenario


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
) -> Dict[str, str]:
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
    ok_entries: List[Dict] = []
    failed_entries: List[Dict] = []
    for job in task["jobs"]:
        scen = job["scenario"]
        meta = job["meta"]
        try:
            res = _run_scenario_in_worker(
                cfg=cfg,
                scen=scen,
                group_seed=int(task["group_seed"]),
                ramp_update_minutes=int(task["ramp_update_minutes"]),
                ramp_shape=str(task["ramp_shape"]),
            )
            ok_entries.append(
                {
                    "scenario_id": scen.scenario_id,
                    "status": "ok",
                    "scenario_dir": res.get("scenario_dir"),
                    "sensors_csv": res.get("sensors_path"),
                    "sensors_gt_csv": res.get("sensors_gt_path"),
                    "leak_flow_m3h_csv": res.get("leak_path"),
                    "meta_json": res.get("meta_path"),
                    "scenario_seed": int(task["group_seed"]),
                    **meta,
                }
            )
        except Exception as e:
            failed_entries.append(
                {
                    "group_id": int(task["group_id"]),
                    "scenario_id": scen.scenario_id,
                    "error": repr(e),
                }
            )
            if not bool(task["continue_on_error"]):
                raise

    return {
        "group_id": int(task["group_id"]),
        "ok_entries": ok_entries,
        "failed_entries": failed_entries,
    }


def main():
    ap = argparse.ArgumentParser(description=("Generate oracle-paired abrupt leak dataset. Each group contains exactly 1 leak scenario and 1 matched oracle baseline."))
    ap.add_argument("--config", type=str, help="simulation config yaml")
    ap.add_argument("--output_root", type=str, help="output dir, overrides cfg.paths.output_dir")
    ap.add_argument("--seed", type=int, default=42, help="base seed")

    # pipe sampling
    ap.add_argument("--pipe_sample_ratio", type=float, default=1.0, help="ratio of pipes used")
    ap.add_argument("--abrupt_per_pipe", type=int, default=1, help="number of abrupt matched groups per pipe")
    ap.add_argument("--max_pipes", type=int, default=None, help="maximum number of sampled pipes")

    # time configuration
    ap.add_argument("--pre_list", type=str, nargs="+", default=["6h", "12h", "24h"], help="candidate pre-leak durations")
    ap.add_argument("--post_list", type=str, nargs="+", default=["24h", "36h", "48h", "60h"], help="candidate post-leak durations")

    # leak diameter tiers
    ap.add_argument("--tiers", type=str, nargs="+", default=["0.008,0.012", "0.012,0.017", "0.017,0.023"], help="leak diameter tiers in meters, format 'lo,hi'")
    ap.add_argument("--tier_mode", type=str, default="balanced", choices=["balanced", "random", "fixed"], help="how to choose leak tier across groups")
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

    out_root = Path(cfg.paths.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"

    pipe_ids_all = load_all_pipe_ids(cfg.paths.inp_path)
    pipe_ids = pick_pipes(pipe_ids_all, args.pipe_sample_ratio, args.max_pipes, rng)
    if not pipe_ids:
        raise RuntimeError("No pipes selected. Check pipe_sample_ratio / max_pipes.")

    pre_list = [parse_duration(x) for x in args.pre_list]
    post_list = [parse_duration(x) for x in args.post_list]
    tiers = parse_tiers(args.tiers)
    if not tiers:
        raise ValueError("No tiers parsed from --tiers")

    num_groups = len(pipe_ids) * int(args.abrupt_per_pipe)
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
    else:
        sid = find_next_sid(out_root, manifest_path)
        if sid > 0:
            print(f"[INFO] append mode: found existing max sid={sid:06d}; new scenarios start from {(sid+1):06d}")

    print(f"[INFO] selected pipes = {len(pipe_ids)} / {len(pipe_ids_all)}")
    print(f"[INFO] abrupt_per_pipe = {int(args.abrupt_per_pipe)}")
    print(f"[INFO] total matched groups = {num_groups}")
    print(f"[INFO] output_root = {out_root}")
    print(f"[INFO] manifest = {manifest_path}")
    print(f"[INFO] num_workers = {max(1, int(args.num_workers))}")

    tasks: List[Dict] = []
    skipped = 0
    group_idx = 0

    for pipe_id in pipe_ids:
        for rep in range(1, int(args.abrupt_per_pipe) + 1):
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
            else:
                start = random_scenario_start(anchor, int(args.jitter_days), step_min, rng)

            sid += 1
            sid_base = sid
            sid += 1
            sid_leak = sid
            base_id = sanitize_id(f"{sid_base:06d}_g{group_id:04d}_{pipe_id}_baseline")
            leak_id = sanitize_id(f"{sid_leak:06d}_g{group_id:04d}_{pipe_id}_abrupt")

            scen_base = build_no_leak_scenario(
                scenario_id=base_id,
                scenario_start=start,
                duration=duration,
                step_min=step_min,
            )
            scen_leak = build_single_leak_scenario(
                scenario_id=leak_id,
                scenario_start=start,
                pre=pre,
                growth=pd.Timedelta(0),
                post=post,
                pipe_id=pipe_id,
                leak_type="abrupt",
                leak_diameter_m=leak_d,
                step_min=step_min,
            )

            jobs: List[Dict] = []
            for scen, meta in [
                (
                    scen_base,
                    {
                        "kind": "baseline",
                        "group_id": group_id,
                        "group_seed": group_seed,
                        "paired_scenario_id": leak_id,
                        "pipe_id": pipe_id,
                        "leak_type": None,
                        "pre": str(pre),
                        "growth": "0s",
                        "post": str(post),
                        "duration": str(duration),
                        "tier": tier_idx,
                        "leak_diameter_m": None,
                        "replicate_idx": rep,
                    },
                ),
                (
                    scen_leak,
                    {
                        "kind": "leak",
                        "group_id": group_id,
                        "group_seed": group_seed,
                        "paired_scenario_id": base_id,
                        "pipe_id": pipe_id,
                        "leak_type": "abrupt",
                        "pre": str(pre),
                        "growth": "0s",
                        "post": str(post),
                        "duration": str(duration),
                        "tier": tier_idx,
                        "leak_diameter_m": leak_d,
                        "replicate_idx": rep,
                    },
                ),
            ]:
                scen_dir = out_root / scen.scenario_id
                if scen_dir.exists() and not args.overwrite:
                    skipped += 1
                    print(f"[INFO] scenario_id {scen.scenario_id} already exists, skipped.")
                    continue
                if scen_dir.exists() and args.overwrite:
                    ensure_removed(scen_dir)
                jobs.append({"scenario": scen, "meta": meta})

            if jobs:
                tasks.append(
                    {
                        "group_id": group_id,
                        "group_seed": group_seed,
                        "config_path": str(args.config),
                        "output_root": str(args.output_root) if args.output_root is not None else None,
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

    def handle_group_result(group_result: Dict) -> None:
        nonlocal ok, failed
        for entry in group_result["ok_entries"]:
            append_manifest_line(manifest_path, entry)
            ok += 1
        for entry in group_result["failed_entries"]:
            failed += 1
            print(f"[ERROR] group={entry['group_id']} scenario={entry['scenario_id']} failed: {entry['error']}")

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
                    failed += len(task["jobs"])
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
