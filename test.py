from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


def _load_datasets_module(path: str | Path):
    path = Path(path)
    spec = importlib.util.spec_from_file_location("datasets_v1_debug", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import datasets module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_sensor_ids(s: Optional[str]) -> Optional[List[str]]:
    if not s:
        return None
    parts = [x.strip() for x in s.split(",")]
    return [x for x in parts if x]


def _df_block(timestamps, arr: np.ndarray, sensor_ids: List[str], idx: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(arr[idx, :], columns=sensor_ids)
    df.insert(0, "datetime", [str(pd.Timestamp(timestamps[int(i)])) for i in idx])
    df.insert(1, "t_idx", idx.astype(int))
    return df


def _print_block(title: str, timestamps, arr: np.ndarray, sensor_ids: List[str], idx: np.ndarray, float_fmt: str) -> None:
    print(f"\n[{title}] rows={len(idx)}, sensors={sensor_ids}")
    if len(idx) == 0:
        print("<empty>")
        return
    df = _df_block(timestamps, arr, sensor_ids, idx)
    with pd.option_context("display.width", 240, "display.max_columns", 200):
        print(df.to_string(index=False, float_format=lambda x: format(float(x), float_fmt)))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Inspect one PredictorScenarioCorpus scene: observed vs known_state head/tail and optional onset neighborhood."
    )
    ap.add_argument("--data_root", type=str, required=True, help="Root directory containing predictor_generation.py manifest.jsonl and HDF5 shards")
    ap.add_argument("--datasets_py", type=str, default="datasets_v1.py", help="Path to datasets_v1.py")
    ap.add_argument("--manifest_name", type=str, default="manifest.jsonl")
    ap.add_argument("--scene_idx", type=int, default=0, help="Scene index in PredictorScenarioCorpus")
    ap.add_argument("--n", type=int, default=5, help="Number of head/tail rows to print")
    ap.add_argument("--num_sensors", type=int, default=5, help="If --sensor_ids is omitted, print first K sensors")
    ap.add_argument("--sensor_ids", type=str, default=None, help="Comma-separated sensor ids to print, e.g. n1,n2,n3")
    ap.add_argument("--max_scenes", type=int, default=None, help="Optionally limit scenes loaded from manifest")
    ap.add_argument("--around_onset", type=int, default=5, help="Rows before/after onset to print; 0 disables")
    ap.add_argument("--float_fmt", type=str, default=".4f")
    args = ap.parse_args()

    mod = _load_datasets_module(args.datasets_py)
    Corpus = mod.PredictorScenarioCorpus

    chosen_sensor_ids = _parse_sensor_ids(args.sensor_ids)
    corpus = Corpus.from_manifest(
        args.data_root,
        manifest_name=args.manifest_name,
        sensor_ids=None,  # load all first; choose display sensors below
        standardizer=None,  # keep raw pressure values for inspection
        max_scenes=args.max_scenes,
    )
    if args.scene_idx < 0 or args.scene_idx >= len(corpus.scene_ids):
        raise IndexError(f"scene_idx={args.scene_idx} out of range [0, {len(corpus.scene_ids)-1}]")

    meta = corpus.get_scene_arrays(args.scene_idx)
    all_sensors = corpus.get_sensor_node_ids()
    if chosen_sensor_ids is None:
        chosen_sensor_ids = all_sensors[: max(1, int(args.num_sensors))]
    missing = [s for s in chosen_sensor_ids if s not in all_sensors]
    if missing:
        raise ValueError(f"Requested sensor_ids not in corpus: {missing}. Available first 20: {all_sensors[:20]}")
    sensor_idx = [all_sensors.index(s) for s in chosen_sensor_ids]

    timestamps = meta["timestamps"]
    observed = np.asarray(meta["observed"], dtype=np.float32)[:, sensor_idx]
    known_state = np.asarray(meta["known_state"], dtype=np.float32)[:, sensor_idx]
    diff = observed - known_state
    T = observed.shape[0]
    n = max(1, int(args.n))
    head_idx = np.arange(0, min(n, T), dtype=np.int64)
    tail_idx = np.arange(max(0, T - n), T, dtype=np.int64)

    print("=" * 80)
    print("Predictor scene summary")
    print("=" * 80)
    print(f"data_root             : {args.data_root}")
    print(f"scene_idx             : {args.scene_idx}")
    print(f"scenario_id           : {meta.get('scenario_id')}")
    print(f"scene_uid             : {meta.get('scene_uid')}")
    print(f"source                : {meta.get('source')}")
    print(f"state_id              : {meta.get('state_id')}")
    print(f"known_pipe_ids        : {meta.get('known_pipe_ids')}")
    print(f"onset_pipe_id         : {meta.get('onset_pipe_id')}")
    print(f"first_activation_idx  : {meta.get('first_activation')}")
    if meta.get("first_activation") is not None:
        print(f"first_activation_time : {pd.Timestamp(timestamps[int(meta['first_activation'])])}")
    print(f"T, num_sensors        : {T}, {len(all_sensors)}")
    print(f"display_sensors       : {chosen_sensor_ids}")

    _print_block("observed head", timestamps, observed, chosen_sensor_ids, head_idx, args.float_fmt)
    _print_block("known_state head", timestamps, known_state, chosen_sensor_ids, head_idx, args.float_fmt)
    _print_block("observed-known_state head", timestamps, diff, chosen_sensor_ids, head_idx, args.float_fmt)

    _print_block("observed tail", timestamps, observed, chosen_sensor_ids, tail_idx, args.float_fmt)
    _print_block("known_state tail", timestamps, known_state, chosen_sensor_ids, tail_idx, args.float_fmt)
    _print_block("observed-known_state tail", timestamps, diff, chosen_sensor_ids, tail_idx, args.float_fmt)

    tau = meta.get("first_activation")
    if tau is not None and int(args.around_onset) > 0:
        k = int(args.around_onset)
        lo = max(0, int(tau) - k)
        hi = min(T, int(tau) + k + 1)
        onset_idx = np.arange(lo, hi, dtype=np.int64)
        _print_block("observed around onset", timestamps, observed, chosen_sensor_ids, onset_idx, args.float_fmt)
        _print_block("known_state around onset", timestamps, known_state, chosen_sensor_ids, onset_idx, args.float_fmt)
        _print_block("observed-known_state around onset", timestamps, diff, chosen_sensor_ids, onset_idx, args.float_fmt)

    # Simple numeric checks.
    print("\n[checks]")
    print(f"mean |observed-known_state| head : {float(np.mean(np.abs(diff[head_idx]))):.6g}")
    print(f"mean |observed-known_state| tail : {float(np.mean(np.abs(diff[tail_idx]))):.6g}")
    if tau is not None:
        before = np.arange(max(0, int(tau) - n), int(tau), dtype=np.int64)
        after = np.arange(int(tau), min(T, int(tau) + n), dtype=np.int64)
        if len(before) > 0:
            print(f"mean |diff| before onset      : {float(np.mean(np.abs(diff[before]))):.6g}")
        if len(after) > 0:
            print(f"mean |diff| after onset       : {float(np.mean(np.abs(diff[after]))):.6g}")


if __name__ == "__main__":
    main()
