#!/usr/bin/env python3
"""
Validate a tiny leak_generation v1.3 dataset against the official L-Town
pressure series. Validator version: v1.3.

The dataset is expected to contain exactly one successful baseline/leak group.
The script:
1) reads the unique group from manifest.jsonl + its HDF5 shard;
2) aligns baseline, leak, and real pressure by exact timestamps and sensor names;
3) prints a compact numerical summary;
4) saves one pressure-curve comparison figure.

Example
-------
python validate_ltown_leak_dataset_v1_3.py \
    --data_root datasets/ltown_leak_tiny \
    --real_pressure_csv data/2019_pressure.csv \
    --output_png datasets/ltown_leak_tiny/pressure_compare.png
"""

from __future__ import annotations

__version__ = "1.3"

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _decode_h5_string(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def _load_unique_manifest_entry(data_root: Path) -> Dict[str, Any]:
    manifest_path = data_root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    entries: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {manifest_path} line {line_no}: {exc}"
                ) from exc
            if str(obj.get("status", "ok")).lower() == "ok":
                entries.append(obj)

    if len(entries) != 1:
        raise ValueError(
            f"expected exactly one successful group in {manifest_path}, "
            f"found {len(entries)}"
        )
    return entries[0]


def _read_h5_timeseries(
    h5: h5py.File,
    prefix: str,
    group_index: int,
) -> Tuple[pd.DatetimeIndex, np.ndarray, List[str]]:
    required = [
        f"{prefix}_offsets",
        f"{prefix}_lengths",
        f"{prefix}_timestamps",
        f"{prefix}_values",
        f"{prefix}_columns_json",
    ]
    missing = [name for name in required if name not in h5]
    if missing:
        raise KeyError(f"missing HDF5 datasets for {prefix}: {missing}")

    offsets = h5[f"{prefix}_offsets"]
    lengths = h5[f"{prefix}_lengths"]
    if group_index < 0 or group_index >= len(offsets):
        raise IndexError(
            f"group index {group_index} is outside {prefix} metadata length {len(offsets)}"
        )

    offset = int(offsets[group_index])
    length = int(lengths[group_index])
    if offset < 0 or length <= 0:
        raise ValueError(
            f"{prefix} is empty for group index {group_index}: "
            f"offset={offset}, length={length}"
        )

    ts_i64 = np.asarray(
        h5[f"{prefix}_timestamps"][offset : offset + length],
        dtype=np.int64,
    )
    values = np.asarray(
        h5[f"{prefix}_values"][offset : offset + length, :],
        dtype=np.float64,
    )

    columns_text = _decode_h5_string(
        h5[f"{prefix}_columns_json"][group_index]
    )
    columns = [str(x) for x in json.loads(columns_text)]

    if values.shape[1] != len(columns):
        raise ValueError(
            f"{prefix} column mismatch: values={values.shape[1]}, names={len(columns)}"
        )

    timestamps = pd.to_datetime(ts_i64)
    return pd.DatetimeIndex(timestamps), values, columns


def _load_generated_group(
    data_root: Path,
    entry: Dict[str, Any],
) -> Dict[str, Any]:
    shard_path = data_root / str(entry["h5_path"])
    if not shard_path.exists():
        raise FileNotFoundError(f"HDF5 shard not found: {shard_path}")

    group_index = int(entry["h5_group_index"])
    with h5py.File(shard_path, "r") as h5:
        base_ts, base_values, base_cols = _read_h5_timeseries(
            h5, "baseline_sensors", group_index
        )
        leak_ts, leak_values, leak_cols = _read_h5_timeseries(
            h5, "leak_sensors", group_index
        )

        flow = None
        if (
            "leak_flow_m3h_offsets" in h5
            and int(h5["leak_flow_m3h_lengths"][group_index]) > 0
        ):
            flow_ts, flow_values, flow_cols = _read_h5_timeseries(
                h5, "leak_flow_m3h", group_index
            )
            flow = {
                "timestamps": flow_ts,
                "values": flow_values,
                "columns": flow_cols,
            }

    if not base_ts.equals(leak_ts):
        raise ValueError("baseline and leak timestamps are not identical")
    if base_cols != leak_cols:
        raise ValueError("baseline and leak sensor columns are not identical")

    return {
        "timestamps": base_ts,
        "baseline": base_values,
        "leak": leak_values,
        "columns": base_cols,
        "flow": flow,
        "shard_path": shard_path,
    }


def _load_real_pressure(
    path: Path,
    *,
    separator: str = ";",
    decimal: str = ",",
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"real pressure CSV not found: {path}")

    # Official L-Town CSV files use semicolons as field separators and
    # commas as decimal marks.
    df = pd.read_csv(
        path,
        sep=separator,
        decimal=decimal,
        encoding="utf-8-sig",
    )
    if df.shape[1] < 2:
        raise ValueError(
            f"real pressure CSV must contain timestamp + sensor columns: {path}"
        )

    timestamp_col = df.columns[0]
    timestamps = pd.to_datetime(df[timestamp_col], errors="raise")
    if timestamps.duplicated().any():
        duplicate_count = int(timestamps.duplicated().sum())
        raise ValueError(
            f"real pressure CSV contains {duplicate_count} duplicate timestamps"
        )

    out = df.drop(columns=[timestamp_col]).copy()
    out.index = pd.DatetimeIndex(timestamps)
    out = out.sort_index()
    return out


def _error_metrics(diff: np.ndarray) -> Dict[str, float]:
    finite = np.isfinite(diff)
    if not finite.any():
        return {"mae": float("nan"), "rmse": float("nan"), "max_abs": float("nan")}
    x = np.asarray(diff[finite], dtype=np.float64)
    return {
        "mae": float(np.mean(np.abs(x))),
        "rmse": float(np.sqrt(np.mean(x * x))),
        "max_abs": float(np.max(np.abs(x))),
    }


def _fmt(value: float) -> str:
    if not np.isfinite(value):
        return "nan"
    return f"{value:.6g}"


def _parse_compare_interval(
    value: str,
    *,
    onset: pd.Timestamp,
    available_start: pd.Timestamp,
    available_end: pd.Timestamp,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """
    Parse a plot interval relative to leak onset.

    Examples:
      all       -> full aligned interval
      0h,6h     -> onset through 6 hours after onset
      -1h,6h    -> 1 hour before onset through 6 hours after onset
    """
    raw = str(value).strip()
    if raw.lower() == "all":
        return pd.Timestamp(available_start), pd.Timestamp(available_end)

    parts = [x.strip() for x in raw.split(",")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(
            "--compare_interval must be 'all' or two comma-separated "
            "pandas durations relative to onset, for example '0h,6h'"
        )

    try:
        start_offset = pd.Timedelta(parts[0])
        end_offset = pd.Timedelta(parts[1])
    except Exception as exc:
        raise ValueError(
            f"invalid --compare_interval={value!r}; example: '0h,6h'"
        ) from exc

    if end_offset <= start_offset:
        raise ValueError(
            "--compare_interval end offset must be greater than start offset"
        )

    start = pd.Timestamp(onset) + start_offset
    end = pd.Timestamp(onset) + end_offset

    clipped_start = max(start, pd.Timestamp(available_start))
    clipped_end = min(end, pd.Timestamp(available_end))
    if clipped_end < clipped_start:
        raise ValueError(
            f"comparison interval [{start}, {end}] does not overlap the "
            f"available aligned range [{available_start}, {available_end}]"
        )
    return clipped_start, clipped_end


def _select_max_effect_sensor(
    *,
    common_cols: List[str],
    baseline: np.ndarray,
    leak: np.ndarray,
    common_ts: pd.DatetimeIndex,
    plot_mask: np.ndarray,
    onset: pd.Timestamp,
) -> Tuple[str, float]:
    """
    Select the sensor with the largest sustained post-onset pressure effect.

    The score is mean absolute baseline/leak difference over the post-onset
    portion of the requested comparison interval. This is less sensitive than
    a single-point maximum to valve-control timing shifts.
    """
    effect_mask = plot_mask & (common_ts >= onset)
    if not effect_mask.any():
        effect_mask = plot_mask

    delta = np.abs(leak[effect_mask, :] - baseline[effect_mask, :])
    scores = np.nanmean(delta, axis=0)
    if not np.isfinite(scores).any():
        raise ValueError("cannot select max-effect sensor: all effect scores are non-finite")

    idx = int(np.nanargmax(scores))
    return common_cols[idx], float(scores[idx])


def _select_nearest_sensor(
    *,
    inp_path: Path,
    pipe_id: str,
    common_cols: List[str],
    baseline: np.ndarray,
    leak: np.ndarray,
    common_ts: pd.DatetimeIndex,
    plot_mask: np.ndarray,
    onset: pd.Timestamp,
) -> Tuple[str, int, float]:
    """
    Select the pressure sensor with the minimum undirected topological hop
    distance from either endpoint of the target pipe.

    All link types are included. Ties are broken by the same sustained
    post-onset mean absolute pressure effect used by max_effect mode.
    """
    if not inp_path.exists():
        raise FileNotFoundError(f"INP file not found: {inp_path}")

    try:
        import networkx as nx
        import wntr
    except ImportError as exc:
        raise RuntimeError(
            "nearest sensor mode requires wntr and networkx"
        ) from exc

    wn = wntr.network.WaterNetworkModel(str(inp_path))
    if str(pipe_id) not in wn.link_name_list:
        raise ValueError(f"target pipe/link {pipe_id!r} not found in {inp_path}")

    target_link = wn.get_link(str(pipe_id))
    source_nodes = [
        str(target_link.start_node_name),
        str(target_link.end_node_name),
    ]

    graph = nx.Graph()
    for link_name in wn.link_name_list:
        link = wn.get_link(link_name)
        graph.add_edge(
            str(link.start_node_name),
            str(link.end_node_name),
        )

    distances: Dict[str, int] = {}
    for source in source_nodes:
        for node, distance in nx.single_source_shortest_path_length(graph, source).items():
            node = str(node)
            distance = int(distance)
            if node not in distances or distance < distances[node]:
                distances[node] = distance

    candidates = [sensor for sensor in common_cols if sensor in distances]
    if not candidates:
        raise ValueError(
            "none of the common pressure sensor names match reachable INP node names"
        )

    effect_mask = plot_mask & (common_ts >= onset)
    if not effect_mask.any():
        effect_mask = plot_mask

    delta = np.abs(leak[effect_mask, :] - baseline[effect_mask, :])
    effect_scores = {
        sensor: float(np.nanmean(delta[:, common_cols.index(sensor)]))
        for sensor in candidates
    }

    min_hops = min(distances[sensor] for sensor in candidates)
    nearest = [sensor for sensor in candidates if distances[sensor] == min_hops]
    selected = max(nearest, key=lambda sensor: effect_scores[sensor])

    return selected, int(min_hops), float(effect_scores[selected])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the unique baseline/leak group from leak_generation v1.3 "
            "with official L-Town pressure data."
        )
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        required=True,
        help="dataset root containing manifest.jsonl and shard_*.h5",
    )
    parser.add_argument(
        "--real_pressure_csv",
        type=Path,
        required=True,
        help="official pressure CSV; the first column must be timestamps",
    )
    parser.add_argument(
        "--output_png",
        type=Path,
        default=None,
        help="output figure path; default: <data_root>/pressure_compare.png",
    )
    parser.add_argument(
        "--real_sep",
        type=str,
        default=";",
        help="field separator of the real pressure CSV; default: ';'",
    )
    parser.add_argument(
        "--real_decimal",
        type=str,
        default=",",
        help="decimal mark of the real pressure CSV; default: ','",
    )
    parser.add_argument(
        "--sensor_mode",
        type=str,
        default="max_effect",
        choices=["max_effect", "nearest", "manual"],
        help=(
            "sensor selection mode: max_effect selects the largest sustained "
            "post-onset pressure difference in the comparison interval; "
            "nearest selects the topologically nearest pressure sensor to the "
            "target pipe; manual uses --sensor. Default: max_effect"
        ),
    )
    parser.add_argument(
        "--sensor",
        type=str,
        default=None,
        help="sensor name used when --sensor_mode=manual",
    )
    parser.add_argument(
        "--inp_path",
        type=Path,
        default=None,
        help="Real INP path, required when --sensor_mode=nearest",
    )
    parser.add_argument(
        "--compare_interval",
        type=str,
        default="all",
        help=(
            "plot interval relative to leak onset. Use 'all' for the full "
            "aligned range, or two comma-separated durations such as "
            "'0h,6h' or '-1h,6h'. Default: all"
        ),
    )
    parser.add_argument(
        "--match_tolerance",
        type=float,
        default=1e-4,
        help="tolerance used for concise PASS/WARN checks",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output_png = (
        args.output_png.resolve()
        if args.output_png is not None
        else data_root / "pressure_compare.png"
    )

    entry = _load_unique_manifest_entry(data_root)
    generated = _load_generated_group(data_root, entry)
    real_df = _load_real_pressure(
        args.real_pressure_csv.resolve(),
        separator=args.real_sep,
        decimal=args.real_decimal,
    )

    gen_ts: pd.DatetimeIndex = generated["timestamps"]
    generated_cols: List[str] = generated["columns"]

    common_ts = gen_ts.intersection(real_df.index)
    common_cols = [name for name in generated_cols if name in real_df.columns]

    if len(common_ts) == 0:
        raise ValueError(
            "no exact timestamp overlap between generated and real pressure data"
        )
    if len(common_cols) == 0:
        raise ValueError(
            "no common sensor columns between generated and real pressure data"
        )

    gen_position = pd.Series(
        np.arange(len(gen_ts), dtype=np.int64),
        index=gen_ts,
    ).loc[common_ts].to_numpy()
    col_position = np.asarray(
        [generated_cols.index(name) for name in common_cols],
        dtype=np.int64,
    )

    baseline = generated["baseline"][np.ix_(gen_position, col_position)]
    leak = generated["leak"][np.ix_(gen_position, col_position)]
    real = (
        real_df.loc[common_ts, common_cols]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(dtype=np.float64)
    )

    scenario_start = gen_ts[0]
    pre = pd.Timedelta(str(entry["pre"]))
    onset = scenario_start + pre

    plot_start, plot_end = _parse_compare_interval(
        args.compare_interval,
        onset=onset,
        available_start=common_ts[0],
        available_end=common_ts[-1],
    )
    plot_mask = (common_ts >= plot_start) & (common_ts <= plot_end)
    if not plot_mask.any():
        raise ValueError(
            f"no aligned samples inside comparison interval "
            f"[{plot_start}, {plot_end}]"
        )

    baseline_real_metrics = _error_metrics(baseline - real)

    pre_mask = common_ts < onset
    post_mask = common_ts >= onset
    pre_pair_metrics = _error_metrics((leak - baseline)[pre_mask, :])
    post_pair_metrics = _error_metrics((leak - baseline)[post_mask, :])

    sensor_mode = str(args.sensor_mode)

    # Preserve convenience for older calls that supplied --sensor alone.
    if args.sensor is not None and sensor_mode == "max_effect":
        sensor_mode = "manual"

    sensor_detail = ""
    if sensor_mode == "manual":
        if args.sensor is None:
            raise ValueError("--sensor is required when --sensor_mode=manual")
        if args.sensor not in common_cols:
            raise ValueError(
                f"requested sensor {args.sensor!r} is not common to generated "
                f"and real data; available count={len(common_cols)}"
            )
        selected_sensor = args.sensor
        sensor_detail = "manual"
    elif sensor_mode == "max_effect":
        selected_sensor, effect_score = _select_max_effect_sensor(
            common_cols=common_cols,
            baseline=baseline,
            leak=leak,
            common_ts=common_ts,
            plot_mask=plot_mask,
            onset=onset,
        )
        sensor_detail = f"mean_abs_effect={_fmt(effect_score)}"
    elif sensor_mode == "nearest":
        if args.inp_path is None:
            raise ValueError("--inp_path is required when --sensor_mode=nearest")
        selected_sensor, hop_distance, effect_score = _select_nearest_sensor(
            inp_path=args.inp_path.resolve(),
            pipe_id=str(entry.get("pipe_id")),
            common_cols=common_cols,
            baseline=baseline,
            leak=leak,
            common_ts=common_ts,
            plot_mask=plot_mask,
            onset=onset,
        )
        sensor_detail = (
            f"topological_hops={hop_distance} | "
            f"mean_abs_effect={_fmt(effect_score)}"
        )
    else:
        raise ValueError(f"unsupported sensor_mode: {sensor_mode}")

    selected_idx = common_cols.index(selected_sensor)

    first_positive_flow = None
    peak_flow = None
    flow = generated["flow"]
    if flow is not None:
        flow_sum = np.sum(np.asarray(flow["values"], dtype=np.float64), axis=1)
        positive = np.flatnonzero(flow_sum > 1e-9)
        if len(positive) > 0:
            first_positive_flow = flow["timestamps"][int(positive[0])]
            peak_flow = float(np.max(flow_sum))

    baseline_ok = baseline_real_metrics["max_abs"] <= float(args.match_tolerance)
    pre_ok = (
        not pre_mask.any()
        or pre_pair_metrics["max_abs"] <= float(args.match_tolerance)
    )
    post_effective = (
        post_mask.any()
        and post_pair_metrics["max_abs"] > float(args.match_tolerance)
    )

    print(
        f"[GROUP] pipe={entry.get('pipe_id')} | backend={entry.get('simulator_backend')} "
        f"| start={scenario_start} | onset={onset}"
    )
    print(
        f"[ALIGN] samples={len(common_ts)}/{len(gen_ts)} | "
        f"sensors={len(common_cols)}/{len(generated_cols)}"
    )
    print(
        f"[PLOT WINDOW] {plot_start} -> {plot_end} | "
        f"samples={int(np.sum(plot_mask))}"
    )
    print(
        f"[SENSOR] mode={sensor_mode} | sensor={selected_sensor} | "
        f"{sensor_detail}"
    )
    print(
        "[BASELINE vs REAL] "
        f"RMSE={_fmt(baseline_real_metrics['rmse'])} | "
        f"MAE={_fmt(baseline_real_metrics['mae'])} | "
        f"MAX={_fmt(baseline_real_metrics['max_abs'])} | "
        f"{'PASS' if baseline_ok else 'WARN'}"
    )
    print(
        "[LEAK vs BASELINE, pre-onset] "
        f"RMSE={_fmt(pre_pair_metrics['rmse'])} | "
        f"MAX={_fmt(pre_pair_metrics['max_abs'])} | "
        f"{'PASS' if pre_ok else 'WARN'}"
    )
    print(
        "[LEAK vs BASELINE, post-onset] "
        f"RMSE={_fmt(post_pair_metrics['rmse'])} | "
        f"MAX={_fmt(post_pair_metrics['max_abs'])} | "
        f"{'PASS' if post_effective else 'WARN'}"
    )
    if first_positive_flow is not None:
        print(
            f"[LEAK FLOW] first_positive={first_positive_flow} | "
            f"peak={_fmt(float(peak_flow))} m3/h"
        )
    else:
        print("[LEAK FLOW] no positive leak flow found")

    output_png.parent.mkdir(parents=True, exist_ok=True)

    plot_ts = common_ts[plot_mask]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        plot_ts,
        real[plot_mask, selected_idx],
        label="Real",
        linewidth=2.0,
    )
    ax.plot(
        plot_ts,
        baseline[plot_mask, selected_idx],
        label="Baseline",
        linewidth=1.4,
        linestyle="--",
    )
    ax.plot(
        plot_ts,
        leak[plot_mask, selected_idx],
        label="Leak",
        linewidth=1.2,
    )
    if plot_start <= onset <= plot_end:
        ax.axvline(onset, linestyle=":", linewidth=1.4, label="Leak onset")
    ax.set_title(
        f"L-Town pressure comparison — sensor {selected_sensor}, pipe {entry.get('pipe_id')}"
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Pressure")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"[PLOT] sensor={selected_sensor} | saved={output_png}")

    return 0 if baseline_ok and pre_ok and post_effective else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
