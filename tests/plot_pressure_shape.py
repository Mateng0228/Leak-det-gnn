#!/usr/bin/env python3
"""
Visualize one randomly selected pressure sensor: simulated vs real history.

Assumptions:
  - Simulated CSV defaults to leak_simulator output: comma-separated, dot decimal.
  - Real historical CSV defaults to European style: semicolon-separated, comma decimal.
  - Both files are wide tables: first column is datetime, remaining columns are sensor IDs.
  - The script clips both series by --start / --end, aligns them, randomly selects one
    common sensor, and writes exactly one PNG.

Example:
  python visualize_pressure_shape_compare.py \
    --sim_csv p193_single/sensors.csv \
    --real_csv real_history_pressure.csv \
    --start "2018-01-01 00:00" \
    --end "2018-01-08 00:00" \
    --out pressure_sensor_compare.png

If the simulated and real files use different absolute dates but you still want to
compare shapes over the clipped interval, use:
  --align relative
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_pressure_csv(
    path: str | Path,
    *,
    sep: str = ",",
    decimal: str = ".",
    datetime_col: Optional[str] = None,
) -> pd.DataFrame:
    """Read a pressure wide-table: datetime column + sensor columns."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")

    df = pd.read_csv(p, sep=sep, decimal=decimal)
    if df.shape[1] < 2:
        raise ValueError(f"CSV must contain datetime column plus at least one sensor column: {p}")

    if datetime_col is not None:
        if datetime_col not in df.columns:
            raise ValueError(f"datetime column {datetime_col!r} not found in {p}")
        ts_raw = df[datetime_col]
        val_df = df.drop(columns=[datetime_col])
    else:
        ts_raw = df.iloc[:, 0]
        val_df = df.iloc[:, 1:]

    ts = pd.to_datetime(ts_raw, errors="raise")
    vals = val_df.apply(pd.to_numeric, errors="coerce")
    vals.index = pd.DatetimeIndex(ts)
    vals.columns = [str(c) for c in vals.columns]
    vals = vals.sort_index()
    return vals.astype(float)


def clip_by_date(df: pd.DataFrame, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    out = df
    if start:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out


def choose_common_sensors(sim: pd.DataFrame, real: pd.DataFrame, sensors_arg: str) -> List[str]:
    common = [c for c in sim.columns if c in set(real.columns)]
    if not common:
        raise ValueError("No common sensor columns between simulated and real CSVs.")

    sensors_arg = str(sensors_arg or "all").strip()
    if sensors_arg.lower() == "all":
        return common

    requested = [x.strip() for x in sensors_arg.split(",") if x.strip()]
    missing = [s for s in requested if s not in common]
    if missing:
        raise ValueError(f"Requested sensors not found in both CSVs: {missing}")
    return requested


def align_one_sensor(
    sim: pd.Series,
    real: pd.Series,
    *,
    mode: str,
    resample: Optional[str],
) -> Tuple[pd.Series, pd.Series, np.ndarray, str]:
    """Align simulated and real sensor series."""
    if resample:
        sim = sim.resample(resample).mean()
        real = real.resample(resample).mean()

    mode = str(mode).lower()
    if mode == "absolute":
        common_idx = sim.index.intersection(real.index)
        if len(common_idx) == 0:
            raise ValueError(
                "No overlapping timestamps after date clipping. "
                "Use --align relative if the two files use different absolute dates."
            )
        sim_a = sim.loc[common_idx].copy()
        real_a = real.loc[common_idx].copy()
        x = common_idx
        x_label = "Datetime"
    elif mode == "relative":
        n = min(len(sim), len(real))
        if n <= 0:
            raise ValueError("No rows available after date clipping.")
        sim_a = sim.iloc[:n].copy()
        real_a = real.iloc[:n].copy()
        x = np.arange(n, dtype=float)
        x_label = "Elapsed sample index"
    else:
        raise ValueError("--align must be 'absolute' or 'relative'")

    valid = ~(sim_a.isna() | real_a.isna())
    sim_a = sim_a.loc[valid]
    real_a = real_a.loc[valid]
    if mode == "absolute":
        x = sim_a.index
    else:
        x = np.arange(len(sim_a), dtype=float)

    if len(sim_a) == 0:
        raise ValueError("No valid aligned rows after removing NaN values.")
    return sim_a, real_a, x, x_label


def rmse(a: pd.Series, b: pd.Series) -> float:
    return float(np.sqrt(np.nanmean((a.to_numpy(dtype=float) - b.to_numpy(dtype=float)) ** 2)))


def mae(a: pd.Series, b: pd.Series) -> float:
    return float(np.nanmean(np.abs(a.to_numpy(dtype=float) - b.to_numpy(dtype=float))))


def corr(a: pd.Series, b: pd.Series) -> float:
    pair = pd.concat([a, b], axis=1).dropna()
    if len(pair) < 2:
        return float("nan")
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot one random pressure sensor: simulated vs real history.")
    ap.add_argument("--sim_csv", type=str, default="p193_single/sensors.csv", help="simulated pressure CSV")
    ap.add_argument("--real_csv", type=str, default="real_history_pressure.csv", help="real historical pressure CSV")
    ap.add_argument("--out", type=str, default="pressure_sensor_compare.png", help="output PNG path")
    ap.add_argument("--start", type=str, default=None, help="start datetime/date for clipping")
    ap.add_argument("--end", type=str, default=None, help="end datetime/date for clipping, inclusive")
    ap.add_argument("--align", type=str, default="absolute", choices=["absolute", "relative"], help="timestamp or elapsed-index alignment")
    ap.add_argument("--sensors", type=str, default="all", help="comma-separated candidate sensors, or 'all'")
    ap.add_argument("--sensor", type=str, default=None, help="specific sensor to plot; overrides random selection")
    ap.add_argument("--seed", type=int, default=42, help="random seed used when selecting a sensor")
    ap.add_argument("--resample", type=str, default=None, help="optional pandas frequency before alignment, e.g. 15min, 1h")
    ap.add_argument("--sim_label", type=str, default="simulated sensors.csv")
    ap.add_argument("--real_label", type=str, default="real history")
    ap.add_argument("--sim_sep", type=str, default=",", help="CSV separator for simulated data")
    ap.add_argument("--sim_decimal", type=str, default=".", help="decimal mark for simulated data")
    ap.add_argument("--real_sep", type=str, default=";", help="CSV separator for real data; default is semicolon")
    ap.add_argument("--real_decimal", type=str, default=",", help="decimal mark for real data; default is comma")
    ap.add_argument("--datetime_col", type=str, default=None, help="datetime column name; default uses first column for both files")
    ap.add_argument("--dpi", type=int, default=180)
    args = ap.parse_args()

    sim = read_pressure_csv(args.sim_csv, sep=args.sim_sep, decimal=args.sim_decimal, datetime_col=args.datetime_col)
    real = read_pressure_csv(args.real_csv, sep=args.real_sep, decimal=args.real_decimal, datetime_col=args.datetime_col)

    sim = clip_by_date(sim, args.start, args.end)
    real = clip_by_date(real, args.start, args.end)

    candidate_sensors = choose_common_sensors(sim, real, args.sensors)
    if args.sensor:
        if args.sensor not in candidate_sensors:
            raise ValueError(f"--sensor {args.sensor!r} is not available in both CSVs or not included by --sensors")
        sensor = str(args.sensor)
    else:
        rng = np.random.default_rng(int(args.seed))
        sensor = str(rng.choice(candidate_sensors))

    sim_s, real_s, x, x_label = align_one_sensor(
        sim[sensor],
        real[sensor],
        mode=args.align,
        resample=args.resample,
    )

    rmse_val = rmse(sim_s, real_s)
    mae_val = mae(sim_s, real_s)
    corr_val = corr(sim_s, real_s)

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(x, sim_s.to_numpy(dtype=float), label=args.sim_label, linewidth=1.4)
    ax.plot(x, real_s.to_numpy(dtype=float), label=args.real_label, linewidth=1.4)
    ax.set_title(
        f"Pressure curve comparison for sensor {sensor}\n"
        f"RMSE={rmse_val:.4f} m | MAE={mae_val:.4f} m | corr={corr_val:.4f} | rows={len(sim_s)}",
        fontsize=12,
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel("Pressure / head (m)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    subtitle = f"sim={args.sim_csv} | real={args.real_csv} | align={args.align}"
    if args.start or args.end:
        subtitle += f" | clip=[{args.start or '-inf'}, {args.end or '+inf'}]"
    fig.text(0.5, 0.01, subtitle, ha="center", va="bottom", fontsize=8)

    fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")
    print(f"Selected sensor: {sensor}")
    print(f"Aligned rows: {len(sim_s)}")
    print(f"RMSE: {rmse_val:.6f} m")
    print(f"MAE: {mae_val:.6f} m")
    print(f"Correlation: {corr_val:.6f}")


if __name__ == "__main__":
    main()
# python tests/plot_pressure_shape.py \
#   --sim_csv data/temp/ltown_2019_short_test/sensors_gt.csv \
#   --real_csv data/raw/L-TOWN/2019_SCADA_Pressures.csv \
#   --start "2019-01-01 00:00" \
#   --end "2019-01-02 00:00" \
#   --out pressure_sensor_compare.png --sensor n188