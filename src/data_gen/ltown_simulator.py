from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import tempfile
import time
from array import array
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import wntr
import yaml

from config_io import SimConfig
from leak_simulator import (
    LeakRecord,
    LeakScenario,
    LeakSimExecutor,
    enable_wntr_leak_area_setter,
)


INP_INFO_FORMAT_VERSION = 1
PATTERN_PLACEHOLDER = "; __LTOWN_PATTERN_PLACEHOLDER__"
PATTERN_VALUES_FILENAME = "pattern_values.npy"
NETWORK_TEMPLATE_FILENAME = "network_template.inp"
MANIFEST_FILENAME = "manifest.json"

DEFAULT_BACKGROUND_LEAKS: Tuple[Tuple[str, float], ...] = (
    ("p257", 0.011843),
    ("p427", 0.0090731),
    ("p810", 0.010028),
    ("p654", 0.0087735),
)

LTOWN_MONITORED_LINK_FLOW_IDS: Tuple[str, ...] = (
    "p227",
    "p235",
    "PUMP_1",
)

SECTION_RE = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]\s*(?:;.*)?$")
SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class LTownSimulationError(RuntimeError):
    pass


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _set_attr(obj: Any, name: str, value: Any) -> None:
    try:
        setattr(obj, name, value)
    except Exception:
        object.__setattr__(obj, name, value)


def _boolean_switches(obj: Any) -> Dict[str, bool]:
    """Return boolean config switches without depending on one config class."""
    if obj is None:
        return {}

    raw: Any = None
    if isinstance(obj, Mapping):
        raw = dict(obj)
    elif is_dataclass(obj):
        raw = asdict(obj)
    elif hasattr(obj, "model_dump"):
        try:
            raw = obj.model_dump()
        except Exception:
            raw = None
    elif hasattr(obj, "dict"):
        try:
            raw = obj.dict()
        except Exception:
            raw = None
    elif hasattr(obj, "__dict__"):
        try:
            raw = vars(obj)
        except Exception:
            raw = None

    if not isinstance(raw, Mapping):
        return {}

    switches: Dict[str, bool] = {}
    for key, value in raw.items():
        if isinstance(value, (bool, np.bool_)):
            switches[str(key)] = bool(value)
    return switches


def _pattern_demand_fast_path_decision(noise_switches: Any) -> Tuple[bool, Dict[str, bool]]:
    """
    Decide whether the compact INP can be used without demand-pattern rebuilding.

    ``structure`` and ``sensor`` noise do not require demand-pattern processing.
    Every other enabled boolean switch is treated conservatively as potentially
    demand/pattern related. If the switch object cannot be inspected, the
    inherited processing path is retained.
    """
    switches = _boolean_switches(noise_switches)
    if not switches:
        return False, switches

    unrelated_switches = {
        "structure",
        "structure_noise",
        "sensor",
        "sensor_noise",
        "measurement",
        "measurement_noise",
    }
    relevant = {
        name: enabled
        for name, enabled in switches.items()
        if name.strip().lower() not in unrelated_switches
    }
    return not any(relevant.values()), switches


def _section_name(line: str) -> Optional[str]:
    match = SECTION_RE.match(line.rstrip("\r\n"))
    if match is None:
        return None
    return match.group(1).strip().upper()


def _strip_comment(line: str) -> str:
    return line.split(";", 1)[0].strip()


def _parse_epanet_time_seconds(value: str) -> float:
    text = str(value).strip()
    if ":" not in text:
        try:
            return float(text) * 3600.0
        except ValueError as exc:
            raise LTownSimulationError(f"Invalid EPANET time value: {value}") from exc

    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise LTownSimulationError(f"Invalid EPANET time value: {value}")
    try:
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2]) if len(parts) == 3 else 0.0
    except ValueError as exc:
        raise LTownSimulationError(f"Invalid EPANET time value: {value}") from exc
    return hours * 3600.0 + minutes * 60.0 + seconds


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            block = file.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    cleaned = SAFE_ID_RE.sub("_", str(value).strip()).strip("_")
    return cleaned or "item"


def _datetime(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp


def _seconds_since_midnight(timestamp: pd.Timestamp) -> int:
    ts = _datetime(timestamp)
    return int(
        ts.hour * 3600
        + ts.minute * 60
        + ts.second
        + ts.microsecond // 1_000_000
    )


def _result_datetime_index(
    result_index: pd.Index,
    simulation_start: pd.Timestamp,
) -> pd.DatetimeIndex:
    if isinstance(result_index, pd.DatetimeIndex):
        index = result_index
        if index.tz is not None:
            index = index.tz_localize(None)
        return index

    numeric = pd.to_numeric(pd.Index(result_index), errors="coerce")
    if np.isnan(np.asarray(numeric, dtype=float)).any():
        raise LTownSimulationError(
            "WNTR result index is neither a DatetimeIndex nor elapsed seconds"
        )
    return pd.DatetimeIndex(
        simulation_start + pd.to_timedelta(np.asarray(numeric, dtype=float), unit="s")
    )


def _jsonable_record(record: LeakRecord) -> Dict[str, Any]:
    if is_dataclass(record):
        raw = asdict(record)
    else:
        raw = dict(vars(record))
    for key in ("start_datetime", "peak_datetime", "end_datetime"):
        if raw.get(key) is not None:
            raw[key] = _datetime(raw[key]).isoformat(sep=" ")
    return raw


def _write_float_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index_label="datetime", float_format="%.4f")


def _extract_ltown_link_flows_m3h(
    results: Any,
    *,
    result_time_index: pd.DatetimeIndex,
    output_start: pd.Timestamp,
    output_end: pd.Timestamp,
) -> pd.DataFrame:
    """Extract the three official L-Town link-flow channels.

    Values are converted from WNTR's SI flow unit (m^3/s) to m^3/h.
    The original sign is preserved so flow direction remains observable.
    """
    if "flowrate" not in results.link:
        raise LTownSimulationError(
            "WNTR results contain no link['flowrate']"
        )

    flowrate_all = results.link["flowrate"].copy()
    if len(flowrate_all.index) != len(result_time_index):
        raise LTownSimulationError(
            "Link flow result length does not match node pressure result length"
        )
    flowrate_all.index = result_time_index

    missing = [
        link_id
        for link_id in LTOWN_MONITORED_LINK_FLOW_IDS
        if link_id not in flowrate_all.columns
    ]
    if missing:
        raise LTownSimulationError(
            "Monitored L-Town links are missing from flow results: "
            + ", ".join(missing)
        )

    output_mask = (
        (flowrate_all.index >= output_start)
        & (flowrate_all.index <= output_end)
    )
    return (
        flowrate_all.loc[
            output_mask,
            list(LTOWN_MONITORED_LINK_FLOW_IDS),
        ]
        .astype(float)
        * 3600.0
    )


def _copy_record_with_pipe(record: LeakRecord, pipe_id: str) -> LeakRecord:
    if is_dataclass(record):
        return replace(record, pipe_id=pipe_id)
    return LeakRecord(
        leak_id=record.leak_id,
        pipe_id=pipe_id,
        leak_type=record.leak_type,
        start_datetime=record.start_datetime,
        peak_datetime=record.peak_datetime,
        end_datetime=record.end_datetime,
        leak_diameter_m=record.leak_diameter_m,
        discharge_coeff=getattr(record, "discharge_coeff", None),
    )




def _is_step_aligned(
    timestamp: pd.Timestamp,
    *,
    origin: pd.Timestamp,
    step_seconds: int,
    tolerance_seconds: float = 1e-6,
) -> bool:
    delta = float((_datetime(timestamp) - _datetime(origin)).total_seconds())
    quotient = delta / float(step_seconds)
    return math.isclose(
        quotient,
        round(quotient),
        rel_tol=0.0,
        abs_tol=float(tolerance_seconds) / float(step_seconds),
    )


def load_historical_leak_records(
    leakage_config_path: str | Path,
    *,
    step_seconds: Optional[int] = None,
    alignment_origin: Optional[pd.Timestamp] = None,
) -> List[LeakRecord]:
    """
    Load the official BattleDIM-style ``leakages`` list.

    Expected YAML entries::

        leakages:
        - # linkID, startTime, endTime, leakDiameter (m), leakType, peakTime
        - p257, 2018-01-08 13:30, 2019-12-31 23:55, 0.011843, incipient, 2018-01-25 08:30

    Comment-only list items are parsed as ``None`` by PyYAML and are ignored.
    """
    path = Path(leakage_config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Historical leakage config does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)

    if not isinstance(payload, Mapping):
        raise LTownSimulationError(
            f"Historical leakage config must contain a YAML mapping: {path}"
        )

    raw_items = payload.get("leakages")
    if not isinstance(raw_items, list):
        raise LTownSimulationError(
            f"Historical leakage config has no list-valued 'leakages': {path}"
        )

    if step_seconds is not None:
        step_seconds = int(step_seconds)
        if step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        if alignment_origin is None:
            raise ValueError(
                "alignment_origin is required when step_seconds is provided"
            )
        alignment_origin = _datetime(alignment_origin)

    records: List[LeakRecord] = []
    seen_signatures: set[Tuple[str, pd.Timestamp, pd.Timestamp]] = set()

    for raw_index, raw_item in enumerate(raw_items, start=1):
        if raw_item is None:
            continue

        if isinstance(raw_item, str):
            parts = [part.strip() for part in raw_item.split(",")]
        elif isinstance(raw_item, Sequence) and not isinstance(
            raw_item, (bytes, bytearray)
        ):
            parts = [str(part).strip() for part in raw_item]
        else:
            raise LTownSimulationError(
                f"Unsupported leakage entry #{raw_index}: {raw_item!r}"
            )

        if not any(parts):
            continue
        if len(parts) != 6:
            raise LTownSimulationError(
                f"Leakage entry #{raw_index} must contain 6 comma-separated "
                f"fields, got {len(parts)}: {raw_item!r}"
            )

        (
            pipe_id,
            start_text,
            end_text,
            diameter_text,
            leak_type_text,
            peak_text,
        ) = parts

        if not pipe_id:
            raise LTownSimulationError(
                f"Leakage entry #{raw_index} has an empty link ID"
            )

        try:
            start_datetime = _datetime(start_text)
            end_datetime = _datetime(end_text)
            diameter_m = float(diameter_text)
        except Exception as exc:
            raise LTownSimulationError(
                f"Invalid leakage entry #{raw_index}: {raw_item!r}"
            ) from exc

        if diameter_m <= 0:
            raise LTownSimulationError(
                f"Leakage entry #{raw_index} has non-positive diameter: "
                f"{diameter_m}"
            )
        if end_datetime <= start_datetime:
            raise LTownSimulationError(
                f"Leakage entry #{raw_index} has end <= start: {raw_item!r}"
            )

        leak_type = leak_type_text.strip().lower()
        if leak_type not in {"abrupt", "incipient"}:
            raise LTownSimulationError(
                f"Leakage entry #{raw_index} has unsupported leak type "
                f"'{leak_type_text}'"
            )

        peak_datetime: Optional[pd.Timestamp]
        if peak_text:
            try:
                peak_datetime = _datetime(peak_text)
            except Exception as exc:
                raise LTownSimulationError(
                    f"Invalid peak time in leakage entry #{raw_index}: "
                    f"{raw_item!r}"
                ) from exc
        else:
            peak_datetime = None

        if leak_type == "incipient":
            if peak_datetime is None:
                raise LTownSimulationError(
                    f"Incipient leakage entry #{raw_index} requires peakTime"
                )
            if not (
                start_datetime < peak_datetime <= end_datetime
            ):
                raise LTownSimulationError(
                    f"Incipient leakage entry #{raw_index} must satisfy "
                    f"start < peak <= end: {raw_item!r}"
                )
        else:
            if peak_datetime is not None and peak_datetime != start_datetime:
                raise LTownSimulationError(
                    f"Abrupt leakage entry #{raw_index} must have an empty "
                    f"peakTime or peakTime == startTime: {raw_item!r}"
                )
            peak_datetime = start_datetime

        if step_seconds is not None and alignment_origin is not None:
            for label, timestamp in (
                ("startTime", start_datetime),
                ("endTime", end_datetime),
                ("peakTime", peak_datetime),
            ):
                if timestamp is None:
                    continue
                if not _is_step_aligned(
                    timestamp,
                    origin=alignment_origin,
                    step_seconds=step_seconds,
                ):
                    raise LTownSimulationError(
                        f"Leakage entry #{raw_index} {label}={timestamp} "
                        f"is not aligned to {step_seconds}-second steps "
                        f"relative to {alignment_origin}"
                    )

        signature = (str(pipe_id), start_datetime, end_datetime)
        if signature in seen_signatures:
            raise LTownSimulationError(
                f"Duplicate historical leakage record: {raw_item!r}"
            )
        seen_signatures.add(signature)

        records.append(
            LeakRecord(
                leak_id=f"H{len(records) + 1:03d}",
                pipe_id=str(pipe_id),
                leak_type=leak_type,
                start_datetime=start_datetime,
                peak_datetime=peak_datetime,
                end_datetime=end_datetime,
                leak_diameter_m=float(diameter_m),
                discharge_coeff=None,
            )
        )

    if not records:
        raise LTownSimulationError(
            f"No valid historical leakage records were found in {path}"
        )

    return records


def prepare_ltown_inp_info(
    source_inp: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    encoding: str = "utf-8-sig",
) -> Path:
    """
    Parse a large INP once into a read-only resource directory.

    Output:
      network_template.inp  - original INP with [PATTERNS] replaced by a placeholder
      pattern_values.npy    - all multipliers in one float64 array
      manifest.json         - pattern offsets, lengths, timestep, and source fingerprint

    The function is intentionally independent of dataset scheduling. A generation script
    may call it once before starting workers, then pass the directory to every executor.
    """
    source_path = Path(source_inp).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()

    if not source_path.is_file():
        raise FileNotFoundError(f"Source INP does not exist: {source_path}")

    if destination.exists():
        if not overwrite:
            manifest_path = destination / MANIFEST_FILENAME
            if manifest_path.is_file():
                return destination
            raise FileExistsError(
                f"INP information directory exists but is incomplete: {destination}"
            )
        shutil.rmtree(destination)

    destination.mkdir(parents=True, exist_ok=False)
    template_path = destination / NETWORK_TEMPLATE_FILENAME
    raw_values_path = destination / "pattern_values.raw"
    npy_values_path = destination / PATTERN_VALUES_FILENAME

    section: Optional[str] = None
    pattern_timestep_seconds: Optional[float] = None
    pattern_start_seconds: Optional[float] = None
    patterns: List[Dict[str, Any]] = []
    seen_pattern_ids: set[str] = set()
    current_pattern_id: Optional[str] = None
    current_pattern_offset = 0
    current_pattern_length = 0
    total_values = 0
    placeholder_written = False

    def finalize_pattern() -> None:
        nonlocal current_pattern_id, current_pattern_offset, current_pattern_length
        if current_pattern_id is None:
            return
        if current_pattern_length <= 0:
            raise LTownSimulationError(
                f"Pattern '{current_pattern_id}' contains no multipliers"
            )
        patterns.append(
            {
                "id": current_pattern_id,
                "offset": int(current_pattern_offset),
                "length": int(current_pattern_length),
            }
        )
        seen_pattern_ids.add(current_pattern_id)
        current_pattern_id = None
        current_pattern_length = 0

    try:
        with source_path.open("r", encoding=encoding, newline="") as source, \
             template_path.open("w", encoding="utf-8", newline="") as template, \
             raw_values_path.open("wb") as raw_values:

            for line_number, line in enumerate(source, start=1):
                header = _section_name(line)
                if header is not None:
                    if section == "PATTERNS":
                        finalize_pattern()
                    section = header

                    if section == "PATTERNS":
                        template.write(line)
                        template.write(PATTERN_PLACEHOLDER + "\n")
                        placeholder_written = True
                    else:
                        template.write(line)
                    continue

                if section == "PATTERNS":
                    data = _strip_comment(line)
                    if not data:
                        continue
                    tokens = data.split()
                    if len(tokens) < 2:
                        continue

                    pattern_id = tokens[0]
                    if current_pattern_id is None:
                        if pattern_id in seen_pattern_ids:
                            raise LTownSimulationError(
                                f"Pattern '{pattern_id}' is non-contiguous "
                                f"(line {line_number})"
                            )
                        current_pattern_id = pattern_id
                        current_pattern_offset = total_values
                    elif pattern_id != current_pattern_id:
                        finalize_pattern()
                        if pattern_id in seen_pattern_ids:
                            raise LTownSimulationError(
                                f"Pattern '{pattern_id}' is non-contiguous "
                                f"(line {line_number})"
                            )
                        current_pattern_id = pattern_id
                        current_pattern_offset = total_values

                    try:
                        values = array("d", (float(value) for value in tokens[1:]))
                    except ValueError as exc:
                        raise LTownSimulationError(
                            f"Invalid multiplier at line {line_number}: {line.rstrip()}"
                        ) from exc

                    values.tofile(raw_values)
                    count = len(values)
                    current_pattern_length += count
                    total_values += count
                    continue

                template.write(line)

                if section == "TIMES":
                    tokens = _strip_comment(line).split()
                    lowered = [token.lower() for token in tokens]
                    if len(tokens) >= 3 and lowered[:2] == ["pattern", "timestep"]:
                        pattern_timestep_seconds = _parse_epanet_time_seconds(tokens[2])
                    elif len(tokens) >= 3 and lowered[:2] == ["pattern", "start"]:
                        pattern_start_seconds = _parse_epanet_time_seconds(tokens[2])

            if section == "PATTERNS":
                finalize_pattern()

        if not placeholder_written:
            raise LTownSimulationError("Source INP has no [PATTERNS] section")
        if pattern_timestep_seconds is None or pattern_timestep_seconds <= 0:
            raise LTownSimulationError(
                "Could not read a positive Pattern Timestep from [TIMES]"
            )
        if not patterns:
            raise LTownSimulationError("No pattern multipliers were parsed")

        source_values = np.memmap(
            raw_values_path,
            dtype=np.float64,
            mode="r",
            shape=(total_values,),
        )
        target_values = np.lib.format.open_memmap(
            npy_values_path,
            mode="w+",
            dtype=np.float64,
            shape=(total_values,),
        )
        chunk = 1_000_000
        for start in range(0, total_values, chunk):
            stop = min(total_values, start + chunk)
            target_values[start:stop] = source_values[start:stop]
        target_values.flush()
        del target_values
        del source_values
        raw_values_path.unlink(missing_ok=True)

        source_stat = source_path.stat()
        manifest = {
            "format": "ltown_inp_info",
            "format_version": INP_INFO_FORMAT_VERSION,
            "source_inp_name": source_path.name,
            "source_inp_path": str(source_path),
            "source_size_bytes": int(source_stat.st_size),
            "source_mtime_ns": int(source_stat.st_mtime_ns),
            "source_sha256": _sha256_file(source_path),
            "network_template": NETWORK_TEMPLATE_FILENAME,
            "pattern_values": PATTERN_VALUES_FILENAME,
            "pattern_values_dtype": "float64",
            "pattern_timestep_seconds": float(pattern_timestep_seconds),
            "pattern_start_seconds": float(pattern_start_seconds or 0.0),
            "pattern_count": len(patterns),
            "pattern_value_count": int(total_values),
            "patterns": patterns,
        }
        with (destination / MANIFEST_FILENAME).open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)

    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise

    return destination


class LTownInpInfo:
    """Read-only view over a prepared INP information directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser().resolve()
        manifest_path = self.directory / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing INP manifest: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as file:
            self.manifest = json.load(file)

        if self.manifest.get("format") != "ltown_inp_info":
            raise LTownSimulationError(
                f"Unsupported INP information format in {manifest_path}"
            )
        if int(self.manifest.get("format_version", -1)) != INP_INFO_FORMAT_VERSION:
            raise LTownSimulationError(
                "Unsupported INP information version: "
                f"{self.manifest.get('format_version')}"
            )

        self.template_path = self.directory / self.manifest["network_template"]
        self.values_path = self.directory / self.manifest["pattern_values"]
        if not self.template_path.is_file():
            raise FileNotFoundError(f"Missing network template: {self.template_path}")
        if not self.values_path.is_file():
            raise FileNotFoundError(f"Missing pattern array: {self.values_path}")

        self.pattern_timestep_seconds = float(
            self.manifest["pattern_timestep_seconds"]
        )
        self.pattern_start_seconds = float(
            self.manifest.get("pattern_start_seconds", 0.0)
        )
        if self.pattern_timestep_seconds <= 0:
            raise LTownSimulationError("Pattern timestep must be positive")
        if abs(self.pattern_start_seconds) > 1e-9:
            raise LTownSimulationError(
                "ltown_simulator_v1 currently requires Pattern Start = 0"
            )

        self.patterns = list(self.manifest["patterns"])
        expected_count = int(self.manifest["pattern_value_count"])
        self.values = np.load(self.values_path, mmap_mode="r")
        if self.values.dtype != np.float64:
            raise LTownSimulationError(
                f"Expected float64 pattern array, got {self.values.dtype}"
            )
        if self.values.ndim != 1 or int(self.values.shape[0]) != expected_count:
            raise LTownSimulationError(
                f"Pattern array shape mismatch: {self.values.shape}, "
                f"expected ({expected_count},)"
            )

    def _window_values(
        self,
        pattern: Mapping[str, Any],
        start_step: int,
        count: int,
    ) -> np.ndarray:
        offset = int(pattern["offset"])
        length = int(pattern["length"])
        if length <= 0:
            raise LTownSimulationError(
                f"Pattern '{pattern['id']}' has invalid length {length}"
            )

        local_indices = (start_step + np.arange(count, dtype=np.int64)) % length
        return np.asarray(self.values[offset + local_indices], dtype=np.float64)

    def write_window_inp(
        self,
        output_path: str | Path,
        *,
        pattern_origin_datetime: pd.Timestamp,
        simulation_start_datetime: pd.Timestamp,
        simulation_end_datetime: pd.Timestamp,
        values_per_line: int = 6,
    ) -> Dict[str, Any]:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        origin = _datetime(pattern_origin_datetime)
        simulation_start = _datetime(simulation_start_datetime)
        simulation_end = _datetime(simulation_end_datetime)
        if simulation_end < simulation_start:
            raise ValueError("simulation_end_datetime precedes simulation_start_datetime")

        delta_seconds = (simulation_start - origin).total_seconds()
        start_step_float = delta_seconds / self.pattern_timestep_seconds
        start_step = int(round(start_step_float))
        if not math.isclose(
            start_step_float,
            start_step,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise LTownSimulationError(
                "Simulation start is not aligned to Pattern Timestep: "
                f"start={simulation_start}, origin={origin}, "
                f"step={self.pattern_timestep_seconds}s"
            )

        duration_seconds = (simulation_end - simulation_start).total_seconds()
        count_float = duration_seconds / self.pattern_timestep_seconds
        count_steps = int(math.floor(count_float + 1e-12))
        pattern_points = count_steps + 1

        placeholder_count = 0
        with self.template_path.open("r", encoding="utf-8", newline="") as template, \
             output.open("w", encoding="utf-8", newline="") as target:
            for line in template:
                if line.rstrip("\r\n") != PATTERN_PLACEHOLDER:
                    target.write(line)
                    continue

                placeholder_count += 1
                for pattern in self.patterns:
                    pattern_id = str(pattern["id"])
                    values = self._window_values(pattern, start_step, pattern_points)
                    for begin in range(0, pattern_points, values_per_line):
                        chunk = values[begin : begin + values_per_line]
                        serialized = " ".join(format(float(value), ".15g") for value in chunk)
                        target.write(f" {pattern_id} {serialized}\n")

        if placeholder_count != 1:
            output.unlink(missing_ok=True)
            raise LTownSimulationError(
                f"Expected exactly one pattern placeholder, found {placeholder_count}"
            )

        return {
            "pattern_start_step": int(start_step),
            "compact_pattern_points": int(pattern_points),
            "pattern_timestep_seconds": float(self.pattern_timestep_seconds),
            "pattern_count": len(self.patterns),
        }


class LTownSimExecutor(LeakSimExecutor):
    """
    L-Town-specific single-scenario executor.

    Parameters
    ----------
    cfg:
        Existing SimConfig. cfg.simulation.start_datetime is interpreted as the
        absolute datetime corresponding to pattern index 0.
    inp_info_dir:
        Optional read-only INP information directory produced by
        prepare_ltown_inp_info(). It is deliberately not part of YAML.
    """

    def __init__(
        self,
        cfg: SimConfig,
        inp_info_dir: Optional[str | Path] = None,
    ) -> None:
        super().__init__(cfg)
        self.inp_info_dir = (
            None if inp_info_dir is None else Path(inp_info_dir).expanduser().resolve()
        )
        self._inp_info: Optional[LTownInpInfo] = None
        self._temporary_info_dir: Optional[tempfile.TemporaryDirectory[str]] = None

    @staticmethod
    def prepare_inp_info(
        source_inp: str | Path,
        output_dir: str | Path,
        *,
        overwrite: bool = False,
        encoding: str = "utf-8-sig",
    ) -> Path:
        return prepare_ltown_inp_info(
            source_inp,
            output_dir,
            overwrite=overwrite,
            encoding=encoding,
        )

    def close(self) -> None:
        self._inp_info = None
        if self._temporary_info_dir is not None:
            self._temporary_info_dir.cleanup()
            self._temporary_info_dir = None

    def __enter__(self) -> "LTownSimExecutor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _get_inp_info(self) -> LTownInpInfo:
        if self._inp_info is not None:
            return self._inp_info

        if self.inp_info_dir is not None:
            self._inp_info = LTownInpInfo(self.inp_info_dir)
            return self._inp_info

        source_inp = Path(self.cfg.paths.inp_path).expanduser().resolve()
        self._temporary_info_dir = tempfile.TemporaryDirectory(
            prefix="ltown_inp_info_"
        )
        prepared_dir = Path(self._temporary_info_dir.name) / "info"
        prepare_ltown_inp_info(
            source_inp,
            prepared_dir,
            overwrite=False,
        )
        self._inp_info = LTownInpInfo(prepared_dir)
        return self._inp_info

    def prepare_window_inp(
        self,
        *,
        simulation_start_datetime: pd.Timestamp,
        simulation_end_datetime: pd.Timestamp,
        output_path: str | Path,
    ) -> Dict[str, Any]:
        info = self._get_inp_info()
        return info.write_window_inp(
            output_path,
            pattern_origin_datetime=_datetime(
                self.cfg.simulation.start_datetime
            ),
            simulation_start_datetime=_datetime(simulation_start_datetime),
            simulation_end_datetime=_datetime(simulation_end_datetime),
        )

    @staticmethod
    def _configure_network_options(
        wn: Any,
        cfg: SimConfig,
        *,
        duration_seconds: int,
        step_min: int,
        simulation_start: pd.Timestamp,
    ) -> None:
        step_seconds = int(step_min) * 60
        wn.options.time.duration = int(duration_seconds)
        wn.options.time.hydraulic_timestep = step_seconds
        wn.options.time.report_timestep = step_seconds
        try:
            wn.options.time.quality_timestep = step_seconds
        except Exception:
            pass

        # Keep the INP text unchanged, but preserve actual clock time for any
        # clock-time controls that may exist.
        try:
            wn.options.time.start_clocktime = _seconds_since_midnight(
                simulation_start
            )
        except Exception:
            pass

        solver = _get_attr(_get_attr(cfg, "simulation"), "solver")
        if solver is None:
            return

        headloss = _get_attr(solver, "headloss")
        if headloss is not None:
            normalized = str(headloss).strip()
            mapping = {
                "Hazen-Williams": "H-W",
                "Darcy-Weisbach": "D-W",
                "Chezy-Manning": "C-M",
            }
            wn.options.hydraulic.headloss = mapping.get(normalized, normalized)

        accuracy = _get_attr(solver, "accuracy")
        if accuracy is not None:
            wn.options.hydraulic.accuracy = float(accuracy)

        trials = _get_attr(solver, "trials")
        if trials is not None:
            wn.options.hydraulic.trials = int(trials)

        unbalanced = _get_attr(solver, "unbalanced")
        if unbalanced is not None:
            mode = _get_attr(unbalanced, "mode")
            if mode is not None:
                wn.options.hydraulic.unbalanced = str(mode)
            unbalanced_trials = _get_attr(unbalanced, "trials")
            if unbalanced_trials is not None:
                try:
                    wn.options.hydraulic.unbalanced_value = int(
                        unbalanced_trials
                    )
                except Exception:
                    pass

    @staticmethod
    def _split_pipe_inplace(
        wn: Any,
        *,
        pipe_id: str,
        new_pipe_id: str,
        new_node_id: str,
        split_at_point: float = 0.5,
        add_pipe_at_end: bool = True,
    ) -> Any:
        split_function = getattr(wntr.morph, "split_pipe", None)
        if split_function is None:
            raise LTownSimulationError("wntr.morph.split_pipe is unavailable")

        kwargs = {
            "split_at_point": float(split_at_point),
            "add_pipe_at_end": bool(add_pipe_at_end),
        }
        try:
            signature = inspect.signature(split_function)
            if "return_copy" in signature.parameters:
                kwargs["return_copy"] = False
        except (TypeError, ValueError):
            pass

        result = split_function(
            wn,
            pipe_id,
            new_pipe_id,
            new_node_id,
            **kwargs,
        )
        return wn if result is None else result

    def _inject_background_leaks(
        self,
        wn: Any,
        *,
        duration_seconds: int,
        step_seconds: int,
        discharge_coeff: float,
    ) -> Tuple[Any, Dict[str, str], Dict[str, str]]:
        """
        Return:
          updated wn,
          original pipe -> background leak node,
          original pipe -> second pipe segment used for a possible scenario leak.
        """
        pipe_to_node: Dict[str, str] = {}
        pipe_to_second_segment: Dict[str, str] = {}

        for pipe_id, diameter_m in DEFAULT_BACKGROUND_LEAKS:
            if pipe_id not in wn.pipe_name_list:
                raise LTownSimulationError(
                    f"Background leak pipe '{pipe_id}' is absent from the INP"
                )

            suffix = _safe_name(pipe_id)
            new_node_id = f"LBGN_{suffix}"
            new_pipe_id = f"LBGP_{suffix}"
            if new_node_id in wn.node_name_list or new_pipe_id in wn.link_name_list:
                raise LTownSimulationError(
                    f"Reserved background-leak ID already exists for {pipe_id}"
                )

            wn = self._split_pipe_inplace(
                wn,
                pipe_id=pipe_id,
                new_pipe_id=new_pipe_id,
                new_node_id=new_node_id,
                split_at_point=0.5,
                add_pipe_at_end=True,
            )

            area_m2 = math.pi * float(diameter_m) ** 2 / 4.0
            node = wn.get_node(new_node_id)
            node.add_leak(
                wn,
                area=area_m2,
                discharge_coeff=float(discharge_coeff),
                start_time=0,
                end_time=int(duration_seconds + step_seconds),
            )
            pipe_to_node[pipe_id] = new_node_id
            pipe_to_second_segment[pipe_id] = new_pipe_id

        return wn, pipe_to_node, pipe_to_second_segment

    @staticmethod
    def _build_runtime_cfg(
        cfg: SimConfig,
        *,
        compact_inp_path: Path,
        simulation_start: pd.Timestamp,
    ) -> SimConfig:
        runtime_cfg = copy.deepcopy(cfg)
        _set_attr(runtime_cfg.paths, "inp_path", str(compact_inp_path))
        _set_attr(
            runtime_cfg.simulation,
            "start_datetime",
            simulation_start.isoformat(sep=" "),
        )
        _set_attr(runtime_cfg.simulation, "warmup_days", 0)
        return runtime_cfg

    @staticmethod
    def _build_runtime_scenario(
        scenario: LeakScenario,
        *,
        simulation_start: pd.Timestamp,
        duration_seconds: int,
        pipe_segment_alias: Mapping[str, str],
    ) -> Tuple[LeakScenario, Dict[str, str]]:
        original_pipe_counts: Dict[str, int] = {}
        effective_records: List[LeakRecord] = []
        effective_to_original: Dict[str, str] = {}

        for record in scenario.leak_records:
            original_pipe = str(record.pipe_id)
            original_pipe_counts[original_pipe] = (
                original_pipe_counts.get(original_pipe, 0) + 1
            )
            if original_pipe_counts[original_pipe] > 1:
                raise LTownSimulationError(
                    "ltown_simulator_v1 does not support multiple scenario leak "
                    f"records on the same original pipe: {original_pipe}"
                )

            effective_pipe = pipe_segment_alias.get(original_pipe, original_pipe)
            effective_records.append(
                _copy_record_with_pipe(record, effective_pipe)
            )
            effective_to_original[effective_pipe] = original_pipe

        runtime_scenario = LeakScenario(
            scenario_id=scenario.scenario_id,
            start_datetime=simulation_start,
            duration_seconds=int(duration_seconds),
            leak_records=effective_records,
        )
        return runtime_scenario, effective_to_original


    @staticmethod
    def _select_historical_replay_records(
        records: Sequence[LeakRecord],
        *,
        simulation_start: pd.Timestamp,
        simulation_end: pd.Timestamp,
        background_diameter_abs_tol: float = 1e-9,
        background_diameter_rel_tol: float = 1e-6,
    ) -> Tuple[List[LeakRecord], List[LeakRecord]]:
        """
        Separate default background records from non-background replay records.

        The four default L-Town background leaks are always injected by the
        dedicated background-leak path. Matching records in the official list
        are therefore validated and removed to prevent double injection.
        """
        background_diameters = {
            str(pipe_id): float(diameter_m)
            for pipe_id, diameter_m in DEFAULT_BACKGROUND_LEAKS
        }
        matched_background: List[LeakRecord] = []
        selected_non_background: List[LeakRecord] = []
        seen_background_pipes: set[str] = set()

        for record in records:
            pipe_id = str(record.pipe_id)
            start_datetime = _datetime(record.start_datetime)
            end_datetime = _datetime(record.end_datetime)
            peak_datetime = (
                start_datetime
                if getattr(record, "peak_datetime", None) is None
                else _datetime(record.peak_datetime)
            )

            if pipe_id in background_diameters:
                expected_diameter = background_diameters[pipe_id]
                actual_diameter = float(record.leak_diameter_m)
                if not math.isclose(
                    actual_diameter,
                    expected_diameter,
                    rel_tol=float(background_diameter_rel_tol),
                    abs_tol=float(background_diameter_abs_tol),
                ):
                    raise LTownSimulationError(
                        f"Historical record for default background pipe "
                        f"'{pipe_id}' has diameter {actual_diameter}, expected "
                        f"{expected_diameter}"
                    )
                if pipe_id in seen_background_pipes:
                    raise LTownSimulationError(
                        f"Multiple historical records match default background "
                        f"pipe '{pipe_id}'"
                    )
                seen_background_pipes.add(pipe_id)

                # The v1.3 replay mode is intended for 2019, where all four
                # default background leaks have already reached peak and remain
                # active throughout the replay interval.
                if peak_datetime > simulation_start:
                    raise LTownSimulationError(
                        f"Default background leak '{pipe_id}' has not reached "
                        f"peak at simulation_start={simulation_start}. "
                        "The v1.3 default-background shortcut is intended for "
                        "2019 replay windows."
                    )
                if end_datetime < simulation_end:
                    raise LTownSimulationError(
                        f"Default background leak '{pipe_id}' ends at "
                        f"{end_datetime}, before simulation_end={simulation_end}"
                    )
                matched_background.append(record)
                continue

            # No hydraulic effect if the leak is already over at the simulation
            # start or begins strictly after the simulation end.
            if end_datetime <= simulation_start:
                continue
            if start_datetime > simulation_end:
                continue
            selected_non_background.append(record)

        return selected_non_background, matched_background

    @staticmethod
    def _historical_area_fraction(
        *,
        timestamp: pd.Timestamp,
        start_datetime: pd.Timestamp,
        peak_datetime: pd.Timestamp,
        ramp_shape: str,
    ) -> float:
        if timestamp <= start_datetime:
            return 0.0
        if timestamp >= peak_datetime:
            return 1.0

        denominator = float(
            (peak_datetime - start_datetime).total_seconds()
        )
        if denominator <= 0:
            return 1.0
        progress = float(
            (timestamp - start_datetime).total_seconds()
        ) / denominator
        progress = min(max(progress, 0.0), 1.0)

        normalized_shape = str(ramp_shape).strip().lower()
        if normalized_shape == "quadratic":
            return progress * progress
        if normalized_shape == "linear":
            return progress
        raise ValueError(
            f"Unsupported historical ramp_shape={ramp_shape!r}; "
            "expected 'linear' or 'quadratic'"
        )

    def _inject_historical_replay_leaks(
        self,
        wn: Any,
        *,
        records: Sequence[LeakRecord],
        simulation_start: pd.Timestamp,
        simulation_end: pd.Timestamp,
        step_seconds: int,
        ramp_update_minutes: int,
        ramp_shape: str,
        default_discharge_coeff: float,
        pipe_segment_alias: Mapping[str, str],
    ) -> Tuple[Any, List[Dict[str, Any]]]:
        """
        Inject historical leaks on their absolute timeline.

        Incipient leaks use the same area-ramp convention as the existing
        quadratic simulator path: quadratic means leak area grows with the
        square of normalized time from start to peak. If the simulation begins
        during growth, the initial area is set to the already-reached value and
        later controls continue on the original absolute ramp grid.
        """
        if int(ramp_update_minutes) <= 0:
            raise ValueError("ramp_update_minutes must be positive")
        ramp_update_seconds = int(ramp_update_minutes) * 60
        duration_seconds = int(
            (simulation_end - simulation_start).total_seconds()
        )

        from wntr.network.controls import Control, ControlAction

        injected: List[Dict[str, Any]] = []

        for record_index, record in enumerate(records, start=1):
            original_pipe = str(record.pipe_id)
            effective_pipe = str(
                pipe_segment_alias.get(original_pipe, original_pipe)
            )
            if effective_pipe not in wn.pipe_name_list:
                raise LTownSimulationError(
                    f"Historical leak pipe '{original_pipe}' "
                    f"(effective segment '{effective_pipe}') is absent "
                    "from the compact INP"
                )

            safe_pipe = _safe_name(original_pipe)
            safe_leak = _safe_name(str(record.leak_id))
            new_node_id = (
                f"LHRN_{record_index:03d}_{safe_pipe}_{safe_leak}"
            )
            new_pipe_id = (
                f"LHRP_{record_index:03d}_{safe_pipe}_{safe_leak}"
            )
            if (
                new_node_id in wn.node_name_list
                or new_pipe_id in wn.link_name_list
            ):
                raise LTownSimulationError(
                    f"Reserved historical-replay ID already exists: "
                    f"{new_node_id} / {new_pipe_id}"
                )

            wn = self._split_pipe_inplace(
                wn,
                pipe_id=effective_pipe,
                new_pipe_id=new_pipe_id,
                new_node_id=new_node_id,
                split_at_point=0.5,
                add_pipe_at_end=True,
            )

            start_datetime = _datetime(record.start_datetime)
            end_datetime = _datetime(record.end_datetime)
            peak_datetime = (
                start_datetime
                if getattr(record, "peak_datetime", None) is None
                else _datetime(record.peak_datetime)
            )
            leak_type = str(record.leak_type).strip().lower()
            if leak_type not in {"abrupt", "incipient"}:
                raise LTownSimulationError(
                    f"Unsupported historical leak type: {record.leak_type}"
                )

            active_start = max(start_datetime, simulation_start)
            if active_start > simulation_end or end_datetime <= simulation_start:
                continue

            full_area_m2 = (
                math.pi * float(record.leak_diameter_m) ** 2 / 4.0
            )
            discharge_coeff = getattr(record, "discharge_coeff", None)
            if discharge_coeff is None:
                discharge_coeff = float(default_discharge_coeff)
            else:
                discharge_coeff = float(discharge_coeff)

            if leak_type == "abrupt" or active_start >= peak_datetime:
                initial_fraction = 1.0
            else:
                initial_fraction = self._historical_area_fraction(
                    timestamp=active_start,
                    start_datetime=start_datetime,
                    peak_datetime=peak_datetime,
                    ramp_shape=ramp_shape,
                )
            initial_area_m2 = full_area_m2 * initial_fraction

            start_time_seconds = max(
                0,
                int(round(
                    (active_start - simulation_start).total_seconds()
                )),
            )
            if end_datetime <= simulation_end:
                end_time_seconds = max(
                    0,
                    int(round(
                        (end_datetime - simulation_start).total_seconds()
                    )),
                )
            else:
                end_time_seconds = duration_seconds + int(step_seconds)

            node = wn.get_node(new_node_id)
            node.add_leak(
                wn,
                area=float(initial_area_m2),
                discharge_coeff=float(discharge_coeff),
                start_time=int(start_time_seconds),
                end_time=int(end_time_seconds),
            )

            control_count = 0
            if (
                leak_type == "incipient"
                and active_start < peak_datetime
                and start_datetime < peak_datetime
            ):
                elapsed_at_active_start = max(
                    0.0,
                    float(
                        (active_start - start_datetime).total_seconds()
                    ),
                )
                next_grid_index = (
                    int(math.floor(
                        elapsed_at_active_start
                        / float(ramp_update_seconds)
                    ))
                    + 1
                )
                update_datetime = (
                    start_datetime
                    + pd.Timedelta(
                        seconds=next_grid_index * ramp_update_seconds
                    )
                )
                last_scheduled_datetime: Optional[pd.Timestamp] = None

                while (
                    update_datetime < peak_datetime
                    and update_datetime <= simulation_end
                ):
                    fraction = self._historical_area_fraction(
                        timestamp=update_datetime,
                        start_datetime=start_datetime,
                        peak_datetime=peak_datetime,
                        ramp_shape=ramp_shape,
                    )
                    action = ControlAction(
                        node,
                        "leak_area",
                        float(full_area_m2 * fraction),
                    )
                    run_at = int(round(
                        (update_datetime - simulation_start).total_seconds()
                    ))
                    control = Control._time_control(
                        wn,
                        run_at,
                        "SIM_TIME",
                        False,
                        action,
                    )
                    control_name = (
                        f"LHR_AREA_{record_index:03d}_{control_count:06d}"
                    )
                    wn.add_control(control_name, control)
                    control_count += 1
                    last_scheduled_datetime = update_datetime
                    update_datetime += pd.Timedelta(
                        seconds=ramp_update_seconds
                    )

                if (
                    peak_datetime <= simulation_end
                    and peak_datetime > active_start
                    and peak_datetime != last_scheduled_datetime
                ):
                    action = ControlAction(
                        node,
                        "leak_area",
                        float(full_area_m2),
                    )
                    run_at = int(round(
                        (peak_datetime - simulation_start).total_seconds()
                    ))
                    control = Control._time_control(
                        wn,
                        run_at,
                        "SIM_TIME",
                        False,
                        action,
                    )
                    control_name = (
                        f"LHR_AREA_{record_index:03d}_{control_count:06d}"
                    )
                    wn.add_control(control_name, control)
                    control_count += 1

            injected.append(
                {
                    "leak_id": str(record.leak_id),
                    "original_pipe_id": original_pipe,
                    "effective_pipe_id": effective_pipe,
                    "leak_node_id": new_node_id,
                    "new_pipe_id": new_pipe_id,
                    "leak_type": leak_type,
                    "start_datetime": start_datetime,
                    "peak_datetime": peak_datetime,
                    "end_datetime": end_datetime,
                    "leak_diameter_m": float(record.leak_diameter_m),
                    "full_area_m2": float(full_area_m2),
                    "initial_area_fraction": float(initial_fraction),
                    "initial_area_m2": float(initial_area_m2),
                    "discharge_coeff": float(discharge_coeff),
                    "area_control_count": int(control_count),
                }
            )

        return wn, injected

    def run_scenario(
        self,
        scenario: LeakScenario,
        *,
        ramp_update_minutes: int = 60,
        ramp_shape: str = "quadratic",
        default_discharge_coeff: float = 0.75,
    ) -> Dict[str, str]:
        cfg = self.cfg
        step_min = int(cfg.simulation.timestep_min)
        if step_min <= 0:
            raise ValueError("cfg.simulation.timestep_min must be positive")
        step_seconds = step_min * 60

        output_start = _datetime(scenario.start_datetime)
        output_end = output_start + pd.Timedelta(
            seconds=int(scenario.duration_seconds)
        )
        warmup_days = float(_get_attr(cfg.simulation, "warmup_days", 0) or 0)
        if warmup_days < 0:
            raise ValueError("warmup_days must be non-negative")
        warmup_seconds = int(round(warmup_days * 86400.0))

        simulation_start = output_start - pd.Timedelta(seconds=warmup_seconds)
        simulation_end = output_end
        simulation_duration_seconds = int(
            (simulation_end - simulation_start).total_seconds()
        )

        output_root = Path(cfg.paths.output_dir)
        scenario_dir = output_root / str(scenario.scenario_id)
        scenario_dir.mkdir(parents=True, exist_ok=True)

        compact_inp_path = scenario_dir / "_tmp_ltown_window.inp"
        sensors_path = scenario_dir / "sensors.csv"
        sensors_gt_path = scenario_dir / "sensors_gt.csv"
        leak_path = scenario_dir / "leak_flow_m3h.csv"
        link_flows_path = scenario_dir / "link_flows_m3h.csv"
        diagnostics_path = scenario_dir / "ltown_diagnostics.csv"
        meta_path = scenario_dir / "meta.json"

        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        compact_meta = self.prepare_window_inp(
            simulation_start_datetime=simulation_start,
            simulation_end_datetime=simulation_end,
            output_path=compact_inp_path,
        )
        timings["compact_inp_prepare_seconds"] = time.perf_counter() - t0

        runtime_cfg = self._build_runtime_cfg(
            cfg,
            compact_inp_path=compact_inp_path,
            simulation_start=simulation_start,
        )
        runtime = LeakSimExecutor(runtime_cfg)

        pattern_demand_fast_path, noise_switch_snapshot = (
            _pattern_demand_fast_path_decision(runtime_cfg.noise_switches)
        )
        required_methods = [
            "_apply_structure_noise",
            "_inject_leaks_with_ramp",
            "_apply_sensor_noise",
        ]
        if not pattern_demand_fast_path:
            required_methods.append("_apply_pattern_and_demand_noise")
        missing_methods = [
            name for name in required_methods if not hasattr(runtime, name)
        ]
        if missing_methods:
            raise LTownSimulationError(
                "The installed leak_simulator.py is incompatible; missing: "
                + ", ".join(missing_methods)
            )

        t0 = time.perf_counter()
        wn = wntr.network.WaterNetworkModel(str(compact_inp_path))
        timings["network_load_seconds"] = time.perf_counter() - t0

        self._configure_network_options(
            wn,
            runtime_cfg,
            duration_seconds=simulation_duration_seconds,
            step_min=step_min,
            simulation_start=simulation_start,
        )

        time_index_all = pd.date_range(
            start=simulation_start,
            end=simulation_end,
            freq=pd.Timedelta(minutes=step_min),
        )

        if bool(_get_attr(runtime_cfg.noise_switches, "structure", False)):
            runtime._apply_structure_noise(wn)

        # runtime_cfg.simulation.start_datetime equals simulation_start, therefore
        # the inherited pattern logic sees zero absolute offset. When all
        # demand/pattern-related noise switches are disabled, the compact INP is
        # already final and can be used directly without rebuilding node patterns.
        t0 = time.perf_counter()
        if not pattern_demand_fast_path:
            runtime._apply_pattern_and_demand_noise(
                wn,
                time_index=time_index_all,
                step_min=step_min,
            )
        timings["pattern_demand_processing_seconds"] = (
            time.perf_counter() - t0
        )

        enable_wntr_leak_area_setter()

        t0 = time.perf_counter()
        wn, background_pipe_to_node, background_pipe_to_segment = (
            self._inject_background_leaks(
                wn,
                duration_seconds=simulation_duration_seconds,
                step_seconds=step_seconds,
                discharge_coeff=float(default_discharge_coeff),
            )
        )

        runtime_scenario, effective_to_original = self._build_runtime_scenario(
            scenario,
            simulation_start=simulation_start,
            duration_seconds=simulation_duration_seconds,
            pipe_segment_alias=background_pipe_to_segment,
        )
        scenario_pipe_to_node = runtime._inject_leaks_with_ramp(
            wn,
            runtime_scenario,
            ramp_update_minutes=int(ramp_update_minutes),
            ramp_shape=str(ramp_shape),
            default_discharge_coeff=float(default_discharge_coeff),
        )
        timings["leak_injection_seconds"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        simulator = wntr.sim.WNTRSimulator(wn)
        results = simulator.run_sim()
        timings["hydraulic_simulation_seconds"] = time.perf_counter() - t0

        if "pressure" not in results.node:
            raise LTownSimulationError("WNTR results contain no node pressure")
        result_time_index = _result_datetime_index(
            results.node["pressure"].index,
            simulation_start,
        )

        pressure_all = results.node["pressure"].copy()
        pressure_all.index = result_time_index
        output_mask = (
            (pressure_all.index >= output_start)
            & (pressure_all.index <= output_end)
        )
        pressure_output = pressure_all.loc[output_mask]

        configured_sensors = list(cfg.sensors.pressure_node_ids)
        sensor_nodes = [
            node_id for node_id in configured_sensors
            if node_id in pressure_output.columns
        ]
        if not sensor_nodes:
            raise LTownSimulationError(
                "None of cfg.sensors.pressure_node_ids are present in results"
            )

        label_df = pressure_output.loc[:, sensor_nodes].copy()
        sensor_df = runtime._apply_sensor_noise(label_df.copy())
        link_flows_df = _extract_ltown_link_flows_m3h(
            results,
            result_time_index=result_time_index,
            output_start=output_start,
            output_end=output_end,
        )

        if "leak_demand" not in results.node:
            raise LTownSimulationError(
                "WNTR results contain no node['leak_demand']; "
                "the installed WNTR leak patch may be missing"
            )
        leak_raw = results.node["leak_demand"].copy()
        leak_raw.index = result_time_index
        leak_output = leak_raw.loc[output_mask]

        original_pipe_columns = list(
            dict.fromkeys(str(record.pipe_id) for record in scenario.leak_records)
        )
        leak_df = pd.DataFrame(
            0.0,
            index=leak_output.index,
            columns=original_pipe_columns,
        )
        for effective_pipe, leak_node in scenario_pipe_to_node.items():
            if leak_node not in leak_output.columns:
                continue
            original_pipe = effective_to_original.get(
                str(effective_pipe),
                str(effective_pipe),
            )
            if original_pipe not in leak_df.columns:
                leak_df[original_pipe] = 0.0
            flow_m3h = (
                leak_output[leak_node]
                .astype(float)
                .clip(lower=0.0)
                * 3600.0
            )
            leak_df[original_pipe] += flow_m3h

        diagnostics = pd.DataFrame(index=result_time_index)
        if "head" in results.node and "T1" in results.node["head"].columns:
            tank = wn.get_node("T1")
            tank_elevation = float(getattr(tank, "elevation", 0.0))
            diagnostics["T1_level_m"] = (
                results.node["head"]["T1"].astype(float).to_numpy()
                - tank_elevation
            )
        elif "T1" in pressure_all.columns:
            diagnostics["T1_level_m"] = pressure_all["T1"].astype(float).to_numpy()

        if "flowrate" in results.link and "PUMP_1" in results.link["flowrate"].columns:
            diagnostics["PUMP_1_flow_m3h"] = (
                results.link["flowrate"]["PUMP_1"].astype(float).to_numpy()
                * 3600.0
            )
        if "status" in results.link and "PUMP_1" in results.link["status"].columns:
            diagnostics["PUMP_1_status"] = (
                results.link["status"]["PUMP_1"].astype(float).to_numpy()
            )

        for pipe_id, leak_node in background_pipe_to_node.items():
            column_name = f"background_{pipe_id}_flow_m3h"
            if leak_node in leak_raw.columns:
                diagnostics[column_name] = (
                    leak_raw[leak_node].astype(float).clip(lower=0.0).to_numpy()
                    * 3600.0
                )
            else:
                diagnostics[column_name] = np.nan

        diagnostics.index = result_time_index

        t0 = time.perf_counter()
        _write_float_csv(sensor_df, sensors_path)
        _write_float_csv(label_df, sensors_gt_path)
        _write_float_csv(leak_df, leak_path)
        _write_float_csv(link_flows_df, link_flows_path)
        _write_float_csv(diagnostics, diagnostics_path)

        source_mode = (
            "inp_info_dir" if self.inp_info_dir is not None else "source_inp_fallback"
        )
        meta = {
            "config_meta": {
                "version": _get_attr(cfg.meta, "version"),
                "random_seed": _get_attr(cfg.meta, "random_seed"),
            },
            "paths": {
                "inp_path": str(cfg.paths.inp_path),
                "inp_info_dir": (
                    None if self.inp_info_dir is None else str(self.inp_info_dir)
                ),
                "output_dir": str(cfg.paths.output_dir),
                "scenario_dir": str(scenario_dir),
            },
            "simulation": {
                "pattern_origin_datetime": _datetime(
                    cfg.simulation.start_datetime
                ).isoformat(sep=" "),
                "simulation_start_datetime": simulation_start.isoformat(sep=" "),
                "output_start_datetime": output_start.isoformat(sep=" "),
                "simulation_end_datetime": simulation_end.isoformat(sep=" "),
                "duration_seconds": int(scenario.duration_seconds),
                "duration_days": float(scenario.duration_seconds) / 86400.0,
                "warmup_days": warmup_days,
                "warmup_seconds": warmup_seconds,
                "timestep_min": step_min,
                "n_time_steps_after_warmup": int(len(label_df)),
                "n_time_steps_full": int(len(diagnostics)),
            },
            "scenario": {
                "scenario_id": str(scenario.scenario_id),
                "n_leaks": len(scenario.leak_records),
                "leak_records": [
                    _jsonable_record(record)
                    for record in scenario.leak_records
                ],
                "ramp_update_minutes": int(ramp_update_minutes),
                "ramp_shape": str(ramp_shape),
                "default_discharge_coeff": float(default_discharge_coeff),
            },
            "ltown": {
                "version": "v1.4",
                "inp_source_mode": source_mode,
                "compact_inp": compact_meta,
                "background_leaks": [
                    {
                        "pipe_id": pipe_id,
                        "leak_diameter_m": diameter_m,
                        "discharge_coeff": float(default_discharge_coeff),
                        "fully_active_from_simulation_start": True,
                    }
                    for pipe_id, diameter_m in DEFAULT_BACKGROUND_LEAKS
                ],
                "background_leaks_excluded_from_label_csv": True,
                "pattern_demand_processing": {
                    "mode": (
                        "compact_inp_direct"
                        if pattern_demand_fast_path
                        else "inherited_noise_pipeline"
                    ),
                    "fast_path": bool(pattern_demand_fast_path),
                    "noise_switches": noise_switch_snapshot,
                },
                "pump_control_assistance": False,
                "tank_level_source": "inp_default",
                "monitored_link_flows": {
                    "link_ids": list(LTOWN_MONITORED_LINK_FLOW_IDS),
                    "unit": "m3/h",
                    "flow_direction_preserved": True,
                    "warmup_excluded": True,
                },
            },
            "timings": timings,
            "outputs": {
                "sensors_csv": str(sensors_path),
                "sensors_gt_csv": str(sensors_gt_path),
                "leak_flow_m3h_csv": str(leak_path),
                "link_flows_m3h_csv": str(link_flows_path),
                "ltown_diagnostics_csv": str(diagnostics_path),
            },
        }
        timings["result_export_seconds"] = time.perf_counter() - t0
        with meta_path.open("w", encoding="utf-8") as file:
            json.dump(meta, file, ensure_ascii=False, indent=2)

        compact_inp_path.unlink(missing_ok=True)

        return {
            "scenario_dir": str(scenario_dir),
            "sensors_path": str(sensors_path),
            "sensors_gt_path": str(sensors_gt_path),
            "leak_path": str(leak_path),
            "link_flows_path": str(link_flows_path),
            "meta_path": str(meta_path),
            "diagnostics_path": str(diagnostics_path),
        }

    def run_historical_replay(
        self,
        scenario: LeakScenario,
        leakage_config_path: str | Path,
        *,
        ramp_update_minutes: Optional[int] = None,
        ramp_shape: str = "quadratic",
        default_discharge_coeff: float = 0.75,
        background_diameter_abs_tol: float = 1e-9,
        background_diameter_rel_tol: float = 1e-6,
    ) -> Dict[str, str]:
        """
        Replay the official historical leakage timeline without any noise.

        ``scenario`` only defines scenario_id, output start, and output duration.
        ``scenario.leak_records`` are intentionally ignored in this mode.

        The official YAML ``leakages`` list is parsed from
        ``leakage_config_path``. The four default 2019 background leaks remain
        injected through the dedicated background path and matching YAML entries
        are validated and de-duplicated.
        """
        cfg = self.cfg
        step_min = int(cfg.simulation.timestep_min)
        if step_min <= 0:
            raise ValueError("cfg.simulation.timestep_min must be positive")
        step_seconds = step_min * 60

        if ramp_update_minutes is None:
            ramp_update_minutes = step_min
        ramp_update_minutes = int(ramp_update_minutes)
        if ramp_update_minutes <= 0:
            raise ValueError("ramp_update_minutes must be positive")
        normalized_ramp_shape = str(ramp_shape).strip().lower()
        if normalized_ramp_shape not in {"linear", "quadratic"}:
            raise ValueError(
                "ramp_shape must be either 'linear' or 'quadratic'"
            )

        output_start = _datetime(scenario.start_datetime)
        output_end = output_start + pd.Timedelta(
            seconds=int(scenario.duration_seconds)
        )
        warmup_days = float(
            _get_attr(cfg.simulation, "warmup_days", 0) or 0
        )
        if warmup_days < 0:
            raise ValueError("warmup_days must be non-negative")
        warmup_seconds = int(round(warmup_days * 86400.0))

        simulation_start = (
            output_start - pd.Timedelta(seconds=warmup_seconds)
        )
        simulation_end = output_end
        simulation_duration_seconds = int(
            (simulation_end - simulation_start).total_seconds()
        )

        output_root = Path(cfg.paths.output_dir)
        scenario_dir = output_root / str(scenario.scenario_id)
        scenario_dir.mkdir(parents=True, exist_ok=True)

        compact_inp_path = scenario_dir / "_tmp_ltown_window.inp"
        sensors_path = scenario_dir / "sensors.csv"
        sensors_gt_path = scenario_dir / "sensors_gt.csv"
        leak_path = scenario_dir / "leak_flow_m3h.csv"
        link_flows_path = scenario_dir / "link_flows_m3h.csv"
        diagnostics_path = scenario_dir / "ltown_diagnostics.csv"
        meta_path = scenario_dir / "meta.json"

        timings: Dict[str, float] = {}

        t0 = time.perf_counter()
        historical_records_all = load_historical_leak_records(
            leakage_config_path,
            step_seconds=step_seconds,
            alignment_origin=_datetime(
                cfg.simulation.start_datetime
            ),
        )
        (
            historical_records,
            matched_background_records,
        ) = self._select_historical_replay_records(
            historical_records_all,
            simulation_start=simulation_start,
            simulation_end=simulation_end,
            background_diameter_abs_tol=(
                background_diameter_abs_tol
            ),
            background_diameter_rel_tol=(
                background_diameter_rel_tol
            ),
        )
        timings["historical_config_parse_seconds"] = (
            time.perf_counter() - t0
        )

        t0 = time.perf_counter()
        compact_meta = self.prepare_window_inp(
            simulation_start_datetime=simulation_start,
            simulation_end_datetime=simulation_end,
            output_path=compact_inp_path,
        )
        timings["compact_inp_prepare_seconds"] = (
            time.perf_counter() - t0
        )

        t0 = time.perf_counter()
        wn = wntr.network.WaterNetworkModel(
            str(compact_inp_path)
        )
        timings["network_load_seconds"] = (
            time.perf_counter() - t0
        )

        self._configure_network_options(
            wn,
            cfg,
            duration_seconds=simulation_duration_seconds,
            step_min=step_min,
            simulation_start=simulation_start,
        )

        # Historical replay is deliberately a no-noise fast path:
        # no structure noise, no pattern/demand reconstruction, and no
        # sensor noise. The compact INP already contains the original
        # absolute-time-aligned patterns.
        enable_wntr_leak_area_setter()

        t0 = time.perf_counter()
        (
            wn,
            background_pipe_to_node,
            background_pipe_to_segment,
        ) = self._inject_background_leaks(
            wn,
            duration_seconds=simulation_duration_seconds,
            step_seconds=step_seconds,
            discharge_coeff=float(default_discharge_coeff),
        )
        wn, historical_injected = (
            self._inject_historical_replay_leaks(
                wn,
                records=historical_records,
                simulation_start=simulation_start,
                simulation_end=simulation_end,
                step_seconds=step_seconds,
                ramp_update_minutes=ramp_update_minutes,
                ramp_shape=normalized_ramp_shape,
                default_discharge_coeff=float(
                    default_discharge_coeff
                ),
                pipe_segment_alias=background_pipe_to_segment,
            )
        )
        timings["leak_injection_seconds"] = (
            time.perf_counter() - t0
        )

        t0 = time.perf_counter()
        simulator = wntr.sim.WNTRSimulator(wn)
        results = simulator.run_sim()
        timings["hydraulic_simulation_seconds"] = (
            time.perf_counter() - t0
        )

        if "pressure" not in results.node:
            raise LTownSimulationError(
                "WNTR results contain no node pressure"
            )
        result_time_index = _result_datetime_index(
            results.node["pressure"].index,
            simulation_start,
        )

        pressure_all = results.node["pressure"].copy()
        pressure_all.index = result_time_index
        output_mask = (
            (pressure_all.index >= output_start)
            & (pressure_all.index <= output_end)
        )
        pressure_output = pressure_all.loc[output_mask]

        configured_sensors = list(
            cfg.sensors.pressure_node_ids
        )
        sensor_nodes = [
            node_id
            for node_id in configured_sensors
            if node_id in pressure_output.columns
        ]
        if not sensor_nodes:
            raise LTownSimulationError(
                "None of cfg.sensors.pressure_node_ids are "
                "present in results"
            )

        label_df = pressure_output.loc[
            :, sensor_nodes
        ].copy()
        sensor_df = label_df.copy()
        link_flows_df = _extract_ltown_link_flows_m3h(
            results,
            result_time_index=result_time_index,
            output_start=output_start,
            output_end=output_end,
        )

        if "leak_demand" not in results.node:
            raise LTownSimulationError(
                "WNTR results contain no node['leak_demand']; "
                "the installed WNTR leak patch may be missing"
            )
        leak_raw = results.node["leak_demand"].copy()
        leak_raw.index = result_time_index
        leak_output = leak_raw.loc[output_mask]

        replay_pipe_columns = list(
            dict.fromkeys(
                str(item["original_pipe_id"])
                for item in historical_injected
            )
        )
        leak_df = pd.DataFrame(
            0.0,
            index=leak_output.index,
            columns=replay_pipe_columns,
        )
        for item in historical_injected:
            leak_node = str(item["leak_node_id"])
            original_pipe = str(
                item["original_pipe_id"]
            )
            if leak_node not in leak_output.columns:
                continue
            if original_pipe not in leak_df.columns:
                leak_df[original_pipe] = 0.0
            leak_df[original_pipe] += (
                leak_output[leak_node]
                .astype(float)
                .clip(lower=0.0)
                * 3600.0
            )

        diagnostics = pd.DataFrame(
            index=result_time_index
        )
        if (
            "head" in results.node
            and "T1" in results.node["head"].columns
        ):
            tank = wn.get_node("T1")
            tank_elevation = float(
                getattr(tank, "elevation", 0.0)
            )
            diagnostics["T1_level_m"] = (
                results.node["head"]["T1"]
                .astype(float)
                .to_numpy()
                - tank_elevation
            )
        elif "T1" in pressure_all.columns:
            diagnostics["T1_level_m"] = (
                pressure_all["T1"]
                .astype(float)
                .to_numpy()
            )

        if (
            "flowrate" in results.link
            and "PUMP_1"
            in results.link["flowrate"].columns
        ):
            diagnostics["PUMP_1_flow_m3h"] = (
                results.link["flowrate"]["PUMP_1"]
                .astype(float)
                .to_numpy()
                * 3600.0
            )
        if (
            "status" in results.link
            and "PUMP_1"
            in results.link["status"].columns
        ):
            diagnostics["PUMP_1_status"] = (
                results.link["status"]["PUMP_1"]
                .astype(float)
                .to_numpy()
            )

        for (
            pipe_id,
            leak_node,
        ) in background_pipe_to_node.items():
            column_name = (
                f"background_{pipe_id}_flow_m3h"
            )
            if leak_node in leak_raw.columns:
                diagnostics[column_name] = (
                    leak_raw[leak_node]
                    .astype(float)
                    .clip(lower=0.0)
                    .to_numpy()
                    * 3600.0
                )
            else:
                diagnostics[column_name] = np.nan

        diagnostics.index = result_time_index

        t0 = time.perf_counter()
        _write_float_csv(sensor_df, sensors_path)
        _write_float_csv(label_df, sensors_gt_path)
        _write_float_csv(leak_df, leak_path)
        _write_float_csv(link_flows_df, link_flows_path)
        _write_float_csv(
            diagnostics,
            diagnostics_path,
        )

        source_mode = (
            "inp_info_dir"
            if self.inp_info_dir is not None
            else "source_inp_fallback"
        )
        meta = {
            "config_meta": {
                "version": _get_attr(
                    cfg.meta, "version"
                ),
                "random_seed": _get_attr(
                    cfg.meta, "random_seed"
                ),
            },
            "paths": {
                "inp_path": str(
                    cfg.paths.inp_path
                ),
                "inp_info_dir": (
                    None
                    if self.inp_info_dir is None
                    else str(self.inp_info_dir)
                ),
                "historical_leakage_config_path": str(
                    Path(leakage_config_path)
                    .expanduser()
                    .resolve()
                ),
                "output_dir": str(
                    cfg.paths.output_dir
                ),
                "scenario_dir": str(scenario_dir),
            },
            "simulation": {
                "pattern_origin_datetime": _datetime(
                    cfg.simulation.start_datetime
                ).isoformat(sep=" "),
                "simulation_start_datetime": (
                    simulation_start.isoformat(
                        sep=" "
                    )
                ),
                "output_start_datetime": (
                    output_start.isoformat(sep=" ")
                ),
                "simulation_end_datetime": (
                    simulation_end.isoformat(
                        sep=" "
                    )
                ),
                "duration_seconds": int(
                    scenario.duration_seconds
                ),
                "duration_days": (
                    float(
                        scenario.duration_seconds
                    )
                    / 86400.0
                ),
                "warmup_days": warmup_days,
                "warmup_seconds": warmup_seconds,
                "timestep_min": step_min,
                "n_time_steps_after_warmup": int(
                    len(label_df)
                ),
                "n_time_steps_full": int(
                    len(diagnostics)
                ),
            },
            "scenario": {
                "scenario_id": str(
                    scenario.scenario_id
                ),
                "scenario_leak_records_ignored": [
                    _jsonable_record(record)
                    for record
                    in scenario.leak_records
                ],
            },
            "historical_replay": {
                "enabled": True,
                "noise_forced_off": True,
                "structure_noise_applied": False,
                "pattern_noise_applied": False,
                "demand_noise_applied": False,
                "sensor_noise_applied": False,
                "total_yaml_leak_count": int(
                    len(historical_records_all)
                ),
                "matched_background_yaml_count": int(
                    len(
                        matched_background_records
                    )
                ),
                "selected_non_background_count": int(
                    len(historical_records)
                ),
                "injected_non_background_count": int(
                    len(historical_injected)
                ),
                "ramp_update_minutes": int(
                    ramp_update_minutes
                ),
                "incipient_ramp_shape": (
                    normalized_ramp_shape
                ),
                "incipient_ramp_shape_source": (
                    "assumed_from_observed_curve"
                ),
                "historical_records": [
                    _jsonable_record(record)
                    for record
                    in historical_records
                ],
                "matched_background_records": [
                    _jsonable_record(record)
                    for record
                    in matched_background_records
                ],
                "injected_records": [
                    {
                        **{
                            key: value
                            for key, value
                            in item.items()
                            if key
                            not in {
                                "start_datetime",
                                "peak_datetime",
                                "end_datetime",
                            }
                        },
                        "start_datetime": item[
                            "start_datetime"
                        ].isoformat(sep=" "),
                        "peak_datetime": item[
                            "peak_datetime"
                        ].isoformat(sep=" "),
                        "end_datetime": item[
                            "end_datetime"
                        ].isoformat(sep=" "),
                    }
                    for item in historical_injected
                ],
            },
            "ltown": {
                "version": "v1.4",
                "inp_source_mode": source_mode,
                "compact_inp": compact_meta,
                "background_leaks": [
                    {
                        "pipe_id": pipe_id,
                        "leak_diameter_m": (
                            diameter_m
                        ),
                        "discharge_coeff": float(
                            default_discharge_coeff
                        ),
                        "fully_active_from_simulation_start": True,
                    }
                    for (
                        pipe_id,
                        diameter_m,
                    ) in DEFAULT_BACKGROUND_LEAKS
                ],
                "background_leaks_excluded_from_label_csv": True,
                "pump_control_assistance": False,
                "tank_level_source": "inp_default",
                "monitored_link_flows": {
                    "link_ids": list(LTOWN_MONITORED_LINK_FLOW_IDS),
                    "unit": "m3/h",
                    "flow_direction_preserved": True,
                    "warmup_excluded": True,
                },
            },
            "timings": timings,
            "outputs": {
                "sensors_csv": str(
                    sensors_path
                ),
                "sensors_gt_csv": str(
                    sensors_gt_path
                ),
                "leak_flow_m3h_csv": str(
                    leak_path
                ),
                "link_flows_m3h_csv": str(
                    link_flows_path
                ),
                "ltown_diagnostics_csv": str(
                    diagnostics_path
                ),
            },
        }
        timings["result_export_seconds"] = (
            time.perf_counter() - t0
        )
        with meta_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                meta,
                file,
                ensure_ascii=False,
                indent=2,
            )

        compact_inp_path.unlink(missing_ok=True)

        return {
            "scenario_dir": str(scenario_dir),
            "sensors_path": str(sensors_path),
            "sensors_gt_path": str(
                sensors_gt_path
            ),
            "leak_path": str(leak_path),
            "link_flows_path": str(link_flows_path),
            "meta_path": str(meta_path),
            "diagnostics_path": str(
                diagnostics_path
            ),
        }

