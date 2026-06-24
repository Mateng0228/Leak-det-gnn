#!/usr/bin/env python3
"""
Convert an EPANET INP file to a new logical start date and transfer Area tags.

Default conversion:
- source pattern origin: 2018-01-01 00:00
- target pattern origin: 2019-01-01 00:00
- T1 initial level: 3.41 m
- transfer trailing "; Area X" tags from a second INP file

Important:
EPANET INP files do not store an absolute calendar date. This script therefore:
1) rephases every [PATTERNS] series to the target date;
2) leaves all [TIMES] entries unchanged;
3) writes a metadata comment recording the logical target start datetime.

The implementation processes [PATTERNS] one pattern at a time, so it is suitable
for large L-TOWN_Real.inp files.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, TextIO


SECTION_RE = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]\s*(?:;.*)?$")
TOKEN_RE = re.compile(r"\S+")
AREA_RE = re.compile(r"\bArea\s+([A-Za-z0-9_.-]+)\b", re.IGNORECASE)

DEFAULT_AREA_SECTIONS = ("JUNCTIONS", "PIPES")


class ConversionError(RuntimeError):
    pass


@dataclass
class ConversionStats:
    pattern_count: int = 0
    rotated_pattern_count: int = 0
    unchanged_cycle_pattern_count: int = 0
    area_tag_count: int = 0
    tank_update_count: int = 0


def split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n") or line.endswith("\r"):
        return line[:-1], line[-1]
    return line, ""


def split_data_comment(line: str) -> tuple[str, str, str]:
    """Return (data_part_without_eol, comment_without_semicolon, eol)."""
    body, eol = split_line_ending(line)
    if ";" in body:
        data, comment = body.split(";", 1)
        return data, comment, eol
    return body, "", eol


def parse_section_header(line: str) -> str | None:
    body, _ = split_line_ending(line)
    match = SECTION_RE.match(body)
    if not match:
        return None
    return match.group(1).strip().upper()


def token_spans(data: str) -> list[re.Match[str]]:
    return list(TOKEN_RE.finditer(data))


def replace_token(line: str, token_index: int, new_value: str) -> str:
    data, comment, eol = split_data_comment(line)
    spans = token_spans(data)
    if token_index >= len(spans):
        raise ConversionError(
            f"Cannot replace token {token_index} in line: {line.rstrip()}"
        )
    span = spans[token_index]
    new_data = data[: span.start()] + new_value + data[span.end() :]
    if comment:
        return new_data + ";" + comment + eol
    return new_data + eol


def replace_pattern_values(line: str, new_values: list[str]) -> str:
    """
    Replace multiplier tokens in a [PATTERNS] data line while preserving:
    - the pattern ID
    - original spacing
    - comments
    - line endings
    """
    data, comment, eol = split_data_comment(line)
    spans = token_spans(data)
    if len(spans) < 2:
        raise ConversionError(f"Invalid [PATTERNS] line: {line.rstrip()}")
    if len(new_values) != len(spans) - 1:
        raise ConversionError("Internal error: multiplier count mismatch")

    pieces: list[str] = []
    cursor = 0
    for span, value in zip(spans[1:], new_values):
        pieces.append(data[cursor : span.start()])
        pieces.append(value)
        cursor = span.end()
    pieces.append(data[cursor:])
    new_data = "".join(pieces)

    if comment:
        return new_data + ";" + comment + eol
    return new_data + eol


def parse_epanet_time_seconds(value: str) -> float:
    """
    Parse an EPANET time value.

    Supported examples:
      0:05
      1:30:00
      0.0833333333   # decimal hours
    """
    value = value.strip()
    if ":" not in value:
        try:
            return float(value) * 3600.0
        except ValueError as exc:
            raise ConversionError(f"Invalid EPANET time value: {value}") from exc

    parts = value.split(":")
    if len(parts) not in (2, 3):
        raise ConversionError(f"Invalid EPANET time value: {value}")

    try:
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2]) if len(parts) == 3 else 0.0
    except ValueError as exc:
        raise ConversionError(f"Invalid EPANET time value: {value}") from exc

    return hours * 3600.0 + minutes * 60.0 + seconds


def parse_datetime(value: str) -> datetime:
    normalized = value.strip().replace("T", " ")
    try:
        result = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ConversionError(
            f"Invalid datetime '{value}'. Use a format such as "
            f"'2019-01-01 00:00'."
        ) from exc
    if result.tzinfo is not None:
        raise ConversionError("Use timezone-naive datetimes for EPANET conversion")
    return result


def scan_pattern_timestep(
    inp_path: Path,
    encoding: str,
) -> float:
    section: str | None = None

    with inp_path.open("r", encoding=encoding, newline="") as file:
        for line in file:
            header = parse_section_header(line)
            if header is not None:
                section = header
                continue

            if section != "TIMES":
                continue

            data, _, _ = split_data_comment(line)
            tokens = data.split()
            if len(tokens) >= 3 and [token.lower() for token in tokens[:2]] == [
                "pattern",
                "timestep",
            ]:
                seconds = parse_epanet_time_seconds(tokens[2])
                if seconds <= 0:
                    raise ConversionError("Pattern Timestep must be positive")
                return seconds

    raise ConversionError(
        f"Could not find 'Pattern Timestep' in [TIMES] of {inp_path}"
    )


def extract_area_map(
    area_inp_path: Path,
    encoding: str,
    sections: Iterable[str],
) -> dict[tuple[str, str], str]:
    wanted_sections = {section.upper() for section in sections}
    area_map: dict[tuple[str, str], str] = {}
    section: str | None = None

    with area_inp_path.open("r", encoding=encoding, newline="") as file:
        for line_number, line in enumerate(file, start=1):
            header = parse_section_header(line)
            if header is not None:
                section = header
                continue

            if section not in wanted_sections:
                continue

            data, comment, _ = split_data_comment(line)
            tokens = data.split()
            if not tokens:
                continue

            area_match = AREA_RE.search(comment)
            if not area_match:
                continue

            item_id = tokens[0]
            area_tag = f"Area {area_match.group(1)}"
            key = (section, item_id)

            previous = area_map.get(key)
            if previous is not None and previous.lower() != area_tag.lower():
                raise ConversionError(
                    f"Conflicting area tags for [{section}] {item_id}: "
                    f"'{previous}' versus '{area_tag}' "
                    f"(line {line_number} of {area_inp_path})"
                )
            area_map[key] = area_tag

    if not area_map:
        raise ConversionError(
            f"No '; Area X' tags were found in {area_inp_path}"
        )
    return area_map


def apply_area_tag(line: str, area_tag: str) -> str:
    body, eol = split_line_ending(line)

    if ";" in body:
        data, comment = body.split(";", 1)
        if AREA_RE.search(comment):
            new_comment = AREA_RE.sub(area_tag, comment, count=1)
            return data + ";" + new_comment + eol
        return body.rstrip() + f" ; {area_tag}" + eol

    return body.rstrip() + f" ; {area_tag}" + eol


def parse_pattern_data_line(line: str) -> tuple[str, list[str]] | None:
    data, _, _ = split_data_comment(line)
    spans = token_spans(data)
    if not spans:
        return None

    tokens = [match.group(0) for match in spans]
    if len(tokens) < 2:
        return None

    for multiplier in tokens[1:]:
        try:
            float(multiplier)
        except ValueError as exc:
            raise ConversionError(
                f"Non-numeric multiplier in [PATTERNS]: {line.rstrip()}"
            ) from exc

    return tokens[0], tokens[1:]


def is_section_data_line(line: str) -> bool:
    data, _, _ = split_data_comment(line)
    return bool(data.split())


class PatternGroupWriter:
    def __init__(
        self,
        output: TextIO,
        shift_steps: int,
        stats: ConversionStats,
    ) -> None:
        self.output = output
        self.shift_steps = shift_steps
        self.stats = stats
        self.current_id: str | None = None
        self.records: list[tuple[str, str, int]] = []
        self.seen_ids: set[str] = set()

    def add_raw_line(self, line: str) -> None:
        if self.current_id is None:
            self.output.write(line)
        else:
            self.records.append(("raw", line, 0))

    def add_data_line(self, line: str, pattern_id: str, value_count: int) -> None:
        if self.current_id is None:
            self._start(pattern_id)
        elif pattern_id != self.current_id:
            self.flush()
            self._start(pattern_id)

        self.records.append(("data", line, value_count))

    def _start(self, pattern_id: str) -> None:
        if pattern_id in self.seen_ids:
            raise ConversionError(
                f"Pattern ID '{pattern_id}' appears in multiple non-contiguous "
                "blocks. Reorder the source INP so each pattern is contiguous."
            )
        self.current_id = pattern_id

    def flush(self) -> None:
        if self.current_id is None:
            return

        values: list[str] = []
        for kind, line, _ in self.records:
            if kind != "data":
                continue
            parsed = parse_pattern_data_line(line)
            if parsed is None:
                raise ConversionError(
                    f"Internal error while reading pattern {self.current_id}"
                )
            pattern_id, line_values = parsed
            if pattern_id != self.current_id:
                raise ConversionError("Internal pattern grouping error")
            values.extend(line_values)

        if not values:
            raise ConversionError(
                f"Pattern '{self.current_id}' contains no multipliers"
            )

        effective_shift = self.shift_steps % len(values)
        if effective_shift:
            rotated = values[effective_shift:] + values[:effective_shift]
            self.stats.rotated_pattern_count += 1
        else:
            rotated = values
            self.stats.unchanged_cycle_pattern_count += 1

        cursor = 0
        for kind, line, value_count in self.records:
            if kind == "raw":
                self.output.write(line)
                continue

            new_values = rotated[cursor : cursor + value_count]
            self.output.write(replace_pattern_values(line, new_values))
            cursor += value_count

        if cursor != len(rotated):
            raise ConversionError("Internal pattern output length mismatch")

        self.stats.pattern_count += 1
        self.seen_ids.add(self.current_id)
        self.current_id = None
        self.records = []


def convert_inp(
    target_inp: Path,
    area_inp: Path,
    output_inp: Path,
    source_origin: datetime,
    target_origin: datetime,
    tank_id: str,
    tank_level: str,
    area_sections: tuple[str, ...],
    allow_missing_area: bool,
    input_encoding: str,
    output_encoding: str,
    add_metadata_comment: bool,
    force: bool,
) -> ConversionStats:
    if not target_inp.is_file():
        raise ConversionError(f"Target INP does not exist: {target_inp}")
    if not area_inp.is_file():
        raise ConversionError(f"Area-reference INP does not exist: {area_inp}")

    if output_inp.exists() and not force:
        raise ConversionError(
            f"Output file already exists: {output_inp}. Use --force to overwrite."
        )

    if target_inp.resolve() == output_inp.resolve():
        raise ConversionError("Output INP must be different from the target INP")

    pattern_timestep_seconds = scan_pattern_timestep(
        target_inp,
        input_encoding,
    )

    delta_seconds = (target_origin - source_origin).total_seconds()
    raw_shift_steps = delta_seconds / pattern_timestep_seconds
    rounded_shift_steps = round(raw_shift_steps)

    if abs(raw_shift_steps - rounded_shift_steps) > 1e-9:
        raise ConversionError(
            "The source-to-target datetime shift is not an integer multiple of "
            f"Pattern Timestep ({pattern_timestep_seconds} seconds)"
        )
    shift_steps = int(rounded_shift_steps)

    area_map = extract_area_map(
        area_inp,
        input_encoding,
        area_sections,
    )

    wanted_area_sections = {section.upper() for section in area_sections}
    matched_area_keys: set[tuple[str, str]] = set()
    missing_area_keys: list[tuple[str, str]] = []
    stats = ConversionStats()

    output_inp.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        prefix=output_inp.name + ".",
        suffix=".tmp",
        dir=str(output_inp.parent),
    )
    os.close(fd)
    temporary_path = Path(temporary_name)

    try:
        with target_inp.open(
            "r",
            encoding=input_encoding,
            newline="",
        ) as input_file, temporary_path.open(
            "w",
            encoding=output_encoding,
            newline="",
        ) as output_file:
            if add_metadata_comment:
                output_file.write(
                    f"; DEFAULT_START_DATETIME {target_origin.isoformat(sep=' ')}\n"
                )
                output_file.write(
                    f"; SOURCE_PATTERN_ORIGIN {source_origin.isoformat(sep=' ')}\n"
                )
                output_file.write(
                    "; Patterns rephased by convert_inp_start_and_area.py\n"
                )

            section: str | None = None
            pattern_writer = PatternGroupWriter(
                output_file,
                shift_steps,
                stats,
            )

            for line in input_file:
                header = parse_section_header(line)
                if header is not None:
                    if section == "PATTERNS":
                        pattern_writer.flush()
                    section = header
                    output_file.write(line)
                    continue

                if section == "PATTERNS":
                    parsed_pattern = parse_pattern_data_line(line)
                    if parsed_pattern is None:
                        pattern_writer.add_raw_line(line)
                    else:
                        pattern_id, values = parsed_pattern
                        pattern_writer.add_data_line(
                            line,
                            pattern_id,
                            len(values),
                        )
                    continue

                converted_line = line

                if section == "TANKS" and is_section_data_line(converted_line):
                    data, _, _ = split_data_comment(converted_line)
                    tokens = data.split()
                    if tokens and tokens[0] == tank_id:
                        if len(tokens) < 3:
                            raise ConversionError(
                                f"Invalid [TANKS] line for {tank_id}: "
                                f"{converted_line.rstrip()}"
                            )
                        converted_line = replace_token(
                            converted_line,
                            2,
                            tank_level,
                        )
                        stats.tank_update_count += 1

                if (
                    section in wanted_area_sections
                    and is_section_data_line(converted_line)
                ):
                    data, _, _ = split_data_comment(converted_line)
                    item_id = data.split()[0]
                    key = (section, item_id)
                    area_tag = area_map.get(key)

                    if area_tag is None:
                        missing_area_keys.append(key)
                    else:
                        converted_line = apply_area_tag(
                            converted_line,
                            area_tag,
                        )
                        matched_area_keys.add(key)
                        stats.area_tag_count += 1

                output_file.write(converted_line)

            if section == "PATTERNS":
                pattern_writer.flush()

        if stats.tank_update_count != 1:
            raise ConversionError(
                f"Expected exactly one [TANKS] entry for '{tank_id}', "
                f"but updated {stats.tank_update_count}"
            )

        unique_missing = sorted(set(missing_area_keys))
        if unique_missing and not allow_missing_area:
            preview = ", ".join(
                f"[{section}] {item_id}"
                for section, item_id in unique_missing[:20]
            )
            remainder = len(unique_missing) - 20
            if remainder > 0:
                preview += f", ... and {remainder} more"
            raise ConversionError(
                "Some target nodes/pipes have no Area tag in the reference INP: "
                + preview
                + ". Use --allow-missing-area to keep them unchanged."
            )

        os.replace(temporary_path, output_inp)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    unmatched_reference = sorted(set(area_map) - matched_area_keys)
    if unmatched_reference:
        print(
            f"Warning: {len(unmatched_reference)} Area-tagged entries in the "
            "reference INP were not present in the target INP.",
            file=sys.stderr,
        )

    print(f"Pattern timestep: {pattern_timestep_seconds:g} seconds")
    print(f"Logical source origin: {source_origin}")
    print(f"Logical target origin: {target_origin}")
    print(f"Pattern shift: {shift_steps} timestep(s)")
    print(f"Patterns processed: {stats.pattern_count}")
    print(f"Patterns effectively rotated: {stats.rotated_pattern_count}")
    print(
        "Patterns unchanged because shift was a full cycle: "
        f"{stats.unchanged_cycle_pattern_count}"
    )
    print(f"Tank '{tank_id}' initial level set to: {tank_level}")
    print(f"Area tags transferred: {stats.area_tag_count}")
    if missing_area_keys and allow_missing_area:
        print(
            f"Area tags missing and left unchanged: "
            f"{len(set(missing_area_keys))}"
        )
    print(f"Output written to: {output_inp}")

    return stats


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rephase EPANET demand patterns to 2019-01-01, set T1 initial "
            "level, and transfer '; Area X' tags from a reference INP."
        )
    )
    parser.add_argument(
        "target_inp",
        type=Path,
        help="INP file to convert, e.g. L-TOWN_Real.inp",
    )
    parser.add_argument(
        "area_inp",
        type=Path,
        help="Reference INP containing trailing '; Area X' tags",
    )
    parser.add_argument(
        "output_inp",
        type=Path,
        help="Converted output INP",
    )
    parser.add_argument(
        "--source-origin",
        default="2018-01-01 00:00",
        help="Logical datetime of the first source multiplier",
    )
    parser.add_argument(
        "--target-origin",
        default="2019-01-01 00:00",
        help="Logical datetime that should become multiplier index 0",
    )
    parser.add_argument(
        "--tank-id",
        default="T1",
        help="Tank ID whose initial level should be changed",
    )
    parser.add_argument(
        "--tank-level",
        default="3.41",
        help="New initial level for --tank-id",
    )
    parser.add_argument(
        "--area-sections",
        nargs="+",
        default=list(DEFAULT_AREA_SECTIONS),
        help=(
            "Sections from which Area tags are transferred. "
            "Default: JUNCTIONS PIPES"
        ),
    )
    parser.add_argument(
        "--allow-missing-area",
        action="store_true",
        help=(
            "Do not fail when a target node/pipe has no Area tag in the "
            "reference INP"
        ),
    )
    parser.add_argument(
        "--input-encoding",
        default="utf-8-sig",
        help="Encoding used to read both INP files",
    )
    parser.add_argument(
        "--output-encoding",
        default="utf-8",
        help="Encoding used to write the converted INP",
    )
    parser.add_argument(
        "--no-metadata-comment",
        action="store_true",
        help="Do not add logical start-date comments at the top of the output",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    try:
        convert_inp(
            target_inp=args.target_inp,
            area_inp=args.area_inp,
            output_inp=args.output_inp,
            source_origin=parse_datetime(args.source_origin),
            target_origin=parse_datetime(args.target_origin),
            tank_id=args.tank_id,
            tank_level=args.tank_level,
            area_sections=tuple(
                section.upper() for section in args.area_sections
            ),
            allow_missing_area=args.allow_missing_area,
            input_encoding=args.input_encoding,
            output_encoding=args.output_encoding,
            add_metadata_comment=not args.no_metadata_comment,
            force=args.force,
        )
    except (ConversionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
