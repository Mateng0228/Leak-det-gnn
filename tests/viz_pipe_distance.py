#!/usr/bin/env python3
"""Compute pipe-to-candidate average distance and visualize selected pipes on a WDN map.

Example:
    python pipe_distance_viz.py \
        --inp data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
        --anchor p101 \
        --candidates p23,p45,p102 \
        --out outputs/anchor_candidates.png

Candidate pipes can also be read from a text file, one pipe id per line, or from a JSON detector event with top-level candidates[{pipe_id, rank, ...}]:
    python pipe_distance_viz.py --inp net.inp --anchor p101 --candidates-file candidates.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx


def make_candidate_colors(num_candidates: int, *, cmap_name: str = "Oranges") -> List[Tuple[float, float, float, float]]:
    """Generate same-hue candidate colors from dark to light in input order.

    The first candidate gets the darkest orange, and the last candidate gets the lightest one.
    We avoid the extreme ends of the colormap so that all pipes stay visible on a gray background.
    """
    if num_candidates <= 0:
        return []
    cmap = plt.get_cmap(cmap_name)
    if num_candidates == 1:
        return [cmap(0.78)]

    # Dark -> light. Use a restricted range to keep both contrast and visibility.
    values = [0.82 - (0.82 - 0.38) * i / (num_candidates - 1) for i in range(num_candidates)]
    return [cmap(v) for v in values]


NodeId = str
PipeId = str
XY = Tuple[float, float]


@dataclass(frozen=True)
class Pipe:
    pipe_id: PipeId
    start_node: NodeId
    end_node: NodeId
    length: float


def _strip_comment(line: str) -> str:
    return line.split(";", 1)[0].strip()


def parse_inp(inp_path: str | Path) -> Tuple[Dict[PipeId, Pipe], Dict[NodeId, XY]]:
    """Parse [PIPES] and [COORDINATES] from an EPANET INP file.

    For [PIPES], EPANET columns are expected as:
        ID Node1 Node2 Length Diameter Roughness MinorLoss Status
    Only the first four fields are used here.
    """
    inp_path = Path(inp_path)
    pipes: Dict[PipeId, Pipe] = {}
    coords: Dict[NodeId, XY] = {}
    section: Optional[str] = None

    with inp_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = _strip_comment(raw_line)
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip().upper()
                continue

            toks = line.split()
            if section == "PIPES" and len(toks) >= 4:
                pipe_id = toks[0]
                start_node = toks[1]
                end_node = toks[2]
                try:
                    length = float(toks[3])
                except ValueError as exc:
                    raise ValueError(f"Invalid pipe length in [PIPES]: {raw_line.rstrip()}") from exc
                if length < 0:
                    raise ValueError(f"Pipe length must be non-negative: {pipe_id} length={length}")
                pipes[pipe_id] = Pipe(pipe_id, start_node, end_node, length)

            elif section == "COORDINATES" and len(toks) >= 3:
                node_id = toks[0]
                try:
                    coords[node_id] = (float(toks[1]), float(toks[2]))
                except ValueError as exc:
                    raise ValueError(f"Invalid coordinate in [COORDINATES]: {raw_line.rstrip()}") from exc

    if not pipes:
        raise ValueError(f"No pipes found in [PIPES] section: {inp_path}")
    return pipes, coords


def build_pipe_graph(pipes: Dict[PipeId, Pipe]) -> nx.Graph:
    """Build an undirected weighted graph where edge weight is pipe length."""
    graph = nx.Graph()
    for pipe in pipes.values():
        u, v = pipe.start_node, pipe.end_node
        # If parallel pipes exist between the same node pair, keep the shorter physical path.
        if graph.has_edge(u, v):
            if pipe.length < float(graph[u][v]["weight"]):
                graph[u][v].update(weight=pipe.length, pipe_id=pipe.pipe_id)
        else:
            graph.add_edge(u, v, weight=pipe.length, pipe_id=pipe.pipe_id)
    return graph


def pipe_distance_endpoint_min(
    graph: nx.Graph,
    pipes: Dict[PipeId, Pipe],
    anchor_pipe_id: PipeId,
    candidate_pipe_id: PipeId,
) -> float:
    """Shortest physical path distance between two pipe endpoint sets.

    This is min shortest_path_length(a_endpoint, c_endpoint), using pipe length as edge weight.
    The distance is 0 for the same pipe or for two adjacent pipes sharing a node.
    """
    if anchor_pipe_id == candidate_pipe_id:
        return 0.0

    a = pipes[anchor_pipe_id]
    c = pipes[candidate_pipe_id]
    best = math.inf
    for src in (a.start_node, a.end_node):
        lengths = nx.single_source_dijkstra_path_length(graph, src, weight="weight")
        for dst in (c.start_node, c.end_node):
            if dst in lengths and lengths[dst] < best:
                best = float(lengths[dst])
    return best


def pipe_distance_centerline(
    graph: nx.Graph,
    pipes: Dict[PipeId, Pipe],
    anchor_pipe_id: PipeId,
    candidate_pipe_id: PipeId,
) -> float:
    """Approximate shortest path distance between pipe center points.

    This adds half of the anchor length and half of the candidate length to the minimum endpoint
    path distance. The distance is 0 for the same pipe.
    """
    if anchor_pipe_id == candidate_pipe_id:
        return 0.0
    base = pipe_distance_endpoint_min(graph, pipes, anchor_pipe_id, candidate_pipe_id)
    if not math.isfinite(base):
        return base
    return 0.5 * pipes[anchor_pipe_id].length + base + 0.5 * pipes[candidate_pipe_id].length


def _dedupe_preserve_order(candidates: Iterable[PipeId]) -> List[PipeId]:
    """Deduplicate pipe ids while preserving the first occurrence."""
    seen = set()
    uniq: List[PipeId] = []
    for pid in candidates:
        pid = str(pid).strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        uniq.append(pid)
    return uniq


def _load_candidates_from_json(file_path: str | Path) -> List[PipeId]:
    """Load ranked candidates from a detector event JSON file.

    Expected format:
        {
          "candidates": [
            {"pipe_id": "p643", "rank": 1, "softmax": 0.0365},
            {"pipe_id": "p642", "rank": 2, "softmax": 0.0318}
          ]
        }

    The output order follows ascending rank. If rank is missing, the original JSON order is used
    after ranked entries. Duplicate pipe ids are removed after sorting.
    """
    file_path = Path(file_path)
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = data.get("candidates")
    if not isinstance(rows, list):
        raise ValueError(f"JSON candidates file must contain a top-level list field named 'candidates': {file_path}")

    parsed: List[Tuple[float, int, PipeId]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Each JSON candidate must be an object, got {type(row).__name__} at index {idx}")

        pipe_id = row.get("pipe_id")
        if pipe_id is None:
            raise ValueError(f"JSON candidate at index {idx} is missing 'pipe_id'")

        rank = row.get("rank", None)
        if rank is None:
            sort_rank = float("inf")
        else:
            try:
                sort_rank = float(rank)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid rank for pipe_id={pipe_id!r}: {rank!r}") from exc

        parsed.append((sort_rank, idx, str(pipe_id).strip()))

    parsed.sort(key=lambda item: (item[0], item[1]))
    return _dedupe_preserve_order(pid for _, _, pid in parsed)


def _load_candidates_from_text(file_path: str | Path) -> List[PipeId]:
    candidates: List[PipeId] = []
    with Path(file_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = _strip_comment(line)
            if not line:
                continue
            # Allow either one id per line or comma-separated ids in a line.
            candidates.extend([x.strip() for x in line.split(",") if x.strip()])
    return _dedupe_preserve_order(candidates)


def load_candidates(values: Optional[str], file_path: Optional[str | Path]) -> List[PipeId]:
    """Load candidates from --candidates and/or --candidates-file.

    --candidates keeps the user-provided comma order.

    --candidates-file supports:
      1. Plain text: one pipe id per line or comma-separated pipe ids.
      2. JSON detector event: top-level "candidates" list with {"pipe_id", "rank", ...}.
         JSON candidates are sorted by ascending rank before plotting.
    """
    candidates: List[PipeId] = []

    if values:
        candidates.extend([x.strip() for x in values.split(",") if x.strip()])

    if file_path:
        path = Path(file_path)
        # Prefer suffix-based detection, but also allow JSON content with non-.json suffix.
        is_json = path.suffix.lower() == ".json"
        if not is_json:
            with path.open("r", encoding="utf-8") as f:
                first_non_ws = f.read(1)
                while first_non_ws and first_non_ws.isspace():
                    first_non_ws = f.read(1)
            is_json = first_non_ws in ("{", "[")

        if is_json:
            candidates.extend(_load_candidates_from_json(path))
        else:
            candidates.extend(_load_candidates_from_text(path))

    return _dedupe_preserve_order(candidates)


def validate_pipe_ids(pipes: Dict[PipeId, Pipe], anchor: PipeId, candidates: Sequence[PipeId]) -> None:
    missing = []
    if anchor not in pipes:
        missing.append(anchor)
    missing.extend([pid for pid in candidates if pid not in pipes])
    if missing:
        preview = ", ".join(sorted(pipes.keys())[:20])
        raise KeyError(
            "Unknown pipe id(s): " + ", ".join(missing) +
            f"\nThe INP contains {len(pipes)} pipes. First available ids: {preview}"
        )
    if not candidates:
        raise ValueError("Candidate pipe set is empty. Use --candidates or --candidates-file.")


def draw_pipe(
    ax,
    pipe: Pipe,
    coords: Dict[NodeId, XY],
    *,
    color: str,
    linewidth: float,
    alpha: float,
    zorder: int,
    label: Optional[str] = None,
) -> None:
    if pipe.start_node not in coords or pipe.end_node not in coords:
        return
    x1, y1 = coords[pipe.start_node]
    x2, y2 = coords[pipe.end_node]
    ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, alpha=alpha, zorder=zorder, label=label)


def pipe_midpoint(pipe: Pipe, coords: Dict[NodeId, XY]) -> Optional[XY]:
    if pipe.start_node not in coords or pipe.end_node not in coords:
        return None
    x1, y1 = coords[pipe.start_node]
    x2, y2 = coords[pipe.end_node]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def finalize_legend(ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, label in zip(handles, labels):
        if label and label not in uniq:
            uniq[label] = h
    if uniq:
        ax.legend(list(uniq.values()), list(uniq.keys()), loc="upper right", frameon=True)


def draw_candidate_order_table(ax, candidates: Sequence[PipeId], candidate_colors, distances: Dict[PipeId, float]) -> None:
    """Draw a simple ordered candidate table on the right side of the figure."""
    if not candidates:
        return

    n = len(candidates)
    if n <= 12:
        fontsize = 9
    elif n <= 20:
        fontsize = 8
    else:
        fontsize = 7

    ax.text(1.02, 0.98, "Candidate order", transform=ax.transAxes, ha="left", va="top",
            fontsize=max(fontsize + 1, 9), fontweight="bold", clip_on=False)

    start_y = 0.94
    bottom_y = 0.06
    step = min(0.055, (start_y - bottom_y) / max(n - 1, 1))

    for idx, pid in enumerate(candidates):
        y = start_y - idx * step
        color = candidate_colors[idx]
        # colored line swatch
        ax.plot([1.02, 1.08], [y, y], transform=ax.transAxes, color=color, linewidth=4.0,
                solid_capstyle="round", clip_on=False)

        dist = distances.get(pid, math.inf)
        dist_text = f"{dist:.1f} m" if math.isfinite(dist) else "inf"
        label = f"{idx + 1:>2}. {pid} ({dist_text})"
        ax.text(1.10, y, label, transform=ax.transAxes, ha="left", va="center",
                fontsize=fontsize, color="black", clip_on=False)


def plot_network(
    pipes: Dict[PipeId, Pipe],
    coords: Dict[NodeId, XY],
    anchor: PipeId,
    candidates: Sequence[PipeId],
    out_png: str | Path,
    *,
    avg_distance: float,
    distances: Dict[PipeId, float],
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10.0, 8.0),
    dpi: int = 240,
    show_labels: bool = False,
) -> None:
    if not coords:
        raise ValueError("No [COORDINATES] section found in INP, so a PNG topology map cannot be drawn.")

    missing_coord_pipes = [
        pid for pid, pipe in pipes.items()
        if pipe.start_node not in coords or pipe.end_node not in coords
    ]
    if len(missing_coord_pipes) == len(pipes):
        raise ValueError("None of the pipe endpoints have coordinates; cannot draw topology map.")

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(right=0.75)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.02)

    # Background network, similar to the uploaded visualization script: raw INP coordinates,
    # equal aspect ratio, light gray background links, then highlighted selected pipes.
    for pipe in pipes.values():
        draw_pipe(ax, pipe, coords, color="0.75", linewidth=0.8, alpha=0.50, zorder=1)

    first_candidate = True
    candidate_colors = make_candidate_colors(len(candidates))
    for rank_idx, pid in enumerate(candidates):
        draw_pipe(
            ax,
            pipes[pid],
            coords,
            color=candidate_colors[rank_idx],
            linewidth=3.0,
            alpha=0.96,
            zorder=3,
            label="candidate pipes (ordered dark→light)" if first_candidate else None,
        )
        first_candidate = False

    draw_pipe(
        ax,
        pipes[anchor],
        coords,
        color="#d62728",
        linewidth=4.2,
        alpha=0.98,
        zorder=4,
        label="anchor pipe",
    )

    # Node dots are unobtrusive but help reveal disconnected/missing geometry.
    xs = [xy[0] for xy in coords.values()]
    ys = [xy[1] for xy in coords.values()]
    ax.scatter(xs, ys, s=3, color="0.55", alpha=0.25, zorder=2)

    if show_labels:
        label_pipes = [anchor] + [pid for pid in candidates if pid != anchor]
        candidate_rank = {pid: idx + 1 for idx, pid in enumerate(candidates)}
        for pid in label_pipes:
            mid = pipe_midpoint(pipes[pid], coords)
            if mid is not None:
                label_text = pid if pid == anchor else f"{candidate_rank[pid]}:{pid}"
                ax.text(mid[0], mid[1], label_text, fontsize=7, ha="center", va="center", zorder=5)

    finite_distances = [d for d in distances.values() if math.isfinite(d)]
    if title is None:
        title = (
            f"anchor={anchor} | candidates={len(candidates)} | "
            f"avg_dist={avg_distance:.2f} m | candidate order: dark→light"
        )
        if len(finite_distances) != len(candidates):
            title += f" | unreachable={len(candidates) - len(finite_distances)}"
    ax.set_title(title, pad=12)
    finalize_legend(ax)
    draw_candidate_order_table(ax, candidates, candidate_colors, distances)
    ax.axis("off")

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_csv(distances: Dict[PipeId, float], csv_path: str | Path) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_pipe", "distance_m"])
        for pid, dist in distances.items():
            writer.writerow([pid, dist])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute the average physical shortest-path distance from an anchor pipe "
                    "to candidate pipes, and save a highlighted WDN PNG map."
    )
    parser.add_argument("--inp", required=True, help="Path to EPANET .inp file.")
    parser.add_argument("--anchor", required=True, help="Anchor pipe id, e.g., p101.")
    parser.add_argument("--candidates", default=None, help="Comma-separated candidate pipe ids, e.g., p1,p2,p3.")
    parser.add_argument("--candidates-file", default=None, help="Candidate file. Supports plain text ids or detector event JSON with top-level candidates[{pipe_id, rank, ...}].")
    parser.add_argument("--out", default="anchor_candidates.png", help="Output PNG path.")
    parser.add_argument("--csv", default=None, help="Optional CSV path for per-candidate distances.")
    parser.add_argument(
        "--distance-mode",
        choices=["endpoint_min", "centerline"],
        default="endpoint_min",
        help=(
            "endpoint_min: min shortest path between the two pipes' endpoints; "
            "centerline: endpoint_min plus half lengths of both pipes."
        ),
    )
    parser.add_argument("--figsize", nargs=2, type=float, default=(10.0, 8.0), metavar=("W", "H"))
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--show-labels", action="store_true", help="Draw pipe ids on anchor/candidate pipes.")
    args = parser.parse_args()

    pipes, coords = parse_inp(args.inp)
    candidates = load_candidates(args.candidates, args.candidates_file)
    validate_pipe_ids(pipes, args.anchor, candidates)

    graph = build_pipe_graph(pipes)
    if args.distance_mode == "endpoint_min":
        dist_func = pipe_distance_endpoint_min
    else:
        dist_func = pipe_distance_centerline

    distances = {
        pid: dist_func(graph, pipes, args.anchor, pid)
        for pid in candidates
    }
    finite_distances = [d for d in distances.values() if math.isfinite(d)]
    avg_distance = sum(finite_distances) / len(finite_distances) if finite_distances else math.inf

    plot_network(
        pipes,
        coords,
        args.anchor,
        candidates,
        args.out,
        avg_distance=avg_distance,
        distances=distances,
        figsize=tuple(args.figsize),
        dpi=args.dpi,
        show_labels=args.show_labels,
    )

    if args.csv:
        write_csv(distances, args.csv)

    print(f"anchor_pipe: {args.anchor}")
    print(f"candidate_count: {len(candidates)}")
    print(f"distance_mode: {args.distance_mode}")
    if math.isfinite(avg_distance):
        print(f"average_distance_m: {avg_distance:.6f}")
    else:
        print("average_distance_m: inf")
    unreachable = [pid for pid, d in distances.items() if not math.isfinite(d)]
    if unreachable:
        print("unreachable_candidates: " + ",".join(unreachable))
    print(f"saved_png: {args.out}")
    if args.csv:
        print(f"saved_csv: {args.csv}")


if __name__ == "__main__":
    main()
# # p861 p850 --show-labels tests/candidates.txt
# python tests/viz_pipe_distance.py \
#   --inp data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --anchor p860 \
#   --candidates-file results/Pipeline/l4_i1d/events/event_002/detector_event.json \
#   --distance-mode centerline  \
#   --out tests/anchor_candidates.png \