#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Annotate L-TOWN Area A/B/C labels directly into an EPANET INP file.

Default L-TOWN rule used here:
  - Cut bridge/control links before graph search: PUMP_1 and PRV-3.
  - Area C is the component reached from T1 after cutting those links.
    T1 itself is excluded from node annotation by default.
  - Area B is the component reached from n226 after cutting those links.
  - Area A is the remaining part of the network.

Only two sections are modified:
  [JUNCTIONS] lines get appended with: ; Area X
  [PIPES]     lines get appended with: ; Area X

The following sections are intentionally kept unchanged, because they are not
leak-localization targets in the current area-wise Detector evaluation:
  [TANKS], [RESERVOIRS], [PUMPS], [VALVES], etc.

The script is idempotent for [JUNCTIONS] and [PIPES]: existing '; Area A/B/C'
annotations in those sections are removed before the new label is appended.

Example:
    python annotate_ltown_areas_v2.py \
        --inp L-TOWN_Real.inp \
        --out L-TOWN_Real_area_annotated_v2.inp

Custom boundary/seed setting:
    python annotate_ltown_areas_v2.py \
        --inp L-TOWN_Real.inp \
        --out annotated.inp \
        --cut-link PUMP_1 --cut-link PRV-3 \
        --zone C:T1 --zone B:n226 \
        --exclude-node C:T1
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


LINK_SECTIONS = {"PIPES", "PUMPS", "VALVES"}
NODE_SECTIONS = {"JUNCTIONS", "RESERVOIRS", "TANKS"}
AREAS = {"A", "B", "C"}


Link = Dict[str, str]


SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]")
AREA_MARK_RE = re.compile(r"\s*(?:[;|]\s*)?Area\s+([ABC])\b", re.IGNORECASE)


def split_comment_preserve(line_no_newline: str) -> Tuple[str, Optional[str]]:
    """Split one line into data part and comment part, without newline."""
    if ";" not in line_no_newline:
        return line_no_newline, None
    data, comment = line_no_newline.split(";", 1)
    return data, comment


def strip_comment(line: str) -> str:
    """Remove EPANET-style semicolon comments."""
    return line.split(";", 1)[0].strip()


def clean_existing_area_comment(comment: Optional[str]) -> str:
    """Remove old 'Area A/B/C' markers from an existing comment."""
    if comment is None:
        return ""
    cleaned = AREA_MARK_RE.sub("", comment)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Remove leftover separators if the old area marker was the only content.
    cleaned = cleaned.strip(" ;|")
    return cleaned


def append_area_annotation(raw_line: str, area: str) -> str:
    """
    Append '; Area X' to a data line, preserving the original newline style.

    Existing Area A/B/C annotations are removed first, so repeated runs do not
    produce duplicated area labels.
    """
    if raw_line.endswith("\r\n"):
        newline = "\r\n"
        body = raw_line[:-2]
    elif raw_line.endswith("\n"):
        newline = "\n"
        body = raw_line[:-1]
    else:
        newline = ""
        body = raw_line

    data, comment = split_comment_preserve(body)
    data = data.rstrip()
    cleaned_comment = clean_existing_area_comment(comment)

    if cleaned_comment:
        return f"{data} ; {cleaned_comment} ; Area {area}{newline}"
    return f"{data} ; Area {area}{newline}"


def parse_zone_arg(values: Iterable[str]) -> Dict[str, str]:
    """Parse repeated AREA:SEED arguments, e.g. C:T1."""
    zones: Dict[str, str] = {}
    for value in values:
        if ":" not in value:
            raise ValueError(f"Invalid zone rule {value!r}; expected AREA:SEED, e.g. C:T1")
        area, seed = value.split(":", 1)
        area = area.strip().upper()
        seed = seed.strip()
        if area not in AREAS:
            raise ValueError(f"Invalid area {area!r}; expected one of A/B/C")
        if not seed:
            raise ValueError(f"Invalid zone rule {value!r}; empty seed node")
        zones[area] = seed
    return zones


def parse_exclude_node_arg(values: Iterable[str]) -> Dict[str, Set[str]]:
    """Parse repeated AREA:NODE arguments, e.g. C:T1."""
    out: Dict[str, Set[str]] = defaultdict(set)
    for value in values:
        if ":" not in value:
            raise ValueError(f"Invalid exclude-node rule {value!r}; expected AREA:NODE, e.g. C:T1")
        area, node = value.split(":", 1)
        area = area.strip().upper()
        node = node.strip()
        if area not in AREAS:
            raise ValueError(f"Invalid area {area!r}; expected one of A/B/C")
        if not node:
            raise ValueError(f"Invalid exclude-node rule {value!r}; empty node id")
        out[area].add(node)
    return out


def get_section(line: str) -> Optional[str]:
    m = SECTION_RE.match(line)
    if not m:
        return None
    return m.group(1).strip().upper()


def read_inp_lines(inp_path: Path) -> List[str]:
    with open(inp_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        return f.readlines()


def parse_inp_topology(lines: Iterable[str]):
    """
    Parse only the parts needed for area assignment.

    Returns:
      nodes: node_id -> {node_type}
      junctions: set of node IDs in [JUNCTIONS]
      links: link_id -> {section, link_type, from_node, to_node}
    """
    nodes: Dict[str, Dict[str, str]] = {}
    junctions: Set[str] = set()
    links: Dict[str, Link] = {}

    current_section: Optional[str] = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue

        sec = get_section(stripped)
        if sec is not None:
            current_section = sec
            continue

        clean = strip_comment(raw)
        if not clean:
            continue

        parts = clean.split()
        if not parts:
            continue

        if current_section in NODE_SECTIONS:
            node_id = parts[0]
            node_type = current_section[:-1]  # JUNCTION / RESERVOIR / TANK
            nodes.setdefault(node_id, {})["node_id"] = node_id
            nodes[node_id]["node_type"] = node_type
            if current_section == "JUNCTIONS":
                junctions.add(node_id)

        elif current_section in LINK_SECTIONS:
            if len(parts) < 3:
                continue
            link_id, n1, n2 = parts[0], parts[1], parts[2]
            link_type = current_section[:-1]  # PIPE / PUMP / VALVE
            links[link_id] = {
                "link_id": link_id,
                "section": current_section,
                "link_type": link_type,
                "from_node": n1,
                "to_node": n2,
            }
            for nid in (n1, n2):
                nodes.setdefault(nid, {})["node_id"] = nid
                nodes[nid].setdefault("node_type", "UNKNOWN")

    return nodes, junctions, links


def build_graph(links: Dict[str, Link], cut_links: Set[str]) -> Dict[str, List[Tuple[str, str]]]:
    """Build an undirected graph using all links except the specified cut links."""
    adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for link_id, e in links.items():
        if link_id in cut_links:
            continue
        n1, n2 = e["from_node"], e["to_node"]
        adj[n1].append((n2, link_id))
        adj[n2].append((n1, link_id))
    return adj


def bfs_component(seed: str, adj: Dict[str, List[Tuple[str, str]]]) -> Set[str]:
    seen: Set[str] = {seed}
    q = deque([seed])
    while q:
        u = q.popleft()
        for v, _link_id in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def compute_area_nodes(
    all_nodes: Set[str],
    zones: Dict[str, str],
    exclude_nodes: Dict[str, Set[str]],
    adj: Dict[str, List[Tuple[str, str]]],
):
    """
    Compute raw and final area node sets.

    raw_area_nodes keeps the full BFS component, useful for assigning pipes
    adjacent to excluded boundary nodes such as T1.

    final_area_nodes applies exclude_nodes and is used for [JUNCTIONS]
    annotation.
    """
    raw_area_nodes: Dict[str, Set[str]] = {}
    final_area_nodes: Dict[str, Set[str]] = {}

    for area, seed in zones.items():
        raw = bfs_component(seed, adj)
        raw_area_nodes[area] = raw
        final_area_nodes[area] = raw - exclude_nodes.get(area, set())

    # Ensure seeded non-A areas do not overlap after exclusions.
    non_a = [area for area in sorted(final_area_nodes) if area != "A"]
    for i, a1 in enumerate(non_a):
        for a2 in non_a[i + 1 :]:
            overlap = final_area_nodes[a1] & final_area_nodes[a2]
            if overlap:
                sample = sorted(overlap)[:10]
                raise RuntimeError(
                    f"Area {a1} and Area {a2} overlap after cutting links. "
                    f"Overlap count={len(overlap)}, sample={sample}. "
                    "Please check --cut-link and --zone settings."
                )

    non_a_final_nodes: Set[str] = set()
    for area in non_a:
        non_a_final_nodes |= final_area_nodes[area]

    excluded_all: Set[str] = set()
    for ns in exclude_nodes.values():
        excluded_all |= ns

    # Area A is the remaining part. Excluded nodes such as T1 are not annotated.
    area_a = set(all_nodes) - non_a_final_nodes - excluded_all
    raw_area_nodes["A"] = set(area_a)
    final_area_nodes["A"] = set(area_a)

    return raw_area_nodes, final_area_nodes


def build_node_area(final_area_nodes: Dict[str, Set[str]]) -> Dict[str, str]:
    node_area: Dict[str, str] = {}
    # Explicit non-A zones first, then A.
    for area in sorted([a for a in final_area_nodes if a != "A"]):
        for nid in final_area_nodes[area]:
            node_area[nid] = area
    for nid in final_area_nodes.get("A", set()):
        node_area.setdefault(nid, "A")
    return node_area


def classify_pipe_area(
    pipe: Link,
    raw_area_nodes: Dict[str, Set[str]],
    final_area_nodes: Dict[str, Set[str]],
) -> Optional[str]:
    """Assign one Area A/B/C label to a pipe, or None if mixed/unassigned."""
    n1, n2 = pipe["from_node"], pipe["to_node"]

    # Non-A raw components have priority. This keeps pipes adjacent to an
    # excluded boundary node such as T1 on the correct C side.
    for area in sorted([a for a in raw_area_nodes if a != "A"]):
        if n1 in raw_area_nodes[area] and n2 in raw_area_nodes[area]:
            return area

    # Remaining pipes should fall inside Area A.
    if n1 in final_area_nodes.get("A", set()) and n2 in final_area_nodes.get("A", set()):
        return "A"

    return None


def annotate_inp_lines(
    lines: Iterable[str],
    junction_area: Dict[str, str],
    pipe_area: Dict[str, str],
) -> List[str]:
    """Return new INP lines with area annotations in [JUNCTIONS] and [PIPES]."""
    out: List[str] = []
    current_section: Optional[str] = None

    for raw in lines:
        sec = get_section(raw.strip())
        if sec is not None:
            current_section = sec
            out.append(raw)
            continue

        clean = strip_comment(raw)
        parts = clean.split()

        if parts and current_section == "JUNCTIONS":
            node_id = parts[0]
            area = junction_area.get(node_id)
            if area in AREAS:
                out.append(append_area_annotation(raw, area))
            else:
                out.append(raw)

        elif parts and current_section == "PIPES":
            pipe_id = parts[0]
            area = pipe_area.get(pipe_id)
            if area in AREAS:
                out.append(append_area_annotation(raw, area))
            else:
                out.append(raw)

        else:
            # Other sections, blank lines, and pure comments are kept unchanged.
            out.append(raw)

    return out


def default_output_path(inp_path: Path) -> Path:
    return inp_path.with_name(f"{inp_path.stem}_area_annotated_v2{inp_path.suffix}")


def main():
    parser = argparse.ArgumentParser(
        description="Annotate L-TOWN Area A/B/C labels into [JUNCTIONS] and [PIPES] of an EPANET INP file."
    )
    parser.add_argument("--inp", required=True, help="Input EPANET INP file")
    parser.add_argument(
        "--out",
        default=None,
        help="Output annotated INP file. Default: <input_stem>_area_annotated_v2.inp",
    )
    parser.add_argument(
        "--cut-link",
        action="append",
        default=None,
        help="Bridge/control link to remove before BFS. Can be repeated. Default: PUMP_1 and PRV-3.",
    )
    parser.add_argument(
        "--zone",
        action="append",
        default=None,
        help="Area seed rule AREA:SEED. Can be repeated. Default: C:T1 and B:n226.",
    )
    parser.add_argument(
        "--exclude-node",
        action="append",
        default=None,
        help="Exclude one node from one area annotation AREA:NODE. Can be repeated. Default: C:T1.",
    )
    parser.add_argument(
        "--allow-unassigned-pipes",
        action="store_true",
        help="Do not stop if some [PIPES] lines cannot be assigned to a single area; leave them unannotated.",
    )
    args = parser.parse_args()

    inp_path = Path(args.inp)
    out_path = Path(args.out) if args.out else default_output_path(inp_path)

    cut_links = set(args.cut_link if args.cut_link is not None else ["PUMP_1", "PRV-3"])
    zones = parse_zone_arg(args.zone if args.zone is not None else ["C:T1", "B:n226"])
    exclude_nodes = parse_exclude_node_arg(args.exclude_node if args.exclude_node is not None else ["C:T1"])

    lines = read_inp_lines(inp_path)
    nodes, junctions, links = parse_inp_topology(lines)

    missing_cut = sorted([lid for lid in cut_links if lid not in links])
    missing_seeds = sorted([seed for seed in zones.values() if seed not in nodes])
    if missing_cut:
        raise RuntimeError(f"Cut link(s) not found in INP: {missing_cut}")
    if missing_seeds:
        raise RuntimeError(f"Zone seed node(s) not found in INP: {missing_seeds}")

    adj = build_graph(links, cut_links)
    raw_area_nodes, final_area_nodes = compute_area_nodes(
        all_nodes=set(nodes.keys()),
        zones=zones,
        exclude_nodes=exclude_nodes,
        adj=adj,
    )
    node_area = build_node_area(final_area_nodes)

    # Only [JUNCTIONS] lines are annotated as nodes.
    junction_area = {jid: node_area[jid] for jid in junctions if node_area.get(jid) in AREAS}

    pipe_area: Dict[str, str] = {}
    unassigned_pipes: List[str] = []
    for link_id, e in links.items():
        if e["section"] != "PIPES":
            continue
        area = classify_pipe_area(e, raw_area_nodes, final_area_nodes)
        if area in AREAS:
            pipe_area[link_id] = area
        else:
            unassigned_pipes.append(link_id)

    if unassigned_pipes and not args.allow_unassigned_pipes:
        sample = unassigned_pipes[:20]
        raise RuntimeError(
            f"{len(unassigned_pipes)} pipe(s) could not be assigned to a single Area A/B/C. "
            f"Sample={sample}. This usually means an ordinary [PIPES] link crosses the proposed boundary. "
            "Check the boundary rule, or rerun with --allow-unassigned-pipes to leave them unannotated."
        )

    annotated = annotate_inp_lines(lines, junction_area, pipe_area)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        f.writelines(annotated)

    # Print compact summary only; no extra files are written.
    print("[OK] Annotated INP written:", out_path)
    print("[INFO] Cut links:", ", ".join(sorted(cut_links)))
    print("[INFO] Zone seeds:", ", ".join(f"{a}:{s}" for a, s in sorted(zones.items())))
    print("[INFO] Modified sections: [JUNCTIONS], [PIPES]")
    print("[INFO] Unmodified sections include: [TANKS], [RESERVOIRS], [PUMPS], [VALVES]")
    print("[SUMMARY]")
    for area in ["A", "B", "C"]:
        j_count = sum(1 for v in junction_area.values() if v == area)
        p_count = sum(1 for v in pipe_area.values() if v == area)
        print(f"  Area {area}: junctions={j_count}, pipes={p_count}")
    if unassigned_pipes:
        print(f"[WARN] Unassigned pipes left unannotated: {len(unassigned_pipes)}")
        print("       sample:", ", ".join(unassigned_pipes[:20]))


if __name__ == "__main__":
    main()
