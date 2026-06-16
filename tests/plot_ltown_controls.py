#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Plot EPANET INP network and highlight PUMPS / VALVES with endpoint node labels.

Example:
    python plot_ltown_controls.py \
        --inp L-TOWN_Real.inp \
        --out ltown_controls.png \
        --csv pump_valve_endpoints.csv \
        --dpi 300
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def strip_comment(line: str) -> str:
    """Remove EPANET-style semicolon comments."""
    return line.split(";", 1)[0].strip()


def parse_inp(inp_path: str):
    """
    Lightweight EPANET INP parser.

    Only parses sections needed for topology plotting:
      [COORDINATES]
      [JUNCTIONS]
      [RESERVOIRS]
      [TANKS]
      [PIPES]
      [PUMPS]
      [VALVES]
    """
    coords = {}
    node_types = {}
    links = {
        "PIPES": [],
        "PUMPS": [],
        "VALVES": [],
    }

    current_section = None

    with open(inp_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            # Section header
            if line.startswith("[") and line.endswith("]"):
                current_section = line.strip("[]").upper()
                continue

            clean = strip_comment(line)
            if not clean:
                continue

            parts = clean.split()
            if not parts:
                continue

            if current_section == "COORDINATES":
                # Format: Node  X-Coord  Y-Coord
                if len(parts) >= 3:
                    node_id = parts[0]
                    try:
                        x = float(parts[1])
                        y = float(parts[2])
                        coords[node_id] = (x, y)
                    except ValueError:
                        pass

            elif current_section == "JUNCTIONS":
                # Format: ID  Elevation  Demand  Pattern
                node_types[parts[0]] = "JUNCTION"

            elif current_section == "RESERVOIRS":
                node_types[parts[0]] = "RESERVOIR"

            elif current_section == "TANKS":
                node_types[parts[0]] = "TANK"

            elif current_section in ("PIPES", "PUMPS", "VALVES"):
                # Common first fields:
                # PIPES:  ID  Node1  Node2  Length  Diameter ...
                # PUMPS:  ID  Node1  Node2  Parameters ...
                # VALVES: ID  Node1  Node2  Diameter  Type ...
                if len(parts) >= 3:
                    link_id = parts[0]
                    n1 = parts[1]
                    n2 = parts[2]
                    links[current_section].append(
                        {
                            "link_id": link_id,
                            "type": current_section[:-1],  # PIPE / PUMP / VALVE
                            "from_node": n1,
                            "to_node": n2,
                            "raw": clean,
                        }
                    )

    return coords, node_types, links


def get_extent(coords):
    xs = [v[0] for v in coords.values()]
    ys = [v[1] for v in coords.values()]
    return min(xs), max(xs), min(ys), max(ys)


def draw_link(ax, coords, n1, n2, **kwargs):
    if n1 not in coords or n2 not in coords:
        return False
    x1, y1 = coords[n1]
    x2, y2 = coords[n2]
    ax.plot([x1, x2], [y1, y2], **kwargs)
    return True


def midpoint(coords, n1, n2):
    x1, y1 = coords[n1]
    x2, y2 = coords[n2]
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def write_control_csv(csv_path, coords, links):
    rows = []

    for sec in ("PUMPS", "VALVES"):
        for e in links[sec]:
            n1 = e["from_node"]
            n2 = e["to_node"]

            x1, y1 = coords.get(n1, (None, None))
            x2, y2 = coords.get(n2, (None, None))

            rows.append(
                {
                    "link_id": e["link_id"],
                    "link_type": e["type"],
                    "from_node": n1,
                    "to_node": n2,
                    "from_x": x1,
                    "from_y": y1,
                    "to_x": x2,
                    "to_y": y2,
                    "raw_inp_line": e["raw"],
                }
            )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "link_id",
                "link_type",
                "from_node",
                "to_node",
                "from_x",
                "from_y",
                "to_x",
                "to_y",
                "raw_inp_line",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_network(
    coords,
    node_types,
    links,
    out_path,
    title=None,
    dpi=300,
    figsize=(18, 16),
    label_control_endpoints=True,
    label_control_links=True,
):
    fig, ax = plt.subplots(figsize=figsize)

    # 1. Draw ordinary pipes
    drawn_pipes = 0
    skipped_pipes = 0
    for e in links["PIPES"]:
        ok = draw_link(
            ax,
            coords,
            e["from_node"],
            e["to_node"],
            color="lightgray",
            linewidth=0.5,
            alpha=0.65,
            zorder=1,
        )
        if ok:
            drawn_pipes += 1
        else:
            skipped_pipes += 1

    # 2. Draw all nodes lightly
    node_x = []
    node_y = []
    for nid, (x, y) in coords.items():
        node_x.append(x)
        node_y.append(y)

    ax.scatter(
        node_x,
        node_y,
        s=4,
        color="black",
        alpha=0.35,
        linewidths=0,
        zorder=2,
        label="Nodes",
    )

    # 3. Highlight tanks and reservoirs if coordinates exist
    tank_x, tank_y = [], []
    res_x, res_y = [], []
    for nid, ntype in node_types.items():
        if nid not in coords:
            continue
        x, y = coords[nid]
        if ntype == "TANK":
            tank_x.append(x)
            tank_y.append(y)
        elif ntype == "RESERVOIR":
            res_x.append(x)
            res_y.append(y)

    if tank_x:
        ax.scatter(
            tank_x,
            tank_y,
            s=55,
            marker="s",
            color="dodgerblue",
            edgecolors="black",
            linewidths=0.5,
            zorder=5,
            label="Tanks",
        )

    if res_x:
        ax.scatter(
            res_x,
            res_y,
            s=65,
            marker="^",
            color="royalblue",
            edgecolors="black",
            linewidths=0.5,
            zorder=5,
            label="Reservoirs",
        )

    # 4. Draw pumps and valves
    control_endpoint_nodes = set()

    style_by_section = {
        "PUMPS": {
            "color": "red",
            "linewidth": 2.2,
            "alpha": 0.95,
            "label": "Pumps",
        },
        "VALVES": {
            "color": "orange",
            "linewidth": 2.2,
            "alpha": 0.95,
            "label": "Valves",
        },
    }

    for sec in ("PUMPS", "VALVES"):
        first = True
        style = style_by_section[sec]

        for e in links[sec]:
            n1 = e["from_node"]
            n2 = e["to_node"]

            ok = draw_link(
                ax,
                coords,
                n1,
                n2,
                color=style["color"],
                linewidth=style["linewidth"],
                alpha=style["alpha"],
                zorder=6,
                label=style["label"] if first else None,
            )

            if ok:
                control_endpoint_nodes.add(n1)
                control_endpoint_nodes.add(n2)

                if label_control_links:
                    mx, my = midpoint(coords, n1, n2)
                    ax.text(
                        mx,
                        my,
                        e["link_id"],
                        fontsize=7,
                        color=style["color"],
                        ha="center",
                        va="center",
                        zorder=8,
                        bbox=dict(
                            facecolor="white",
                            edgecolor="none",
                            alpha=0.65,
                            pad=0.8,
                        ),
                    )

            first = False

    # 5. Highlight endpoint nodes of pumps / valves
    endpoint_x = []
    endpoint_y = []
    endpoint_ids = []

    for nid in sorted(control_endpoint_nodes):
        if nid not in coords:
            continue
        x, y = coords[nid]
        endpoint_x.append(x)
        endpoint_y.append(y)
        endpoint_ids.append(nid)

    if endpoint_x:
        ax.scatter(
            endpoint_x,
            endpoint_y,
            s=42,
            color="yellow",
            edgecolors="black",
            linewidths=0.7,
            zorder=7,
            label="Pump/Valve endpoint nodes",
        )

    # 6. Label endpoint node IDs
    if label_control_endpoints:
        # Offset based on network size
        xmin, xmax, ymin, ymax = get_extent(coords)
        dx = 0.004 * (xmax - xmin)
        dy = 0.004 * (ymax - ymin)

        for nid in endpoint_ids:
            x, y = coords[nid]
            ax.text(
                x + dx,
                y + dy,
                nid,
                fontsize=7,
                color="black",
                ha="left",
                va="bottom",
                zorder=9,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.75,
                    pad=0.8,
                ),
            )

    # 7. Final figure settings
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")

    if title is None:
        title = (
            "EPANET Network with Pumps / Valves Highlighted\n"
            f"Pipes: {len(links['PIPES'])}, Pumps: {len(links['PUMPS'])}, "
            f"Valves: {len(links['VALVES'])}"
        )

    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linewidth=0.3, alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

    print(f"[OK] Figure saved to: {out_path}")
    print(f"[INFO] pipes drawn: {drawn_pipes}, skipped due to missing coords: {skipped_pipes}")
    print(f"[INFO] pumps: {len(links['PUMPS'])}, valves: {len(links['VALVES'])}")
    print(f"[INFO] control endpoint nodes with coords: {len(endpoint_ids)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", required=True, help="Path to EPANET .inp file")
    parser.add_argument("--out", default="network_controls.png", help="Output figure path")
    parser.add_argument("--csv", default="pump_valve_endpoints.csv", help="Output CSV path")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--figsize", nargs=2, type=float, default=(18, 16))
    parser.add_argument(
        "--no-endpoint-labels",
        action="store_true",
        help="Do not label pump/valve endpoint node IDs",
    )
    parser.add_argument(
        "--no-control-link-labels",
        action="store_true",
        help="Do not label pump/valve link IDs",
    )
    args = parser.parse_args()

    inp_path = Path(args.inp)
    out_path = Path(args.out)
    csv_path = Path(args.csv)

    coords, node_types, links = parse_inp(str(inp_path))

    print(f"[INFO] coordinates: {len(coords)}")
    print(f"[INFO] node types: {len(node_types)}")
    print(f"[INFO] pipes: {len(links['PIPES'])}")
    print(f"[INFO] pumps: {len(links['PUMPS'])}")
    print(f"[INFO] valves: {len(links['VALVES'])}")

    plot_network(
        coords=coords,
        node_types=node_types,
        links=links,
        out_path=str(out_path),
        dpi=args.dpi,
        figsize=tuple(args.figsize),
        label_control_endpoints=not args.no_endpoint_labels,
        label_control_links=not args.no_control_link_labels,
    )

    write_control_csv(str(csv_path), coords, links)
    print(f"[OK] Pump/valve endpoint CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()