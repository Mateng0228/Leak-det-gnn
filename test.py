from __future__ import annotations
from pathlib import Path
from collections import deque
import networkx as nx

def _strip_comment(line: str) -> str:
    """Remove EPANET-style comments starting with ';'."""
    return line.split(";", 1)[0].strip()


def parse_links_from_inp(inp_path: str):
    """
    Parse [PIPES], [PUMPS], [VALVES] from an EPANET .inp file.

    Returns:
        links: list of dicts, each with:
            {
                "link_id": str,
                "u": str,
                "v": str,
                "length": float | None,   # usually only available for pipes
                "link_type": "pipe" | "pump" | "valve"
            }
    """
    inp_path = Path(inp_path)
    lines = inp_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    current_section = None
    links = []

    for raw in lines:
        line = _strip_comment(raw)
        if not line:
            continue

        upper = line.upper()

        # Section switch
        if upper in ("[PIPES]", "[PUMPS]", "[VALVES]"):
            current_section = upper
            continue

        # Leave current target section if a new section starts
        if line.startswith("[") and line.endswith("]"):
            current_section = None
            continue

        if current_section is None:
            continue

        # Skip possible header lines
        low = line.lower()
        if low.startswith("id") or low.startswith("link"):
            continue

        parts = line.split()

        if current_section == "[PIPES]":
            # Standard:
            # ID Node1 Node2 Length Diameter Roughness MinorLoss Status
            if len(parts) < 3:
                continue

            link_id = parts[0]
            u = parts[1]
            v = parts[2]

            length = None
            if len(parts) >= 4:
                try:
                    length = float(parts[3])
                except ValueError:
                    length = None

            links.append({
                "link_id": link_id,
                "u": u,
                "v": v,
                "length": length,
                "link_type": "pipe",
            })

        elif current_section == "[PUMPS]":
            # Standard:
            # ID Node1 Node2 Parameters...
            if len(parts) < 3:
                continue

            link_id = parts[0]
            u = parts[1]
            v = parts[2]

            links.append({
                "link_id": link_id,
                "u": u,
                "v": v,
                "length": None,
                "link_type": "pump",
            })

        elif current_section == "[VALVES]":
            # Standard:
            # ID Node1 Node2 Diameter Type Setting MinorLoss
            if len(parts) < 3:
                continue

            link_id = parts[0]
            u = parts[1]
            v = parts[2]

            links.append({
                "link_id": link_id,
                "u": u,
                "v": v,
                "length": None,
                "link_type": "valve",
            })

    if not links:
        raise ValueError("No links found in [PIPES]/[PUMPS]/[VALVES]. Please check the .inp file.")

    return links


def build_graph_from_links(links):
    """
    Build an undirected graph from parsed links.

    Nodes = network nodes
    Edges = pipes / pumps / valves
    """
    G = nx.Graph()

    for lk in links:
        u = lk["u"]
        v = lk["v"]

        G.add_node(u)
        G.add_node(v)
        G.add_edge(
            u,
            v,
            link_id=lk["link_id"],
            length=lk["length"],
            link_type=lk["link_type"],
        )

    return G


def multi_source_hop_distance(G: nx.Graph, source_nodes: list[str]) -> dict[str, int]:
    """
    Compute shortest hop distance from each node to the nearest source node.
    Unreachable nodes (if any) are omitted from the returned dict.
    """
    valid_sources = [s for s in source_nodes if s in G]
    if not valid_sources:
        raise ValueError("None of the provided sensor nodes are present in the graph.")

    dist = {}
    q = deque()

    for s in valid_sources:
        dist[s] = 0
        q.append(s)

    while q:
        cur = q.popleft()
        for nb in G.neighbors(cur):
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                q.append(nb)

    return dist


def compute_hop_coverages(
    inp_path: str,
    sensor_nodes: list[str],
    ks=(2, 6, 10),
    edge_target: str = "pipes_only",  # "pipes_only" | "all_links"
):
    """
    Compute node/edge coverage rates for multiple hop thresholds.

    Node coverage:
        fraction of nodes whose shortest hop distance to any sensor <= K

    Edge coverage:
        fraction of target edges whose at least one endpoint has shortest hop distance <= K

    Args:
        edge_target:
            - "pipes_only": only count pipe edges in edge coverage denominator/numerator
            - "all_links": count pipes + pumps + valves
    """
    links = parse_links_from_inp(inp_path)
    G = build_graph_from_links(links)
    dist = multi_source_hop_distance(G, sensor_nodes)

    total_nodes = G.number_of_nodes()
    missing_sensors = [s for s in sensor_nodes if s not in G]

    if edge_target == "pipes_only":
        target_edges = [
            (u, v, data)
            for u, v, data in G.edges(data=True)
            if data.get("link_type") == "pipe"
        ]
    elif edge_target == "all_links":
        target_edges = list(G.edges(data=True))
    else:
        raise ValueError("edge_target must be 'pipes_only' or 'all_links'.")

    total_target_edges = len(target_edges)

    result = {
        "num_nodes": total_nodes,
        "num_all_links": G.number_of_edges(),
        "num_target_edges": total_target_edges,
        "edge_target": edge_target,
        "num_input_sensors": len(sensor_nodes),
        "num_valid_sensors": len(sensor_nodes) - len(missing_sensors),
        "missing_sensors": missing_sensors,
        "coverages": {}
    }

    for k in ks:
        covered_nodes = sum(1 for n in G.nodes if dist.get(n, float("inf")) <= k)

        covered_edges = 0
        for u, v, data in target_edges:
            du = dist.get(u, float("inf"))
            dv = dist.get(v, float("inf"))
            if min(du, dv) <= k:
                covered_edges += 1

        result["coverages"][k] = {
            "covered_nodes": covered_nodes,
            "node_coverage_rate": covered_nodes / total_nodes if total_nodes > 0 else 0.0,
            "covered_edges": covered_edges,
            "edge_coverage_rate": covered_edges / total_target_edges if total_target_edges > 0 else 0.0,
        }

    return result


def pretty_print_coverages(result: dict):
    print("=== Graph Summary ===")
    print(f"Nodes: {result['num_nodes']}")
    print(f"All links (pipes+pumps+valves): {result['num_all_links']}")
    print(f"Target edges for coverage: {result['num_target_edges']} ({result['edge_target']})")
    print(f"Input sensors: {result['num_input_sensors']}")
    print(f"Valid sensors in graph: {result['num_valid_sensors']}")

    if result["missing_sensors"]:
        print("Missing sensors (not found in graph):")
        for s in result["missing_sensors"]:
            print(f"  - {s}")

    print("\n=== Hop Coverage ===")
    for k, stats in result["coverages"].items():
        print(f"K = {k}")
        print(
            f"  Node coverage: {stats['covered_nodes']} / {result['num_nodes']} "
            f"= {stats['node_coverage_rate']:.4f}"
        )
        print(
            f"  Edge coverage: {stats['covered_edges']} / {result['num_target_edges']} "
            f"= {stats['edge_coverage_rate']:.4f}"
        )


if __name__ == "__main__":
    sensors = ['n54', 'n105', 'n114', 'n163', 'n188', 'n229', 'n288', 'n296', 'n332', 'n342', 'n410', 'n415', 'n429', 'n458', 'n469', 'n495', 'n506', 'n516', 'n519', 'n549', 'n613', 'n636', 'n644', 'n679', 'n722', 'n726', 'n740', 'n752', 'n769']
    inp_file = "data/raw/L-TOWN-A/L-TOWN_AreaA.inp"

    result = compute_hop_coverages(
        inp_path=inp_file,
        sensor_nodes=sensors,
        ks=(2, 6, 10),
    )

    pretty_print_coverages(result)