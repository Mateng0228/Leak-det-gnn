from __future__ import annotations
import os, sys
from pathlib import Path
from typing import Tuple, List, Dict, Sequence, Literal
import math
import heapq
from collections import deque
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.window_evaluator import PipeDistanceOracle


def _multi_source_bfs_hop(node_adj, source_idx: List[int]) -> np.ndarray:
    n = len(node_adj)
    dist = np.full(n, np.inf, dtype=np.float32)

    q = deque()
    for s in source_idx:
        dist[s] = 0.0
        q.append(s)
    while q:
        u = q.popleft()
        du = dist[u]
        for item in node_adj[u]:
            if isinstance(item, tuple) or isinstance(item, list):
                v = int(item[0])
            else:
                v = int(item)

            if np.isinf(dist[v]):
                dist[v] = du + 1.0
                q.append(v)

    return dist

def _multi_source_dijkstra(adj, starts):
    n = len(adj)
    dist = np.full(n, np.inf, dtype=np.float64)
    pq = []
    for s in starts:
        dist[s] = 0.0
        heapq.heappush(pq, (0.0, int(s)))
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + float(w)
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (float(nd), int(v)))
    return dist.astype(np.float32, copy=False)

def _parse_sensor_data(dir_path: str | Path, start_time: str, time_window_h: int, parse_type = "leak") -> Tuple[List, List, torch.Tensor]:
    dir_path = Path(dir_path)
    start_time = pd.to_datetime(start_time)
    end_time = start_time + pd.to_timedelta(time_window_h, unit="h")
    parse_type = parse_type.lower()
    valid_types = {"leak", "no_leak"}
    if parse_type not in valid_types:
        raise ValueError("Invalid parse type")
    
    result_map: Dict[str, torch.Tensor] = dict()
    for pipe_dir in dir_path.iterdir():
        if not pipe_dir.is_dir(): continue
        if parse_type == "leak" and "no_leak" in pipe_dir.name: continue
        if parse_type == "no_leak" and "no_leak" not in pipe_dir.name: continue

        pipe_name = pipe_dir.name.split("_")[1].strip()
        sensor_path = pipe_dir / "sensors_gt.csv"
        sensor_df = pd.read_csv(sensor_path, parse_dates=["datetime"], index_col="datetime")
        sensor_df = sensor_df.loc[start_time:end_time]
        pipe_tensor = torch.from_numpy(sensor_df.values).float()
        result_map[pipe_name] = pipe_tensor
    
    pipe_names, pipe_values = zip(*result_map.items())
    return sensor_df.columns.to_list(), list(pipe_names), torch.stack(pipe_values)


def build_pipe_distance(inp_path: str | Path, sensor_names: List[str], pipe_names: List[str]) -> torch.Tensor:
    inp_path = str(inp_path)
    sensor_names, pipe_names = list(sensor_names), list(pipe_names)

    oracle = PipeDistanceOracle.build(inp_path, pipe_names)
    sensor_idx = [oracle.node_to_idx[s] for s in sensor_names if s in oracle.node_to_idx]
    if len(sensor_idx) == 0:
        raise ValueError("No valid sensor ids found in oracle.node_to_idx")

    node_to_sensor = _multi_source_dijkstra(oracle.node_adj, sensor_idx)
    ends = oracle.pipe_ends
    plen = oracle.pipe_len
    d_pipe = np.minimum(node_to_sensor[ends[:, 0]], node_to_sensor[ends[:, 1]]) + 0.5 * plen

    return torch.from_numpy(d_pipe).float()


def build_pipe_hop_distance(inp_path: str | Path, sensor_names: List[str], pipe_names: List[str]) -> torch.Tensor:
    inp_path = str(inp_path)
    sensor_names, pipe_names = list(sensor_names), list(pipe_names)

    oracle = PipeDistanceOracle.build(inp_path, pipe_names)

    sensor_idx = [oracle.node_to_idx[s] for s in sensor_names if s in oracle.node_to_idx]
    if len(sensor_idx) == 0:
        raise ValueError("No valid sensor ids found in oracle.node_to_idx")

    node_to_sensor_hop = _multi_source_bfs_hop(oracle.node_adj, sensor_idx)
    ends = oracle.pipe_ends  # (P, 2)
    pipe_hop = np.minimum(node_to_sensor_hop[ends[:, 0]], node_to_sensor_hop[ends[:, 1]])
    return torch.from_numpy(pipe_hop).float()


def build_fingerprint(dir_path: str | Path, start_time: str, time_window_h: int) -> Tuple[List, List, torch.Tensor]:
    _, _, normal_sensors = _parse_sensor_data(dir_path, start_time, time_window_h, "no_leak")
    sensor_names, pipe_names, pipe_sensors = _parse_sensor_data(dir_path, start_time, time_window_h, "leak")
    
    raw_fp = (pipe_sensors - normal_sensors).float()  # (num_pipes, T, num_sensors)
    return sensor_names, pipe_names, raw_fp


def build_spatial_fingerprint(
    raw_fp: torch.Tensor,   # (P, T, S)
    time_idx: int,
    center: bool = False,
) -> torch.Tensor:
    """
    从 raw fingerprint 中取单个时间点的空间指纹。

    return:
        x: (P, S)
    """
    if raw_fp.ndim != 3:
        raise ValueError(f"raw_fp must have shape (P,T,S), got {tuple(raw_fp.shape)}")

    P, T, S = raw_fp.shape
    if time_idx < 0:
        time_idx = T + time_idx
    if not (0 <= time_idx < T):
        raise ValueError(f"time_idx out of range: {time_idx}, T={T}")

    x = raw_fp[:, time_idx, :].float()  # (P, S)

    if center:
        x = x - x.mean(dim=1, keepdim=True)

    return x


def compute_pairwise_similarities(x: torch.Tensor, eps: float = 1e-12) -> dict:
    """
    统一计算四种 pairwise 相似度/距离矩阵。

    return:
        {
            "l2": (P,P),          # 越小越相似
            "cos": (P,P),         # 越大越相似
            "pearson": (P,P),     # 越大越相似
            "js": (P,P),          # 越大越相似
        }
    """
    if x.ndim != 2:
        raise ValueError(f"x must have shape (P,S), got {tuple(x.shape)}")

    x = x.double()
    P, S = x.shape

    # 1) L2 distance
    l2_mat = torch.cdist(x, x, p=2)

    # 2) Cosine similarity
    x_cos = F.normalize(x, p=2, dim=1, eps=eps)
    cos_mat = x_cos @ x_cos.T

    # 3) Pearson correlation
    # Pearson = cosine(centered vectors)
    x_pear = x - x.mean(dim=1, keepdim=True)
    x_pear = F.normalize(x_pear, p=2, dim=1, eps=eps)
    pearson_mat = x_pear @ x_pear.T

    # 4) JS similarity
    # 先把绝对值转成传感器响应分布
    p = x.abs() + eps
    p = p / p.sum(dim=1, keepdim=True)

    p_i = p[:, None, :]   # (P,1,S)
    p_j = p[None, :, :]   # (1,P,S)
    m = 0.5 * (p_i + p_j)

    kl_i = (p_i * (torch.log(p_i) - torch.log(m))).sum(dim=-1)
    kl_j = (p_j * (torch.log(p_j) - torch.log(m))).sum(dim=-1)
    jsd = 0.5 * (kl_i + kl_j)              # in [0, log(2)]
    js_sim = 1.0 - jsd / math.log(2.0)     # normalize to [0,1]

    return {
        "l2": l2_mat,
        "cos": cos_mat,
        "pearson": pearson_mat,
        "js": js_sim,
    }


def summarize_identifiability(
    pipe_names,
    pipe_sensor_dist,
    pairwise,
    bins,
    *,
    topk: int = 5,
    cos_tau: float = 0.999,
    pearson_tau: float = 0.95,
    js_tau: float = 0.99,
    l2_tau: float | None = None,
    right: bool = False,
    print_summary: bool = True,
):
    """
    根据 pairwise 相似度/距离矩阵，输出：
      1) per-pipe 详细表
      2) 分桶汇总表
      3) 整体汇总表（overall）
    """
    if isinstance(pipe_sensor_dist, torch.Tensor):
        pipe_sensor_dist = pipe_sensor_dist.detach().cpu().numpy()
    pipe_sensor_dist = np.asarray(pipe_sensor_dist)

    P = len(pipe_names)
    if len(pipe_sensor_dist) != P:
        raise ValueError("pipe_names and pipe_sensor_dist length mismatch")

    l2_mat = pairwise["l2"].clone()
    cos_mat = pairwise["cos"].clone()
    pearson_mat = pairwise["pearson"].clone()
    js_mat = pairwise["js"].clone()

    if l2_mat.shape != (P, P):
        raise ValueError("pairwise matrices shape mismatch")

    eye = torch.eye(P, dtype=torch.bool, device=l2_mat.device)
    k = min(topk, P - 1)

    # L2: smaller = more similar
    l2_mat[eye] = float("inf")
    l2_topk = torch.topk(l2_mat, k=k, dim=1, largest=False).values
    nn_l2 = l2_topk[:, 0]
    topk_l2 = l2_topk.mean(dim=1)

    # Cos: larger = more similar
    cos_mat[eye] = float("-inf")
    cos_topk = torch.topk(cos_mat, k=k, dim=1, largest=True).values
    nn_cos = cos_topk[:, 0]
    topk_cos = cos_topk.mean(dim=1)
    amb_cos = (cos_mat >= cos_tau).sum(dim=1)

    # Pearson: larger = more similar
    pearson_mat[eye] = float("-inf")
    pear_topk = torch.topk(pearson_mat, k=k, dim=1, largest=True).values
    nn_pearson = pear_topk[:, 0]
    topk_pearson = pear_topk.mean(dim=1)
    amb_pearson = (pearson_mat >= pearson_tau).sum(dim=1)

    # JS: larger = more similar
    js_mat[eye] = float("-inf")
    js_topk = torch.topk(js_mat, k=k, dim=1, largest=True).values
    nn_js = js_topk[:, 0]
    topk_js = js_topk.mean(dim=1)
    amb_js = (js_mat >= js_tau).sum(dim=1)

    data = {
        "pipe_name": list(pipe_names),
        "pipe_sensor_dist": pipe_sensor_dist,
        "nn_l2": nn_l2.detach().cpu().numpy(),
        "topk_l2": topk_l2.detach().cpu().numpy(),
        "nn_cos": nn_cos.detach().cpu().numpy(),
        "topk_cos": topk_cos.detach().cpu().numpy(),
        "amb_cos": amb_cos.detach().cpu().numpy(),
        "nn_pearson": nn_pearson.detach().cpu().numpy(),
        "topk_pearson": topk_pearson.detach().cpu().numpy(),
        "amb_pearson": amb_pearson.detach().cpu().numpy(),
        "nn_js": nn_js.detach().cpu().numpy(),
        "topk_js": topk_js.detach().cpu().numpy(),
        "amb_js": amb_js.detach().cpu().numpy(),
    }

    if l2_tau is not None:
        data["amb_l2"] = (l2_mat <= l2_tau).sum(dim=1).detach().cpu().numpy()

    per_pipe = pd.DataFrame(data)
    per_pipe["dist_bin"] = pd.cut(
        per_pipe["pipe_sensor_dist"],
        bins=bins,
        right=right,
        include_lowest=True,
    )

    # 分桶汇总
    rows = []
    for bin_name, sub in per_pipe.groupby("dist_bin", observed=True):
        row = {
            "dist_bin": str(bin_name),
            "n": len(sub),
            "nn_l2": sub["nn_l2"].mean(),
            "nn_cos": sub["nn_cos"].mean(),
            "nn_pearson": sub["nn_pearson"].mean(),
            "nn_js": sub["nn_js"].mean(),
            "amb_cos": sub["amb_cos"].mean(),
            "amb_pearson": sub["amb_pearson"].mean(),
            "amb_js": sub["amb_js"].mean(),
        }
        if l2_tau is not None:
            row["amb_l2"] = sub["amb_l2"].mean()
        rows.append(row)

    summary = pd.DataFrame(rows)

    # 整体汇总
    overall = pd.DataFrame([{
        "n": len(per_pipe),

        "nn_l2_mean": per_pipe["nn_l2"].mean(),
        "nn_l2_median": per_pipe["nn_l2"].median(),
        "nn_l2_std": per_pipe["nn_l2"].std(ddof=0),

        "amb_pearson_mean": per_pipe["amb_pearson"].mean(),
        "amb_pearson_median": per_pipe["amb_pearson"].median(),
        "amb_pearson_std": per_pipe["amb_pearson"].std(ddof=0),
    }])

    if print_summary:
        print("\n=== Overall ambiguity summary ===")
        print(overall.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        print("\n=== Binned ambiguity summary ===")
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return per_pipe, summary, overall


def plot_pipe_similarity_map(
    inp_path,
    pipe_names,
    pairwise_similarity,   # torch.Tensor or np.ndarray, shape (P,P)
    target_pipe,           # pipe name or integer index
    sensor_names=None,
    mode="continuous",     # "continuous" or "threshold"
    tau=0.95,
    cmap="viridis",
    figsize=(8, 6),
    linewidth=2.0,
    bg_linewidth=1.0,
    sensor_size=22,
    title=None,
    fig_name="test.png"
):
    def _parse_coords(inp_path):
        lines = Path(inp_path).read_text(encoding="utf-8", errors="ignore").splitlines()
        coords, in_sec = {}, False
        for raw in lines:
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            u = line.upper()
            if u == "[COORDINATES]":
                in_sec = True
                continue
            if in_sec and line.startswith("[") and line.endswith("]"):
                break
            if not in_sec:
                continue
            parts = line.split()
            if len(parts) >= 3:
                nid = parts[0]
                try:
                    x, y = float(parts[1]), float(parts[2])
                    coords[nid] = (x, y)
                except ValueError:
                    pass
        if not coords:
            raise ValueError("No [COORDINATES] found in inp file.")
        return coords

    if hasattr(pairwise_similarity, "detach"):
        sim = pairwise_similarity.detach().cpu().numpy()
    else:
        sim = np.asarray(pairwise_similarity)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"pairwise_similarity must be square, got {sim.shape}")

    pipe_names = list(pipe_names)
    P = len(pipe_names)
    if sim.shape[0] != P:
        raise ValueError(f"pairwise size {sim.shape} != len(pipe_names) {P}")

    target_idx = target_pipe if isinstance(target_pipe, int) else pipe_names.index(target_pipe)
    target_name = pipe_names[target_idx]

    coords = _parse_coords(inp_path)
    oracle = PipeDistanceOracle.build(inp_path, pipe_names)
    ends = oracle.pipe_ends
    idx_to_node = {v: k for k, v in oracle.node_to_idx.items()}

    segments, values, valid_idx = [], [], []
    for i in range(P):
        u_idx, v_idx = int(ends[i, 0]), int(ends[i, 1])
        u_name, v_name = idx_to_node[u_idx], idx_to_node[v_idx]
        if u_name not in coords or v_name not in coords:
            continue
        segments.append([coords[u_name], coords[v_name]])
        values.append(float(sim[target_idx, i]))
        valid_idx.append(i)

    values = np.asarray(values)
    valid_idx = np.asarray(valid_idx)

    fig, ax = plt.subplots(figsize=figsize)

    if mode == "continuous":
        lc = LineCollection(segments, array=values, cmap=cmap, linewidths=linewidth)
        ax.add_collection(lc)
        cb = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("similarity")

    elif mode == "threshold":
        lc_bg = LineCollection(segments, colors="lightgray", linewidths=bg_linewidth, alpha=0.8)
        ax.add_collection(lc_bg)

        mask = values >= tau
        if mask.any():
            lc_fg = LineCollection(
                [segments[j] for j in np.where(mask)[0]],
                array=values[mask],
                cmap=cmap,
                linewidths=linewidth + 0.8,
            )
            ax.add_collection(lc_fg)
            cb = fig.colorbar(lc_fg, ax=ax, fraction=0.03, pad=0.02)
            cb.set_label(f"similarity (>= {tau})")
    else:
        raise ValueError("mode must be 'continuous' or 'threshold'")

    # 高亮目标 pipe
    if target_idx in valid_idx:
        j = int(np.where(valid_idx == target_idx)[0][0])
        lc_target = LineCollection([segments[j]], colors="black", linewidths=linewidth + 1.8)
        ax.add_collection(lc_target)

    # 标记传感器位置
    if sensor_names is not None:
        sensor_names = list(sensor_names)
        xs, ys = [], []
        for s in sensor_names:
            if s in coords:
                xs.append(coords[s][0])
                ys.append(coords[s][1])
        if len(xs) > 0:
            ax.scatter(
                xs, ys,
                s=sensor_size,
                c="red",
                marker="o",
                edgecolors="white",
                linewidths=0.6,
                zorder=5,
                label="sensors",
            )
            ax.legend(loc="best", frameon=True)

    ax.set_aspect("equal")
    ax.autoscale()
    ax.axis("off")
    if title is None:
        title = f"Similarity to {target_name}"
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(fig_name)


if __name__ == "__main__":
    sensor_names, pipe_names, raw_fp = build_fingerprint("data/simulate/L-TOWN-A/leakage/test_v1", "2018-01-02 06:00:00", 3)
    pipe_dist = build_pipe_distance("data/raw/L-TOWN-A/L-TOWN_AreaA.inp", sensor_names, pipe_names)
    bins = [0, 50, 100, 150, 200, 250, 300, np.inf]
    # pipe_dist = build_pipe_hop_distance("data/raw/L-TOWN-A/L-TOWN_AreaA.inp", sensor_names, pipe_names)
    # bins = [0, 2, 4, 6, np.inf]

    # 单时刻空间指纹
    x = build_spatial_fingerprint(
        raw_fp=raw_fp,
        time_idx=24,
        center=False,
    )
    # 相似度/距离矩阵
    pairwise = compute_pairwise_similarities(x)

    # 全部管段和某特定管段之间的统计信息
    pipe_id = pipe_names.index("p395") # p123
    _, sim_indices = torch.sort(pairwise["pearson"][pipe_id], descending=True)
    pipes_s = [pipe_names[i] for i in sim_indices.tolist()]

    oracle = PipeDistanceOracle.build("data/raw/L-TOWN-A/L-TOWN_AreaA.inp", pipe_names)
    ends = oracle.pipe_ends
    end_points = [int(end_point) for end_point in ends[pipe_id]]
    node_dists = _multi_source_dijkstra(oracle.node_adj, end_points)
    pipe_dists = np.minimum(node_dists[ends[:, 0]], node_dists[ends[:, 1]]) + 0.5 * oracle.pipe_len
    dist_indices = np.argsort(pipe_dists)
    pipes_d = [pipe_names[i] for i in dist_indices.tolist()]

    tar_indices = np.where((pipe_dists >= 0) & (pipe_dists <= 50))[0]  # p42 p416
    pipes_t = [pipe_names[i] for i in tar_indices]
  
    print(pipes_t[:10])
    print(pipes_s[:20])
    print(pipes_d[:20])

    # # 汇总
    # plot_pipe_similarity_map(
    #     inp_path="data/raw/L-TOWN-A/L-TOWN_AreaA.inp",
    #     pipe_names=pipe_names,
    #     pairwise_similarity=pairwise["pearson"],
    #     target_pipe="p123",
    #     sensor_names=sensor_names,
    #     mode="continuous",
    #     cmap="viridis",
    # )

    # per_pipe, summary, overall  = summarize_identifiability(
    #     pipe_names=pipe_names,
    #     pipe_sensor_dist=pipe_dist,
    #     pairwise=pairwise,
    #     bins=bins,
    #     topk=5,
    #     cos_tau=0.9,
    #     pearson_tau=0.95,
    #     js_tau=0.9,
    #     l2_tau=None,
    #     right=False,
    # )