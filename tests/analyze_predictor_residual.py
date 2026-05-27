from __future__ import annotations

import os
import sys
import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import SensorStandardizer, PredictorScenarioCorpus
from src.models.adaptive_predictor import AdaptivePredictor
from src import utils


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def json_dump(obj: Any, path: str | Path) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_checkpoint_object(path: str | Path) -> Dict[str, Any]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError(f"Checkpoint must be a dict, got {type(obj)} from {path}")
    return obj


def get_model_state_from_checkpoint(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if "model_state" in ckpt:
        return ckpt["model_state"]
    raise KeyError("Checkpoint does not contain 'model_state_dict' or 'model_state'")


# -----------------------------------------------------------------------------
# INP graph, sensor static features and topology bias
# Copied in spirit from train_apt_predictor.py so this script can be standalone.
# -----------------------------------------------------------------------------
def _build_adj(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))
    return adj


def _bfs_dist(adj: Sequence[Sequence[int]], src: int) -> List[int]:
    dist = [-1] * len(adj)
    dist[int(src)] = 0
    q: deque[int] = deque([int(src)])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _fill_none_with_median(values: Sequence[Optional[float]], name: str) -> List[float]:
    arr = np.asarray([np.nan if v is None else float(v) for v in values], dtype=np.float32)
    if np.all(np.isnan(arr)):
        arr[:] = 0.0
    else:
        arr[np.isnan(arr)] = float(np.nanmedian(arr))
    return [float(x) for x in arr.tolist()]


def _parse_pipe_ids_from_inp(inp_path: str | Path) -> List[str]:
    sections = utils.parse_epanet_inp(inp_path)
    pipe_ids: List[str] = []
    for line in sections.get("PIPES", []):
        toks = line.split()
        if toks:
            pipe_ids.append(str(toks[0]))
    if not pipe_ids:
        raise ValueError(f"No pipe ids found in [PIPES] section of {inp_path}")
    return pipe_ids


def _parse_reservoir_ids_from_inp(inp_path: str | Path, node_to_idx: Dict[str, int]) -> List[str]:
    sections = utils.parse_epanet_inp(inp_path)
    reservoir_ids: List[str] = []
    for line in sections.get("RESERVOIRS", []):
        toks = line.split()
        if toks and str(toks[0]) in node_to_idx:
            reservoir_ids.append(str(toks[0]))
    return reservoir_ids


def build_anchor_nodes(adj: Sequence[Sequence[int]], reservoirs: Sequence[str], node_to_idx: Dict[str, int], anchor_k: int) -> List[int]:
    if int(anchor_k) <= 0:
        return []
    anchor_nodes = [node_to_idx[x] for x in reservoirs if x in node_to_idx]
    if len(anchor_nodes) == 0:
        degrees = [len(a) for a in adj]
        anchor_nodes = [int(max(range(len(adj)), key=lambda i: degrees[i]))]
    candidate_nodes = [i for i in range(len(adj)) if i not in set(anchor_nodes)]
    dist_cache: Dict[int, List[int]] = {}

    def get_dist(src: int) -> List[int]:
        if src not in dist_cache:
            dist_cache[src] = _bfs_dist(adj, src)
        return dist_cache[src]

    while len(anchor_nodes) < int(anchor_k) and candidate_nodes:
        best_node: Optional[int] = None
        best_score = -1
        for n in candidate_nodes:
            dn = [get_dist(a)[n] for a in anchor_nodes]
            dn = [d for d in dn if d >= 0]
            score = min(dn) if dn else -1
            if score > best_score:
                best_score = score
                best_node = n
        if best_node is None:
            break
        anchor_nodes.append(best_node)
        candidate_nodes.remove(best_node)
    return anchor_nodes[: int(anchor_k)]


def build_sensor_static_and_topology(
    inp_path: str | Path,
    sensor_ids: Sequence[str],
    anchor_k: int = 6,
    include_region: bool = True,
    include_topology_bias: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    sensor_ids = [str(s) for s in sensor_ids]
    all_pipe_ids = _parse_pipe_ids_from_inp(inp_path)
    graph = utils.build_wdn_graph_from_inp(
        inp_path,
        sensor_node_ids=sensor_ids,
        pipe_ids_in_order=all_pipe_ids,
        include_all_nodes=True,
        add_self_loops=False,
        make_undirected=True,
    )
    node_names = graph.node_names
    node_to_idx = graph.node_to_idx
    missing = [s for s in sensor_ids if s not in node_to_idx]
    if missing:
        raise ValueError(f"Sensor ids are not EPANET node names or are missing in INP: {missing[:10]} (and {max(0, len(missing)-10)} more)")

    edges: List[Tuple[int, int]] = []
    for n1, n2 in graph.link_endpoints.values():
        u = node_to_idx[n1]
        v = node_to_idx[n2]
        if u != v:
            edges.append((u, v))
    adj = _build_adj(len(node_names), edges)
    sensor_node_idx = [node_to_idx[s] for s in sensor_ids]

    node_attrs = utils.build_node_attribute(inp_path, node_names, graph.link_endpoints, types=("coordinate", "degree"))
    coord_xs: List[Optional[float]] = []
    coord_ys: List[Optional[float]] = []
    degrees: List[Optional[float]] = []
    for s in sensor_ids:
        attr_map = node_attrs.get(s, {})
        coord = attr_map.get("coordinate", None)
        if coord is not None and len(coord) == 2:
            x, y = coord
            coord_xs.append(None if x is None else float(x))
            coord_ys.append(None if y is None else float(y))
        else:
            coord_xs.append(None)
            coord_ys.append(None)
        deg = attr_map.get("degree", None)
        degrees.append(None if deg is None else float(deg))

    coord_xs_f = torch.tensor(_fill_none_with_median(coord_xs, "coord_x"), dtype=torch.float32)
    coord_ys_f = torch.tensor(_fill_none_with_median(coord_ys, "coord_y"), dtype=torch.float32)
    degrees_f = torch.tensor(_fill_none_with_median(degrees, "degree"), dtype=torch.float32)

    coord_xs_f = 2.0 * utils.norm_minmax(coord_xs_f) - 1.0
    coord_ys_f = 2.0 * utils.norm_minmax(coord_ys_f) - 1.0
    degrees_f = degrees_f / torch.clamp(degrees_f.max(), min=1e-8)
    feats = [coord_xs_f[:, None], coord_ys_f[:, None], degrees_f[:, None]]

    reservoirs = _parse_reservoir_ids_from_inp(inp_path, node_to_idx)
    anchor_nodes: List[int] = []
    if include_region and int(anchor_k) > 0:
        anchor_nodes = build_anchor_nodes(adj, reservoirs, node_to_idx, int(anchor_k))
        region_cols: List[torch.Tensor] = []
        for a in anchor_nodes:
            dist = _bfs_dist(adj, a)
            vals = [dist[i] if dist[i] >= 0 else 10**9 for i in sensor_node_idx]
            region_cols.append(torch.tensor(vals, dtype=torch.float32))
        if region_cols:
            region = torch.stack(region_cols, dim=-1)
            finite = region[region < 10**8]
            maxv = torch.clamp(finite.max() if finite.numel() > 0 else torch.tensor(1.0), min=1.0)
            region = torch.where(region >= 10**8, maxv.to(region.dtype), region) / maxv.to(region.dtype)
            feats.append(region.to(dtype=torch.float32))
    sensor_static = torch.cat(feats, dim=1).to(dtype=torch.float32)

    topology_bias: Optional[torch.Tensor] = None
    if include_topology_bias:
        all_sensor_dists = [_bfs_dist(adj, s) for s in sensor_node_idx]
        mat = torch.zeros((len(sensor_node_idx), len(sensor_node_idx)), dtype=torch.float32)
        for i, dist in enumerate(all_sensor_dists):
            for j, node in enumerate(sensor_node_idx):
                d = dist[node]
                mat[i, j] = float(d if d >= 0 else 10**9)
        finite = mat[mat < 10**8]
        maxv = torch.clamp(finite.max() if finite.numel() > 0 else torch.tensor(1.0), min=1.0)
        mat = torch.where(mat >= 10**8, maxv.to(mat.dtype), mat)
        topology_bias = -(mat / maxv.to(mat.dtype))

    meta = {
        "num_nodes": len(node_names),
        "num_edges": len(edges),
        "num_pipes": len(all_pipe_ids),
        "sensor_static_dim": int(sensor_static.shape[1]),
        "anchor_k_requested": int(anchor_k),
        "anchor_nodes": [node_names[i] for i in anchor_nodes],
        "reservoirs": list(reservoirs),
        "include_region": bool(include_region),
        "include_topology_bias": bool(include_topology_bias),
        "topology_source": "utils.build_wdn_graph_from_inp",
    }
    return sensor_static, topology_bias, meta


# -----------------------------------------------------------------------------
# Residual analysis helpers
# -----------------------------------------------------------------------------
def select_scene(corpus: PredictorScenarioCorpus, scene_idx: int, scene_uid: str) -> int:
    if scene_uid:
        if scene_uid not in corpus.scene_uid_to_idx:
            raise KeyError(f"scene_uid={scene_uid!r} not found in corpus")
        return int(corpus.scene_uid_to_idx[scene_uid])
    if scene_idx < 0:
        return 0
    if scene_idx >= len(corpus.scene_ids):
        raise IndexError(f"scene_idx={scene_idx} out of range for corpus with {len(corpus.scene_ids)} scenes")
    return int(scene_idx)


def get_array(meta: Dict[str, Any], key: str) -> np.ndarray:
    arr = meta.get(key)
    if arr is None:
        raise ValueError(f"Requested {key}, but it is not available for scene_uid={meta.get('scene_uid')}")
    return np.asarray(arr, dtype=np.float32)


def classify_time_bucket(t: int, window_steps: int, first_activation: Optional[int]) -> str:
    if first_activation is None:
        return "clean"
    tau = int(first_activation)
    L = int(window_steps)
    if int(t) <= tau:
        return "clean"
    if (int(t) - L) < tau < int(t):
        return "cross_onset"
    if (int(t) - L) >= tau:
        return "post_onset"
    return "unknown"


def inverse_pressure(x: np.ndarray, standardizer: Optional[SensorStandardizer]) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if standardizer is None:
        return x
    return standardizer.inverse_transform(x).astype(np.float32, copy=False)


def build_time_indices(
    *,
    T: int,
    window_steps: int,
    first_activation: Optional[int],
    start_idx: Optional[int],
    end_idx: Optional[int],
    stride: int,
    bucket: str,
    max_steps: int,
) -> List[int]:
    st = max(int(window_steps), 0 if start_idx is None else int(start_idx))
    ed = int(T) if end_idx is None or int(end_idx) < 0 else min(int(T), int(end_idx))
    if ed <= st:
        return []
    all_t = list(range(st, ed, max(1, int(stride))))
    bucket = str(bucket).lower()
    if bucket not in {"all", "clean", "cross_onset", "post_onset", "onset"}:
        raise ValueError("--bucket must be one of all, clean, cross_onset, post_onset, onset")
    if bucket != "all":
        keep: List[int] = []
        for t in all_t:
            b = classify_time_bucket(t, window_steps, first_activation)
            if bucket == "onset" and b in {"cross_onset", "post_onset"}:
                keep.append(t)
            elif b == bucket:
                keep.append(t)
        all_t = keep
    if int(max_steps) > 0:
        all_t = all_t[: int(max_steps)]
    return all_t


@torch.no_grad()
def predict_scene(
    *,
    model: torch.nn.Module,
    x_arr: np.ndarray,
    time_feat: np.ndarray,
    t_indices: Sequence[int],
    window_steps: int,
    device: torch.device,
    sensor_static: torch.Tensor,
    topology_bias: Optional[torch.Tensor],
    batch_size: int,
    amp: bool,
) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    use_amp = bool(amp and device.type == "cuda")
    t_indices = [int(t) for t in t_indices]
    for off in range(0, len(t_indices), int(batch_size)):
        ts = t_indices[off: off + int(batch_size)]
        x_hist = np.stack([x_arr[t - window_steps: t] for t in ts], axis=0).astype(np.float32)
        time_hist = np.stack([time_feat[t - window_steps: t] for t in ts], axis=0).astype(np.float32)
        time_target = np.stack([time_feat[t] for t in ts], axis=0).astype(np.float32)
        x_t = torch.from_numpy(x_hist).to(device)
        th_t = torch.from_numpy(time_hist).to(device)
        tt_t = torch.from_numpy(time_target).to(device)
        if use_amp:
            with torch.amp.autocast("cuda", enabled=True):
                out = model(x_t, th_t, tt_t, sensor_static=sensor_static, topology_bias=topology_bias, return_dict=True)
        else:
            out = model(x_t, th_t, tt_t, sensor_static=sensor_static, topology_bias=topology_bias, return_dict=True)
        preds.append(out["pred"].detach().float().cpu().numpy())
    if not preds:
        return np.zeros((0, x_arr.shape[1]), dtype=np.float32)
    return np.concatenate(preds, axis=0).astype(np.float32, copy=False)


def safe_cosine(a: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    dot = np.sum(a * b, axis=1)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = na * nb
    out = np.full((a.shape[0],), np.nan, dtype=np.float32)
    mask = denom > float(eps)
    out[mask] = (dot[mask] / denom[mask]).astype(np.float32)
    return out


def safe_corr(a: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    aa = a - a.mean(axis=1, keepdims=True)
    bb = b - b.mean(axis=1, keepdims=True)
    return safe_cosine(aa, bb, eps=eps)


def mean_or_nan(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    if np.all(np.isnan(x)):
        return float("nan")
    return float(np.nanmean(x))


def compute_metrics_by_bucket(summary: pd.DataFrame) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    metrics["n"] = int(len(summary))
    for bucket in ["all", "clean", "cross_onset", "post_onset", "onset"]:
        if bucket == "all":
            df = summary
        elif bucket == "onset":
            df = summary[summary["bucket"].isin(["cross_onset", "post_onset"])]
        else:
            df = summary[summary["bucket"] == bucket]
        if len(df) == 0:
            continue
        prefix = bucket
        metrics[f"{prefix}_n"] = int(len(df))
        metrics[f"{prefix}_pred_mae_raw"] = float(df["pred_mae_raw"].mean())
        metrics[f"{prefix}_residual_mae_raw"] = float(df["residual_mae_raw"].mean())
        metrics[f"{prefix}_oracle_l2_raw"] = float(df["oracle_l2_raw"].mean())
        metrics[f"{prefix}_predictor_l2_raw"] = float(df["predictor_l2_raw"].mean())
        metrics[f"{prefix}_amplitude_ratio_mean"] = mean_or_nan(df["amplitude_ratio"].to_numpy())
        metrics[f"{prefix}_cosine_mean"] = mean_or_nan(df["cosine"].to_numpy())
        metrics[f"{prefix}_corr_mean"] = mean_or_nan(df["corr"].to_numpy())
    return metrics


def save_plots(
    *,
    out_dir: Path,
    summary: pd.DataFrame,
    observed_raw: np.ndarray,
    known_raw: np.ndarray,
    pred_raw: np.ndarray,
    oracle_residual: np.ndarray,
    sensor_ids: Sequence[str],
    first_activation: Optional[int],
    plot_sensor_count: int,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warn] matplotlib unavailable; skip plots. reason={exc}")
        return

    if len(summary) == 0:
        return
    t_idx = summary["t_idx"].to_numpy()
    onset_x = None if first_activation is None else int(first_activation)

    fig = plt.figure(figsize=(10, 4))
    plt.plot(t_idx, summary["cosine"].to_numpy(), label="cosine")
    plt.plot(t_idx, summary["amplitude_ratio"].to_numpy(), label="amplitude_ratio")
    if onset_x is not None:
        plt.axvline(onset_x, linestyle="--", label="onset")
    plt.xlabel("t_idx")
    plt.ylabel("value")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "residual_similarity.png", dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 4))
    plt.plot(t_idx, summary["oracle_l2_raw"].to_numpy(), label="oracle_residual_l2")
    plt.plot(t_idx, summary["predictor_l2_raw"].to_numpy(), label="predictor_residual_l2")
    if onset_x is not None:
        plt.axvline(onset_x, linestyle="--", label="onset")
    plt.xlabel("t_idx")
    plt.ylabel("L2 norm")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "residual_norm.png", dpi=180)
    plt.close(fig)

    k = max(0, int(plot_sensor_count))
    if k <= 0:
        return
    # Choose sensors with largest average absolute oracle residual over the selected interval.
    sensor_score = np.mean(np.abs(oracle_residual), axis=0)
    top_idx = np.argsort(-sensor_score)[: min(k, len(sensor_ids))]
    for rank, sidx in enumerate(top_idx.tolist(), start=1):
        fig = plt.figure(figsize=(10, 4))
        plt.plot(t_idx, observed_raw[:, sidx], label="observed")
        plt.plot(t_idx, known_raw[:, sidx], label="known_state")
        plt.plot(t_idx, pred_raw[:, sidx], label="predictor")
        if onset_x is not None:
            plt.axvline(onset_x, linestyle="--", label="onset")
        plt.xlabel("t_idx")
        plt.ylabel("pressure")
        plt.title(f"sensor {sensor_ids[sidx]}")
        plt.legend()
        plt.tight_layout()
        fig.savefig(out_dir / f"pressure_sensor_top{rank}_{sensor_ids[sidx]}.png", dpi=180)
        plt.close(fig)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analyze oracle residual vs predictor residual for one predictor scene.")
    p.add_argument("--data_path", type=str, required=True, help="Predictor dataset directory containing manifest.jsonl and HDF5 shards.")
    p.add_argument("--checkpoint", type=str, required=True, help="Adaptive predictor checkpoint, e.g., best.pt.")
    p.add_argument("--inp_path", type=str, required=True, help="EPANET INP file. Sensor ids must be EPANET node names.")
    p.add_argument("--output_dir", type=str, default="results/PredictorResidualAnalysis")

    p.add_argument("--scene_idx", type=int, default=0, help="Scene index in PredictorScenarioCorpus. Ignored if --scene_uid is given.")
    p.add_argument("--scene_uid", type=str, default="")
    p.add_argument("--window_steps", type=int, default=36)
    p.add_argument("--start_idx", type=int, default=-1, help="Target-time start index. Default uses window_steps.")
    p.add_argument("--end_idx", type=int, default=-1, help="Exclusive target-time end index. Default uses full scene length.")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=0, help="Limit number of target times after filtering. 0 means no limit.")
    p.add_argument("--bucket", type=str, default="all", choices=["all", "clean", "cross_onset", "post_onset", "onset"])

    p.add_argument("--observed_source", type=str, default="observed", choices=["observed", "observed_gt", "known_state", "known_state_gt"])
    p.add_argument("--known_source", type=str, default="known_state", choices=["observed", "observed_gt", "known_state", "known_state_gt"])

    p.add_argument("--anchor_k", type=int, default=6)
    p.add_argument("--disable_region_encoding", action="store_true")
    p.add_argument("--disable_topology_bias", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--non_strict_load", action="store_true")

    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--no_plots", action="store_true")
    p.add_argument("--plot_sensor_count", type=int, default=4)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    out_dir = ensure_dir(args.output_dir)
    data_path = Path(args.data_path)
    if not data_path.is_dir():
        raise ValueError(f"--data_path must be a predictor dataset directory, got {data_path}")

    ckpt = load_checkpoint_object(args.checkpoint)
    if "sensor_ids" not in ckpt:
        raise KeyError("Checkpoint must contain 'sensor_ids'")
    if "model_config" not in ckpt:
        raise KeyError("Checkpoint must contain 'model_config'")
    sensor_ids = [str(s) for s in ckpt["sensor_ids"]]
    model_config = dict(ckpt["model_config"])

    std_mean = ckpt.get("standardizer_mean")
    std_std = ckpt.get("standardizer_std")
    standardizer: Optional[SensorStandardizer] = None
    if std_mean is not None and std_std is not None:
        standardizer = SensorStandardizer(
            mean=np.asarray(std_mean, dtype=np.float32),
            std=np.asarray(std_std, dtype=np.float32),
        )

    corpus = PredictorScenarioCorpus.from_manifest(
        data_path,
        manifest_name="manifest.jsonl",
        sensor_ids=sensor_ids,
        standardizer=standardizer,
    )
    scene_idx = select_scene(corpus, args.scene_idx, args.scene_uid)
    meta = corpus.get_scene_arrays(scene_idx)

    sensor_static, topology_bias, static_meta = build_sensor_static_and_topology(
        inp_path=args.inp_path,
        sensor_ids=sensor_ids,
        anchor_k=args.anchor_k,
        include_region=not args.disable_region_encoding,
        include_topology_bias=not args.disable_topology_bias,
    )
    if int(model_config.get("num_sensors", -1)) != len(sensor_ids):
        raise ValueError(f"Checkpoint model_config num_sensors={model_config.get('num_sensors')} does not match sensor count={len(sensor_ids)}")
    if int(model_config.get("sensor_static_dim", -1)) != int(sensor_static.shape[1]):
        raise ValueError(
            f"Checkpoint model_config sensor_static_dim={model_config.get('sensor_static_dim')} does not match "
            f"rebuilt sensor_static_dim={int(sensor_static.shape[1])}. Use the same INP/static-feature settings as training."
        )

    device = torch.device(args.device)
    sensor_static = sensor_static.to(device)
    if topology_bias is not None:
        topology_bias = topology_bias.to(device)

    model = AdaptivePredictor(
        **model_config,
        sensor_static=sensor_static.detach().cpu(),
        topology_bias=None if topology_bias is None else topology_bias.detach().cpu(),
    ).to(device)
    model.load_state_dict(get_model_state_from_checkpoint(ckpt), strict=not bool(args.non_strict_load))
    model.eval()

    x_arr = get_array(meta, args.observed_source)
    known_arr = get_array(meta, args.known_source)
    time_feat = np.asarray(meta["time_feat"], dtype=np.float32)
    T, N = x_arr.shape
    if known_arr.shape != x_arr.shape:
        raise ValueError(f"observed_source and known_source shape mismatch: {x_arr.shape} vs {known_arr.shape}")
    if N != len(sensor_ids):
        raise ValueError(f"scene array sensor dim={N}, checkpoint sensor_ids={len(sensor_ids)}")

    first_activation = meta.get("first_activation")
    t_indices = build_time_indices(
        T=T,
        window_steps=int(args.window_steps),
        first_activation=None if first_activation is None else int(first_activation),
        start_idx=None if int(args.start_idx) < 0 else int(args.start_idx),
        end_idx=None if int(args.end_idx) < 0 else int(args.end_idx),
        stride=int(args.stride),
        bucket=str(args.bucket),
        max_steps=int(args.max_steps),
    )
    if not t_indices:
        raise ValueError("No target indices selected. Check --bucket/--start_idx/--end_idx/--window_steps.")

    pred_std = predict_scene(
        model=model,
        x_arr=x_arr,
        time_feat=time_feat,
        t_indices=t_indices,
        window_steps=int(args.window_steps),
        device=device,
        sensor_static=sensor_static,
        topology_bias=topology_bias,
        batch_size=int(args.batch_size),
        amp=bool(args.amp),
    )

    observed_sel_std = x_arr[np.asarray(t_indices, dtype=np.int64)]
    known_sel_std = known_arr[np.asarray(t_indices, dtype=np.int64)]
    observed_raw = inverse_pressure(observed_sel_std, standardizer)
    known_raw = inverse_pressure(known_sel_std, standardizer)
    pred_raw = inverse_pressure(pred_std, standardizer)

    oracle_residual = observed_raw - known_raw
    predictor_residual = observed_raw - pred_raw
    residual_error = predictor_residual - oracle_residual

    oracle_l2 = np.linalg.norm(oracle_residual, axis=1)
    predictor_l2 = np.linalg.norm(predictor_residual, axis=1)
    amplitude_ratio = predictor_l2 / np.maximum(oracle_l2, float(args.eps))
    cosine = safe_cosine(oracle_residual, predictor_residual, eps=float(args.eps))
    corr = safe_corr(oracle_residual, predictor_residual, eps=float(args.eps))
    pred_mae = np.mean(np.abs(pred_raw - known_raw), axis=1)
    pred_rmse = np.sqrt(np.mean((pred_raw - known_raw) ** 2, axis=1))
    residual_mae = np.mean(np.abs(residual_error), axis=1)
    residual_rmse = np.sqrt(np.mean(residual_error ** 2, axis=1))

    timestamps = meta.get("timestamps")
    buckets = [classify_time_bucket(t, int(args.window_steps), None if first_activation is None else int(first_activation)) for t in t_indices]
    summary = pd.DataFrame({
        "t_idx": np.asarray(t_indices, dtype=np.int64),
        "timestamp": [str(timestamps[int(t)]) if timestamps is not None else "" for t in t_indices],
        "bucket": buckets,
        "pred_mae_raw": pred_mae,
        "pred_rmse_raw": pred_rmse,
        "residual_mae_raw": residual_mae,
        "residual_rmse_raw": residual_rmse,
        "oracle_l2_raw": oracle_l2,
        "predictor_l2_raw": predictor_l2,
        "amplitude_ratio": amplitude_ratio,
        "cosine": cosine,
        "corr": corr,
        "oracle_abs_mean_raw": np.mean(np.abs(oracle_residual), axis=1),
        "predictor_abs_mean_raw": np.mean(np.abs(predictor_residual), axis=1),
    })

    metrics = compute_metrics_by_bucket(summary)
    metrics.update({
        "scene_idx": int(scene_idx),
        "scene_uid": str(meta.get("scene_uid", "")),
        "scenario_id": str(meta.get("scenario_id", "")),
        "observed_source": str(args.observed_source),
        "known_source": str(args.known_source),
        "num_sensors": int(N),
        "window_steps": int(args.window_steps),
        "first_activation_idx": None if first_activation is None else int(first_activation),
        "first_activation_t": "" if first_activation is None else str(timestamps[int(first_activation)]),
        "standardized_input": bool(standardizer is not None),
        "static_topology": static_meta,
    })

    summary.to_csv(out_dir / "residual_summary.csv", index=False)
    np.savez_compressed(
        out_dir / "residual_arrays.npz",
        t_indices=np.asarray(t_indices, dtype=np.int64),
        sensor_ids=np.asarray(sensor_ids),
        observed_raw=observed_raw.astype(np.float32),
        known_raw=known_raw.astype(np.float32),
        pred_raw=pred_raw.astype(np.float32),
        oracle_residual=oracle_residual.astype(np.float32),
        predictor_residual=predictor_residual.astype(np.float32),
    )
    json_dump(metrics, out_dir / "residual_metrics.json")
    json_dump(vars(args), out_dir / "args.json")

    if not args.no_plots:
        save_plots(
            out_dir=out_dir,
            summary=summary,
            observed_raw=observed_raw,
            known_raw=known_raw,
            pred_raw=pred_raw,
            oracle_residual=oracle_residual,
            sensor_ids=sensor_ids,
            first_activation=None if first_activation is None else int(first_activation),
            plot_sensor_count=int(args.plot_sensor_count),
        )

    print(json.dumps({
        "scene_uid": metrics.get("scene_uid"),
        "all_pred_mae_raw": metrics.get("all_pred_mae_raw"),
        "onset_pred_mae_raw": metrics.get("onset_pred_mae_raw"),
        "onset_cosine_mean": metrics.get("onset_cosine_mean"),
        "onset_amplitude_ratio_mean": metrics.get("onset_amplitude_ratio_mean"),
        "output_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
# python tests/analyze_predictor_residual.py \
#   --data_path data/simulate/L-TOWN-A/predictor/pretrain_normal_1200x1d \
#   --checkpoint results/Tmp/best.pt \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --scene_idx 3 \
#   --window_steps 36 \
#   --bucket all \
#   --output_dir results/Analysis/residual_analysis/scene3_1
