from __future__ import annotations
import os
import sys
import argparse
import json
import math
import random
from datetime import datetime
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import SensorStandardizer, PredictorScenarioCorpus, PredictorWindowDataset, compute_sensor_stats
from src.models.adaptive_predictor import AdaptivePredictor, AdaptivePredictorLoss
from src import utils


# -----------------------------------------------------------------------------
# Reproducibility / small helpers
# -----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def json_dump(obj: Any, path: str | Path) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def parse_bucket_weights(text: Optional[str]) -> Dict[str, float]:
    if not text:
        return {}
    p = Path(text)
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        return {str(k): float(v) for k, v in obj.items()}
    out: Dict[str, float] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid bucket weight item: {part!r}; expected bucket=value")
        k, v = part.split("=", 1)
        out[str(k).strip()] = float(v)
    return out


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_print(message: str, *, quiet: bool = False) -> None:
    if not bool(quiet):
        print(f"{now()} {message}")


# -----------------------------------------------------------------------------
# Standardizer IO and predictor-HDF5 stats
# -----------------------------------------------------------------------------
def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("status", "ok")).lower() == "ok":
                rows.append(row)
    return rows


def _manifest_rows_with_root(data_root: str | Path, manifest_name: str = "manifest.jsonl") -> List[Dict[str, Any]]:
    root = Path(data_root)
    rows = _read_manifest_jsonl(root / manifest_name)
    for r in rows:
        r.setdefault("data_root", str(root))
    return rows


def _h5_full_path(row: Dict[str, Any]) -> Path:
    if row.get("h5_full_path") is not None:
        return Path(str(row["h5_full_path"]))
    if row.get("h5_path") is not None and row.get("data_root") is not None:
        return Path(str(row["data_root"])) / str(row["h5_path"])
    raise ValueError("Manifest row must include h5_full_path, or data_root + h5_path")


def _decode_h5_str(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.bytes_):
        return x.astype(str)
    return str(x)


def _load_flat_timeseries_from_h5(h5: Any, prefix: str, group_idx: int) -> Optional[Dict[str, Any]]:
    off_key = f"{prefix}_offsets"
    len_key = f"{prefix}_lengths"
    if off_key not in h5 or len_key not in h5:
        return None
    offset = int(h5[off_key][group_idx])
    length = int(h5[len_key][group_idx])
    if offset < 0 or length <= 0:
        return None
    cols_json = _decode_h5_str(h5[f"{prefix}_columns_json"][group_idx]) if f"{prefix}_columns_json" in h5 else ""
    ts = np.asarray(h5[f"{prefix}_timestamps"][offset: offset + length], dtype=np.int64)
    vals = np.asarray(h5[f"{prefix}_values"][offset: offset + length], dtype=np.float32)
    cols = json.loads(cols_json) if cols_json else []
    return {"timestamps_ns": ts, "values": vals, "columns": [str(c) for c in cols]}


def _infer_sensor_ids_from_predictor_rows(rows: Sequence[Dict[str, Any]]) -> List[str]:
    if not rows:
        raise ValueError("Cannot infer sensor_ids from empty rows")
    row = rows[0]
    h5_path = _h5_full_path(row)
    group_idx = int(row["h5_group_index"])
    with h5py.File(str(h5_path), "r") as h5:
        for prefix in ("known_state_sensors_gt", "known_state_sensors", "observed_sensors_gt", "observed_sensors"):
            ent = _load_flat_timeseries_from_h5(h5, prefix, group_idx)
            if ent is not None and ent.get("columns"):
                return [str(c) for c in ent["columns"]]
    raise ValueError(f"Unable to infer sensor ids from {h5_path}, group_idx={group_idx}")


# -----------------------------------------------------------------------------
# INP graph, sensor static features and topology bias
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
    anchor_k: int = 4,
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
# Dataset construction and splitting
# -----------------------------------------------------------------------------
def build_bucket_samples(args: argparse.Namespace) -> Dict[str, int]:
    bucket: Dict[str, int] = {}
    if args.train_samples_clean > 0:
        bucket["clean"] = int(args.train_samples_clean)
    if args.train_samples_onset > 0:
        if args.train_samples_cross_onset > 0 or args.train_samples_post_onset > 0:
            raise ValueError("Use either --train_samples_onset or --train_samples_cross_onset/--train_samples_post_onset, not both")
        bucket["onset"] = int(args.train_samples_onset)
    else:
        if args.train_samples_cross_onset > 0:
            bucket["cross_onset"] = int(args.train_samples_cross_onset)
        if args.train_samples_post_onset > 0:
            bucket["post_onset"] = int(args.train_samples_post_onset)
    if args.train_samples_stable > 0:
        bucket["stable"] = int(args.train_samples_stable)
    return bucket


def split_scene_indices(num_scenes: int, train_count: int, val_count: int, test_count: int, seed: int) -> Tuple[List[int], List[int], List[int]]:
    train_count = int(train_count)
    val_count = int(val_count)
    test_count = int(test_count)
    if min(train_count, val_count, test_count) < 0:
        raise ValueError("train/val/test scene counts must be >= 0")
    total = train_count + val_count + test_count
    if total > int(num_scenes):
        raise ValueError(f"Requested {total} scenes, but corpus only has {num_scenes}")
    rng = np.random.default_rng(int(seed))
    idx = np.arange(int(num_scenes), dtype=np.int64)
    rng.shuffle(idx)
    train_idx = idx[:train_count].astype(int).tolist()
    val_idx = idx[train_count: train_count + val_count].astype(int).tolist()
    test_idx = idx[train_count + val_count: total].astype(int).tolist()
    return train_idx, val_idx, test_idx


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------
def batch_forward(model: torch.nn.Module, batch: Dict[str, Any], sensor_static: torch.Tensor, topology_bias: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
    return model(
        batch["x_hist"],
        batch["time_hist"],
        batch.get("time_target"),
        sensor_static=sensor_static,
        topology_bias=topology_bias,
        return_dict=True,
    )


def _bucket_list(batch: Dict[str, Any], B: int) -> List[str]:
    b = batch.get("bucket")
    if isinstance(b, str):
        return [b] * B
    if isinstance(b, (list, tuple)):
        return [str(x) for x in b]
    try:
        return [str(x) for x in list(b)]
    except Exception:
        return ["unknown"] * B


@torch.no_grad()
def evaluate(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    sensor_static: torch.Tensor,
    topology_bias: Optional[torch.Tensor],
    amp: bool = False,
    standardizer: Optional[SensorStandardizer] = None,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = defaultdict(float)
    n_batches = 0
    n_samples = 0
    bucket_sum_abs: Dict[str, float] = defaultdict(float)
    bucket_sum_sq: Dict[str, float] = defaultdict(float)
    bucket_count: Dict[str, int] = defaultdict(int)
    diag: Dict[str, float] = defaultdict(float)
    diag_count = 0
    pred_sum_abs = 0.0
    pred_sum_sq = 0.0
    base_sum_abs = 0.0
    base_sum_sq = 0.0
    base_count = 0

    std_mean_t: Optional[torch.Tensor] = None
    std_std_t: Optional[torch.Tensor] = None

    def to_raw_pressure(x: torch.Tensor) -> torch.Tensor:
        nonlocal std_mean_t, std_std_t
        if standardizer is None:
            return x
        if std_mean_t is None or std_mean_t.device != x.device or std_mean_t.dtype != x.dtype:
            std_mean_t = torch.as_tensor(standardizer.mean, device=x.device, dtype=x.dtype)
            std_std_t = torch.as_tensor(standardizer.std, device=x.device, dtype=x.dtype)
        return x * std_std_t[None, :] + std_mean_t[None, :]

    def delta_to_raw_pressure(x: torch.Tensor) -> torch.Tensor:
        nonlocal std_std_t
        if standardizer is None:
            return x
        if std_std_t is None or std_std_t.device != x.device or std_std_t.dtype != x.dtype:
            std_std_t = torch.as_tensor(standardizer.std, device=x.device, dtype=x.dtype)
        return x * std_std_t[None, :]

    autocast_enabled = bool(amp and device.type == "cuda")
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        with torch.autocast(device_type="cuda", enabled=autocast_enabled):
            out = batch_forward(model, batch, sensor_static, topology_bias)
            loss_dict = criterion(out, batch)
        B = int(batch["y"].shape[0])
        n_batches += 1
        n_samples += B
        for k, v in loss_dict.items():
            if torch.is_tensor(v) and v.ndim == 0:
                totals[k] += float(v.detach().cpu().item())

        pred = out["pred"].detach()
        target = batch["y"].to(device=pred.device, dtype=pred.dtype)
        pred_raw = to_raw_pressure(pred)
        target_raw = to_raw_pressure(target)
        abs_per_sample = (pred_raw - target_raw).abs().mean(dim=1)
        sq_per_sample = (pred_raw - target_raw).pow(2).mean(dim=1)
        pred_sum_abs += float(abs_per_sample.detach().sum().cpu().item())
        pred_sum_sq += float(sq_per_sample.detach().sum().cpu().item())

        if "p_base" in out:
            p_base = out["p_base"].detach().to(device=target.device, dtype=target.dtype)
            p_base_raw = to_raw_pressure(p_base)
            base_abs_per_sample = (p_base_raw - target_raw).abs().mean(dim=1)
            base_sq_per_sample = (p_base_raw - target_raw).pow(2).mean(dim=1)
            base_sum_abs += float(base_abs_per_sample.detach().sum().cpu().item())
            base_sum_sq += float(base_sq_per_sample.detach().sum().cpu().item())
            base_count += B

        buckets = _bucket_list(batch, B)
        for i, bucket in enumerate(buckets):
            bucket_sum_abs[bucket] += float(abs_per_sample[i].detach().cpu().item())
            bucket_sum_sq[bucket] += float(sq_per_sample[i].detach().cpu().item())
            bucket_count[bucket] += 1

        if "corr" in out:
            corr_raw = delta_to_raw_pressure(out["corr"].detach())
            diag["mean_abs_corr_raw"] += float(corr_raw.abs().mean().cpu().item())
        if "pred_raw" in out and "p_base" in out:
            pred_raw_branch = to_raw_pressure(out["pred_raw"].detach())
            p_base_raw = to_raw_pressure(out["p_base"].detach().to(device=target.device, dtype=target.dtype))
            diag["mean_abs_pred_minus_base_raw"] += float((pred_raw_branch - p_base_raw).abs().mean().cpu().item())
        if "gates" in out:
            g = out["gates"].detach()
            diag["mean_gate_dev"] += float(g[..., 0].mean().cpu().item())
            diag["mean_gate_dx"] += float(g[..., 1].mean().cpu().item())
            diag["mean_gate_cum"] += float(g[..., 2].mean().cpu().item())
        diag_count += 1

    out_metrics: Dict[str, float] = {}
    denom_batches = max(n_batches, 1)
    for k, v in totals.items():
        out_metrics[k] = v / denom_batches
    for k, v in diag.items():
        out_metrics[k] = v / max(diag_count, 1)
    total_n = max(n_samples, 1)
    if n_samples > 0:
        out_metrics["mae_raw"] = pred_sum_abs / total_n
        out_metrics["rmse_raw"] = math.sqrt(pred_sum_sq / total_n)
    if base_count > 0:
        out_metrics["base_mae_raw"] = base_sum_abs / float(base_count)
        out_metrics["base_rmse_raw"] = math.sqrt(base_sum_sq / float(base_count))
    for bucket, cnt in bucket_count.items():
        if cnt <= 0:
            continue
        out_metrics[f"mae_raw_{bucket}"] = bucket_sum_abs[bucket] / cnt
        out_metrics[f"rmse_raw_{bucket}"] = math.sqrt(bucket_sum_sq[bucket] / cnt)
        out_metrics[f"n_{bucket}"] = float(cnt)
    out_metrics["n_samples"] = float(n_samples)
    return out_metrics


def _fmt_metric(metrics: Dict[str, float], key: str) -> str:
    val = metrics.get(key, float("nan"))
    if isinstance(val, float) and math.isnan(val):
        return "nan"
    return f"{float(val):.6f}"


def format_eval_metrics(prefix: str, metrics: Dict[str, float]) -> List[str]:
    """Format validation/test metrics in a compact raw-pressure layout."""
    line1 = (
        f"{prefix} "
        f"pred_mae_raw={_fmt_metric(metrics, 'mae_raw')} "
        f"pred_rmse_raw={_fmt_metric(metrics, 'rmse_raw')} "
        f"base_mae_raw={_fmt_metric(metrics, 'base_mae_raw')} "
        f"base_rmse_raw={_fmt_metric(metrics, 'base_rmse_raw')}"
    )
    line2 = (
        f"{prefix} diag: "
        f"corr_abs_raw={_fmt_metric(metrics, 'mean_abs_corr_raw')} "
        f"pred_minus_base_abs_raw={_fmt_metric(metrics, 'mean_abs_pred_minus_base_raw')} "
        f"gate_dev={_fmt_metric(metrics, 'mean_gate_dev')} "
        f"gate_dx={_fmt_metric(metrics, 'mean_gate_dx')} "
        f"gate_cum={_fmt_metric(metrics, 'mean_gate_cum')}"
    )

    ordered = ["clean", "cross_onset", "post_onset", "stable"]
    seen = set(ordered)
    extra = sorted(
        k[len("mae_raw_"):] for k in metrics
        if k.startswith("mae_raw_") and k[len("mae_raw_"):] not in seen
    )
    parts: List[str] = []
    for bucket in ordered + extra:
        n_key = f"n_{bucket}"
        if n_key not in metrics:
            continue
        parts.append(
            f"{bucket}(mae_raw={_fmt_metric(metrics, f'mae_raw_{bucket}')},"
            f"rmse_raw={_fmt_metric(metrics, f'rmse_raw_{bucket}')},"
            f"n={int(metrics.get(n_key, 0.0))})"
        )
    line3 = f"{prefix} segments: " + (" | ".join(parts) if parts else "none")
    return [line1, line3]


def train_one_epoch(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    sensor_static: torch.Tensor,
    topology_bias: Optional[torch.Tensor],
    amp: bool = False,
    grad_clip: float = 0.0,
    epoch: Optional[int] = None,
    log_every: int = 0,
    quiet: bool = False,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = defaultdict(float)
    interval_totals: Dict[str, float] = defaultdict(float)
    n_batches = 0
    interval_batches = 0
    use_amp = bool(amp and device.type == "cuda")
    log_every = int(log_every)
    total_batches = len(loader) if hasattr(loader, "__len__") else None

    def accumulate_loss_items(loss_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
        scalar_items: Dict[str, float] = {}
        for k, v in loss_dict.items():
            if torch.is_tensor(v) and v.ndim == 0:
                val = float(v.detach().cpu().item())
                totals[k] += val
                interval_totals[k] += val
                scalar_items[k] = val
        return scalar_items

    def maybe_log_batch() -> None:
        if bool(quiet) or log_every <= 0 or interval_batches <= 0:
            return
        if n_batches % log_every != 0:
            return
        prefix = "[train]" if epoch is None else f"[epoch {int(epoch):03d}]"
        if total_batches is None:
            msg = f"{prefix} batch {n_batches}"
        else:
            msg = f"{prefix} batch {n_batches}/{total_batches}"
        interval_avg: Dict[str, float] = {k: v / float(interval_batches) for k, v in interval_totals.items()}
        for key in ("loss", "loss_pred", "loss_base", "loss_corr"):
            if key in interval_avg:
                msg += f" {key}={interval_avg[key]:.6f}"
        weighted_parts: List[str] = []
        for loss_key, lambda_key, out_key in (
            ("loss_pred", "lambda_pred", "w_pred"),
            ("loss_base", "lambda_base", "w_base"),
            ("loss_corr", "lambda_corr", "w_corr"),
        ):
            if loss_key in interval_avg and lambda_key in interval_avg:
                weighted_parts.append(f"{out_key}={interval_avg[loss_key] * interval_avg[lambda_key]:.6f}")
        if weighted_parts:
            msg += " | " + " ".join(weighted_parts)
        log_print(msg, quiet=quiet)

    if use_amp:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=True):
                out = batch_forward(model, batch, sensor_static, topology_bias)
                loss_dict = criterion(out, batch)
                loss = loss_dict["loss"]
            scaler.scale(loss).backward()
            if float(grad_clip) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()

            n_batches += 1
            interval_batches += 1
            accumulate_loss_items(loss_dict)
            maybe_log_batch()
            if log_every > 0 and n_batches % log_every == 0:
                interval_totals.clear()
                interval_batches = 0
    else:
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            out = batch_forward(model, batch, sensor_static, topology_bias)
            loss_dict = criterion(out, batch)
            loss = loss_dict["loss"]
            loss.backward()
            if float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()

            n_batches += 1
            interval_batches += 1
            accumulate_loss_items(loss_dict)
            maybe_log_batch()
            if log_every > 0 and n_batches % log_every == 0:
                interval_totals.clear()
                interval_batches = 0

    return {k: v / max(n_batches, 1) for k, v in totals.items()}

# -----------------------------------------------------------------------------
# Checkpoints
# -----------------------------------------------------------------------------
def load_checkpoint_object(path: str | Path) -> Dict[str, Any]:
    obj = torch.load(str(path), map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError(f"Checkpoint must be a dict, got {type(obj)} from {path}")
    return obj


def get_model_state_from_checkpoint(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if "model_state" in ckpt:
        return ckpt["model_state"]
    raise KeyError("Checkpoint does not contain 'model_state_dict' or 'model_state'")


def get_optimizer_state_from_checkpoint(ckpt: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if "optimizer_state_dict" in ckpt:
        return ckpt["optimizer_state_dict"]
    if "optimizer_state" in ckpt:
        return ckpt["optimizer_state"]
    return None


def get_best_metric_from_checkpoint(ckpt: Dict[str, Any]) -> float:
    if "best_val_loss" in ckpt:
        return float(ckpt["best_val_loss"])
    if "best_metric" in ckpt:
        return float(ckpt["best_metric"])
    return float("inf")


def make_model_config_from_args(args: argparse.Namespace, *, num_sensors: int, sensor_static_dim: int) -> Dict[str, Any]:
    return {
        "num_sensors": int(num_sensors),
        "time_dim": 9,
        "sensor_static_dim": int(sensor_static_dim),
        "hidden_channels": int(args.hidden_channels),
        "baseline_embed_dim": int(args.baseline_embed_dim),
        "baseline_hidden_dim": int(args.baseline_hidden_dim),
        "gate_hidden_dim": int(args.gate_hidden_dim),
        "tcn_kernel_size": int(args.tcn_kernel_size),
        "tcn_num_blocks": int(args.tcn_num_blocks),
        "attention_heads": int(args.attention_heads),
        "adapter_dim": None if int(args.adapter_dim) <= 0 else int(args.adapter_dim),
        "dropout": float(args.dropout),
        "gate_min": float(args.gate_min),
        "attention_gamma_init": float(args.attention_gamma_init),
        "topology_bias_scale_init": float(args.topology_bias_scale_init),
        "correction_scale_init": float(args.correction_scale_init),
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    best_metric: float,
    sensor_ids: Sequence[str],
    standardizer_mean: Optional[np.ndarray],
    standardizer_std: Optional[np.ndarray],
    model_config: Dict[str, Any],
    include_optimizer: bool = False,
) -> None:
    """Save a compact checkpoint.
    The checkpoint stores only the model state and the data conventions required
    to reuse it safely: sensor order, pressure standardizer and model config.
    """
    path = Path(path)
    ensure_dir(path.parent)
    ckpt: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_metric),
        "sensor_ids": [str(s) for s in sensor_ids],
        "standardizer_mean": None if standardizer_mean is None else np.asarray(standardizer_mean, dtype=np.float32),
        "standardizer_std": None if standardizer_std is None else np.asarray(standardizer_std, dtype=np.float32),
        "model_config": dict(model_config),
    }
    if include_optimizer and optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(ckpt, str(path))

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the adaptive WDS pressure Predictor")

    # Data.
    p.add_argument("--data_path", type=str, required=True, help="Predictor dataset directory containing manifest.jsonl and HDF5 shards.")
    p.add_argument("--train_scene_count", type=int, required=True)
    p.add_argument("--val_scene_count", type=int, required=True)
    p.add_argument("--test_scene_count", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input_source", type=str, default="observed", choices=["observed", "observed_gt", "known_state", "known_state_gt"])
    p.add_argument("--target_source", type=str, default="known_state", choices=["observed", "observed_gt", "known_state", "known_state_gt"])

    # Standardizer.
    p.add_argument("--no_standardize", action="store_true", help="Disable pressure standardization when training from scratch. Ignored when a checkpoint carries a standardizer.")

    # INP/static/topology.
    p.add_argument("--inp_path", type=str, required=True, help="EPANET INP file. Sensor ids must be EPANET node names.")
    p.add_argument("--anchor_k", type=int, default=6, help="Number of anchor-region distance features appended to sensor static features.")
    p.add_argument("--disable_region_encoding", action="store_true")
    p.add_argument("--disable_topology_bias", action="store_true")

    # Dataset/window.
    p.add_argument("--window_steps", type=int, default=36)
    p.add_argument("--train_samples_clean", type=int, default=64)
    p.add_argument("--train_samples_cross_onset", type=int, default=16)
    p.add_argument("--train_samples_post_onset", type=int, default=16)
    p.add_argument("--train_samples_onset", type=int, default=0, help="Aggregate onset sampling. Mutually exclusive with cross/post onset sample args.")
    p.add_argument("--train_samples_stable", type=int, default=0)
    p.add_argument("--eval_stride", type=int, default=4)

    # Model.
    p.add_argument("--hidden_channels", type=int, default=128)
    p.add_argument("--baseline_embed_dim", type=int, default=64)
    p.add_argument("--baseline_hidden_dim", type=int, default=128)
    p.add_argument("--gate_hidden_dim", type=int, default=64)
    p.add_argument("--tcn_kernel_size", type=int, default=3)
    p.add_argument("--tcn_num_blocks", type=int, default=4)
    p.add_argument("--attention_heads", type=int, default=4)
    p.add_argument("--adapter_dim", type=int, default=0, help="0 means model default hidden//4")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--gate_min", type=float, default=0.3)
    p.add_argument("--attention_gamma_init", type=float, default=0.0)
    p.add_argument("--topology_bias_scale_init", type=float, default=1.0)
    p.add_argument("--correction_scale_init", type=float, default=1.0)
    p.add_argument("--adapt_mode", type=str, default="full", choices=["full", "state_adapter", "state_head", "calibration", "last_blocks"])
    p.add_argument("--last_n_tcn_blocks", type=int, default=1)
    p.add_argument("--train_adapter_in_calibration", action="store_true")

    # Loss.
    p.add_argument("--loss_type", type=str, default="huber", choices=["huber", "smooth_l1", "mse", "l1"])
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--lambda_pred", type=float, default=1.0)
    p.add_argument("--lambda_base", type=float, default=0.2)
    p.add_argument("--lambda_corr", type=float, default=1e-4)
    p.add_argument("--lambda_gate_clean", type=float, default=1e-2)
    p.add_argument("--lambda_gate_smooth", type=float, default=0.0)
    p.add_argument("--bucket_weights", type=str, default="", help="JSON file or comma string like clean=1,cross_onset=1,post_onset=1.5")

    # Optimization.
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--amp", action="store_true")

    # Checkpoint/logging.
    p.add_argument("--save_dir", type=str, default="results/Tmp")
    p.add_argument("--checkpoint", type=str, default="", help="Model checkpoint to initialize from or resume from when --resume is set.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--non_strict_load", action="store_true")
    p.add_argument("--log_every", type=int, default=0, help="Print average training loss every N batches within each epoch. 0 disables batch-level logging.")
    p.add_argument("--quiet", action="store_true", help="Suppress all progress logs except the final test result.")

    # Reserved for future observation mode.
    p.add_argument("--observation_csv", type=str, default="", help="Reserved; not implemented in first training script.")
    p.add_argument("--stable_intervals_json", type=str, default="", help="Reserved for observation calibration.")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)

    save_dir = ensure_dir(args.save_dir)
    if args.observation_csv:
        raise NotImplementedError("Observation-mode training is reserved for a later version of train_apt_predictor.py")
    data_path = Path(args.data_path)
    manifest_name = "manifest.jsonl"
    if not data_path.is_dir():
        raise ValueError(f"First version expects --data_path to be a predictor dataset directory, got: {data_path}")

    ckpt: Optional[Dict[str, Any]] = None
    ckpt_model_config: Optional[Dict[str, Any]] = None
    if args.checkpoint:
        ckpt = load_checkpoint_object(args.checkpoint)
        if "sensor_ids" not in ckpt:
            raise KeyError("Checkpoint must contain 'sensor_ids' so the current data can be reordered consistently")
        sensor_ids = [str(s) for s in ckpt["sensor_ids"]]
        ckpt_model_config = dict(ckpt.get("model_config", {})) if ckpt.get("model_config") is not None else None
        log_print(f"[checkpoint] using sensor_ids and standardizer convention from {args.checkpoint}", quiet=args.quiet)
    else:
        rows = _manifest_rows_with_root(data_path, manifest_name)
        sensor_ids = _infer_sensor_ids_from_predictor_rows(rows)
        log_print(f"[data] inferred {len(sensor_ids)} sensor ids from {data_path}", quiet=args.quiet)

    standardizer = None
    std_mean: Optional[np.ndarray] = None
    std_std: Optional[np.ndarray] = None
    if ckpt is not None:
        std_mean_obj = ckpt.get("standardizer_mean")
        std_std_obj = ckpt.get("standardizer_std")
        if std_mean_obj is not None and std_std_obj is not None:
            std_mean = np.asarray(std_mean_obj, dtype=np.float32)
            std_std = np.asarray(std_std_obj, dtype=np.float32)
            if args.no_standardize:
                log_print("[standardizer] WARNING: --no_standardize was set, but checkpoint contains a standardizer; using checkpoint standardizer for consistency", quiet=args.quiet)
            standardizer = SensorStandardizer(mean=std_mean, std=std_std)
            log_print("[standardizer] loaded from checkpoint", quiet=args.quiet)
        elif not args.no_standardize:
            log_print("[standardizer] checkpoint has no standardizer; continuing without standardization", quiet=args.quiet)
    else:
        if not args.no_standardize:
            std_mean, std_std, stats_sensor_ids = compute_sensor_stats(data_path, sensor_ids, manifest_name=manifest_name, source="known_state_gt", fallback_source="known_state")
            if stats_sensor_ids != sensor_ids:
                raise ValueError("Internal sensor id mismatch while computing standardizer")
            standardizer = SensorStandardizer(mean=std_mean, std=std_std)
            log_print(f"[standardizer] computed from {data_path} using known_state_gt fallback known_state", quiet=args.quiet)
        else:
            log_print("[standardizer] disabled", quiet=args.quiet)

    corpus = PredictorScenarioCorpus.from_manifest(data_path, manifest_name=manifest_name, sensor_ids=sensor_ids, standardizer=standardizer)
    num_scenes = len(corpus.scene_ids)
    train_idx, val_idx, test_idx = split_scene_indices(num_scenes, args.train_scene_count, args.val_scene_count, args.test_scene_count, args.seed)
    log_print(f"[data] scenes total={num_scenes}, train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}", quiet=args.quiet)

    bucket_samples = build_bucket_samples(args)
    train_ds = PredictorWindowDataset(
        corpus,
        train_idx,
        window_steps=args.window_steps,
        train_mode=True,
        bucket_samples_per_scene=bucket_samples,
        eval_stride=args.eval_stride,
        input_source=args.input_source,
        target_source=args.target_source,
        seed=args.seed,
    )
    val_ds = PredictorWindowDataset(
        corpus,
        val_idx,
        window_steps=args.window_steps,
        train_mode=False,
        eval_stride=args.eval_stride,
        input_source=args.input_source,
        target_source=args.target_source,
        seed=args.seed,
    ) if val_idx else None
    test_ds = PredictorWindowDataset(
        corpus,
        test_idx,
        window_steps=args.window_steps,
        train_mode=False,
        eval_stride=args.eval_stride,
        input_source=args.input_source,
        target_source=args.target_source,
        seed=args.seed,
    ) if test_idx else None
    log_print(f"[dataset] train_samples={len(train_ds)}, val_samples={0 if val_ds is None else len(val_ds)}, test_samples={0 if test_ds is None else len(test_ds)}", quiet=args.quiet)

    sensor_static, topology_bias, static_meta = build_sensor_static_and_topology(
        inp_path=args.inp_path,
        sensor_ids=sensor_ids,
        anchor_k=args.anchor_k,
        include_region=not args.disable_region_encoding,
        include_topology_bias=not args.disable_topology_bias,
    )
    device = torch.device(args.device)
    sensor_static = sensor_static.to(device)
    if topology_bias is not None:
        topology_bias = topology_bias.to(device)

    if ckpt_model_config:
        model_config = dict(ckpt_model_config)
        if int(model_config.get("num_sensors", -1)) != len(sensor_ids):
            raise ValueError(f"Checkpoint model_config num_sensors={model_config.get('num_sensors')} does not match sensor_ids={len(sensor_ids)}")
        if int(model_config.get("sensor_static_dim", -1)) != int(sensor_static.shape[1]):
            raise ValueError(
                "Checkpoint model_config sensor_static_dim={model_config.get('sensor_static_dim')} does not match rebuilt sensor_static_dim={int(sensor_static.shape[1])}. "
                "Use the same INP/static-feature settings as the checkpoint."
            )
        log_print("[model] using model_config from checkpoint", quiet=args.quiet)
    else:
        model_config = make_model_config_from_args(args, num_sensors=len(sensor_ids), sensor_static_dim=int(sensor_static.shape[1]))

    model = AdaptivePredictor(
        **model_config,
        sensor_static=sensor_static.detach().cpu(),
        topology_bias=None if topology_bias is None else topology_bias.detach().cpu(),
    ).to(device)

    criterion = AdaptivePredictorLoss(
        loss_type=args.loss_type,
        huber_delta=args.huber_delta,
        lambda_pred=args.lambda_pred,
        lambda_base=args.lambda_base,
        lambda_corr=args.lambda_corr,
        lambda_gate_clean=args.lambda_gate_clean,
        lambda_gate_smooth=args.lambda_gate_smooth,
        bucket_weights=parse_bucket_weights(args.bucket_weights),
    ).to(device)

    start_epoch = 1
    best_metric = float("inf")
    if ckpt is not None:
        model.load_state_dict(get_model_state_from_checkpoint(ckpt), strict=not bool(args.non_strict_load))
        if args.resume:
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_metric = get_best_metric_from_checkpoint(ckpt)
            log_print(f"[checkpoint] resumed model from {args.checkpoint}, start_epoch={start_epoch}, best_metric={best_metric:.6g}", quiet=args.quiet)
        else:
            log_print(f"[checkpoint] initialized model weights from {args.checkpoint}", quiet=args.quiet)

    model.set_adapt_mode(args.adapt_mode, train_adapter_in_calibration=args.train_adapter_in_calibration, last_n_tcn_blocks=args.last_n_tcn_blocks)
    log_print(f"[model] adapt_mode={args.adapt_mode}, params={model.trainable_parameter_summary()}", quiet=args.quiet)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    if args.resume and ckpt is not None:
        opt_state = get_optimizer_state_from_checkpoint(ckpt)
        if opt_state is not None:
            try:
                optimizer.load_state_dict(opt_state)
                log_print("[checkpoint] restored optimizer state", quiet=args.quiet)
            except Exception as exc:
                log_print(f"[checkpoint] could not restore optimizer after adapt_mode reset; using fresh optimizer. reason={exc}", quiet=args.quiet)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = None if val_ds is None else DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = None if test_ds is None else DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    # Save compact run configuration. Heavy/static tensors stay out of config and checkpoints.
    run_cfg = vars(args).copy()
    run_cfg.update({
        "sensor_ids": sensor_ids,
        "sensor_static_dim": int(sensor_static.shape[1]),
        "bucket_samples_per_scene": bucket_samples,
        "model_config": model_config,
        "standardizer": {
            "enabled": standardizer is not None,
            "source": "checkpoint" if ckpt is not None and std_mean is not None else ("computed_from_data" if std_mean is not None else "none"),
        },
        "static_topology": static_meta,
    })
    json_dump(run_cfg, save_dir / "config.json")

    for epoch in range(start_epoch, start_epoch + int(args.epochs)):
        train_ds.resample_epoch(args.seed + epoch)
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            sensor_static=sensor_static,
            topology_bias=topology_bias,
            amp=args.amp,
            grad_clip=args.grad_clip,
            epoch=epoch,
            log_every=args.log_every,
            quiet=args.quiet,
        )
        val_metrics: Dict[str, float] = {}
        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                sensor_static=sensor_static,
                topology_bias=topology_bias,
                amp=args.amp,
                standardizer=standardizer,
            )
        monitor = val_metrics.get("loss", train_metrics.get("loss", float("inf")))
        if val_metrics:
            for line in format_eval_metrics("[val]", val_metrics):
                log_print(line, quiet=args.quiet)

        save_checkpoint(
            save_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_metric,
            sensor_ids=sensor_ids,
            standardizer_mean=std_mean,
            standardizer_std=std_std,
            model_config=model_config,
            include_optimizer=True,
        )
        if monitor < best_metric:
            best_metric = float(monitor)
            save_checkpoint(
                save_dir / "best.pt",
                model=model,
                optimizer=None,
                epoch=epoch,
                best_metric=best_metric,
                sensor_ids=sensor_ids,
                standardizer_mean=std_mean,
                standardizer_std=std_std,
                model_config=model_config,
                include_optimizer=False,
            )

    if test_loader is not None:
        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            sensor_static=sensor_static,
            topology_bias=topology_bias,
            amp=args.amp,
            standardizer=standardizer,
        )
        for line in format_eval_metrics("[test]", test_metrics):
            log_print(line, quiet=False)


if __name__ == "__main__":
    main()
