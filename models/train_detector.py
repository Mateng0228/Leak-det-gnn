"""
Train + evaluate the leak detector on abrupt single-pipe leak scenarios (+ no-leak).

Outputs:
- best.ckpt + last.ckpt
"""
from __future__ import annotations
import argparse
import json
import random
import math, heapq
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Sequence, Optional
from dataclasses import asdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .datasets import AbruptLeakDetectorDataset, compute_sensor_stats_from_normal
from .predictor import NormalPredictorTCN, NormalPredictorGRU
from .detector import LeakDetector
from .window_evaluator import DetectorEvaluator, PipeDistanceOracle
from .utils import now, build_residual_sequence_from_segment

# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device: str) -> torch.device:
    if device == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")

        gpu_memory = []
        for i in range(torch.cuda.device_count()):
            free_mem, total_mem = torch.cuda.mem_get_info(i)
            used_mem = total_mem - free_mem
            gpu_memory.append(used_mem)
        gpu_id = gpu_memory.index(min(gpu_memory))
        # print(f"[Device] Auto-selected GPU: cuda:{gpu_id}")
        return torch.device(f"cuda:{gpu_id}")

    return torch.device(device)


def scenario_to_pipe_id(sid: str) -> str:
    # format example: 001927_p534_abrupt_r1
    parts = sid.split("_")
    if len(parts) < 2:
        raise ValueError(f"Bad scenario_id format: {sid}")
    return parts[1]

def split_leak_scenids(leak_scene_ids: List[str], seed: int, ratio=(0.8, 0.1, 0.1)) -> Tuple[List[str], List[str], List[str]]:
    rng = random.Random(seed)

    pipe2scenes = defaultdict(list)
    for sid in leak_scene_ids:
        pipe2scenes[scenario_to_pipe_id(sid)].append(sid)

    # 1) 保证每个 pipe 至少 1 个进 train
    train_ids: List[str] = []
    pipe2rest = {}
    for pid, scenes in pipe2scenes.items():
        scenes = list(scenes)
        rng.shuffle(scenes)
        train_ids.append(scenes[0])
        pipe2rest[pid] = scenes[1:]

    # 2) 剩余场景池
    rest_pool_total = sum(len(v) for v in pipe2rest.values())
    r_train, r_val, r_test = ratio
    denom = float(r_train + r_val + r_test)
    val_target = int(round(rest_pool_total * (r_val / denom)))
    test_target = int(round(rest_pool_total * (r_test / denom)))

    # 3) 用“round-robin across pipes”填 val/test，保持一定 pipe 多样性（但不强制覆盖全部 pipe）
    val_ids: List[str] = []
    test_ids: List[str] = []
    pipe_keys = list(pipe2rest.keys())
    rng.shuffle(pipe_keys)
    def pop_one_round_robin(target_n: int) -> List[str]:
        out: List[str] = []
        while len(out) < target_n:
            progressed = False
            for pid in pipe_keys:
                if len(out) >= target_n:
                    break
                lst = pipe2rest[pid]
                if lst:
                    out.append(lst.pop())
                    progressed = True
            if not progressed:
                break  # pool exhausted
        return out
    val_ids = pop_one_round_robin(val_target)
    test_ids = pop_one_round_robin(test_target)

    # 4) 剩余全部进 train
    for pid in pipe_keys:
        train_ids.extend(pipe2rest[pid])

    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    rng.shuffle(test_ids)
    return train_ids, val_ids, test_ids

def split_normal_scenids(ids: List[str], seed: int, ratios=(0.8, 0.1, 0.1)) -> Tuple[List[str], List[str], List[str]]:
    assert abs(sum(ratios) - 1.0) < 1e-6
    rng = random.Random(seed)
    ids = list(ids)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]
    return train_ids, val_ids, test_ids


def load_predictor(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "tcn")
    sensor_ids = ckpt["sensor_ids"]
    S = len(sensor_ids)
    if arch == "gru":
        model = NormalPredictorGRU(num_sensors=S, time_dim=9)
    else:
        model = NormalPredictorTCN(num_sensors=S, time_dim=9)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt

# -----------------------------------------------------------------------------
# Distance weighting helpers
# -----------------------------------------------------------------------------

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


def build_pipe_distance_weights(inp_path, pipe_ids_in_order: Sequence[str], sensor_ids: Sequence[str], *,
    ref_m: float = 300.0, scale_m: float = 100.0, alpha: float = 1.0, max_w: float = 2.0, 
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build tail-only distance weights for leak pipe classes.
    Weight formula:
        w(d) = 1                                  if d < ref_m
        w(d) = 1 + alpha * log(1 + (d-ref_m)/scale)   if d >= ref_m
    followed by clipping to [1, max_w].

    Returns
    -------
    pipe_to_sensor_dist_m : (P,) np.ndarray
    pipe_weight           : (P,) np.ndarray
    """
    oracle = PipeDistanceOracle.build(inp_path, pipe_ids_in_order)
    sensor_idx = [oracle.node_to_idx[s] for s in sensor_ids if s in oracle.node_to_idx]
    if len(sensor_idx) == 0:
        raise ValueError("No valid sensor ids found in oracle.node_to_idx")

    node_to_sensor = _multi_source_dijkstra(oracle.node_adj, sensor_idx)
    ends = oracle.pipe_ends
    plen = oracle.pipe_len
    d_pipe = np.minimum(node_to_sensor[ends[:, 0]], node_to_sensor[ends[:, 1]]) + 0.5 * plen

    excess = np.maximum(d_pipe - float(ref_m), 0.0)
    w = 1.0 + float(alpha) * np.log1p(excess / float(scale_m))
    w = np.clip(w, 1.0, float(max_w)).astype(np.float32)
    return d_pipe.astype(np.float32), w.astype(np.float32)

# -----------------------------------------------------------------------------
# Main helpers
# -----------------------------------------------------------------------------

def _write_meta(args: argparse.Namespace, data_map: Dict[str, Any], out_dir: Path, out_suffix: str):
    meta_path = out_dir / f"detector_meta{out_suffix}.json"
    meta = {
        "inp_path": str(args.inp_path),
        "predictor_ckpt": str(args.predictor_ckpt),
        "sensor_ids": data_map["sensor_ids"],
        "pipe_ids_in_order": data_map["pipe_ids_in_order"],
        "split": {
            "leak_train": data_map["split"]["leak_train"], "leak_val": data_map["split"]["leak_val"], "leak_test": data_map["split"]["leak_test"],
            "noleak_train": data_map["split"]["noleak_train"],
            "noleak_val": data_map["split"]["noleak_val"],
            "noleak_test": data_map["split"]["noleak_test"],
        },
        "args": vars(args),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _print_eval_metrics(prefix, metrics, evaluator, topk, bins_m: List) -> None:
    print(
        f"{prefix} "
        f"leak_ar={metrics['ar_mean']:.4f} leak_hit@{topk}={metrics[f'leak_acc_top{topk}']:.4f} "
        f"det_f1={metrics.get('det_f1', 0.0):.4f} det_p={metrics.get('det_precision', 0.0):.4f} det_r={metrics.get('det_recall', 0.0):.4f} ",
        end="",
    )
    if "atd" in evaluator.metric_groups:
        print(f"ATD={metrics['atd_mean_m']:.4f} ", end="")
    if "success" in evaluator.metric_groups:
        for r in evaluator.success_radii_m:
            key = f"success_at_{int(r)}"
            key_e2e = f"success_at_{int(r)}_e2e"
            use_key = key_e2e if key_e2e in metrics else key
            print(f"success_at_{int(r)}={metrics[use_key]:.4f} ", end="")
    if "accuracy_i" in evaluator.metric_groups:
        for ii in evaluator.accuracy_is:
            print(f"accuracy_{int(ii)}={metrics[f'accuracy_{int(ii)}']:.4f} ", end="")
    print()
    if "spatial" in evaluator.metric_groups:
        print("SPATIAL", end=" ")
        nbin = len(bins_m) - 1
        for b in range(nbin):
            lo, hi = int(bins_m[b]), bins_m[b + 1]
            hi_name = "inf" if (not np.isfinite(hi)) else str(int(hi))
            key0 = f"spatial_{lo}_{hi_name}"
            if f"{key0}_n" not in metrics:
                continue

            print(
                f"[{lo},{hi_name}) "
                f"n={metrics.get(f'{key0}_n', 0.0):.0f} "
                f"det={metrics.get(f'{key0}_detected_rate', 0.0):.3f} "
                f"ar={metrics.get(f'{key0}_ar_mean', float('inf')):.1f} "
                f"atd={metrics.get(f'{key0}_atd_mean_m', float('inf')):.1f} "
                f"s300={metrics.get(f'{key0}_success_at_300_e2e', 0.0):.3f}",
                end=" | "
            )
        print()


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leak_root", type=str, required=True, help="Path to leak dataset root")
    ap.add_argument("--inp_path", type=str, required=True, help="Path to EPANET .inp file")
    ap.add_argument("--predictor_ckpt", type=str, required=True, help="Path to trained predictor checkpoint")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for detector checkpoints/logs")
    ap.add_argument("--out_suffix", type=str, default="", help="Additional suffix for output files")

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps_per_epoch", type=int, default=100000)
    ap.add_argument("--val_steps", type=int, default=10000)
    ap.add_argument("--test_steps", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    ap.add_argument("--loc_loss_weight", type=float, default=1.0, help="Weight on localization loss.")
    ap.add_argument("--det_threshold", type=float, default=0.5, help="Leak decision threshold for evaluation.")

    ap.add_argument(
        "--loc_loss_mode",
        type=str,
        default="plain",
        choices=["plain", "dist_weight"],
        help="Localization loss mode: plain CE or distance-weighted CE.",
    )
    ap.add_argument("--dist_weight_alpha", type=float, default=1.0, help="Tail-weight gain alpha.")
    ap.add_argument("--dist_weight_max", type=float, default=2.0, help="Upper cap of distance weighting.")
    ap.add_argument("--dist_weight_ref_m", type=float, default=300.0, help="Weighting starts when distance >= ref_m.")
    ap.add_argument("--dist_weight_scale_m", type=float, default=100.0, help="Growth scale s in tail-only log weighting.")
    ap.add_argument("--dist_eval_bins_m", type=str, default="0,100,300,450,600")

    ap.add_argument("--dt_use_node_static", action="store_true")
    ap.add_argument("--dt_use_pipe_static", action="store_true")
    ap.add_argument("--dt_use_jk", type=str, default="none", choices=["none", "concat"], help="Jumping Knowledge mode for detector.")
    ap.add_argument("--dt_input_mode", type=str, default="residual", choices=["residual", "triple"], help="Detector sensor input mode.")
    ap.add_argument("--dt_triple_channels", type=str, default="obs,pred,residual", help="Comma-separated channels used when dt_input_mode=triple. Choices: obs,pred,residual")
    ap.add_argument("--dt_triple_channel_scales", type=str, default="1,1,1", help="Comma-separated scales aligned with dt_triple_channels")

    ap.add_argument("--dt_sensor_hidden", type=int, default=64)
    ap.add_argument("--dt_node_hidden", type=int, default=64)
    ap.add_argument("--dt_gnn_layers", type=int, default=6)
    ap.add_argument("--dt_head_hidden", type=int, default=256)
    ap.add_argument("--dt_dropout", type=float, default=0.1)

    ap.add_argument("--l_pred", type=int, default=36)
    ap.add_argument("--l_det", type=int, default=36)
    ap.add_argument("--topk", type=int, default=5)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--quiet", action="store_true")
    return ap


def build_data(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    # Load predictor (frozen)
    predictor, predictor_ckpt = load_predictor(args.predictor_ckpt, device)
    
    sensor_ids: List[str] = predictor_ckpt["sensor_ids"]
    std_mean = predictor_ckpt.get("standardizer_mean", None)
    std_std = predictor_ckpt.get("standardizer_std", None)
    if std_mean is None or std_std is None:
        raise ValueError("Error: predictor ckpt missing standardizer stats.")
    else:
        from .datasets import SensorStandardizer
        stdzr = SensorStandardizer(mean=np.asarray(std_mean, dtype=np.float32), std=np.asarray(std_std, dtype=np.float32))

    # Build temp dataset to get pipe_to_idx and scenario IDs
    base_ds = AbruptLeakDetectorDataset(leak_root=args.leak_root, steps_per_epoch=1, seed=args.seed, standardizer=stdzr, cache_size=2048)
    if sensor_ids != base_ds.get_sensor_node_ids():
        raise ValueError("Sensor IDs do not match between the normal and abrupt datasets.")
    pipe_ids_in_order = base_ds.get_pipe_ids_in_order()

    # Split by scenario IDs (leak and noleak separately)
    leak_train, leak_val, leak_test = split_leak_scenids(base_ds.leak_scene_ids, args.seed, ratio=(0.8, 0.1, 0.1))
    nl_train, nl_val, nl_test = split_normal_scenids(base_ds.noleak_scene_ids, args.seed + 11, ratios=(0.8, 0.1, 0.1))
    
    train_pipes, all_pipes = {scenario_to_pipe_id(s) for s in leak_train}, set(pipe_ids_in_order)
    missing = all_pipes - train_pipes
    if missing:
        raise RuntimeError(f"Train split missing {len(missing)} pipes, e.g. {sorted(list(missing))[:10]}")
    if not args.quiet:
        print(f"{now()} [detector] train dataset covers leak pipes: {len(train_pipes)}/{len(all_pipes)}")
        print(f"{now()} [detector] unique leak pipes: train={len(train_pipes)} val={len({scenario_to_pipe_id(s) for s in leak_val})} test={len({scenario_to_pipe_id(s) for s in leak_test})}")
        print(f"{now()} [detector] leak scenes: total={len(base_ds.leak_scene_ids)} train={len(leak_train)} val={len(leak_val)} test={len(leak_test)}")
        print(f"{now()} [detector] noleak scenes: total={len(base_ds.noleak_scene_ids)} train={len(nl_train)} val={len(nl_val)} test={len(nl_test)}")
        print(f"{now()} [detector] classes: num_pipes={base_ds.num_pipes} num_classes={base_ds.num_pipes+1}")

    # Build datasets for train/val/test
    train_ds = AbruptLeakDetectorDataset(
        leak_root=args.leak_root,
        l_pred_steps=args.l_pred,
        l_det_steps=args.l_det,
        steps_per_epoch=args.steps_per_epoch,
        seed=args.seed,
        sensor_ids=sensor_ids,
        standardizer=stdzr,
        cache_size=4096,
    )
    val_ds = AbruptLeakDetectorDataset(
        leak_root=args.leak_root,
        l_pred_steps=args.l_pred,
        l_det_steps=args.l_det,
        steps_per_epoch=args.val_steps,
        seed=args.seed + 1,
        sensor_ids=sensor_ids,
        standardizer=stdzr,
        cache_size=2048,
    )
    test_ds = AbruptLeakDetectorDataset(
        leak_root=args.leak_root,
        l_pred_steps=args.l_pred,
        l_det_steps=args.l_det,
        steps_per_epoch=args.test_steps,
        seed=args.seed + 2,
        sensor_ids=sensor_ids,
        standardizer=stdzr,
        cache_size=2048,
    )

    # Restrict scenario IDs to split
    train_ds.leak_scene_ids = leak_train
    train_ds.noleak_scene_ids = nl_train
    val_ds.leak_scene_ids = leak_val
    val_ds.noleak_scene_ids = nl_val
    test_ds.leak_scene_ids = leak_test
    test_ds.noleak_scene_ids = nl_test
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    return {
        "predictor": predictor, "sensor_ids": sensor_ids, "pipe_ids_in_order": pipe_ids_in_order,
        "train_loader": train_loader, "val_loader": val_loader, "test_loader": test_loader,
        "split": {
            "leak_train": leak_train, "leak_val": leak_val, "leak_test": leak_test,
            "noleak_train": nl_train, "noleak_val": nl_val, "noleak_test": nl_test,
        },
    }


def build_training_objects(args, device, predictor, sensor_ids, pipe_ids_in_order) -> Dict[str, Any]:
    # Detector model
    triple_channels = [x.strip() for x in str(args.dt_triple_channels).split(",") if x.strip()]
    triple_channel_scales = [float(x.strip()) for x in str(args.dt_triple_channel_scales).split(",") if x.strip()]
    detector = LeakDetector(
        inp_path=args.inp_path,
        sensor_node_ids=sensor_ids, # CSV columns are node IDs
        pipe_ids_in_order=pipe_ids_in_order, # aligns with dataset label indices
        sensor_hidden=args.dt_sensor_hidden, node_hidden=args.dt_node_hidden, head_hidden=args.dt_head_hidden, dropout=args.dt_dropout,
        gnn_layers=args.dt_gnn_layers,
        use_time=True, use_node_static=args.dt_use_node_static, use_pipe_static=args.dt_use_pipe_static, use_jk=args.dt_use_jk,
        input_mode=args.dt_input_mode, triple_channels=triple_channels, triple_channel_scales=triple_channel_scales
    ).to(device)

    # optimizer and loss function
    opt = torch.optim.AdamW(detector.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    det_loss_fn = nn.BCEWithLogitsLoss()
    loc_loss_fn = nn.CrossEntropyLoss(reduction="none")

    # optiional distance-weight for localization loss
    pipe_to_sensor_dist_m, pipe_dist_weight = None, None
    if args.loc_loss_mode == "dist_weight":
        pipe_to_sensor_dist_m, pipe_weight_np = build_pipe_distance_weights(
            args.inp_path, pipe_ids_in_order, sensor_ids,
            ref_m=args.dist_weight_ref_m,
            scale_m=args.dist_weight_scale_m,
            alpha=args.dist_weight_alpha,
            max_w=args.dist_weight_max,
        )
        pipe_dist_weight = torch.tensor(pipe_weight_np, device=device, dtype=torch.float32)

    # Evaluator
    distance_eval_bins = [float(x) for x in args.dist_eval_bins_m.split(",")]
    evaluator = DetectorEvaluator(
        predictor=predictor, detector=detector, device=device, l_pred=args.l_pred, l_det=args.l_det, det_threshold=0.5,
        metric_groups=("basic", "binary", "bucket", "atd", "success", "spatial"),
        topk=args.topk,
        inp_path=args.inp_path, pipe_ids_in_order=pipe_ids_in_order,
        distance_bins=distance_eval_bins,
    )

    if not args.quiet:
        print(f"{now()} [detector] loc_loss_mode={args.loc_loss_mode}")
        print(f"{now()} [detector] use static node attributes for detector={args.dt_use_node_static}")
        print(f"{now()} [detector] use static pipe attributes for detector={args.dt_use_pipe_static}")
        print(f"{now()} [detector] JK mode for detector={args.dt_use_jk}")
        if args.loc_loss_mode == "dist_weight":
            print(f"{now()} [detector] distance weight ref_m={args.dist_weight_ref_m}, scale={args.dist_weight_scale_m}, "
                  f"alpha={args.dist_weight_alpha}, max={args.dist_weight_max}")
            print(f"{now()} [detector] pipe->sensor dist: "
                  f"min={float(np.min(pipe_to_sensor_dist_m)):.2f}, "
                  f"p50={float(np.percentile(pipe_to_sensor_dist_m, 50)):.2f}, "
                  f"p95={float(np.percentile(pipe_to_sensor_dist_m, 95)):.2f}, "
                  f"max={float(np.max(pipe_to_sensor_dist_m)):.2f}")
            print(f"{now()} [detector] pipe distance weight: "
                  f"min={float(np.min(pipe_weight_np)):.2f}, "
                  f"p50={float(np.percentile(pipe_weight_np, 50)):.2f}, "
                  f"p95={float(np.percentile(pipe_weight_np, 95)):.2f}, "
                  f"max={float(np.max(pipe_weight_np)):.2f}")
        
    return {
        "detector": detector,
        "optimizer": opt, "det_loss_fn": det_loss_fn, "loc_loss_fn": loc_loss_fn,
        "pipe_dist_weight": pipe_dist_weight, "pipe_to_sensor_dist_m": pipe_to_sensor_dist_m,
        "evaluator": evaluator,
    }


def compute_loc_loss(pipe_logits: torch.Tensor, label: torch.Tensor,
    loc_loss_fn: nn.Module, loc_loss_mode: str, pipe_dist_weight: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_pipes = pipe_logits.size(1)
    noleak_class = num_pipes
    leak_mask = (label != noleak_class)

    if leak_mask.any():
        out_pipe = pipe_logits[leak_mask]
        y_pipe = label[leak_mask]
        per_loc = loc_loss_fn(out_pipe, y_pipe)

        if loc_loss_mode == "dist_weight":
            if pipe_dist_weight is None:
                raise ValueError("pipe_dist_weight is required when loc_loss_mode='dist_weight'")
            loss_loc = (per_loc * pipe_dist_weight[y_pipe]).mean()
        else:
            loss_loc = per_loc.mean()
    else:
        loss_loc = pipe_logits.sum() * 0.0

    return loss_loc, leak_mask


def main() -> None:
    args = build_argparser().parse_args()

    # run setup
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_suffix = f"_{args.out_suffix}" if args.out_suffix else ""
    set_seed(args.seed)
    device = pick_device(args.device)
    if not args.quiet:
        print(f"{now()} [detector] device={device} seed={args.seed}")
        print(f"{now()} [detector] leak_root={args.leak_root}")
        print(f"{now()} [detector] inp_path={args.inp_path}")
        print(f"{now()} [detector] predictor_ckpt={args.predictor_ckpt}")

    # prepare data
    data = build_data(args, device)
    predictor = data["predictor"]
    sensor_ids, pipe_ids_in_order = data["sensor_ids"], data["pipe_ids_in_order"]
    train_loader, val_loader, test_loader = data["train_loader"], data["val_loader"], data["test_loader"]

    # build training objects
    train_objects = build_training_objects(args, device, predictor, sensor_ids, pipe_ids_in_order)
    detector = train_objects["detector"]
    opt, det_loss_fn, loc_loss_fn = train_objects["optimizer"], train_objects["det_loss_fn"], train_objects["loc_loss_fn"]
    pipe_dist_weight = train_objects["pipe_dist_weight"]
    evaluator = train_objects["evaluator"]

    best_path = out_dir / f"detector_best{out_suffix}.ckpt"
    last_path = out_dir / f"detector_last{out_suffix}.ckpt"
    _write_meta(args, data, out_dir, out_suffix)

    if not args.quiet:
        print(f"{now()} [detector] start training: epochs={args.epochs}, steps/epoch={args.steps_per_epoch}, batch={args.batch_size}")
    best_score = -1.0
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        detector.train()
        running, running_det, running_loc = 0.0, 0.0, 0.0
        seen, seen_loc = 0, 0

        for it, batch in enumerate(train_loader, start=1):
            noisy_seg = batch["noisy_seg"].to(device)
            time_seg = batch["time_seg"].to(device)
            label = torch.as_tensor(batch["label"], device=device, dtype=torch.long)

            # Build residual on-the-fly
            with torch.no_grad():
                residual = build_residual_sequence_from_segment(predictor, noisy_seg, time_seg, l_pred=args.l_pred, l_det=args.l_det, device=device)
            obs = noisy_seg[:, args.l_pred:, :]   # (B, L_det, S)
            pred = obs - residual                 # (B, L_det, S)
            tfeat = time_seg[:, args.l_pred:, :]  # (B, L_det, 9)

            if args.dt_input_mode == "triple":
                out = detector(residual=residual, obs=obs, pred=pred, tfeat=tfeat)
            else:
                out = detector(residual=residual, tfeat=tfeat)
            pipe_logits = out["pipe_logits"]   # (B, P)
            det_logit = out["det_logit"]       # (B,)

            # detection target: leak=1, noleak=0
            num_pipes = pipe_logits.size(1)
            no_leak_class = num_pipes
            y_det = (label != no_leak_class).float()
            loss_det = det_loss_fn(det_logit, y_det)
            # localization target: only on leak samples
            loss_loc, leak_mask = compute_loc_loss(pipe_logits, label, loc_loss_fn, args.loc_loss_mode, pipe_dist_weight)
            # total loss
            loss = loss_det + args.loc_loss_weight * loss_loc

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(detector.parameters(), args.grad_clip)
            opt.step()

            running += loss.item() * noisy_seg.size(0)
            running_det += loss_det.item() * noisy_seg.size(0)
            seen += noisy_seg.size(0)
            if leak_mask.any():
                n_leak = int(leak_mask.sum().item())
                running_loc += loss_loc.item() * n_leak
                seen_loc += n_leak

            global_step += 1
            if not args.quiet and (it % args.log_every) == 0:
                loss_avg = running / max(seen, 1)
                loss_det_avg = running_det / max(seen, 1)
                loss_loc_avg = running_loc / max(seen_loc, 1)
                print(f"{now()} [detector][epoch {epoch:02d}] step {it:05d}/{len(train_loader):05d} loss={loss_avg:.6f}, loss_det={loss_det_avg:.6f}, loss_loc={loss_loc_avg:.6f} (seen={seen}, seen_loc={seen_loc})")

        train_loss = running / max(seen, 1)
        val_metrics = evaluator.evaluate(val_loader)
        if not args.quiet:
            _print_eval_metrics(
                f"{now()} [detector][epoch {epoch:02d}] done. train_loss={train_loss:.6f} ", 
                val_metrics, evaluator, args.topk, [float(x) for x in args.dist_eval_bins_m.split(",")]
            )
        
        ckpt = {
            "epoch": epoch,
            "detector_state": detector.state_dict(),
            "sensor_ids": sensor_ids,
            "pipe_ids_in_order": pipe_ids_in_order,
            "num_classes": int(len(pipe_ids_in_order) + 1),
            "predictor_ckpt": str(args.predictor_ckpt),
            "args": vars(args),
        }
        torch.save(ckpt, last_path)

        # select best model by success@300
        cur_score = val_metrics["success_at_300_e2e"]
        if cur_score > best_score:
            best_score = cur_score
            torch.save(ckpt, best_path)
            if not args.quiet: print(f"{now()} [detector] new best: success_at_300={best_score:.4f} -> {best_path.name}")

    # final test using best
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    detector.load_state_dict(best_ckpt["detector_state"])
    test_metrics = evaluator.evaluate(test_loader)
    _print_eval_metrics(f"{now()} [detector] TEST:", test_metrics, evaluator, args.topk, [float(x) for x in args.dist_eval_bins_m.split(",")])
    

if __name__ == "__main__":
    main()
