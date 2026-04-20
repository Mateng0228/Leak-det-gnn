from __future__ import annotations
import os
import sys
import argparse
import json
import random
import heapq
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import SensorStandardizer, MultiLeakScenarioCorpus, MultiLeakWindowDataset
from src.models.predictor import NormalPredictorTCN, NormalPredictorGRU
from src.models.detector_v2 import LeakDetectorV2, LeakDetectorLoss
from src.eval.window_evaluator import PipeDistanceOracle, DetectorEvaluator


# -----------------------------------------------------------------------------
# Basic utils
# -----------------------------------------------------------------------------

def now() -> str:
    return pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")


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
        return torch.device(f"cuda:{gpu_id}")
    return torch.device(device)


def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _filter_ok(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if str(r.get("status", "ok")).lower() == "ok"]


def load_predictor(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "tcn")
    sensor_ids = ckpt["sensor_ids"]
    s = len(sensor_ids)
    if arch == "gru":
        model = NormalPredictorGRU(num_sensors=s, time_dim=9)
    else:
        model = NormalPredictorTCN(num_sensors=s, time_dim=9)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


# -----------------------------------------------------------------------------
# Residual / detector input builders
# -----------------------------------------------------------------------------

def build_predictor_outputs_from_segment(
    predictor: nn.Module,
    noisy_seg: torch.Tensor,
    time_seg: torch.Tensor,
    l_pred: int,
    l_det: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return predictor outputs aligned to the detector window.

    input  noisy_seg/time_seg: (B, l_pred+l_det, ...)
    output pred_seq:           (B, l_det, S)
    """
    if noisy_seg.dim() == 2:
        noisy_seg = noisy_seg.unsqueeze(0)
        time_seg = time_seg.unsqueeze(0)
        squeeze_back = True
    else:
        squeeze_back = False

    bsz, seg_len, s = noisy_seg.shape
    assert seg_len == l_pred + l_det, (seg_len, l_pred, l_det)

    if device is not None:
        noisy_seg = noisy_seg.to(device)
        time_seg = time_seg.to(device)

    xs = []
    xt = []
    for kk in range(l_det):
        k = l_pred + kk
        xs.append(noisy_seg[:, k - l_pred : k, :])
        xt.append(time_seg[:, k - l_pred : k, :])

    x = torch.cat(xs, dim=0)
    tfeat = torch.cat(xt, dim=0)
    y_hat = predictor(x, tfeat)
    if y_hat.dim() == 3:
        y_hat = y_hat[:, -1, :]

    pred = y_hat.view(l_det, bsz, s).transpose(0, 1).contiguous()
    if squeeze_back:
        pred = pred.squeeze(0)
    return pred



def prepare_detector_inputs(
    *,
    detector: LeakDetectorV2,
    residual_source: str,
    predictor: Optional[nn.Module],
    leak_noisy_seg: torch.Tensor,
    baseline_noisy_seg: torch.Tensor,
    leak_gt_seg: torch.Tensor,
    baseline_gt_seg: torch.Tensor,
    time_seg: torch.Tensor,
    l_pred: int,
    l_det: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    if residual_source == "predictor":
        if predictor is None:
            raise ValueError("predictor must not be None when residual_source='predictor'")
        with torch.no_grad():
            pred_seq = build_predictor_outputs_from_segment(predictor, leak_noisy_seg, time_seg, l_pred=l_pred, l_det=l_det, device=device)
        obs_seq = leak_noisy_seg[:, l_pred:, :]
        residual = obs_seq - pred_seq
    elif residual_source == "oracle":
        obs_seq = leak_gt_seg[:, l_pred:, :]
        pred_seq = baseline_gt_seg[:, l_pred:, :]
        residual = obs_seq - pred_seq
    else:
        raise ValueError(f"Unknown residual_source={residual_source}")

    tfeat = time_seg[:, l_pred:, :]
    if getattr(detector, "input_mode", "residual") == "triple":
        return {"obs": obs_seq, "pred": pred_seq, "residual": residual, "tfeat": tfeat}
    return {"residual": residual, "tfeat": tfeat}


# -----------------------------------------------------------------------------
# Manifest parsing / scene planning
# -----------------------------------------------------------------------------

def _normalize_pipe_list(row: Dict[str, Any]) -> List[str]:
    if "leak_pipe_ids" in row and row["leak_pipe_ids"] is not None:
        vals = row["leak_pipe_ids"]
        if isinstance(vals, str):
            try:
                vals = json.loads(vals)
            except Exception:
                vals = [x.strip() for x in vals.split(",") if x.strip()]
        return [str(x) for x in vals]
    if "pipe_id" in row and row["pipe_id"] is not None:
        return [str(row["pipe_id"])]
    raise ValueError(f"Cannot infer leak_pipe_ids from row keys={list(row.keys())}")


def _normalize_combo_key(row: Dict[str, Any], pipe_ids: Sequence[str]) -> str:
    if row.get("combo_key"):
        return str(row["combo_key"])
    return "|".join(sorted(str(x) for x in pipe_ids))


def _split_tag(row: Dict[str, Any], default: str) -> str:
    if row.get("split") is not None:
        return str(row["split"])
    return default


def load_scene_rows_for_root(data_root: Path, default_split: Optional[str] = None) -> List[Dict[str, Any]]:
    manifest_path = data_root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    rows = _filter_ok(_read_manifest_jsonl(manifest_path))
    leak_rows = []
    for r in rows:
        if str(r.get("kind", "")).lower() != "leak":
            continue
        rr = dict(r)
        rr["data_root"] = str(data_root)
        leak_pipe_ids = _normalize_pipe_list(rr)
        rr["leak_pipe_ids"] = leak_pipe_ids
        rr["cardinality"] = int(rr.get("n_leaks", len(leak_pipe_ids)))
        rr["combo_key"] = _normalize_combo_key(rr, leak_pipe_ids)
        if default_split is not None and rr.get("split") is None:
            rr["split"] = default_split
        leak_rows.append(rr)
    return leak_rows


def _sample_single_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    split_name: str,
    per_pipe_count: int,
    pipe_ids_in_order: Sequence[str],
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    by_pipe: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        r["split"] = split_name
        pid = str(r["leak_pipe_ids"][0])
        by_pipe[pid].append(r)

    selected: List[Dict[str, Any]] = []
    remain: List[Dict[str, Any]] = []
    for pid in pipe_ids_in_order:
        cand = list(by_pipe.get(str(pid), []))
        if len(cand) == 0:
            continue
        rng.shuffle(cand)
        take = min(int(per_pipe_count), len(cand))
        selected.extend(cand[:take])
        remain.extend(cand[take:])
    rng.shuffle(selected)
    return selected, remain


def _allocate_counts_by_availability(target_total: int, buckets: Dict[str, int]) -> Dict[str, int]:
    if target_total <= 0:
        return {k: 0 for k in buckets}
    total_avail = int(sum(buckets.values()))
    if total_avail <= 0:
        return {k: 0 for k in buckets}
    raw = {k: target_total * (v / total_avail) for k, v in buckets.items()}
    base = {k: min(int(np.floor(val)), buckets[k]) for k, val in raw.items()}
    remain = min(target_total, total_avail) - sum(base.values())
    if remain > 0:
        order = sorted(buckets.keys(), key=lambda k: (raw[k] - base[k], buckets[k] - base[k]), reverse=True)
        for k in order:
            if remain <= 0:
                break
            spare = buckets[k] - base[k]
            if spare <= 0:
                continue
            add = min(spare, remain)
            base[k] += add
            remain -= add
    return base


def _coverage_replicate_select(
    rows: Sequence[Dict[str, Any]],
    *,
    target_total: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Greedy row selection with simple coverage-first and replicate-aware scoring.

    Coverage is approximated through per-pipe selected counts.
    Replicate diversity is approximated through combo_key reuse penalties.
    """
    if target_total <= 0 or len(rows) == 0:
        return []
    if target_total >= len(rows):
        return list(rows)

    rng = random.Random(seed)
    remaining = list(rows)
    rng.shuffle(remaining)

    pipe_counts: Dict[str, int] = defaultdict(int)
    combo_counts: Dict[str, int] = defaultdict(int)
    selected: List[Dict[str, Any]] = []

    while remaining and len(selected) < target_total:
        best_idx = -1
        best_score = None
        candidate_ids = range(len(remaining)) if len(remaining) <= 256 else rng.sample(range(len(remaining)), k=256)
        for i in candidate_ids:
            r = remaining[i]
            pipes = [str(x) for x in r["leak_pipe_ids"]]
            combo_key = str(r["combo_key"])
            coverage_score = sum(1.0 / (1.0 + pipe_counts[p]) for p in pipes)
            combo_bonus = 0.75 if combo_counts[combo_key] == 0 else 0.25 / (1.0 + combo_counts[combo_key])
            cardinality_bonus = 0.05 * max(0, int(r.get("cardinality", len(pipes))) - 1)
            score = coverage_score + combo_bonus + cardinality_bonus
            if (best_score is None) or (score > best_score):
                best_score = score
                best_idx = i
        row = remaining.pop(best_idx)
        selected.append(row)
        for p in row["leak_pipe_ids"]:
            pipe_counts[str(p)] += 1
        combo_counts[str(row["combo_key"])] += 1

    return selected


def _estimate_target_total(single_total: int, single_weight: int, card_weight: int) -> int:
    if single_weight <= 0:
        raise ValueError("single_weight must be > 0 to anchor cardinality budgets")
    return int(round(float(single_total) * float(card_weight) / float(single_weight)))


def _build_weight_map(cardinalities: Sequence[int], weights: Sequence[int]) -> Dict[int, int]:
    if len(cardinalities) != len(weights):
        raise ValueError("train_cardinalities and mix_weights must have the same length")
    out = {int(c): int(w) for c, w in zip(cardinalities, weights)}
    if 1 not in out:
        raise ValueError("train_cardinalities must include 1 so single-leak budgets can anchor 2/3-leak totals")
    for c, w in out.items():
        if c not in (1, 2, 3):
            raise ValueError(f"Unsupported cardinality {c}; only 1/2/3 are currently supported")
        if w <= 0:
            raise ValueError(f"mix weight must be > 0, got cardinality={c}, weight={w}")
    return out


def _summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_card = defaultdict(int)
    by_split = defaultdict(int)
    by_combo = defaultdict(int)
    by_pipe = defaultdict(int)
    for r in rows:
        by_card[int(r["cardinality"])] += 1
        by_split[str(r["split"])] += 1
        by_combo[str(r["combo_key"])] += 1
        for p in r["leak_pipe_ids"]:
            by_pipe[str(p)] += 1
    return {
        "num_rows": len(rows),
        "cardinality_counts": dict(sorted(by_card.items())),
        "split_counts": dict(sorted(by_split.items())),
        "unique_combos": len(by_combo),
        "pipe_scene_count_min": int(min(by_pipe.values())) if by_pipe else 0,
        "pipe_scene_count_mean": float(np.mean(list(by_pipe.values()))) if by_pipe else 0.0,
        "pipe_scene_count_max": int(max(by_pipe.values())) if by_pipe else 0,
    }


def build_scene_plan(
    *,
    single_root: Path,
    double_root: Optional[Path],
    triple_root: Optional[Path],
    train_cardinalities: Sequence[int],
    eval_cardinalities: Sequence[int],
    mix_weights: Sequence[int],
    train_scene_count: int,
    val_scene_count: int,
    test_scene_count: int,
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str], Dict[str, Any]]:
    weight_map = _build_weight_map(train_cardinalities, mix_weights)

    single_rows_all = load_scene_rows_for_root(single_root)
    pipe_ids_in_order = sorted({str(r["leak_pipe_ids"][0]) for r in single_rows_all})

    plan: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
        "val_seen": [],
        "val_unseen": [],
        "test_seen": [],
        "test_unseen": [],
    }
    debug: Dict[str, Any] = {"sources": {}, "budgets": {}}

    # Single leak uses per-pipe scene counts as anchor.
    train_single, single_rows_remain = _sample_single_rows(single_rows_all, split_name="train", per_pipe_count=train_scene_count, pipe_ids_in_order=pipe_ids_in_order, seed=seed + 11)
    val_single, single_rows_remain = _sample_single_rows(single_rows_remain, split_name="val", per_pipe_count=val_scene_count, pipe_ids_in_order=pipe_ids_in_order, seed=seed + 12)
    test_single, _ = _sample_single_rows(single_rows_remain, split_name="test", per_pipe_count=test_scene_count, pipe_ids_in_order=pipe_ids_in_order, seed=seed + 13)
    plan["train"].extend(train_single)
    plan["val"].extend(val_single)
    plan["test"].extend(test_single)
    debug["sources"]["single"] = {"train": _summarize_rows(train_single), "val": _summarize_rows(val_single), "test": _summarize_rows(test_single)}

    single_train_total = len(train_single)
    single_val_total = len(val_single)
    single_test_total = len(test_single)

    root_by_card = {2: double_root, 3: triple_root}
    for card in (2, 3):
        root = root_by_card[card]
        if root is None:
            continue
        rows_all = load_scene_rows_for_root(root)
        rows_all = [r for r in rows_all if int(r["cardinality"]) == card]
        if len(rows_all) == 0:
            continue
        debug["sources"][f"card_{card}_all"] = _summarize_rows(rows_all)

        if card in train_cardinalities:
            train_rows = [r for r in rows_all if _split_tag(r, "train") == "train"]
            target_train = _estimate_target_total(single_train_total, weight_map[1], weight_map[card])
            chosen_train = _coverage_replicate_select(train_rows, target_total=target_train, seed=seed + 100 * card + 1)
            plan["train"].extend(chosen_train)
            debug["budgets"][f"train_card_{card}"] = {"target_total": target_train, "selected_total": len(chosen_train)}
            debug["sources"][f"card_{card}_train"] = _summarize_rows(chosen_train)

        if card in eval_cardinalities:
            # Validation: preserve dataset's seen/unseen availability ratio as much as possible.
            val_seen_rows = [r for r in rows_all if _split_tag(r, "") == "val_seen"]
            val_unseen_rows = [r for r in rows_all if _split_tag(r, "") == "val_unseen"]
            target_val = _estimate_target_total(single_val_total, weight_map[1], weight_map.get(card, weight_map[1]))
            alloc_val = _allocate_counts_by_availability(target_val, {
                "val_seen": len(val_seen_rows),
                "val_unseen": len(val_unseen_rows),
            })
            chosen_val_seen = _coverage_replicate_select(val_seen_rows, target_total=alloc_val["val_seen"], seed=seed + 100 * card + 2)
            chosen_val_unseen = _coverage_replicate_select(val_unseen_rows, target_total=alloc_val["val_unseen"], seed=seed + 100 * card + 3)
            plan["val_seen"].extend(chosen_val_seen)
            plan["val_unseen"].extend(chosen_val_unseen)
            debug["budgets"][f"val_card_{card}"] = {
                "target_total": target_val,
                "alloc": alloc_val,
                "selected_total": len(chosen_val_seen) + len(chosen_val_unseen),
            }

            test_seen_rows = [r for r in rows_all if _split_tag(r, "") == "test_seen"]
            test_unseen_rows = [r for r in rows_all if _split_tag(r, "") == "test_unseen"]
            target_test = _estimate_target_total(single_test_total, weight_map[1], weight_map.get(card, weight_map[1]))
            alloc_test = _allocate_counts_by_availability(target_test, {
                "test_seen": len(test_seen_rows),
                "test_unseen": len(test_unseen_rows),
            })
            chosen_test_seen = _coverage_replicate_select(test_seen_rows, target_total=alloc_test["test_seen"], seed=seed + 100 * card + 4)
            chosen_test_unseen = _coverage_replicate_select(test_unseen_rows, target_total=alloc_test["test_unseen"], seed=seed + 100 * card + 5)
            plan["test_seen"].extend(chosen_test_seen)
            plan["test_unseen"].extend(chosen_test_unseen)
            debug["budgets"][f"test_card_{card}"] = {
                "target_total": target_test,
                "alloc": alloc_test,
                "selected_total": len(chosen_test_seen) + len(chosen_test_unseen),
            }

    # Final merged eval groups.
    plan["val"] = list(plan["val"]) + list(plan["val_seen"]) + list(plan["val_unseen"])
    plan["test"] = list(plan["test"]) + list(plan["test_seen"]) + list(plan["test_unseen"])

    # Attach a stable scene uid.
    uid_counter = 0
    for split_name, rows in plan.items():
        for r in rows:
            if "scene_uid" not in r:
                r["scene_uid"] = f"scene_{uid_counter:08d}"
                uid_counter += 1

    return plan, pipe_ids_in_order, debug


# -----------------------------------------------------------------------------
# Metrics / evaluator
# -----------------------------------------------------------------------------
def evaluate_detector(
    detector: LeakDetectorV2,
    loader: Iterable[Dict[str, Any]],
    device: torch.device,
    *,
    residual_source: str,
    predictor: Optional[nn.Module],
    l_pred: int,
    l_det: int,
    evaluator: DetectorEvaluator,
    loss_fn: Optional[nn.Module],
) -> Dict[str, Any]:
    def _prepare_inputs(batch: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
        leak_noisy_seg = batch["leak_noisy_seg"].to(device)
        baseline_noisy_seg = batch["baseline_noisy_seg"].to(device)
        leak_gt_seg = batch["leak_gt_seg"].to(device)
        baseline_gt_seg = batch["baseline_gt_seg"].to(device)
        time_seg = batch["time_seg"].to(device)
        return prepare_detector_inputs(
            detector=detector,
            residual_source=residual_source,
            predictor=predictor,
            leak_noisy_seg=leak_noisy_seg,
            baseline_noisy_seg=baseline_noisy_seg,
            leak_gt_seg=leak_gt_seg,
            baseline_gt_seg=baseline_gt_seg,
            time_seg=time_seg,
            l_pred=l_pred,
            l_det=l_det,
            device=device,
        )

    metrics = evaluator.evaluate(detector, loader, device, prepare_inputs_fn=_prepare_inputs, loss_fn=loss_fn)
    # backward-compatible aliases for the rest of this script
    metrics.setdefault("pipe_mean_jaccard", metrics.get("pipe_jaccard"))
    metrics.setdefault("pipe_cardinality_mae", metrics.get("card_mae"))
    metrics.setdefault("single_num_samples", metrics.get("single_n"))
    return metrics


def metric_better(new_v: float, best_v: Optional[float], metric_name: str) -> bool:
    if best_v is None:
        return True
    if metric_name.lower() in {"loss", "atd", "card_mae", "pipe_cardinality_mae"}:
        return float(new_v) < float(best_v)
    return float(new_v) > float(best_v)


def format_test_line(tag: str, metrics: Dict[str, Any], success_radii_m: Sequence[float], evaluator: Optional[DetectorEvaluator] = None) -> str:
    if evaluator is not None:
        return evaluator.format_brief(f"{tag} - TEST", metrics)

    parts = [f"{tag} - TEST:"]
    parts.append(f"AR={metrics.get('leak_ar', float('nan')):.4f}")
    for k in (1, 5, 10, 20):
        key = f"accuracy_{k}"
        if key in metrics:
            parts.append(f"{key}={metrics.get(key, float('nan')):.4f}")
    parts.append(f"ATD={metrics.get('ATD', float('nan')):.4f}")
    for r in success_radii_m:
        key = f"success_at_{int(r)}"
        if key in metrics:
            parts.append(f"{key}={metrics.get(key, float('nan')):.4f}")
    parts.append(f"pipe_micro_f1={metrics.get('pipe_micro_f1', float('nan')):.4f}")
    parts.append(f"card_mae={metrics.get('card_mae', float('nan')):.4f}")
    if 'single_n' in metrics:
        parts.append(f"single_n={int(metrics.get('single_n', 0))}")
    if 'det_f1' in metrics:
        parts.append(f"det_f1={metrics.get('det_f1', float('nan')):.4f}")
    return " ".join(parts)


# -----------------------------------------------------------------------------
# Training / experiment runner
# -----------------------------------------------------------------------------
def train_one_epoch(
    detector: LeakDetectorV2,
    loader: Iterable[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    residual_source: str,
    predictor: Optional[nn.Module],
    l_pred: int,
    l_det: int,
    loss_fn: LeakDetectorLoss,
    grad_clip_max_norm: Optional[float] = None,
    log_every: int = 50,
    quiet: bool = False,
) -> float:
    detector.train()
    if predictor is not None:
        predictor.eval()

    total_loss = 0.0
    total_n = 0
    for it, batch in enumerate(loader, start=1):
        leak_noisy_seg = batch["leak_noisy_seg"].to(device)
        baseline_noisy_seg = batch["baseline_noisy_seg"].to(device)
        leak_gt_seg = batch["leak_gt_seg"].to(device)
        baseline_gt_seg = batch["baseline_gt_seg"].to(device)
        time_seg = batch["time_seg"].to(device)
        pipe_target = torch.as_tensor(batch["pipe_target"], dtype=torch.float32, device=device)
        det_target = batch.get("det_target")
        if det_target is None:
            det_target = (pipe_target.sum(dim=1) > 0).float()
        else:
            det_target = torch.as_tensor(det_target, dtype=torch.float32, device=device)

        detector_inputs = prepare_detector_inputs(
            detector=detector,
            residual_source=residual_source,
            predictor=predictor,
            leak_noisy_seg=leak_noisy_seg,
            baseline_noisy_seg=baseline_noisy_seg,
            leak_gt_seg=leak_gt_seg,
            baseline_gt_seg=baseline_gt_seg,
            time_seg=time_seg,
            l_pred=l_pred,
            l_det=l_det,
            device=device,
        )
        out = detector.forward(**detector_inputs)
        loss_dict = loss_fn(out, pipe_target=pipe_target, det_target=det_target)
        loss = loss_dict["loss"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(detector.parameters(), max_norm=float(grad_clip_max_norm))
        optimizer.step()

        bsz = int(pipe_target.size(0))
        total_loss += float(loss.item()) * bsz
        total_n += bsz
        if (not quiet) and (it % log_every == 0):
            print(
                f"{now()} [{residual_source}] train iter={it} "
                f"loss={loss.item():.4f} cls={loss_dict['loss_cls'].item():.4f} det={loss_dict['loss_det'].item():.4f}"
            )

    return float(total_loss / max(total_n, 1))


# -----------------------------------------------------------------------------
# Args
# -----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train V2 detector with single/double/triple leak datasets")

    # data roots / cardinalities
    ap.add_argument("--single_root", type=str, required=True, help="single-leak dataset root")
    ap.add_argument("--double_root", type=str, default=None, help="double-leak dataset root")
    ap.add_argument("--triple_root", type=str, default=None, help="triple-leak dataset root")
    ap.add_argument("--train_cardinalities", type=int, nargs="+", default=[1, 2, 3], help="enabled train cardinalities, e.g. 1 2 or 1 2 3")
    ap.add_argument("--eval_cardinalities", type=int, nargs="+", default=None, help="enabled eval cardinalities; default=train_cardinalities")
    ap.add_argument("--mix_weights", type=int, nargs="+", default=[7, 3, 1], help="weights aligned with --train_cardinalities")
    ap.add_argument("--scene_budget_tol", type=float, default=0.1, help="strong soft tolerance for scene budget summaries")

    ap.add_argument("--predictor_ckpt", type=str, required=True, help="predictor ckpt used for stats and predictor residual")
    ap.add_argument("--inp_path", type=str, required=True, help="EPANET inp path")
    ap.add_argument("--out_dir", type=str, default="results/L-TOWN-A")
    ap.add_argument("--residual_sources", type=str, nargs="+", default=["predictor", "oracle"], choices=["predictor", "oracle"])

    ap.add_argument("--l_pred", type=int, default=36)
    ap.add_argument("--l_det", type=int, default=36)
    ap.add_argument("--step_min", type=int, default=5)
    ap.add_argument("--q0", type=float, default=1e-6)
    ap.add_argument("--early_hours", type=float, default=6.0)

    ap.add_argument("--train_scene_count", type=int, default=12)
    ap.add_argument("--val_scene_count", type=int, default=2)
    ap.add_argument("--test_scene_count", type=int, default=2)
    ap.add_argument("--train_samples_per_scene", type=int, default=30)

    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip_warmup", type=int, default=0, help="apply gradient clipping for the first N epochs")
    ap.add_argument("--grad_clip_max_norm", type=float, default=5.0)

    # detector v2 only (latest version)
    ap.add_argument("--dt_sensor_hidden", type=int, default=128)
    ap.add_argument("--dt_pipe_hidden", type=int, default=128)
    ap.add_argument("--dt_num_heads", type=int, default=4)
    ap.add_argument("--dt_refine_layers", type=int, default=2)
    ap.add_argument("--dt_head_hidden", type=int, default=384)
    ap.add_argument("--dt_dropout", type=float, default=0.1)
    ap.add_argument("--dt_pe_dim", type=int, default=16)
    ap.add_argument("--dt_anchor_k", type=int, default=6)
    ap.add_argument("--dt_input_mode", type=str, default="residual", choices=["residual", "triple"])
    ap.add_argument("--dt_triple_channels", type=str, default="obs,pred,residual")
    ap.add_argument("--dt_triple_channel_scales", type=str, default=None)

    # detector loss (latest multileak version)
    ap.add_argument("--pipe_loss_type", type=str, default="bce", choices=["bce", "focal", "asymmetric"])
    ap.add_argument("--pipe_pos_weight", type=float, default=8.0)
    ap.add_argument("--pipe_neg_weight", type=float, default=1.0)
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--asl_gamma_pos", type=float, default=0.0)
    ap.add_argument("--asl_gamma_neg", type=float, default=4.0)
    ap.add_argument("--asl_clip", type=float, default=0.05)

    # eval metrics
    ap.add_argument("--select_metric", type=str, default="pipe_micro_f1", choices=["pipe_micro_f1", "pipe_mean_jaccard", "det_f1", "accuracy_1", "accuracy_5", "success_at_300", "ATD"])
    ap.add_argument("--topk_values", type=str, default="1,5,10,20")
    ap.add_argument("--success_radii_m", type=str, default="50,100,300")
    ap.add_argument("--dist_eval_bins_m", type=str, default="0,100,300,450")
    ap.add_argument("--pipe_threshold", type=float, default=0.5, help="threshold for simple multi-leak pipe metrics")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--eval_source", type=str, default="all", choices=["all", "early", "late"])
    ap.add_argument("--eval_stride", type=int, default=1)
    ap.add_argument("--test_source", type=str, default="all", choices=["all", "early", "late"])
    ap.add_argument("--test_stride", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--quiet", action="store_true")
    return ap


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = build_argparser().parse_args()
    if args.eval_cardinalities is None:
        args.eval_cardinalities = list(args.train_cardinalities)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    set_seed(args.seed)

    if not args.quiet:
        print(f"{now()} device={device} seed={args.seed}")
        print(f"{now()} single_root={args.single_root}")
        print(f"{now()} double_root={args.double_root}")
        print(f"{now()} triple_root={args.triple_root}")
        print(f"{now()} train_cardinalities={args.train_cardinalities} mix_weights={args.mix_weights}")

    predictor, predictor_ckpt = load_predictor(args.predictor_ckpt, device)
    sensor_ids: List[str] = list(predictor_ckpt["sensor_ids"])
    std_mean = predictor_ckpt.get("standardizer_mean", None)
    std_std = predictor_ckpt.get("standardizer_std", None)
    if std_mean is None or std_std is None:
        raise ValueError("predictor ckpt missing standardizer_mean / standardizer_std")
    stdzr = SensorStandardizer(mean=np.asarray(std_mean, dtype=np.float32), std=np.asarray(std_std, dtype=np.float32))

    scene_plan, pipe_ids_in_order, plan_debug = build_scene_plan(
        single_root=Path(args.single_root),
        double_root=Path(args.double_root) if args.double_root else None,
        triple_root=Path(args.triple_root) if args.triple_root else None,
        train_cardinalities=args.train_cardinalities,
        eval_cardinalities=args.eval_cardinalities,
        mix_weights=args.mix_weights,
        train_scene_count=args.train_scene_count,
        val_scene_count=args.val_scene_count,
        test_scene_count=args.test_scene_count,
        seed=args.seed,
    )

    if not args.quiet:
        for split_name in ("train", "val", "val_seen", "val_unseen", "test", "test_seen", "test_unseen"):
            info = _summarize_rows(scene_plan.get(split_name, []))
            print(f"{now()} split={split_name} summary={info}")

    all_scene_rows: List[Dict[str, Any]] = []
    for split_name, rows in scene_plan.items():
        if split_name not in ("train", "val", "test"): continue
        all_scene_rows.extend(rows)

    corpus = MultiLeakScenarioCorpus(
        all_scene_rows,
        sensor_ids=sensor_ids,
        pipe_ids_in_order=pipe_ids_in_order,
        standardizer=stdzr,
        step_min=args.step_min,
        early_hours=args.early_hours,
        q0=args.q0,
        use_cache=True, cache_mode="rw"
    )
    if sensor_ids != corpus.get_sensor_node_ids():
        raise ValueError("Sensor IDs do not match between predictor ckpt and dataset corpus")
    pipe_ids_in_order = corpus.get_pipe_ids_in_order()
    oracle = PipeDistanceOracle.build(args.inp_path, pipe_ids_in_order)
    oracle.ensure_pipe_matrix()

    train_scene_indices = corpus.scene_idx_from_rows(scene_plan["train"])
    val_scene_indices = corpus.scene_idx_from_rows(scene_plan["val"])
    test_scene_indices = corpus.scene_idx_from_rows(scene_plan["test"])

    train_ds = MultiLeakWindowDataset(
        corpus, train_scene_indices, train_mode=True,
        l_pred_steps=args.l_pred, l_det_steps=args.l_det,
        train_samples_per_scene=args.train_samples_per_scene,
        eval_source=args.eval_source, eval_stride=args.eval_stride,
        seed=args.seed,
    )
    val_ds = MultiLeakWindowDataset(
        corpus, val_scene_indices, train_mode=False,
        l_pred_steps=args.l_pred, l_det_steps=args.l_det,
        train_samples_per_scene=args.train_samples_per_scene,
        eval_source=args.eval_source, eval_stride=args.eval_stride,
        seed=args.seed + 1,
    )
    test_ds = MultiLeakWindowDataset(
        corpus, test_scene_indices, train_mode=False,
        l_pred_steps=args.l_pred, l_det_steps=args.l_det,
        train_samples_per_scene=args.train_samples_per_scene,
        eval_source=args.test_source, eval_stride=args.test_stride,
        seed=args.seed + 2,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    detector = LeakDetectorV2(
        inp_path=args.inp_path,
        sensor_node_ids=sensor_ids,
        pipe_ids_in_order=pipe_ids_in_order,
        sensor_hidden=args.dt_sensor_hidden,
        pipe_hidden=args.dt_pipe_hidden,
        refine_layers=args.dt_refine_layers,
        head_hidden=args.dt_head_hidden,
        dropout=args.dt_dropout,
        input_mode=args.dt_input_mode,
        triple_channels=args.dt_triple_channels,
        triple_channel_scales=args.dt_triple_channel_scales,
        num_heads=args.dt_num_heads,
        pe_dim=args.dt_pe_dim,
        anchor_k=args.dt_anchor_k,
    )
    detector.to(device)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    loss_fn = LeakDetectorLoss(
        det_weight=0.0,
        cls_weight=1.0,
        pipe_pos_weight=args.pipe_pos_weight,
        pipe_neg_weight=args.pipe_neg_weight,
        pipe_loss_type=args.pipe_loss_type,
        focal_gamma=args.focal_gamma,
        asl_gamma_pos=args.asl_gamma_pos,
        asl_gamma_neg=args.asl_gamma_neg,
        asl_clip=args.asl_clip,
    )

    topk_values = [int(x.strip()) for x in args.topk_values.split(",") if x.strip()]
    success_radii_m = [float(x.strip()) for x in args.success_radii_m.split(",") if x.strip()]
    evaluator = DetectorEvaluator(
        oracle=oracle,
        topk_values=topk_values,
        success_radii_m=success_radii_m,
        pipe_threshold=args.pipe_threshold,
        det_threshold=0.5, use_det_gate=False, topk_if_empty=0,
    )

    summary: Dict[str, Any] = {
        "args": vars(args),
        "scene_plan_debug": plan_debug,
        "scene_plan": {
            k: [f"{r['data_root']}::{r['scenario_id']}" for r in rows]
            for k, rows in scene_plan.items()
        },
        "results": {},
    }

    for residual_source in args.residual_sources:
        if not args.quiet:
            print(f"\n{now()} ===== residual_source={residual_source} =====")

        predictor_used = predictor if residual_source == "predictor" else None
        best_metric: Optional[float] = None
        best_epoch = -1
        best_path = out_dir / f"best_{residual_source}.ckpt"
        last_path = out_dir / f"last_{residual_source}.ckpt"
        epoch_logs: List[Dict[str, Any]] = []

        # Fair init across residual sources.
        set_seed(args.seed)
        detector.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
        optimizer = torch.optim.AdamW(detector.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        for epoch in range(1, args.epochs + 1):
            train_ds.resample_epoch(train_ds.seed + epoch)
            current_grad_clip = args.grad_clip_max_norm if epoch <= args.grad_clip_warmup else None

            train_loss = train_one_epoch(
                detector, train_loader, optimizer, device,
                residual_source=residual_source,
                predictor=predictor_used,
                l_pred=args.l_pred,
                l_det=args.l_det,
                loss_fn=loss_fn,
                grad_clip_max_norm=current_grad_clip,
                log_every=args.log_every,
                quiet=args.quiet,
            )
            val_metrics = evaluate_detector(
                detector, val_loader, device,
                residual_source=residual_source,
                predictor=predictor_used,
                l_pred=args.l_pred,
                l_det=args.l_det,
                evaluator=evaluator,
                loss_fn=loss_fn,
            )
            sel_v = float(val_metrics[args.select_metric])
            epoch_logs.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})
            if not args.quiet:
                print(f"{now()} [{residual_source}] VAL {evaluator.format_brief(f'epoch={epoch:03d}', val_metrics)} train_loss={train_loss:.4f} sel({args.select_metric})={sel_v:.4f}")
                print(f"{now()} [{residual_source}] VAL CARD {val_metrics['cardinality_summary']}")
                print(f"{now()} [{residual_source}] VAL SEEN {val_metrics['seen_summary']}")
                print(f"{now()} [{residual_source}] VAL PREDCARD {val_metrics['pred_card_summary']}")
            if metric_better(sel_v, best_metric, args.select_metric):
                best_metric = sel_v
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "residual_source": residual_source,
                        "model_state": detector.state_dict(),
                        "sensor_ids": sensor_ids,
                        "pipe_ids_in_order": pipe_ids_in_order,
                        "args": vars(args),
                        "best_metric": best_metric,
                        "select_metric": args.select_metric,
                    },
                    best_path,
                )

        torch.save(
            {
                "epoch": epoch_logs[-1]["epoch"] if epoch_logs else 0,
                "residual_source": residual_source,
                "model_state": detector.state_dict(),
                "sensor_ids": sensor_ids,
                "pipe_ids_in_order": pipe_ids_in_order,
                "args": vars(args),
            },
            last_path,
        )
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        detector.load_state_dict(best_ckpt["model_state"])
        test_metrics = evaluate_detector(
            detector, test_loader, device,
            residual_source=residual_source,
            predictor=predictor_used,
            l_pred=args.l_pred,
            l_det=args.l_det,
            evaluator=evaluator,
            loss_fn=loss_fn,
        )
        print(format_test_line(residual_source, test_metrics, success_radii_m, evaluator=evaluator))
        print(f"[{residual_source}] TEST CARD {test_metrics['cardinality_summary']}")
        print(f"[{residual_source}] TEST SEEN {test_metrics['seen_summary']}")
        print(f"[{residual_source}] TEST PREDCARD {test_metrics['pred_card_summary']}")

        summary["results"][residual_source] = {
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "val_history": epoch_logs,
            "test_metrics": test_metrics,
            "best_ckpt": str(best_path),
            "last_ckpt": str(last_path),
        }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if not args.quiet:
        print(f"{now()} summary saved to {summary_path}")


if __name__ == "__main__":
    main()
