from __future__ import annotations
import re
import math
import heapq
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Callable
import numpy as np
import torch
import torch.nn as nn



def _dijkstra(adj: List[List[Tuple[int, float]]], start: int) -> np.ndarray:
    """Single-source shortest paths on a sparse graph (non-negative weights)."""
    n = len(adj)
    dist = np.full(n, np.inf, dtype=np.float64)
    dist[start] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + float(w)
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (float(nd), v))
    return dist.astype(np.float32, copy=False)


def _parse_epanet_inp(inp_path: str | Path) -> Dict[str, List[str]]:
    """
    Parse an EPANET .inp file into sections -> lines.

    - Strips comments after ';'
    - Keeps token lines (not split), one per list item.
    """
    _SECTION_RE = re.compile(r"^\s*\[(.+?)\]\s*$")

    inp_path = Path(inp_path)
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    with inp_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            m = _SECTION_RE.match(line)
            if m:
                current = m.group(1).strip().upper()
                sections.setdefault(current, [])
                continue

            if current is None:
                continue

            if ";" in line:
                line = line.split(";", 1)[0].strip()
            if not line:
                continue

            sections[current].append(line)

    return sections


def _parse_links_with_length(inp_path: str | Path, eps: float) -> Dict[str, Tuple[str, str, float, str]]:
    """Return: link_id -> (node1, node2, length_m, kind), where 'kind' in {'PIPES','PUMPS','VALVES'}"""
    sections = _parse_epanet_inp(inp_path)
    out = {}

    # PIPES: ID Node1 Node2 Length ...
    for line in sections.get("PIPES", []):
        toks = line.split()
        if len(toks) < 4: 
            continue
        lid, n1, n2 = toks[0], toks[1], toks[2]
        try:
            length = float(toks[3])
        except Exception:
            length = 1.0
        out[lid] = (n1, n2, length, "PIPES")

    # PUMPS: ID Node1 Node2 ...
    for line in sections.get("PUMPS", []):
        toks = line.split()
        if len(toks) < 3:
            continue
        lid, n1, n2 = toks[0], toks[1], toks[2]
        out[lid] = (n1, n2, float(eps), "PUMPS")

    # VALVES: ID Node1 Node2 ...
    for line in sections.get("VALVES", []):
        toks = line.split()
        if len(toks) < 3:
            continue
        lid, n1, n2 = toks[0], toks[1], toks[2]
        out[lid] = (n1, n2, float(eps), "VALVES")

    return out


@dataclass
class PipeDistanceOracle:
    """Precomputes distances needed for ATD/Success@X/Accuracy_i under a pipe-class setting."""
    inp_path: str
    pipe_ids_in_order: List[str]

    node_names: List[str]
    node_to_idx: Dict[str, int]
    pipe_ends: np.ndarray
    pipe_len: np.ndarray
    node_adj: List[List[Tuple[int, float]]]
    node_dist_cache: Dict[int, np.ndarray]
    pipe_dist: Optional[np.ndarray]
    pipe_rank: Optional[np.ndarray]

    @staticmethod
    def build(inp_path: str | Path, pipe_ids_in_order: Sequence[str], eps: float = 0.1) -> "PipeDistanceOracle":
        inp_path = str(inp_path)
        pipe_ids = list(pipe_ids_in_order)

        links_all = _parse_links_with_length(inp_path, eps)
        if not links_all:
            raise ValueError("No links parsed from inp; cannot compute distance metrics.")
        
        node_set = set()
        for _, (n1, n2, _, _) in links_all.items():
            node_set.add(n1)
            node_set.add(n2)
        node_names = sorted(node_set)
        node_to_idx = {n: i for i, n in enumerate(node_names)}

        adj: List[List[Tuple[int, float]]] = [[] for _ in range(len(node_names))]
        for _, (n1, n2, length_m, _) in links_all.items():
            u = node_to_idx[n1]
            v = node_to_idx[n2]
            w = float(length_m) if (length_m is not None and not math.isnan(length_m)) else 1.0
            adj[u].append((v, w))
            adj[v].append((u, w))

        P = len(pipe_ids)
        pipe_ends = np.zeros((P, 2), dtype=np.int32)
        pipe_len = np.zeros((P,), dtype=np.float32)
        for i, pid in enumerate(pipe_ids):
            if pid not in links_all:
                raise ValueError(f"pipe_id '{pid}' not found in inp [PIPES]/[PUMPS]/[VALVES].")
            n1, n2, length_m, _ = links_all[pid]
            pipe_ends[i, 0] = node_to_idx[n1]
            pipe_ends[i, 1] = node_to_idx[n2]
            pipe_len[i] = float(length_m) if (length_m is not None and not math.isnan(length_m)) else 1.0

        return PipeDistanceOracle(
            inp_path=inp_path,
            pipe_ids_in_order=pipe_ids,
            node_names=node_names,
            node_to_idx=node_to_idx,
            pipe_ends=pipe_ends,
            pipe_len=pipe_len,
            node_adj=adj,
            node_dist_cache={},
            pipe_dist=None,
            pipe_rank=None,
        )

    def _node_dists(self, start: int) -> np.ndarray:
        if start not in self.node_dist_cache:
            self.node_dist_cache[start] = _dijkstra(self.node_adj, start)
        return self.node_dist_cache[start]

    def pipe_distance(self, p: int, q: int) -> float:
        """Distance between pipe p and q (midpoint approximation)."""
        if p == q:
            return 0.0
        up, vp = int(self.pipe_ends[p, 0]), int(self.pipe_ends[p, 1])
        uq, vq = int(self.pipe_ends[q, 0]), int(self.pipe_ends[q, 1])

        d_up = self._node_dists(up)
        d_vp = self._node_dists(vp)
        dmin = min(float(d_up[uq]), float(d_up[vq]), float(d_vp[uq]), float(d_vp[vq]))
        return dmin + 0.5 * float(self.pipe_len[p]) + 0.5 * float(self.pipe_len[q])

    def ensure_pipe_matrix(self) -> None:
        if self.pipe_dist is not None and self.pipe_rank is not None:
            return

        P = len(self.pipe_ids_in_order)
        ends = self.pipe_ends
        L = self.pipe_len

        unique_starts = np.unique(ends.reshape(-1))
        for s in unique_starts.tolist():
            _ = self._node_dists(int(s))

        dist_mat = np.zeros((P, P), dtype=np.float32)
        u_list = ends[:, 0].astype(np.int32)
        v_list = ends[:, 1].astype(np.int32)

        for p in range(P):
            up, vp = int(ends[p, 0]), int(ends[p, 1])
            d_up = self.node_dist_cache[up]
            d_vp = self.node_dist_cache[vp]

            dmin = np.minimum.reduce([
                d_up[u_list],
                d_up[v_list],
                d_vp[u_list],
                d_vp[v_list],
            ]).astype(np.float32)

            dist_mat[p, :] = dmin + 0.5 * L[p] + 0.5 * L
            dist_mat[p, p] = 0.0

        self.pipe_dist = dist_mat
        self.pipe_rank = np.argsort(dist_mat, axis=1).astype(np.int32)


class DetectorEvaluator:
    """
    Unified evaluator for single-leak and multi-leak detector validation/testing.
    Main localization metrics are generalized from the single-leak case:
      - AR: average true-pipe rank over the true leak set
      - Accuracy@K: coverage of the true leak set by Top-K predictions
      - ATD: average distance from each true leak pipe to Top-1 prediction
      - Success@X: fraction of true leak pipes within X meters of Top-1 prediction
    These definitions reduce to the original single-leak metrics when |G| = 1.

    Auxiliary diagnostics:
      - pipe_micro_f1
      - card_mae
      - grouped summaries by cardinality / seen-status
      - predicted-cardinality histograms
    """

    def __init__(
        self,
        *,
        oracle: Optional[Any] = None,
        topk_values: Sequence[int] = (1, 5, 10, 20),
        success_radii_m: Sequence[float] = (50.0, 100.0, 300.0),
        pipe_threshold: float = 0.5,
        det_threshold: float = 0.5,
        use_det_gate: bool = True,
        topk_if_empty: int = 0,
    ) -> None:
        self.oracle = oracle
        self.topk_values = sorted(set(int(k) for k in topk_values if int(k) > 0))
        self.success_radii_m = [float(r) for r in success_radii_m]
        self.pipe_threshold = float(pipe_threshold)
        self.det_threshold = float(det_threshold)
        self.use_det_gate = bool(use_det_gate)
        self.topk_if_empty = int(topk_if_empty)
        if self.topk_if_empty < 0:
            raise ValueError("topk_if_empty must be >= 0")

    @staticmethod
    def _safe_div(num: float, den: float) -> float:
        return float(num / den) if den > 0 else 0.0

    @staticmethod
    def _f1_from_counts(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = DetectorEvaluator._safe_div(tp, tp + fp)
        r = DetectorEvaluator._safe_div(tp, tp + fn)
        f1 = DetectorEvaluator._safe_div(2.0 * p * r, p + r) if (p + r) > 0 else 0.0
        return p, r, f1

    @staticmethod
    def _to_multilabel_target(pipe_logits: torch.Tensor, pipe_target: torch.Tensor) -> torch.Tensor:
        B, P = pipe_logits.shape
        if pipe_target.ndim == 2:
            if pipe_target.shape != pipe_logits.shape:
                raise ValueError(
                    f"pipe_target shape mismatch: expect {tuple(pipe_logits.shape)}, got {tuple(pipe_target.shape)}"
                )
            return pipe_target.float()
        if pipe_target.ndim == 1:
            if pipe_target.numel() != B:
                raise ValueError("Batch size mismatch between pipe_logits and pipe_target")
            target = pipe_logits.new_zeros((B, P))
            valid = (pipe_target >= 0) & (pipe_target < P)
            if valid.any():
                idx = pipe_target[valid].long()
                target[valid, idx] = 1.0
            return target
        raise ValueError(f"Unsupported pipe_target shape={tuple(pipe_target.shape)}")

    @staticmethod
    def _extract_split_values(batch: Dict[str, Any], B: int) -> List[str]:
        if "seen_status" in batch:
            raw = batch["seen_status"]
        else:
            raw = batch.get("split", None)
        if raw is None:
            return ["unknown"] * B
        if isinstance(raw, (list, tuple)):
            vals = [str(x) for x in raw]
            if len(vals) != B:
                return [str(vals[0])] * B if len(vals) == 1 else ["unknown"] * B
            return vals
        if isinstance(raw, torch.Tensor):
            if raw.ndim == 0:
                return [str(raw.item())] * B
            return [str(x.item()) for x in raw.view(-1)]
        return [str(raw)] * B

    @staticmethod
    def _seen_group(split_value: str) -> str:
        s = str(split_value).lower()
        if "unseen" in s:
            return "unseen"
        if "seen" in s:
            return "seen"
        if s in {"train", "val", "test"}:
            return "base"
        return "unknown"

    def _predict_mask(self, outputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pipe_logits = outputs["pipe_logits"]
        pipe_prob = torch.sigmoid(pipe_logits)
        pred_mask = pipe_prob >= self.pipe_threshold

        det_prob = None
        det_pred = None
        if outputs.get("det_logit", None) is not None:
            det_prob = torch.sigmoid(outputs["det_logit"])
            det_pred = det_prob >= self.det_threshold
            if self.use_det_gate:
                pred_mask = pred_mask & det_pred[:, None]

        if self.topk_if_empty > 0:
            empty = pred_mask.sum(dim=1) == 0
            if empty.any():
                k = min(self.topk_if_empty, pipe_logits.size(1))
                topk_idx = torch.topk(pipe_logits[empty], k=k, dim=1).indices
                fill = pred_mask[empty].clone()
                fill.scatter_(1, topk_idx, True)
                if det_pred is not None and self.use_det_gate:
                    active_rows = det_pred[empty]
                    if active_rows.any():
                        fill = fill & active_rows[:, None]
                    else:
                        fill.zero_()
                pred_mask[empty] = fill

        if det_prob is None:
            det_prob = pipe_logits.new_zeros((pipe_logits.size(0),))
            det_pred = (pred_mask.sum(dim=1) > 0)
        return pipe_prob, pred_mask, det_pred

    @staticmethod
    def _loss_scalar(loss_out: Any) -> float:
        if loss_out is None:
            return 0.0
        if isinstance(loss_out, dict):
            if "loss" in loss_out:
                return float(loss_out["loss"].item())
            raise ValueError("loss_fn returned dict without key 'loss'")
        return float(loss_out.item())

    @torch.no_grad()
    def evaluate(
        self,
        detector: nn.Module,
        loader: Iterable[Dict[str, Any]],
        device: torch.device,
        *,
        prepare_inputs_fn: Callable[[Dict[str, Any], torch.device], Dict[str, torch.Tensor]],
        loss_fn: Optional[nn.Module] = None,
    ) -> Dict[str, Any]:
        detector.eval()

        loss_sum = 0.0
        total_samples = 0

        # overall detection counts
        det_tp = det_fp = det_fn = 0

        # auxiliary multilabel counts
        pipe_tp = pipe_fp = pipe_fn = 0
        exact_match_hits = 0
        jaccard_sum = 0.0
        card_abs_err_sum = 0.0

        # main unified localization metrics over true leak set G
        total_true_pipes = 0
        rank_sum = 0.0
        acck_hits = {k: 0 for k in self.topk_values}
        atd_sum = 0.0
        success_hits = {r: 0 for r in self.success_radii_m}

        # grouped diagnostics
        card_groups: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        seen_groups: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        true_card_hist: Dict[int, int] = defaultdict(int)
        pred_card_hist: Dict[int, int] = defaultdict(int)
        pred_card_sum_by_true: Dict[int, float] = defaultdict(float)
        pred_card_n_by_true: Dict[int, int] = defaultdict(int)
        single_n = 0

        for batch in loader:
            model_inputs = prepare_inputs_fn(batch, device)
            outputs = detector.forward(**model_inputs)
            pipe_logits = outputs["pipe_logits"]

            pipe_target = batch["pipe_target"]
            if not isinstance(pipe_target, torch.Tensor):
                pipe_target = torch.as_tensor(pipe_target)
            pipe_target = self._to_multilabel_target(pipe_logits, pipe_target.to(device))
            true_mask = pipe_target > 0.5

            if loss_fn is not None:
                det_target = batch.get("det_target", None)
                if det_target is not None and not isinstance(det_target, torch.Tensor):
                    det_target = torch.as_tensor(det_target)
                if det_target is not None:
                    det_target = det_target.to(device)
                loss_sum += self._loss_scalar(loss_fn(outputs, pipe_target=pipe_target, det_target=det_target)) * int(pipe_logits.size(0))

            _, pred_mask, det_pred = self._predict_mask(outputs)
            true_card = true_mask.sum(dim=1)
            pred_card = pred_mask.sum(dim=1)

            # detection counts
            if "det_target" in batch:
                det_target = batch["det_target"]
                if not isinstance(det_target, torch.Tensor):
                    det_target = torch.as_tensor(det_target)
                det_target = det_target.to(device).bool()
            else:
                det_target = true_card > 0
            det_tp += int((det_pred & det_target).sum().item())
            det_fp += int((det_pred & (~det_target)).sum().item())
            det_fn += int(((~det_pred) & det_target).sum().item())

            # auxiliary multilabel metrics
            pipe_tp += int((pred_mask & true_mask).sum().item())
            pipe_fp += int((pred_mask & (~true_mask)).sum().item())
            pipe_fn += int(((~pred_mask) & true_mask).sum().item())
            exact_match_hits += int((pred_mask == true_mask).all(dim=1).sum().item())
            inter = (pred_mask & true_mask).sum(dim=1).to(torch.float32)
            union = (pred_mask | true_mask).sum(dim=1).to(torch.float32)
            jacc = torch.where(union > 0, inter / union, torch.ones_like(union))
            jaccard_sum += float(jacc.sum().item())
            card_abs_err_sum += float((pred_card.to(torch.float32) - true_card.to(torch.float32)).abs().sum().item())

            total_samples += int(pipe_logits.size(0))
            split_values = self._extract_split_values(batch, int(pipe_logits.size(0)))

            pipe_logits_cpu = pipe_logits.detach().cpu()
            true_mask_cpu = true_mask.cpu().numpy().astype(bool)
            pred_mask_cpu = pred_mask.cpu().numpy().astype(bool)
            true_card_cpu = true_card.cpu().numpy().astype(np.int64)
            pred_card_cpu = pred_card.cpu().numpy().astype(np.int64)

            for i in range(pipe_logits.size(0)):
                tc = int(true_card_cpu[i])
                pc = int(pred_card_cpu[i])
                if tc == 1:
                    single_n += 1
                seen_key = self._seen_group(split_values[i])
                true_card_hist[tc] += 1
                pred_card_hist[pc] += 1
                pred_card_sum_by_true[tc] += float(pc)
                pred_card_n_by_true[tc] += 1

                sample_tp = int(np.logical_and(pred_mask_cpu[i], true_mask_cpu[i]).sum())
                sample_fp = int(np.logical_and(pred_mask_cpu[i], np.logical_not(true_mask_cpu[i])).sum())
                sample_fn = int(np.logical_and(np.logical_not(pred_mask_cpu[i]), true_mask_cpu[i]).sum())
                sample_inter = sample_tp
                sample_union = int(np.logical_or(pred_mask_cpu[i], true_mask_cpu[i]).sum())
                sample_jacc = 1.0 if sample_union == 0 else float(sample_inter / sample_union)
                sample_exact = 1.0 if np.array_equal(pred_mask_cpu[i], true_mask_cpu[i]) else 0.0
                sample_card_mae = float(abs(pc - tc))

                # main generalized localization metrics for this sample
                sample_rank_sum = 0.0
                sample_true_hits_by_k = {k: 0 for k in self.topk_values}
                sample_atd_sum = 0.0
                sample_success_hits = {r: 0 for r in self.success_radii_m}

                if tc > 0 and self.oracle is not None:
                    scores_i = pipe_logits_cpu[i]
                    order = torch.argsort(scores_i, descending=True)
                    order_list = order.tolist()
                    top1 = int(order_list[0])
                    topk_cache = {k: set(order_list[: min(k, len(order_list))]) for k in self.topk_values}
                    true_idx = np.flatnonzero(true_mask_cpu[i]).astype(np.int64)
                    total_true_pipes += int(true_idx.size)
                    for yi in true_idx.tolist():
                        rank_1based = int((order == int(yi)).nonzero(as_tuple=False).item()) + 1
                        rank_sum += float(rank_1based)
                        sample_rank_sum += float(rank_1based)
                        for k in self.topk_values:
                            if int(yi) in topk_cache[k]:
                                acck_hits[k] += 1
                                sample_true_hits_by_k[k] += 1
                        d = float(self.oracle.pipe_distance(int(yi), top1))
                        atd_sum += d
                        sample_atd_sum += d
                        for r in self.success_radii_m:
                            if d <= r:
                                success_hits[r] += 1
                                sample_success_hits[r] += 1
                elif tc > 0:
                    total_true_pipes += int(tc)

                for g in (card_groups[tc], seen_groups[seen_key]):
                    g["n_samples"] += 1.0
                    g["n_true_pipes"] += float(tc)
                    g["tp"] += float(sample_tp)
                    g["fp"] += float(sample_fp)
                    g["fn"] += float(sample_fn)
                    g["jacc_sum"] += sample_jacc
                    g["exact_sum"] += sample_exact
                    g["card_mae_sum"] += sample_card_mae
                    g["rank_sum"] += sample_rank_sum
                    g["atd_sum"] += sample_atd_sum
                    for k in self.topk_values:
                        g[f"acc_hits@{k}"] += float(sample_true_hits_by_k[k])
                    for r in self.success_radii_m:
                        g[f"succ_hits@{int(r)}"] += float(sample_success_hits[r])

        metrics: Dict[str, Any] = {}
        metrics["num_samples"] = int(total_samples)
        metrics["loss"] = self._safe_div(loss_sum, total_samples) if loss_fn is not None else None

        det_p, det_r, det_f1 = self._f1_from_counts(det_tp, det_fp, det_fn)
        metrics["det_precision"] = det_p
        metrics["det_recall"] = det_r
        metrics["det_f1"] = det_f1

        # main unified localization metrics
        metrics["single_n"] = int(single_n)
        metrics["leak_ar"] = self._safe_div(rank_sum, total_true_pipes) if total_true_pipes > 0 else float("nan")
        metrics["ATD"] = self._safe_div(atd_sum, total_true_pipes) if total_true_pipes > 0 else float("nan")
        for k in self.topk_values:
            metrics[f"accuracy_{k}"] = self._safe_div(acck_hits[k], total_true_pipes) if total_true_pipes > 0 else float("nan")
        for r in self.success_radii_m:
            metrics[f"success_at_{int(r)}"] = self._safe_div(success_hits[r], total_true_pipes) if total_true_pipes > 0 else float("nan")

        # auxiliary set/calibration metrics
        pipe_p, pipe_r, pipe_f1 = self._f1_from_counts(pipe_tp, pipe_fp, pipe_fn)
        metrics["pipe_micro_precision"] = pipe_p
        metrics["pipe_micro_recall"] = pipe_r
        metrics["pipe_micro_f1"] = pipe_f1
        metrics["card_mae"] = self._safe_div(card_abs_err_sum, total_samples)
        # keep compatibility fields
        metrics["pipe_exact_match"] = self._safe_div(exact_match_hits, total_samples)
        metrics["pipe_jaccard"] = self._safe_div(jaccard_sum, total_samples)

        # grouped summaries and histograms
        metrics["cardinality_groups"] = self._finalize_groups(card_groups)
        metrics["seen_groups"] = self._finalize_groups(seen_groups)
        metrics["true_card_hist"] = {int(k): int(v) for k, v in sorted(true_card_hist.items())}
        metrics["pred_card_hist"] = {int(k): int(v) for k, v in sorted(pred_card_hist.items())}
        metrics["pred_card_mean_given_true"] = {
            int(k): self._safe_div(pred_card_sum_by_true[k], pred_card_n_by_true[k])
            for k in sorted(pred_card_sum_by_true.keys())
        }

        metrics["cardinality_summary"] = self._format_cardinality_groups(metrics["cardinality_groups"])
        metrics["seen_summary"] = self._format_seen_groups(metrics["seen_groups"])
        metrics["pred_card_summary"] = self._format_pred_card(
            metrics["true_card_hist"], metrics["pred_card_hist"], metrics["pred_card_mean_given_true"]
        )
        return metrics

    def _finalize_groups(self, groups: Dict[Any, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for key, g in groups.items():
            n_samples = int(g.get("n_samples", 0.0))
            n_true = int(g.get("n_true_pipes", 0.0))
            tp = int(g.get("tp", 0.0))
            fp = int(g.get("fp", 0.0))
            fn = int(g.get("fn", 0.0))
            p, r, f1 = self._f1_from_counts(tp, fp, fn)
            item: Dict[str, float] = {
                "n": n_samples,
                "n_true": n_true,
                "leak_ar": self._safe_div(g.get("rank_sum", 0.0), n_true),
                "ATD": self._safe_div(g.get("atd_sum", 0.0), n_true),
                "pipe_micro_precision": p,
                "pipe_micro_recall": r,
                "pipe_micro_f1": f1,
                "card_mae": self._safe_div(g.get("card_mae_sum", 0.0), n_samples),
                # compatibility / diagnostics
                "pipe_jaccard": self._safe_div(g.get("jacc_sum", 0.0), n_samples),
                "pipe_exact_match": self._safe_div(g.get("exact_sum", 0.0), n_samples),
            }
            for k in self.topk_values:
                item[f"accuracy_{k}"] = self._safe_div(g.get(f"acc_hits@{k}", 0.0), n_true)
            for r_m in self.success_radii_m:
                item[f"success_at_{int(r_m)}"] = self._safe_div(g.get(f"succ_hits@{int(r_m)}", 0.0), n_true)
            out[str(key)] = item
        return out

    def _format_cardinality_groups(self, groups: Dict[str, Dict[str, float]]) -> str:
        parts: List[str] = []

        def _sort_key(k: str) -> Tuple[int, str]:
            try:
                return (0, int(k))
            except Exception:
                return (1, str(k))

        main_acc_k = 5 if 5 in self.topk_values else (self.topk_values[0] if self.topk_values else 1)
        main_succ_r = 300 if 300.0 in self.success_radii_m else (int(self.success_radii_m[-1]) if self.success_radii_m else 300)
        for key in sorted(groups.keys(), key=_sort_key):
            g = groups[key]
            parts.append(
                f"card={key} n={g['n']} ar={g['leak_ar']:.4f} acc@{main_acc_k}={g.get(f'accuracy_{main_acc_k}', float('nan')):.4f} "
                f"ATD={g['ATD']:.4f} succ@{main_succ_r}={g.get(f'success_at_{int(main_succ_r)}', float('nan')):.4f} "
                f"micro_f1={g['pipe_micro_f1']:.4f} mae={g['card_mae']:.4f}"
            )
        return " | ".join(parts)

    def _format_seen_groups(self, groups: Dict[str, Dict[str, float]]) -> str:
        order = ["seen", "unseen", "base", "unknown"]
        keys = [k for k in order if k in groups] + [k for k in groups.keys() if k not in order]
        parts: List[str] = []
        main_acc_k = 5 if 5 in self.topk_values else (self.topk_values[0] if self.topk_values else 1)
        main_succ_r = 300 if 300.0 in self.success_radii_m else (int(self.success_radii_m[-1]) if self.success_radii_m else 300)
        for key in keys:
            g = groups[key]
            parts.append(
                f"{key} n={g['n']} ar={g['leak_ar']:.4f} acc@{main_acc_k}={g.get(f'accuracy_{main_acc_k}', float('nan')):.4f} "
                f"ATD={g['ATD']:.4f} succ@{main_succ_r}={g.get(f'success_at_{int(main_succ_r)}', float('nan')):.4f} "
                f"micro_f1={g['pipe_micro_f1']:.4f} mae={g['card_mae']:.4f}"
            )
        return " | ".join(parts)

    def _format_pred_card(
        self,
        true_hist: Dict[int, int],
        pred_hist: Dict[int, int],
        mean_given_true: Dict[int, float],
    ) -> str:
        true_txt = ", ".join([f"{k}:{v}" for k, v in sorted(true_hist.items())])
        pred_txt = ", ".join([f"{k}:{v}" for k, v in sorted(pred_hist.items())])
        cond_txt = ", ".join([f"true={k}->pred_mean={v:.3f}" for k, v in sorted(mean_given_true.items())])
        return f"true_hist[{true_txt}] pred_hist[{pred_txt}] pred_mean_given_true[{cond_txt}]"

    def format_brief(self, tag: str, metrics: Dict[str, Any]) -> str:
        parts = [f"{tag}:"]
        parts.append(f"AR={metrics.get('leak_ar', float('nan')):.4f}")
        for k in self.topk_values:
            parts.append(f"accuracy_{k}={metrics.get(f'accuracy_{k}', float('nan')):.4f}")
        parts.append(f"ATD={metrics.get('ATD', float('nan')):.4f}")
        for r in self.success_radii_m:
            key = f"success_at_{int(r)}"
            parts.append(f"{key}={metrics.get(key, float('nan')):.4f}")
        parts.append(f"pipe_micro_f1={metrics.get('pipe_micro_f1', float('nan')):.4f}")
        parts.append(f"card_mae={metrics.get('card_mae', float('nan')):.4f}")
        if "det_f1" in metrics:
            parts.append(f"det_f1={metrics.get('det_f1', float('nan')):.4f}")
        if "single_n" in metrics:
            parts.append(f"single_n={int(metrics.get('single_n', 0))}")
        return " ".join(parts)