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
    Evaluator for single-leak detector validation/testing.

    Expected batch fields:
      - pipe_label: (B,), single target pipe index; -1 means no localization label.
      - det_target: optional (B,), binary detection target.

    Main localization metrics:
      - leak_ar: average 1-based rank of the true pipe.
      - accuracy@K: fraction of samples whose true pipe is in Top-K predictions.
      - ATD: average pipe-distance from true pipe to Top-1 prediction.
      - Success@X: fraction of samples whose Top-1 prediction is within X meters.

    Detection metrics are computed from det_logit when available.

    Event-level severity metrics are computed in original m3/h units when outputs include
    severity_pred and the batch provides severity_flow_m3h plus severity_scale.
    """

    def __init__(
        self,
        *,
        oracle: Optional[Any] = None,
        topk_values: Sequence[int] = (1, 5, 10, 20),
        success_radii_m: Sequence[float] = (50.0, 100.0, 300.0),
        det_threshold: float = 0.5,
        pipe_ignore_index: int = -1,
        severity_bins_m3h: Sequence[float] = (0.0, 8.0, 16.0, 24.0, float("inf")),
    ) -> None:
        self.oracle = oracle
        self.topk_values = sorted(set(int(k) for k in topk_values if int(k) > 0))
        self.success_radii_m = [float(r) for r in success_radii_m]
        self.det_threshold = float(det_threshold)
        self.pipe_ignore_index = int(pipe_ignore_index)
        bins = [float(x) for x in severity_bins_m3h]
        if len(bins) < 2:
            raise ValueError("severity_bins_m3h must contain at least two boundaries")
        if any(b <= a for a, b in zip(bins[:-1], bins[1:])):
            raise ValueError(f"severity_bins_m3h must be strictly increasing, got {bins}")
        self.severity_bins_m3h = bins
        self.severity_bin_labels = [self._format_severity_bin_label(bins[i], bins[i + 1]) for i in range(len(bins) - 1)]

    @staticmethod
    def _safe_div(num: float, den: float) -> float:
        return float(num / den) if den > 0 else 0.0

    @staticmethod
    def _format_severity_bin_label(lo: float, hi: float) -> str:
        def _fmt(x: float) -> str:
            if math.isinf(x):
                return "inf"
            if float(x).is_integer():
                return str(int(x))
            return str(x).replace(".", "p")
        return f"{_fmt(lo)}_{_fmt(hi)}"

    @staticmethod
    def _f1_from_counts(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = DetectorEvaluator._safe_div(tp, tp + fp)
        r = DetectorEvaluator._safe_div(tp, tp + fn)
        f1 = DetectorEvaluator._safe_div(2.0 * p * r, p + r) if (p + r) > 0 else 0.0
        return p, r, f1

    @staticmethod
    def _loss_scalar(loss_out: Any) -> float:
        if loss_out is None:
            return 0.0
        if isinstance(loss_out, dict):
            if "loss" in loss_out:
                return float(loss_out["loss"].item())
            raise ValueError("loss_fn returned dict without key 'loss'")
        return float(loss_out.item())

    def _extract_pipe_label(self, batch: Dict[str, Any], device: torch.device, batch_size: int) -> torch.Tensor:
        if "pipe_label" not in batch:
            raise KeyError("DetectorEvaluator expects batch['pipe_label'] for single-leak evaluation")
        pipe_label = batch["pipe_label"]
        if not isinstance(pipe_label, torch.Tensor):
            pipe_label = torch.as_tensor(pipe_label)
        pipe_label = pipe_label.to(device=device, dtype=torch.long).view(-1)
        if pipe_label.numel() != batch_size:
            raise ValueError(f"pipe_label batch size mismatch: got {pipe_label.numel()}, expect {batch_size}")
        return pipe_label

    def _extract_det_target(self, batch: Dict[str, Any], device: torch.device, pipe_label: torch.Tensor) -> torch.Tensor:
        if "det_target" in batch:
            det_target = batch["det_target"]
            if not isinstance(det_target, torch.Tensor):
                det_target = torch.as_tensor(det_target)
            return det_target.to(device=device, dtype=torch.float32).view(-1)
        return (pipe_label != self.pipe_ignore_index).to(dtype=torch.float32)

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
        total_loc_samples = 0

        det_tp = det_fp = det_fn = det_tn = 0

        rank_sum = 0.0
        acck_hits = {k: 0 for k in self.topk_values}
        atd_sum = 0.0
        success_hits = {r: 0 for r in self.success_radii_m}

        severity_n = 0
        severity_abs_err_sum = 0.0
        severity_sq_err_sum = 0.0
        severity_bin_n = [0 for _ in self.severity_bin_labels]
        severity_bin_abs_err_sum = [0.0 for _ in self.severity_bin_labels]
        severity_bin_sq_err_sum = [0.0 for _ in self.severity_bin_labels]

        for batch in loader:
            model_inputs = prepare_inputs_fn(batch, device)
            outputs = detector.forward(**model_inputs)
            pipe_logits = outputs["pipe_logits"]
            B, P = pipe_logits.shape

            pipe_label = self._extract_pipe_label(batch, device, B)
            det_target = self._extract_det_target(batch, device, pipe_label)
            if det_target.numel() != B:
                raise ValueError(f"det_target batch size mismatch: got {det_target.numel()}, expect {B}")

            if loss_fn is not None:
                loss_kwargs = {"pipe_label": pipe_label, "det_target": det_target}
                if "severity_target" in batch:
                    severity_target = batch["severity_target"]
                    if not isinstance(severity_target, torch.Tensor):
                        severity_target = torch.as_tensor(severity_target)
                    loss_kwargs["severity_target"] = severity_target.to(device=device, dtype=torch.float32).view(-1)
                loss_sum += self._loss_scalar(loss_fn(outputs, **loss_kwargs)) * B

            total_samples += B

            det_logit = outputs.get("det_logit", None)
            if det_logit is not None:
                det_pred = (torch.sigmoid(det_logit).view(-1) >= self.det_threshold)
                det_true = det_target.view(-1) >= 0.5
                det_tp += int((det_pred & det_true).sum().item())
                det_fp += int((det_pred & (~det_true)).sum().item())
                det_fn += int(((~det_pred) & det_true).sum().item())
                det_tn += int(((~det_pred) & (~det_true)).sum().item())

            valid = (pipe_label != self.pipe_ignore_index) & (pipe_label >= 0) & (pipe_label < P)
            if not valid.any():
                continue

            valid_logits = pipe_logits[valid]
            valid_label = pipe_label[valid]
            order = torch.argsort(valid_logits, dim=1, descending=True)
            total_loc_samples += int(valid_label.numel())

            severity_pred = outputs.get("severity_pred", None)
            if severity_pred is not None and "severity_flow_m3h" in batch and "severity_scale" in batch:
                severity_pred = severity_pred.to(device=device, dtype=pipe_logits.dtype).view(-1)
                if severity_pred.numel() != B:
                    raise ValueError(f"severity_pred batch size mismatch: got {severity_pred.numel()}, expect {B}")

                severity_flow = batch["severity_flow_m3h"]
                if not isinstance(severity_flow, torch.Tensor):
                    severity_flow = torch.as_tensor(severity_flow)
                severity_flow = severity_flow.to(device=device, dtype=pipe_logits.dtype).view(-1)
                if severity_flow.numel() != B:
                    raise ValueError(f"severity_flow_m3h batch size mismatch: got {severity_flow.numel()}, expect {B}")

                severity_scale = batch["severity_scale"]
                if not isinstance(severity_scale, torch.Tensor):
                    severity_scale = torch.as_tensor(severity_scale)
                severity_scale = severity_scale.to(device=device, dtype=pipe_logits.dtype).view(-1)
                if severity_scale.numel() == 1:
                    severity_scale = severity_scale.expand(B)
                if severity_scale.numel() != B:
                    raise ValueError(f"severity_scale batch size mismatch: got {severity_scale.numel()}, expect {B}")

                valid_severity_pred = severity_pred[valid]
                valid_flow = severity_flow[valid]
                valid_scale = severity_scale[valid]
                pred_m3h = valid_severity_pred * valid_scale

                err = pred_m3h - valid_flow
                abs_err = err.abs()
                sq_err = err * err
                severity_n += int(valid_label.numel())
                severity_abs_err_sum += float(abs_err.sum().item())
                severity_sq_err_sum += float(sq_err.sum().item())

                for bi, (lo, hi) in enumerate(zip(self.severity_bins_m3h[:-1], self.severity_bins_m3h[1:])):
                    if math.isinf(hi):
                        bin_mask = valid_flow >= lo
                    else:
                        bin_mask = (valid_flow >= lo) & (valid_flow < hi)
                    if bin_mask.any():
                        n_bin = int(bin_mask.sum().item())
                        severity_bin_n[bi] += n_bin
                        severity_bin_abs_err_sum[bi] += float(abs_err[bin_mask].sum().item())
                        severity_bin_sq_err_sum[bi] += float(sq_err[bin_mask].sum().item())

            for i in range(valid_label.numel()):
                yi = int(valid_label[i].item())
                order_i = order[i]
                rank_1based = int((order_i == yi).nonzero(as_tuple=False).item()) + 1
                rank_sum += float(rank_1based)

                for k in self.topk_values:
                    if rank_1based <= min(k, P):
                        acck_hits[k] += 1

                if self.oracle is not None:
                    top1 = int(order_i[0].item())
                    d = float(self.oracle.pipe_distance(yi, top1))
                    atd_sum += d
                    for r in self.success_radii_m:
                        if d <= r:
                            success_hits[r] += 1

        metrics: Dict[str, Any] = {}
        metrics["num_samples"] = int(total_samples)
        metrics["num_loc_samples"] = int(total_loc_samples)
        metrics["loss"] = self._safe_div(loss_sum, total_samples) if loss_fn is not None else None

        det_p, det_r, det_f1 = self._f1_from_counts(det_tp, det_fp, det_fn)
        metrics["det_precision"] = det_p
        metrics["det_recall"] = det_r
        metrics["det_f1"] = det_f1
        metrics["det_accuracy"] = self._safe_div(det_tp + det_tn, det_tp + det_fp + det_fn + det_tn)

        metrics["leak_ar"] = self._safe_div(rank_sum, total_loc_samples) if total_loc_samples > 0 else float("nan")
        for k in self.topk_values:
            metrics[f"accuracy_{k}"] = self._safe_div(acck_hits[k], total_loc_samples) if total_loc_samples > 0 else float("nan")

        if self.oracle is not None and total_loc_samples > 0:
            metrics["ATD"] = self._safe_div(atd_sum, total_loc_samples)
            for r in self.success_radii_m:
                metrics[f"success_at_{int(r)}"] = self._safe_div(success_hits[r], total_loc_samples)
        else:
            metrics["ATD"] = float("nan")
            for r in self.success_radii_m:
                metrics[f"success_at_{int(r)}"] = float("nan")

        metrics["num_severity_samples"] = int(severity_n)
        if severity_n > 0:
            metrics["severity_mae_m3h"] = self._safe_div(severity_abs_err_sum, severity_n)
            metrics["severity_rmse_m3h"] = math.sqrt(self._safe_div(severity_sq_err_sum, severity_n))
        else:
            metrics["severity_mae_m3h"] = float("nan")
            metrics["severity_rmse_m3h"] = float("nan")

        severity_bins: Dict[str, Dict[str, float]] = {}
        for label, n_bin, abs_sum, sq_sum in zip(
            self.severity_bin_labels,
            severity_bin_n,
            severity_bin_abs_err_sum,
            severity_bin_sq_err_sum,
        ):
            mae = self._safe_div(abs_sum, n_bin) if n_bin > 0 else float("nan")
            rmse = math.sqrt(self._safe_div(sq_sum, n_bin)) if n_bin > 0 else float("nan")
            severity_bins[label] = {"n": int(n_bin), "mae_m3h": mae, "rmse_m3h": rmse}
            metrics[f"severity_n_bin_{label}"] = int(n_bin)
            metrics[f"severity_mae_m3h_bin_{label}"] = mae
            metrics[f"severity_rmse_m3h_bin_{label}"] = rmse
        metrics["severity_bins"] = severity_bins

        return metrics

    def format_brief(self, tag: str, metrics: Dict[str, Any]) -> str:
        parts = [f"{tag}:"]
        if metrics.get("loss") is not None:
            parts.append(f"loss={metrics.get('loss', float('nan')):.4f}")
        parts.append(f"AR={metrics.get('leak_ar', float('nan')):.4f}")
        for k in self.topk_values:
            parts.append(f"accuracy_{k}={metrics.get(f'accuracy_{k}', float('nan')):.4f}")
        parts.append(f"ATD={metrics.get('ATD', float('nan')):.4f}")
        for r in self.success_radii_m:
            key = f"success_at_{int(r)}"
            parts.append(f"{key}={metrics.get(key, float('nan')):.4f}")
        if "severity_mae_m3h" in metrics:
            parts.append(f"sev_mae={metrics.get('severity_mae_m3h', float('nan')):.3f}")
            parts.append(f"sev_rmse={metrics.get('severity_rmse_m3h', float('nan')):.3f}")
        parts.append(f"det_f1={metrics.get('det_f1', float('nan')):.4f}")
        parts.append(f"det_precision={metrics.get('det_precision', float('nan')):.4f}")
        parts.append(f"det_recall={metrics.get('det_recall', float('nan')):.4f}")
        parts.append(f"det_n={int(metrics.get('num_samples', 0)) - int(metrics.get('num_loc_samples', 0))}")
        parts.append(f"loc_n={int(metrics.get('num_loc_samples', 0))}")
        line = " ".join(parts)

        bins = metrics.get("severity_bins")
        if isinstance(bins, dict) and len(bins) > 0:
            bin_parts = []
            for label in self.severity_bin_labels:
                item = bins.get(label, {})
                n = int(item.get("n", 0))
                mae = float(item.get("mae_m3h", float("nan")))
                if n > 0:
                    bin_parts.append(f"{label}:mae={mae:.3f},n={n}")
                else:
                    bin_parts.append(f"{label}:n=0")
            line = line + "\n" + f"{tag} severity_bins: " + " | ".join(bin_parts)
        return line