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
    Unified raw-ranking evaluator for pipe-supervised leak detector validation/testing.

    Required model outputs:
      - pipe_logits: (B, P)

    Optional model outputs:
      - det_logit: (B,), detection/eventness logit.
      - severity_pred: (B,), severity prediction in normalized units.
      - region_logits: (B, R), auxiliary region-classification logits.

    Expected batch fields:
      - pipe_label: (B,), single target pipe index; pipe_ignore_index means no localization label.
      - det_target or event_target: optional (B,), binary detection target.
      - severity_flow_m3h and severity_scale: optional, for severity metrics in original units.
      - severity_target: optional, passed to loss_fn.
      - region_label: optional, region index for leak samples; region_ignore_index for ignored samples.

    Optional grouped evaluation:
      - pass pipe_label_to_area as a sequence indexed by pipe label to aggregate localization/severity
        metrics by Area in the same forward pass. This replaces external AreaFilteredLoader wrappers.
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
        region_names: Optional[Sequence[str]] = None,
        region_topk_values: Sequence[int] = (1, 2),
        region_ignore_index: int = -1,
        pipe_label_to_area: Optional[Sequence[Optional[str]]] = None,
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

        self.region_names = [str(x) for x in region_names] if region_names is not None else []
        if len(set(self.region_names)) != len(self.region_names):
            raise ValueError(f"region_names contains duplicates: {self.region_names}")
        self.region_topk_values = sorted(set(int(k) for k in region_topk_values if int(k) > 0))
        self.region_ignore_index = int(region_ignore_index)

        if pipe_label_to_area is None:
            self.pipe_label_to_area = None
        else:
            self.pipe_label_to_area = [None if x is None else str(x) for x in pipe_label_to_area]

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
            raise KeyError("DetectorEvaluator expects batch['pipe_label']")
        pipe_label = batch["pipe_label"]
        if not isinstance(pipe_label, torch.Tensor):
            pipe_label = torch.as_tensor(pipe_label)
        pipe_label = pipe_label.to(device=device, dtype=torch.long).view(-1)
        if pipe_label.numel() != batch_size:
            raise ValueError(f"pipe_label batch size mismatch: got {pipe_label.numel()}, expect {batch_size}")
        return pipe_label

    def _extract_det_target(self, batch: Dict[str, Any], device: torch.device, pipe_label: torch.Tensor) -> torch.Tensor:
        key = "det_target" if "det_target" in batch else ("event_target" if "event_target" in batch else None)
        if key is not None:
            det_target = batch[key]
            if not isinstance(det_target, torch.Tensor):
                det_target = torch.as_tensor(det_target)
            return det_target.to(device=device, dtype=torch.float32).view(-1)
        return (pipe_label != self.pipe_ignore_index).to(device=device, dtype=torch.float32)

    def _extract_region_label(
        self,
        batch: Dict[str, Any],
        device: torch.device,
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        if "region_label" not in batch:
            return None
        region_label = batch["region_label"]
        if not isinstance(region_label, torch.Tensor):
            region_label = torch.as_tensor(region_label)
        region_label = region_label.to(device=device, dtype=torch.long).view(-1)
        if region_label.numel() != batch_size:
            raise ValueError(f"region_label batch size mismatch: got {region_label.numel()}, expect {batch_size}")
        return region_label

    def _new_loc_accumulator(self) -> Dict[str, Any]:
        return {
            "n": 0,
            "rank_sum": 0.0,
            "acck_hits": {k: 0 for k in self.topk_values},
            "atd_sum": 0.0,
            "success_hits": {r: 0 for r in self.success_radii_m},
            "severity_n": 0,
            "severity_abs_err_sum": 0.0,
            "severity_sq_err_sum": 0.0,
            "severity_bin_n": [0 for _ in self.severity_bin_labels],
            "severity_bin_abs_err_sum": [0.0 for _ in self.severity_bin_labels],
            "severity_bin_sq_err_sum": [0.0 for _ in self.severity_bin_labels],
            "det_pos_pred": 0,
        }

    def _finalize_loc_accumulator(self, acc: Dict[str, Any], *, include_bins: bool = True) -> Dict[str, Any]:
        n = int(acc["n"])
        out: Dict[str, Any] = {"num_loc_samples": n}
        out["leak_ar"] = self._safe_div(acc["rank_sum"], n) if n > 0 else float("nan")
        for k in self.topk_values:
            out[f"accuracy_{k}"] = self._safe_div(acc["acck_hits"][k], n) if n > 0 else float("nan")
        if self.oracle is not None and n > 0:
            out["ATD"] = self._safe_div(acc["atd_sum"], n)
            for r in self.success_radii_m:
                out[f"success_at_{int(r)}"] = self._safe_div(acc["success_hits"][r], n)
        else:
            out["ATD"] = float("nan")
            for r in self.success_radii_m:
                out[f"success_at_{int(r)}"] = float("nan")
        out["det_positive_rate_on_loc"] = self._safe_div(acc.get("det_pos_pred", 0), n) if n > 0 else float("nan")

        severity_n = int(acc["severity_n"])
        out["num_severity_samples"] = severity_n
        if severity_n > 0:
            out["severity_mae_m3h"] = self._safe_div(acc["severity_abs_err_sum"], severity_n)
            out["severity_rmse_m3h"] = math.sqrt(self._safe_div(acc["severity_sq_err_sum"], severity_n))
        else:
            out["severity_mae_m3h"] = float("nan")
            out["severity_rmse_m3h"] = float("nan")

        if include_bins:
            severity_bins: Dict[str, Dict[str, float]] = {}
            for label, n_bin, abs_sum, sq_sum in zip(
                self.severity_bin_labels,
                acc["severity_bin_n"],
                acc["severity_bin_abs_err_sum"],
                acc["severity_bin_sq_err_sum"],
            ):
                mae = self._safe_div(abs_sum, n_bin) if n_bin > 0 else float("nan")
                rmse = math.sqrt(self._safe_div(sq_sum, n_bin)) if n_bin > 0 else float("nan")
                severity_bins[label] = {"n": int(n_bin), "mae_m3h": mae, "rmse_m3h": rmse}
                out[f"severity_n_bin_{label}"] = int(n_bin)
                out[f"severity_mae_m3h_bin_{label}"] = mae
                out[f"severity_rmse_m3h_bin_{label}"] = rmse
            out["severity_bins"] = severity_bins
        return out

    def _accumulate_one_loc(
        self,
        acc: Dict[str, Any],
        *,
        yi: int,
        order_i: torch.Tensor,
        det_pred_i: Optional[bool] = None,
        severity_pred_m3h: Optional[float] = None,
        severity_true_m3h: Optional[float] = None,
    ) -> None:
        rank_1based = int((order_i == yi).nonzero(as_tuple=False).item()) + 1
        acc["n"] += 1
        acc["rank_sum"] += float(rank_1based)
        if det_pred_i is not None and bool(det_pred_i):
            acc["det_pos_pred"] += 1
        for k in self.topk_values:
            if rank_1based <= min(k, int(order_i.numel())):
                acc["acck_hits"][k] += 1
        if self.oracle is not None:
            top1 = int(order_i[0].item())
            d = float(self.oracle.pipe_distance(yi, top1))
            acc["atd_sum"] += d
            for r in self.success_radii_m:
                if d <= r:
                    acc["success_hits"][r] += 1
        if severity_pred_m3h is not None and severity_true_m3h is not None:
            err = float(severity_pred_m3h) - float(severity_true_m3h)
            abs_err = abs(err)
            sq_err = err * err
            acc["severity_n"] += 1
            acc["severity_abs_err_sum"] += abs_err
            acc["severity_sq_err_sum"] += sq_err
            flow = float(severity_true_m3h)
            for bi, (lo, hi) in enumerate(zip(self.severity_bins_m3h[:-1], self.severity_bins_m3h[1:])):
                if (flow >= lo) and (math.isinf(hi) or flow < hi):
                    acc["severity_bin_n"][bi] += 1
                    acc["severity_bin_abs_err_sum"][bi] += abs_err
                    acc["severity_bin_sq_err_sum"][bi] += sq_err
                    break

    def _update_region_accumulator(
        self,
        region_state: Dict[str, Any],
        region_logits: torch.Tensor,
        region_label: torch.Tensor,
        valid_region: torch.Tensor,
    ) -> None:
        if not valid_region.any():
            return
        valid_logits = region_logits[valid_region]
        valid_labels = region_label[valid_region]
        R = region_logits.size(1)
        if (valid_labels < 0).any() or (valid_labels >= R).any():
            raise ValueError(
                f"region_label index out of range for num_regions={R}: "
                f"min={int(valid_labels.min())}, max={int(valid_labels.max())}"
            )
        if region_state["confusion"] is None:
            region_state["confusion"] = np.zeros((R, R), dtype=np.int64)
            region_state["true_count"] = np.zeros((R,), dtype=np.int64)
        order = torch.argsort(valid_logits, dim=1, descending=True)
        pred_top1 = order[:, 0]
        n_valid = int(valid_labels.numel())
        region_state["n"] += n_valid
        region_state["correct_top1"] += int((pred_top1 == valid_labels).sum().item())
        for k in self.region_topk_values:
            kk = min(int(k), R)
            hit = (order[:, :kk] == valid_labels.view(-1, 1)).any(dim=1)
            region_state["topk_hits"][k] += int(hit.sum().item())
        labels_cpu = valid_labels.detach().cpu().numpy().astype(np.int64)
        pred_cpu = pred_top1.detach().cpu().numpy().astype(np.int64)
        confusion = region_state["confusion"]
        true_count = region_state["true_count"]
        for y, p in zip(labels_cpu.tolist(), pred_cpu.tolist()):
            confusion[y, p] += 1
            true_count[y] += 1

    def _finalize_region_metrics(self, region_state: Dict[str, Any]) -> Dict[str, Any]:
        total_region_samples = int(region_state["n"])
        out: Dict[str, Any] = {"num_region_samples": total_region_samples}
        out["region_accuracy"] = (
            self._safe_div(region_state["correct_top1"], total_region_samples)
            if total_region_samples > 0 else float("nan")
        )
        for k in self.region_topk_values:
            key = f"region_top{k}_accuracy"
            out[key] = self._safe_div(region_state["topk_hits"][k], total_region_samples) if total_region_samples > 0 else float("nan")
        if 2 in self.region_topk_values and "region_top2_accuracy" in out:
            out["region_top2_accuracy"] = out["region_top2_accuracy"]

        confusion = region_state["confusion"]
        true_count = region_state["true_count"]
        if confusion is None:
            confusion = np.zeros((0, 0), dtype=np.int64)
            true_count = np.zeros((0,), dtype=np.int64)

        R = confusion.shape[0]
        names = self.region_names if self.region_names else [f"region_{i}" for i in range(R)]
        per_region: Dict[str, Dict[str, float]] = {}
        recalls: List[float] = []
        for i in range(R):
            n_i = int(true_count[i])
            correct_i = int(confusion[i, i])
            recall_i = self._safe_div(correct_i, n_i) if n_i > 0 else float("nan")
            if n_i > 0:
                recalls.append(recall_i)
            name = names[i] if i < len(names) else f"region_{i}"
            per_region[name] = {"n": n_i, "recall": float(recall_i), "correct": correct_i}
            out[f"region_n_{name}"] = n_i
            out[f"region_recall_{name}"] = float(recall_i)
        out["region_macro_recall"] = float(np.mean(recalls)) if recalls else float("nan")
        out["region_confusion_matrix"] = confusion.astype(int).tolist()
        out["region_names"] = names
        out["per_region"] = per_region
        return out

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
        det_tp = det_fp = det_fn = det_tn = 0

        loc_global = self._new_loc_accumulator()
        area_accs: Dict[str, Dict[str, Any]] = {}

        region_state: Dict[str, Any] = {
            "n": 0,
            "correct_top1": 0,
            "topk_hits": {k: 0 for k in self.region_topk_values},
            "confusion": None,
            "true_count": None,
        }

        for batch in loader:
            model_inputs = prepare_inputs_fn(batch, device)
            outputs = detector.forward(**model_inputs)
            if "pipe_logits" not in outputs:
                raise KeyError("DetectorEvaluator expects outputs['pipe_logits']")
            pipe_logits = outputs["pipe_logits"]
            B, P = pipe_logits.shape

            pipe_label = self._extract_pipe_label(batch, device, B)
            det_target = self._extract_det_target(batch, device, pipe_label)
            if det_target.numel() != B:
                raise ValueError(f"det_target batch size mismatch: got {det_target.numel()}, expect {B}")
            region_label = self._extract_region_label(batch, device, B)

            if loss_fn is not None:
                loss_kwargs: Dict[str, Any] = {"pipe_label": pipe_label, "det_target": det_target}
                if "severity_target" in batch:
                    severity_target = batch["severity_target"]
                    if not isinstance(severity_target, torch.Tensor):
                        severity_target = torch.as_tensor(severity_target)
                    loss_kwargs["severity_target"] = severity_target.to(device=device, dtype=torch.float32).view(-1)
                if region_label is not None:
                    loss_kwargs["region_label"] = region_label
                loss_sum += self._loss_scalar(loss_fn(outputs, **loss_kwargs)) * B

            total_samples += B

            det_logit = outputs.get("det_logit", None)
            det_pred: Optional[torch.Tensor]
            if det_logit is not None:
                det_pred = (torch.sigmoid(det_logit).view(-1) >= self.det_threshold)
                if det_pred.numel() != B:
                    raise ValueError(f"det_logit batch size mismatch: got {det_pred.numel()}, expect {B}")
                det_true = det_target.view(-1) >= 0.5
                det_tp += int((det_pred & det_true).sum().item())
                det_fp += int((det_pred & (~det_true)).sum().item())
                det_fn += int(((~det_pred) & det_true).sum().item())
                det_tn += int(((~det_pred) & (~det_true)).sum().item())
            else:
                det_pred = None

            region_logits = outputs.get("region_logits", None)
            if region_logits is not None and region_label is not None:
                if region_logits.ndim != 2:
                    raise ValueError(f"region_logits must have shape (B,R), got {tuple(region_logits.shape)}")
                if region_logits.size(0) != B:
                    raise ValueError(f"region_logits batch size mismatch: got {region_logits.size(0)}, expect {B}")
                if self.region_names and len(self.region_names) != region_logits.size(1):
                    raise ValueError(
                        f"region_names length ({len(self.region_names)}) does not match region_logits width ({region_logits.size(1)})"
                    )
                valid_region = (pipe_label != self.pipe_ignore_index) & (region_label != self.region_ignore_index)
                self._update_region_accumulator(region_state, region_logits, region_label, valid_region)

            valid = (pipe_label != self.pipe_ignore_index) & (pipe_label >= 0) & (pipe_label < P)
            if not valid.any():
                continue

            valid_logits = pipe_logits[valid]
            valid_label = pipe_label[valid]
            order = torch.argsort(valid_logits, dim=1, descending=True)
            valid_indices = torch.nonzero(valid, as_tuple=False).view(-1)

            severity_pred_m3h: Optional[torch.Tensor] = None
            severity_flow: Optional[torch.Tensor] = None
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
                severity_pred_m3h = severity_pred * severity_scale

            for j in range(valid_label.numel()):
                yi = int(valid_label[j].item())
                order_i = order[j]
                batch_i = int(valid_indices[j].item())
                det_pred_i = None if det_pred is None else bool(det_pred[batch_i].item())
                sev_pred_i = None
                sev_true_i = None
                if severity_pred_m3h is not None and severity_flow is not None:
                    sev_pred_i = float(severity_pred_m3h[batch_i].item())
                    sev_true_i = float(severity_flow[batch_i].item())

                self._accumulate_one_loc(
                    loc_global,
                    yi=yi,
                    order_i=order_i,
                    det_pred_i=det_pred_i,
                    severity_pred_m3h=sev_pred_i,
                    severity_true_m3h=sev_true_i,
                )

                if self.pipe_label_to_area is not None:
                    area_name: Optional[str]
                    if 0 <= yi < len(self.pipe_label_to_area):
                        area_name = self.pipe_label_to_area[yi]
                    else:
                        area_name = None
                    if area_name:
                        if area_name not in area_accs:
                            area_accs[area_name] = self._new_loc_accumulator()
                        self._accumulate_one_loc(
                            area_accs[area_name],
                            yi=yi,
                            order_i=order_i,
                            det_pred_i=det_pred_i,
                            severity_pred_m3h=sev_pred_i,
                            severity_true_m3h=sev_true_i,
                        )

        metrics: Dict[str, Any] = {}
        metrics["num_samples"] = int(total_samples)
        metrics["loss"] = self._safe_div(loss_sum, total_samples) if loss_fn is not None else None

        det_p, det_r, det_f1 = self._f1_from_counts(det_tp, det_fp, det_fn)
        det_den = det_tp + det_fp + det_fn + det_tn
        metrics["det_precision"] = det_p
        metrics["det_recall"] = det_r
        metrics["det_f1"] = det_f1
        metrics["det_accuracy"] = self._safe_div(det_tp + det_tn, det_den)
        metrics["det_false_positive_rate"] = self._safe_div(det_fp, det_fp + det_tn)
        metrics["det_true_negative_rate"] = self._safe_div(det_tn, det_fp + det_tn)
        metrics["det_tp"] = int(det_tp)
        metrics["det_fp"] = int(det_fp)
        metrics["det_fn"] = int(det_fn)
        metrics["det_tn"] = int(det_tn)

        metrics.update(self._finalize_loc_accumulator(loc_global, include_bins=True))
        metrics.update(self._finalize_region_metrics(region_state))

        if area_accs:
            area_metrics: Dict[str, Dict[str, Any]] = {}
            for area_name in sorted(area_accs.keys()):
                area_metrics[area_name] = self._finalize_loc_accumulator(area_accs[area_name], include_bins=True)
            metrics["area_metrics"] = area_metrics
        else:
            metrics["area_metrics"] = {}

        return metrics

    def format_brief(self, tag: str, metrics: Dict[str, Any]) -> str:
        parts = [f"{tag}:"]
        if metrics.get("loss") is not None:
            parts.append(f"loss={metrics.get('loss', float('nan')):.4f}")

        parts.append(f"AR={metrics.get('leak_ar', float('nan')):.2f}")
        for k in self.topk_values:
            parts.append(f"a{k}={metrics.get(f'accuracy_{k}', float('nan')):.3f}")
        if self.oracle is not None:
            parts.append(f"ATD={metrics.get('ATD', float('nan')):.1f}")
            for r in self.success_radii_m:
                key = f"success_at_{int(r)}"
                parts.append(f"s{int(r)}={metrics.get(key, float('nan')):.3f}")

        if int(metrics.get("num_severity_samples", 0)) > 0:
            parts.append(f"sev_mae={metrics.get('severity_mae_m3h', float('nan')):.3f}")
            parts.append(f"sev_rmse={metrics.get('severity_rmse_m3h', float('nan')):.3f}")

        det_den = int(metrics.get("det_tp", 0)) + int(metrics.get("det_fp", 0)) + int(metrics.get("det_fn", 0)) + int(metrics.get("det_tn", 0))
        if det_den > 0:
            parts.append(f"det_f1={metrics.get('det_f1', float('nan')):.3f}")
            parts.append(f"det_p={metrics.get('det_precision', float('nan')):.3f}")
            parts.append(f"det_r={metrics.get('det_recall', float('nan')):.3f}")

        if int(metrics.get("num_region_samples", 0)) > 0:
            parts.append(f"region_acc={metrics.get('region_accuracy', float('nan')):.3f}")
            if "region_top2_accuracy" in metrics:
                parts.append(f"region_top2={metrics.get('region_top2_accuracy', float('nan')):.3f}")
            parts.append(f"region_macro_r={metrics.get('region_macro_recall', float('nan')):.3f}")

        parts.append(f"n={int(metrics.get('num_samples', metrics.get('num_loc_samples', 0)))}")
        parts.append(f"loc_n={int(metrics.get('num_loc_samples', 0))}")
        return " ".join(parts)

    def format_region_brief(self, tag: str, metrics: Dict[str, Any]) -> Optional[str]:
        """Return one compact per-region recall line, or ``None`` when unavailable."""
        per_region = metrics.get("per_region")
        if not isinstance(per_region, dict) or not per_region or int(metrics.get("num_region_samples", 0)) <= 0:
            return None
        items: List[str] = []
        for name, item in per_region.items():
            n = int(item.get("n", 0))
            recall = float(item.get("recall", float("nan")))
            items.append(f"{name}:r={recall:.3f},n={n}" if n > 0 else f"{name}:n=0")
        return f"{tag} regions: " + " | ".join(items)

    def format_severity_bins_brief(self, tag: str, metrics: Dict[str, Any]) -> Optional[str]:
        """Return one compact global severity-by-flow-bin line.

        The evaluator already stores the complete bin statistics in
        ``metrics["severity_bins"]``. This helper only formats those values for
        concise VAL/TEST console output. Area-specific bins remain available in
        ``metrics["area_metrics"]`` and ``summary.json`` but are not expanded
        here.
        """
        if int(metrics.get("num_severity_samples", 0)) <= 0:
            return None
        severity_bins = metrics.get("severity_bins")
        if not isinstance(severity_bins, dict) or not severity_bins:
            return None

        def _fmt_bound(x: float) -> str:
            if math.isinf(float(x)):
                return "inf"
            if float(x).is_integer():
                return str(int(x))
            return f"{float(x):g}"

        items: List[str] = []
        for idx, label in enumerate(self.severity_bin_labels):
            item = severity_bins.get(label, {})
            n = int(item.get("n", 0))
            lo = self.severity_bins_m3h[idx]
            hi = self.severity_bins_m3h[idx + 1]
            interval = f"[{_fmt_bound(lo)},{_fmt_bound(hi)})"
            if n > 0:
                mae = float(item.get("mae_m3h", float("nan")))
                rmse = float(item.get("rmse_m3h", float("nan")))
                items.append(f"{interval}:n={n},mae={mae:.3f},rmse={rmse:.3f}")
            else:
                items.append(f"{interval}:n=0")
        return f"{tag} severity bins: " + " | ".join(items)

    def format_area_briefs(self, tag: str, metrics: Dict[str, Any]) -> List[str]:
        """Format one compact raw-ranking localization line per Area."""
        area_metrics = metrics.get("area_metrics")
        if not isinstance(area_metrics, dict) or len(area_metrics) == 0:
            return []

        lines: List[str] = []
        for area_name in sorted(area_metrics.keys()):
            item = area_metrics[area_name]
            parts = [f"{tag} | {area_name}:"]
            parts.append(f"AR={item.get('leak_ar', float('nan')):.2f}")
            for k in self.topk_values:
                parts.append(f"a{k}={item.get(f'accuracy_{k}', float('nan')):.3f}")
            if self.oracle is not None:
                parts.append(f"ATD={item.get('ATD', float('nan')):.1f}")
                for r in self.success_radii_m:
                    parts.append(f"s{int(r)}={item.get(f'success_at_{int(r)}', float('nan')):.3f}")
            if int(item.get("num_severity_samples", 0)) > 0:
                parts.append(f"sev_mae={item.get('severity_mae_m3h', float('nan')):.3f}")
            if not math.isnan(float(item.get("det_positive_rate_on_loc", float("nan")))):
                parts.append(f"det_r={item.get('det_positive_rate_on_loc', float('nan')):.3f}")
            parts.append(f"n={int(item.get('num_loc_samples', 0))}")
            lines.append(" ".join(parts))
        return lines

