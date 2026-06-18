"""
Pipe-centric leak detector for pipe-supervised localization and optional region proposal.
Key ideas:
- shared temporal conv encoder with change-aware soft temporal gate
- pipe queries built from static priors + line-graph PE + anchor-distance region encoding
- topology-biased sensor-to-pipe cross-attention
- shallow line-graph refinement with TransformerConv
- always outputs pipe_logits and det_logit
- optional severity head for local pipe detectors
- optional region head for pipe-supervised region proposal
"""
from __future__ import annotations
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from .. import utils
from ..utils import WDNGraph

_VALID_TRIPLE_CHANNELS = ("obs", "pred", "residual")


def _normalize_triple_channels(channels):
    if isinstance(channels, str):
        channels = [x.strip() for x in channels.split(",") if x.strip()]
    channels = tuple(channels)
    if len(channels) == 0:
        raise ValueError("triple_channels cannot be empty")
    bad = [x for x in channels if x not in _VALID_TRIPLE_CHANNELS]
    if bad:
        raise ValueError(f"Unknown triple channels: {bad}, valid={_VALID_TRIPLE_CHANNELS}")
    return channels


def _normalize_triple_scales(scales, n_channels: int):
    if scales is None:
        return [1.0] * n_channels
    if isinstance(scales, str):
        scales = [float(x.strip()) for x in scales.split(",") if x.strip()]
    else:
        scales = [float(x) for x in scales]
    if len(scales) != n_channels:
        raise ValueError(f"triple_channel_scales length mismatch: got {len(scales)}, expect {n_channels}")
    return scales


def _fill_none_with_median(vals, name: str):
    valid = [float(v) for v in vals if v is not None]
    if len(valid) == 0:
        raise ValueError(f"All values of {name} are missing, cannot impute with median.")
    med = float(median(valid))
    return [med if v is None else float(v) for v in vals]


def _build_adj_list(num_nodes: int, edge_index: torch.Tensor) -> List[List[int]]:
    adj = [set() for _ in range(num_nodes)]
    ei = edge_index.cpu().tolist()
    for u, v in zip(ei[0], ei[1]):
        adj[u].add(v)
    return [sorted(nodes) for nodes in adj]


def _bfs_dist(adj: List[List[int]], start: int) -> List[int]:
    n = len(adj)
    dist = [-1] * n
    q = [start]
    dist[start] = 0
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        du = dist[u] + 1
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = du
                q.append(v)
    return dist


def _parse_inp_named_section(inp_path: str | Path, section_name: str) -> List[str]:
    out: List[str] = []
    current = None
    with open(inp_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current = line[1:-1].strip().upper()
                continue
            if current == section_name.upper():
                toks = line.split()
                if toks:
                    out.append(toks[0])
    return out


def _build_line_graph_edge_index(pipe_ends: Sequence[Tuple[int, int]], num_nodes: int) -> torch.Tensor:
    incident: List[List[int]] = [[] for _ in range(num_nodes)]
    for pid, (u, v) in enumerate(pipe_ends):
        incident[u].append(pid)
        incident[v].append(pid)
    edges = set()
    for plist in incident:
        m = len(plist)
        for i in range(m):
            for j in range(i + 1, m):
                a, b = plist[i], plist[j]
                if a != b:
                    edges.add((a, b))
                    edges.add((b, a))
    if len(edges) == 0:
        return torch.empty(2, 0, dtype=torch.long)
    edge_index = torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()
    return edge_index


def _batchify_edge_index(edge_index_single: torch.Tensor, num_nodes: int, batch_size: int) -> torch.Tensor:
    e = edge_index_single.size(1)
    if e == 0:
        return edge_index_single.new_empty(2, 0)
    edge_index = edge_index_single.repeat(1, batch_size)
    offset = (torch.arange(batch_size, device=edge_index_single.device).repeat_interleave(e) * num_nodes)
    return edge_index + offset.unsqueeze(0)


def _laplacian_pe(edge_index: torch.Tensor, num_nodes: int, pe_dim: int) -> torch.Tensor:
    if pe_dim <= 0:
        return torch.zeros(num_nodes, 0, dtype=torch.float32)
    if num_nodes == 1:
        return torch.zeros(1, pe_dim, dtype=torch.float32)
    A = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)
    if edge_index.numel() > 0:
        A[edge_index[0], edge_index[1]] = 1.0
    A = torch.maximum(A, A.t())
    deg = A.sum(dim=1)
    inv_sqrt = torch.where(deg > 0, deg.rsqrt(), torch.zeros_like(deg))
    I = torch.eye(num_nodes, dtype=torch.float64)
    L = I - inv_sqrt[:, None] * A * inv_sqrt[None, :]
    evals, evecs = torch.linalg.eigh(L)
    pe = evecs[:, 1:1 + pe_dim]
    if pe.size(1) < pe_dim:
        pe = F.pad(pe, (0, pe_dim - pe.size(1)))
    pe = pe.to(torch.float32)
    pe = utils.norm_zscore(pe)
    return pe


def _load_node_attribute(inp_path, node_names, node_to_idx, link_endpoints):
    node_attrs = utils.build_node_attribute(inp_path, node_names, link_endpoints)
    N = len(node_names)

    coord_xs, coord_ys, degrees = [None] * N, [None] * N, [None] * N
    if set(node_attrs.keys()) != set(node_to_idx.keys()):
        raise ValueError("node_attrs and node_to_idx should have the same keys")
    for node, attr_map in node_attrs.items():
        nid = node_to_idx[node]
        coord = attr_map.get("coordinate", None)
        if coord is not None and len(coord) == 2:
            x, y = coord
            coord_xs[nid] = None if x is None else float(x)
            coord_ys[nid] = None if y is None else float(y)
        deg = attr_map.get("degree", None)
        degrees[nid] = None if deg is None else float(deg)

    coord_xs = _fill_none_with_median(coord_xs, "coord_x")
    coord_ys = _fill_none_with_median(coord_ys, "coord_y")
    degrees = _fill_none_with_median(degrees, "degree")

    coord_xs = torch.tensor(coord_xs, dtype=torch.float32)
    coord_ys = torch.tensor(coord_ys, dtype=torch.float32)
    coord_xs = 2 * utils.norm_minmax(coord_xs) - 1
    coord_ys = 2 * utils.norm_minmax(coord_ys) - 1
    degrees = torch.tensor(degrees, dtype=torch.float32)
    degrees = degrees / (degrees.max() + 1e-8)
    return torch.stack([coord_xs, coord_ys, degrees], dim=-1)


def _load_pipe_attribute(inp_path, pipe_ids, pipe_to_idx):
    pipe_attrs = utils.build_pipe_attribute(inp_path, pipe_ids)
    P = len(pipe_ids)
    lengths, diameters, roughness = [None] * P, [None] * P, [None] * P
    if set(pipe_attrs.keys()) != set(pipe_to_idx.keys()):
        raise ValueError("pipe_attrs and pipe_to_idx should have the same keys")
    for pipe, attr_map in pipe_attrs.items():
        pid = pipe_to_idx[pipe]
        lengths[pid] = None if attr_map.get("length", None) is None else float(attr_map.get("length"))
        diameters[pid] = None if attr_map.get("diameter", None) is None else float(attr_map.get("diameter"))
        roughness[pid] = None if attr_map.get("roughness", None) is None else float(attr_map.get("roughness"))

    lengths = _fill_none_with_median(lengths, "length")
    diameters = _fill_none_with_median(diameters, "diameter")
    roughness = _fill_none_with_median(roughness, "roughness")

    lengths = utils.norm_zscore(torch.log1p(torch.tensor(lengths, dtype=torch.float32)))
    diameters = utils.norm_zscore(torch.tensor(diameters, dtype=torch.float32))
    roughness = utils.norm_zscore(torch.tensor(roughness, dtype=torch.float32))
    return torch.stack([lengths, diameters, roughness], dim=-1)


class SharedTemporalGateEncoder(nn.Module):
    """
    Shared sensor encoder.
    Inputs:
      x_sig: (B, L, S, C)
      tfeat: (B, L, T)
    Output:
      sensor_tokens: (B, S, D)
    """
    def __init__(self, signal_dim: int, time_dim: int = 9, hidden_dim: int = 96, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        in_dim = signal_dim + time_dim
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.diff_branch = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gate_conv = nn.Conv1d(hidden_dim * 2, 1, kernel_size=1)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x_sig: torch.Tensor, tfeat: Optional[torch.Tensor]) -> torch.Tensor:
        B, L, S, C = x_sig.shape
        if tfeat is None:
            tfeat = x_sig.new_zeros(B, L, 0)
        T = tfeat.size(-1)
        xx = x_sig.transpose(1, 2).contiguous().view(B * S, L, C)
        if T > 0:
            tf = tfeat.unsqueeze(1).expand(B, S, L, T).contiguous().view(B * S, L, T)
            inp = torch.cat([xx, tf], dim=-1)
        else:
            inp = xx
        inp = inp.transpose(1, 2)  # (B*S, C+T, L)
        delta = torch.zeros_like(inp)
        delta[:, :, 1:] = inp[:, :, 1:] - inp[:, :, :-1]

        h = self.stem(inp)          # (B*S, H, L)
        d = self.diff_branch(delta) # (B*S, H, L)
        g = self.gate_conv(torch.cat([h, d], dim=1)).squeeze(1)  # (B*S, L)
        w = torch.softmax(g, dim=-1)
        pooled = torch.sum(h * w.unsqueeze(1), dim=-1)
        mx = torch.amax(h, dim=-1)
        tok = self.out(torch.cat([pooled, mx], dim=-1))
        return tok.view(B, S, -1)


class TopologyBiasedCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.log_alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, pipe_q: torch.Tensor, sensor_x: torch.Tensor, topo_bias: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, P, D = pipe_q.shape
        _, S, _ = sensor_x.shape
        H = self.heads
        Dh = self.head_dim

        q = self.q_proj(pipe_q).view(B, P, H, Dh).transpose(1, 2)   # (B,H,P,Dh)
        k = self.k_proj(sensor_x).view(B, S, H, Dh).transpose(1, 2) # (B,H,S,Dh)
        v = self.v_proj(sensor_x).view(B, S, H, Dh).transpose(1, 2) # (B,H,S,Dh)

        logits = torch.einsum("bhpd,bhsd->bhps", q, k) / (Dh ** 0.5)
        alpha = F.softplus(self.log_alpha)
        logits = logits + alpha * topo_bias.unsqueeze(0).unsqueeze(0)  # (1,1,P,S)
        attn = torch.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        ctx = torch.einsum("bhps,bhsd->bhpd", attn, v).transpose(1, 2).contiguous().view(B, P, D)
        return self.out_proj(ctx), attn.mean(dim=1)


class PipeUpdate(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([q, c, q - c, q * c], dim=-1))


class ScoreHead(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)


class DetectionHead(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_pool = x.mean(dim=1)
        max_pool = x.amax(dim=1)
        return self.mlp(torch.cat([mean_pool, max_pool], dim=-1)).squeeze(-1)



class RegionHead(nn.Module):
    """Region proposal head that fuses region-level pipe evidence.

    This head is designed for pipe-supervised region proposal.
    It receives both pipe-level representations and pipe logits, then builds one region logit per
    region from four complementary evidence types:
      - mean pooled pipe representation inside the region,
      - max pooled pipe representation inside the region,
      - pipe-logit attention pooled representation inside the region,
      - embedded pipe-logit statistics: normalized logsumexp, max, mean.

    Inputs:
      z:           (B, P, D), pipe-level representations.
      pipe_logits: (B, P), pipe-level localization logits.
    Output:
      region_logits: (B, R), one score per region.
    """
    def __init__(
        self,
        dim: int,
        num_regions: int,
        pipe_region_index: Sequence[int] | torch.Tensor,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        detach_pipe_logits: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_regions = int(num_regions)
        self.detach_pipe_logits = bool(detach_pipe_logits)
        if self.num_regions <= 0:
            raise ValueError(f"num_regions must be positive, got {num_regions}")

        pipe_region_index = torch.as_tensor(pipe_region_index, dtype=torch.long).view(-1)
        if pipe_region_index.numel() == 0:
            raise ValueError("pipe_region_index cannot be empty")
        bad = (pipe_region_index < 0) | (pipe_region_index >= self.num_regions)
        if bool(bad.any().item()):
            vals = pipe_region_index[bad]
            raise ValueError(f"pipe_region_index contains invalid region ids for num_regions={self.num_regions}: min={int(vals.min())}, max={int(vals.max())}")
        counts = torch.bincount(pipe_region_index, minlength=self.num_regions)
        empty = (counts == 0).nonzero(as_tuple=False).view(-1).tolist()
        if empty:
            raise ValueError(f"Each region must contain at least one pipe; empty region ids={empty}")
        self.register_buffer("pipe_region_index", pipe_region_index)
        self.register_buffer("region_pipe_counts", counts.to(torch.float32))

        self.norm = nn.LayerNorm(self.dim)
        self.logit_stats_proj = nn.Sequential(
            nn.Linear(3, self.dim),
            nn.GELU(),
        )
        self.score_mlp = nn.Sequential(
            nn.Linear(self.dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )

    def forward(self, z: torch.Tensor, pipe_logits: torch.Tensor) -> torch.Tensor:
        if z.ndim != 3:
            raise ValueError(f"RegionHead expects z with shape (B,P,D), got {tuple(z.shape)}")
        B, P, D = z.shape
        if D != self.dim:
            raise ValueError(f"Feature dim mismatch: got {D}, expect {self.dim}")
        if P != self.pipe_region_index.numel():
            raise ValueError(f"Pipe count mismatch: got P={P}, expect {self.pipe_region_index.numel()}")
        if pipe_logits.ndim != 2:
            raise ValueError(f"RegionHead expects pipe_logits with shape (B,P), got {tuple(pipe_logits.shape)}")
        if pipe_logits.size(0) != B or pipe_logits.size(1) != P:
            raise ValueError(f"pipe_logits shape mismatch: got {tuple(pipe_logits.shape)}, expect ({B}, {P})")

        z = self.norm(z)
        logits_for_attn = pipe_logits.detach() if self.detach_pipe_logits else pipe_logits
        region_scores = []
        eps = torch.finfo(z.dtype).eps
        for r in range(self.num_regions):
            mask = self.pipe_region_index == r
            zr = z[:, mask, :]               # (B, P_r, D)
            lr = logits_for_attn[:, mask]    # (B, P_r)

            mean_repr = torch.mean(zr, dim=1)
            max_repr = torch.amax(zr, dim=1)

            attn = torch.softmax(lr, dim=1)
            pipe_attn_repr = torch.sum(zr * attn.unsqueeze(-1), dim=1)

            # Pipe-logit statistics provide compact region evidence.
            # The logsumexp term is normalized by region size to reduce the large-region prior.
            pr = lr.size(1)
            norm_lse = torch.logsumexp(lr, dim=1) - torch.log(lr.new_tensor(float(pr)).clamp_min(eps))
            max_score = torch.amax(lr, dim=1)
            mean_score = torch.mean(lr, dim=1)
            stats = torch.stack([norm_lse, max_score, mean_score], dim=-1)
            stats_emb = self.logit_stats_proj(stats)

            region_repr = torch.cat([mean_repr, max_repr, pipe_attn_repr, stats_emb], dim=-1)
            region_scores.append(self.score_mlp(region_repr).squeeze(-1))
        return torch.stack(region_scores, dim=1)

class EventSeverityHead(nn.Module):
    """Event-level severity head.

    Inputs:
      z:                (B, P, D), pipe-level representations
      pipe_logits:      (B, P), localization logits
      residual_summary: (B, 4), residual magnitude summary features
    Output:
      severity_pred:    (B,), normalized to [0, 1]
    """
    def __init__(self, dim: int, hidden_dim: int = 256, dropout: float = 0.1, detach_loc: bool = True) -> None:
        super().__init__()
        self.detach_loc = bool(detach_loc)
        self.res_proj = nn.Sequential(
            nn.Linear(4, dim),
            nn.GELU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )

    def forward(self, z: torch.Tensor, pipe_logits: torch.Tensor, residual_summary: torch.Tensor) -> torch.Tensor:
        mean_pool = z.mean(dim=1)
        max_pool = z.amax(dim=1)

        logits = pipe_logits.detach() if self.detach_loc else pipe_logits
        p_loc = torch.softmax(logits, dim=1)
        attn_pool = torch.sum(z * p_loc.unsqueeze(-1), dim=1)

        res_emb = self.res_proj(residual_summary)
        raw = self.mlp(torch.cat([mean_pool, max_pool, attn_pool, res_emb], dim=-1)).squeeze(-1)
        return torch.sigmoid(raw)


class LeakDetector(nn.Module):
    """
    Inputs:
      residual / obs / pred: (B, L, S)
      tfeat:                 (B, L, T)

    Always outputs:
      pipe_logits:           (B, P)
      det_logit:             (B,)

    Optional outputs:
      severity_pred:         (B,), event-level severity normalized to [0, 1]
      region_logits:         (B, R), leak-region proposal logits
    """
    def __init__(
        self,
        inp_path: str | Path,
        sensor_node_ids: Sequence[str],
        pipe_ids_in_order: Sequence[str],
        include_links: Sequence[str] = ("PIPES", "PUMPS", "VALVES"),
        sensor_hidden: int = 128,
        pipe_hidden: int = 128,
        head_hidden: int = 384,
        dropout: float = 0.1,
        input_mode: str = "residual",
        triple_channels: Sequence[str] = ("obs", "pred", "residual"),
        triple_channel_scales: Optional[Sequence[float]] = None,
        num_heads: int = 4,
        pe_dim: int = 16,
        anchor_k: int = 6,
        refine_layers: int = 2,
        enable_severity_head: bool = True,
        enable_region_head: bool = False,
        region_names: Optional[Sequence[str]] = None,
        pipe_region_index: Optional[Sequence[int]] = None,
        region_detach_pipe_logits: bool = False,
    ) -> None:
        super().__init__()
        if input_mode not in ("residual", "triple"):
            raise ValueError(f"Unsupported input_mode: {input_mode}")
        self.enable_severity_head = bool(enable_severity_head)
        self.enable_region_head = bool(enable_region_head)
        self.input_mode = input_mode
        if self.input_mode == "triple":
            self.triple_channels = _normalize_triple_channels(triple_channels)
            triple_scales = _normalize_triple_scales(triple_channel_scales, len(self.triple_channels))
            self.register_buffer("triple_channel_scales", torch.tensor(triple_scales, dtype=torch.float32))
            self.signal_dim = len(self.triple_channels)
        else:
            self.triple_channels = ("residual",)
            self.register_buffer("triple_channel_scales", torch.tensor([1.0], dtype=torch.float32))
            self.signal_dim = 1

        self.graph: WDNGraph = utils.build_wdn_graph_from_inp(
            inp_path=inp_path,
            sensor_node_ids=sensor_node_ids,
            pipe_ids_in_order=pipe_ids_in_order,
            include_links=include_links,
            add_self_loops=False,
            make_undirected=True,
        )
        self.node_names = self.graph.node_names
        self.node_to_idx = self.graph.node_to_idx
        self.pipe_ids = self.graph.pipe_ids
        self.pipe_to_idx = self.graph.pipe_to_idx
        self.pipe_ends = torch.tensor(self.graph.pipe_ends, dtype=torch.long)  # (P, 2)
        self.sensor_node_ids = list(sensor_node_ids)
        self.sensor_node_idx = torch.tensor([self.node_to_idx[n] for n in self.sensor_node_ids], dtype=torch.long)
        self.num_nodes = len(self.node_names)
        self.num_pipes = len(self.pipe_ids)

        if self.enable_region_head:
            if pipe_region_index is None:
                raise ValueError("pipe_region_index is required when enable_region_head=True")
            pipe_region_index_t = torch.as_tensor(pipe_region_index, dtype=torch.long).view(-1)
            if pipe_region_index_t.numel() != self.num_pipes:
                raise ValueError(f"pipe_region_index length mismatch: got {pipe_region_index_t.numel()}, expect num_pipes={self.num_pipes}")
            if region_names is None:
                max_region = int(pipe_region_index_t.max().item()) if pipe_region_index_t.numel() > 0 else -1
                region_names = [f"region_{i}" for i in range(max_region + 1)]
            self.region_names = list(region_names)
            self.num_regions = len(self.region_names)
            if self.num_regions <= 0:
                raise ValueError("region_names cannot be empty when enable_region_head=True")
            if (pipe_region_index_t < 0).any() or (pipe_region_index_t >= self.num_regions).any():
                bad = pipe_region_index_t[(pipe_region_index_t < 0) | (pipe_region_index_t >= self.num_regions)]
                raise ValueError(f"pipe_region_index contains ids outside [0, {self.num_regions - 1}]: min={int(bad.min())}, max={int(bad.max())}")
            self._pipe_region_index_arg = pipe_region_index_t
        else:
            self.region_names = []
            self.num_regions = 0
            self._pipe_region_index_arg = None

        # static priors
        node_static = _load_node_attribute(inp_path, self.node_names, self.node_to_idx, self.graph.link_endpoints)
        pipe_static = _load_pipe_attribute(inp_path, self.pipe_ids, self.pipe_to_idx)
        line_edge_index = _build_line_graph_edge_index(self.graph.pipe_ends, self.num_nodes)
        line_pe = _laplacian_pe(line_edge_index, self.num_pipes, pe_dim)
        region_enc = self._build_anchor_region_encoding(inp_path=inp_path, edge_index=self.graph.edge_index, anchor_k=anchor_k)
        pipe_sensor_bias = self._build_pipe_sensor_bias(edge_index=self.graph.edge_index)

        self.register_buffer("node_static", node_static)              # (N, 3)
        self.register_buffer("pipe_static", pipe_static)              # (P, 3)
        self.register_buffer("line_graph_edge_index", line_edge_index)
        self.register_buffer("line_graph_pe", line_pe)                # (P, pe_dim)
        self.register_buffer("region_enc", region_enc)                # (P, K)
        self.register_buffer("pipe_sensor_bias", pipe_sensor_bias)    # (P, S), already <= 0

        # pipe query initializer
        endpoint_feat_dim = node_static.size(1) * 2  # mean(u,v), |u-v|
        query_in_dim = pipe_static.size(1) + endpoint_feat_dim + line_pe.size(1) + region_enc.size(1)
        self.pipe_query = nn.Sequential(
            nn.Linear(query_in_dim, pipe_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pipe_hidden, pipe_hidden),
        )

        # sensor encoder + cross-attention + shallow line-graph refinement
        self.sensor_encoder = SharedTemporalGateEncoder(signal_dim=self.signal_dim, hidden_dim=sensor_hidden, out_dim=pipe_hidden, dropout=dropout)
        self.cross_attn = TopologyBiasedCrossAttention(dim=pipe_hidden, heads=num_heads, dropout=dropout)
        self.pipe_update = PipeUpdate(dim=pipe_hidden, dropout=dropout)
        self.refine = nn.ModuleList([
            TransformerConv(pipe_hidden, pipe_hidden // num_heads, heads=num_heads, concat=True, dropout=dropout, beta=False)
            for _ in range(refine_layers)
        ])
        self.refine_norm = nn.ModuleList([nn.LayerNorm(pipe_hidden) for _ in range(refine_layers)])
        self.drop = nn.Dropout(dropout)

        self.loc_head = ScoreHead(pipe_hidden, hidden_dim=head_hidden, dropout=dropout)
        self.det_head = DetectionHead(pipe_hidden, hidden_dim=head_hidden, dropout=dropout)
        self.severity_head = (
            EventSeverityHead(pipe_hidden, hidden_dim=head_hidden, dropout=dropout, detach_loc=True)
            if self.enable_severity_head else None
        )
        if self.enable_region_head:
            self.region_head = RegionHead(
                pipe_hidden,
                num_regions=self.num_regions,
                pipe_region_index=self._pipe_region_index_arg,
                hidden_dim=head_hidden,
                dropout=dropout,
                detach_pipe_logits=region_detach_pipe_logits,
            )
        else:
            self.region_head = None

    def _build_anchor_region_encoding(self, inp_path: str | Path, edge_index: torch.Tensor, anchor_k: int) -> torch.Tensor:
        adj = _build_adj_list(self.num_nodes, edge_index)
        reservoir_ids = [x for x in _parse_inp_named_section(inp_path, "RESERVOIRS") if x in self.node_to_idx]
        anchor_nodes = [self.node_to_idx[x] for x in reservoir_ids]
        if len(anchor_nodes) == 0:
            # fallback: use highest-degree node as a seed anchor
            degrees = [len(a) for a in adj]
            anchor_nodes = [int(max(range(self.num_nodes), key=lambda i: degrees[i]))]

        candidate_nodes = [i for i in range(self.num_nodes) if i not in anchor_nodes]
        dist_cache: Dict[int, List[int]] = {}

        def get_dist(src: int) -> List[int]:
            if src not in dist_cache:
                dist_cache[src] = _bfs_dist(adj, src)
            return dist_cache[src]

        while len(anchor_nodes) < anchor_k and len(candidate_nodes) > 0:
            best_node = None
            best_score = -1
            for n in candidate_nodes:
                dn = [get_dist(a)[n] for a in anchor_nodes]
                dn = [d for d in dn if d >= 0]
                score = min(dn) if len(dn) > 0 else -1
                if score > best_score:
                    best_score = score
                    best_node = n
            if best_node is None:
                break
            anchor_nodes.append(best_node)
            candidate_nodes.remove(best_node)

        anchor_nodes = anchor_nodes[:anchor_k]
        K = len(anchor_nodes)
        if K == 0:
            return torch.zeros(self.num_pipes, 1, dtype=torch.float32)

        u = self.pipe_ends[:, 0].tolist()
        v = self.pipe_ends[:, 1].tolist()
        feats = []
        for a in anchor_nodes:
            dist = get_dist(a)
            vals = [min(dist[uu] if dist[uu] >= 0 else 10**9, dist[vv] if dist[vv] >= 0 else 10**9) for uu, vv in zip(u, v)]
            feats.append(torch.tensor(vals, dtype=torch.float32))
        enc = torch.stack(feats, dim=-1)  # (P, K)
        maxv = torch.clamp(enc.max(), min=1.0)
        return enc / maxv

    def _build_pipe_sensor_bias(self, edge_index: torch.Tensor) -> torch.Tensor:
        adj = _build_adj_list(self.num_nodes, edge_index)
        sensor_nodes = self.sensor_node_idx.tolist()
        sensor_dists = [_bfs_dist(adj, s) for s in sensor_nodes]
        u = self.pipe_ends[:, 0].tolist()
        v = self.pipe_ends[:, 1].tolist()
        rows = []
        for uu, vv in zip(u, v):
            ds = []
            for dist in sensor_dists:
                du = dist[uu] if dist[uu] >= 0 else 10**9
                dv = dist[vv] if dist[vv] >= 0 else 10**9
                ds.append(min(du, dv))
            rows.append(ds)
        bias = torch.tensor(rows, dtype=torch.float32)
        maxv = torch.clamp(bias.max(), min=1.0)
        bias = -(bias / maxv)  # larger distance => more negative
        return bias

    def _make_signal(self, residual: Optional[torch.Tensor], obs: Optional[torch.Tensor], pred: Optional[torch.Tensor]) -> torch.Tensor:
        if self.input_mode == "triple":
            src = {"obs": obs, "pred": pred, "residual": residual}
            missing = [name for name in self.triple_channels if src[name] is None]
            if missing:
                raise ValueError(f"Missing required triple channels: {missing}; configured={self.triple_channels}")
            feats = []
            for i, name in enumerate(self.triple_channels):
                x = src[name]
                scale = self.triple_channel_scales[i].to(device=x.device, dtype=x.dtype)
                feats.append(x * scale)
            return torch.stack(feats, dim=-1)  # (B, L, S, C)
        if residual is None:
            raise ValueError("residual is required when input_mode='residual'")
        return residual.unsqueeze(-1)

    def _make_residual_summary(self, residual: Optional[torch.Tensor], x_sig: torch.Tensor) -> torch.Tensor:
        """Build lightweight residual magnitude features for event-level severity regression."""
        B = x_sig.size(0)
        if residual is None:
            return x_sig.new_zeros((B, 4))
        abs_r = residual.abs()
        global_mean = abs_r.mean(dim=(1, 2))
        global_max = abs_r.amax(dim=(1, 2))
        last_mean = abs_r[:, -1, :].mean(dim=1)
        last_max = abs_r[:, -1, :].amax(dim=1)
        return torch.stack([global_mean, global_max, last_mean, last_max], dim=-1)

    def forward(self, *, residual: torch.Tensor = None, obs: torch.Tensor = None, pred: torch.Tensor = None, tfeat: torch.Tensor = None):
        x_sig = self._make_signal(residual=residual, obs=obs, pred=pred)
        B = x_sig.size(0)
        P = self.num_pipes
        device = x_sig.device

        # sensor tokens
        sensor_tok = self.sensor_encoder(x_sig, tfeat)  # (B, S, D)

        # initial pipe queries from static priors
        u = self.pipe_ends[:, 0]
        v = self.pipe_ends[:, 1]
        node_u = self.node_static[u]
        node_v = self.node_static[v]
        query_static = torch.cat([
            self.pipe_static,
            (node_u + node_v) * 0.5,
            (node_u - node_v).abs(),
            self.line_graph_pe,
            self.region_enc,
        ], dim=-1)
        q0 = self.pipe_query(query_static).unsqueeze(0).expand(B, -1, -1)  # (B, P, D)

        # pipe queries attend to sensor evidence
        ctx, _attn = self.cross_attn(q0, sensor_tok, self.pipe_sensor_bias.to(device))
        z = self.pipe_update(q0, ctx)

        # shallow line-graph refinement
        if len(self.refine) > 0 and self.line_graph_edge_index.numel() > 0:
            edge_index = _batchify_edge_index(self.line_graph_edge_index.to(device), num_nodes=P, batch_size=B)
            x = z.reshape(B * P, -1)
            for conv, norm in zip(self.refine, self.refine_norm):
                x_new = conv(x, edge_index)
                x = norm(x + self.drop(F.gelu(x_new)))
            z = x.view(B, P, -1)

        det_logit = self.det_head(z)
        pipe_logits = self.loc_head(z)

        outputs = {"pipe_logits": pipe_logits, "det_logit": det_logit}

        if self.severity_head is not None:
            residual_summary = self._make_residual_summary(residual, x_sig)
            outputs["severity_pred"] = self.severity_head(z, pipe_logits, residual_summary)

        if self.region_head is not None:
            outputs["region_logits"] = self.region_head(z, pipe_logits)

        return outputs


class LeakDetectorLoss(nn.Module):
    """Unified single-leak loss for pipe-supervised detector training.

    Total loss can include four terms:
        loc_weight      * CE(pipe_logits, pipe_label)
      + det_weight      * BCE(det_logit, det_target)
      + severity_weight * L1(severity_pred, severity_target) on valid pipe samples
      + region_weight   * CE(region_logits, region_label) on valid pipe samples

    `pipe_label == pipe_ignore_index` means the sample has no valid pipe-level
    localization/severity/region target, e.g. clean no-leak windows.
    """
    def __init__(
        self,
        det_weight: float = 1.0,
        loc_weight: float = 1.0,
        severity_weight: float = 0.0,
        region_weight: float = 0.0,
        pipe_ignore_index: int = -1,
        region_ignore_index: int = -1,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.det_weight = float(det_weight)
        self.loc_weight = float(loc_weight)
        self.severity_weight = float(severity_weight)
        self.region_weight = float(region_weight)
        self.pipe_ignore_index = int(pipe_ignore_index)
        self.region_ignore_index = int(region_ignore_index)
        self.label_smoothing = float(label_smoothing)

    def _normalize_pipe_label(self, pipe_label: torch.Tensor, *, batch_size: int, num_pipes: int) -> torch.Tensor:
        if pipe_label.ndim == 0:
            pipe_label = pipe_label.view(1)
        elif pipe_label.ndim > 1:
            pipe_label = pipe_label.view(pipe_label.size(0), -1)
            if pipe_label.size(1) != 1:
                raise ValueError(f"pipe_label must be a single pipe index per sample, got shape={tuple(pipe_label.shape)}")
            pipe_label = pipe_label.squeeze(1)

        if pipe_label.size(0) != batch_size:
            raise ValueError(f"Batch size mismatch between pipe_logits and pipe_label: {batch_size} vs {pipe_label.size(0)}")

        pipe_label = pipe_label.long()
        valid = pipe_label != self.pipe_ignore_index
        if valid.any():
            valid_labels = pipe_label[valid]
            if (valid_labels < 0).any() or (valid_labels >= num_pipes).any():
                raise ValueError(f"pipe_label index out of range for num_pipes={num_pipes}: min={int(valid_labels.min())}, max={int(valid_labels.max())}")
        return pipe_label

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        pipe_label: torch.Tensor,
        det_target: Optional[torch.Tensor] = None,
        severity_target: Optional[torch.Tensor] = None,
        region_label: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if "pipe_logits" not in outputs:
            raise KeyError("LeakDetectorLoss expects outputs['pipe_logits']")
        pipe_logits = outputs["pipe_logits"]
        det_logit = outputs.get("det_logit", None)
        severity_pred = outputs.get("severity_pred", None)
        region_logits = outputs.get("region_logits", None)
        B, P = pipe_logits.shape

        pipe_label = self._normalize_pipe_label(pipe_label, batch_size=B, num_pipes=P).to(pipe_logits.device)
        valid_pipe = pipe_label != self.pipe_ignore_index

        if valid_pipe.any():
            loss_loc = F.cross_entropy(pipe_logits[valid_pipe], pipe_label[valid_pipe], label_smoothing=self.label_smoothing)
        else:
            loss_loc = pipe_logits.new_zeros(())

        total = self.loc_weight * loss_loc

        if det_target is not None and self.det_weight != 0.0:
            if det_logit is None:
                raise ValueError("det_target is provided but outputs has no 'det_logit'")
            det_logit = det_logit.view(-1)
            det_target = det_target.to(device=det_logit.device, dtype=det_logit.dtype).view(-1)
            if det_target.size(0) != det_logit.size(0):
                raise ValueError(f"Batch size mismatch between det_logit and det_target: {det_logit.size(0)} vs {det_target.size(0)}")
            loss_det = F.binary_cross_entropy_with_logits(det_logit, det_target)
            total = total + self.det_weight * loss_det
        else:
            loss_det = pipe_logits.new_zeros(())

        if severity_target is not None and self.severity_weight != 0.0:
            if severity_pred is None:
                raise ValueError("severity_target is provided and severity_weight>0, but outputs has no 'severity_pred'")
            severity_pred = severity_pred.to(device=pipe_logits.device, dtype=pipe_logits.dtype).view(-1)
            if severity_pred.size(0) != B:
                raise ValueError(f"severity_pred batch size mismatch: got {severity_pred.size(0)}, expect {B}")
            severity_target = severity_target.to(device=pipe_logits.device, dtype=pipe_logits.dtype).view(-1)
            if severity_target.size(0) != B:
                raise ValueError(f"Batch size mismatch between pipe_logits and severity_target: {B} vs {severity_target.size(0)}")

            if valid_pipe.any():
                loss_severity = (severity_pred[valid_pipe] - severity_target[valid_pipe]).abs().mean()
                total = total + self.severity_weight * loss_severity
            else:
                loss_severity = pipe_logits.new_zeros(())
        else:
            loss_severity = pipe_logits.new_zeros(())

        if region_label is not None and self.region_weight != 0.0:
            if region_logits is None:
                raise ValueError("region_label is provided and region_weight>0, but outputs has no 'region_logits'")
            if region_logits.ndim != 2:
                raise ValueError(f"region_logits must have shape (B,R), got {tuple(region_logits.shape)}")
            if region_logits.size(0) != B:
                raise ValueError(f"Batch size mismatch between pipe_logits and region_logits: {B} vs {region_logits.size(0)}")
            R = region_logits.size(1)
            region_label = region_label.to(device=region_logits.device, dtype=torch.long).view(-1)
            if region_label.size(0) != B:
                raise ValueError(f"Batch size mismatch between pipe_logits and region_label: {B} vs {region_label.size(0)}")
            valid_region = valid_pipe.to(region_logits.device) & (region_label != self.region_ignore_index)
            if valid_region.any():
                valid_region_labels = region_label[valid_region]
                if (valid_region_labels < 0).any() or (valid_region_labels >= R).any():
                    raise ValueError(f"region_label index out of range for num_regions={R}: min={int(valid_region_labels.min())}, max={int(valid_region_labels.max())}")
                loss_region = F.cross_entropy(region_logits[valid_region], valid_region_labels, label_smoothing=self.label_smoothing)
                total = total + self.region_weight * loss_region
            else:
                loss_region = pipe_logits.new_zeros(())
        else:
            loss_region = pipe_logits.new_zeros(())
            valid_region = torch.zeros(B, device=pipe_logits.device, dtype=torch.bool)

        return {
            "loss": total,
            "loss_det": loss_det,
            "loss_loc": loss_loc,
            "loss_pipe": loss_loc,
            "loss_severity": loss_severity,
            "loss_region": loss_region,
            "num_pipe_samples": valid_pipe.sum().detach(),
            "num_region_samples": valid_region.sum().detach(),
        }
