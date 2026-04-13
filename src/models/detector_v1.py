"""
Leak detector for single-pipe abrupt leaks (softmax multi-class):

Important:
- sensor_node_ids must match CSV columns (node IDs in .inp)
- pipe_ids_in_order MUST match dataset pipe ordering (class indices)
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional, Sequence, List, Dict
from statistics import median
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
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


class SharedSensorGRUEncoder(nn.Module):
    """
    Encodes each sensor's multi-channel time series using a shared GRU.

    Inputs:
      x_sig:   (B, L, S, C)   # C=1 for residual-only, C=3 for [obs, pred, residual]
      tfeat:   (B, L, 9)

    Output:
      h_s:     (B, S, d)
    """
    def __init__(
        self,
        time_dim: int = 9,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        use_time: bool = True,
        signal_dim: int = 1,
    ) -> None:
        super().__init__()
        self.use_time = bool(use_time)
        self.hidden_size = int(hidden_size)
        self.signal_dim = int(signal_dim)

        in_dim = self.signal_dim + (time_dim if self.use_time else 0)
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=self.hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, r: torch.Tensor, tfeat: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, S, C = r.shape
        rr = r.transpose(1, 2).contiguous().view(B * S, L, C)  # (B*S, L, C)
        if self.use_time:
            if tfeat is None:
                raise ValueError("tfeat required when use_time=True")
            tf = tfeat.unsqueeze(1).repeat(1, S, 1, 1).contiguous().view(B * S, L, -1)  # (B*S, L, 9)
            inp = torch.cat([rr, tf], dim=-1)  # (B*S, L, C+9)
        else:
            inp = rr

        out, _ = self.gru(inp)
        h_last = out[:, -1, :]  # (B*S, d)
        return h_last.view(B, S, -1)


class EdgeHead(nn.Module):
    def __init__(self, node_dim: int, pipe_static_dim: int = 0, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.pipe_static_dim = int(pipe_static_dim)
        self.mlp = nn.Sequential(
            nn.Linear(node_dim * 3 + self.pipe_static_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor, pipe_static: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = [h_u, h_v, (h_u - h_v).abs()]
        if self.pipe_static_dim > 0:
            if pipe_static is None:
                raise ValueError("pipe_static is required when pipe_static_dim > 0")
            feats.append(pipe_static)
        feat = torch.cat(feats, dim=-1)
        return self.mlp(feat).squeeze(-1)


class DetectionHead(nn.Module):
    def __init__(self, node_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.mlp(pooled).squeeze(-1)  # (B,)


def _fill_none_with_median(vals, name: str):
    "vals: list[Optional[float]] return: list[float]"
    valid = [float(v) for v in vals if v is not None]
    if len(valid) == 0:
        raise ValueError(f"All values of {name} are missing, cannot impute with median.")
    med = float(median(valid))
    return [med if v is None else float(v) for v in vals]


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

    coord_xs = torch.tensor(coord_xs, dtype=torch.float)
    coord_ys = torch.tensor(coord_ys, dtype=torch.float)
    coord_xs = 2 * utils.norm_minmax(coord_xs) - 1
    coord_ys = 2 * utils.norm_minmax(coord_ys) - 1

    degrees = torch.tensor(degrees, dtype=torch.float)
    degrees = degrees / (degrees.max() + 1e-8)

    return torch.stack([coord_xs, coord_ys, degrees], dim=-1)


def _load_pipe_attribute(inp_path, pipe_ids, pipe_to_idx):
    pipe_attrs = utils.build_pipe_attribute(inp_path, pipe_ids, types=("length", "diameter"))
    P = len(pipe_ids)
    
    lengths, diameters = [None] * P, [None] * P
    if set(pipe_attrs.keys()) != set(pipe_to_idx.keys()):
        raise ValueError("pipe_attrs and pipe_to_idx should have the same keys")
    for pipe, attr_map in pipe_attrs.items():
        pid = pipe_to_idx[pipe]
        length = attr_map.get("length", None)
        diameter = attr_map.get("diameter", None)
        lengths[pid] = None if length is None else float(length)
        diameters[pid] = None if diameter is None else float(diameter)
    
    lengths = _fill_none_with_median(lengths, "length")
    diameters = _fill_none_with_median(diameters, "diameter")

    lengths = torch.tensor(lengths, dtype=torch.float)
    lengths = utils.norm_zscore(torch.log1p(lengths))
    diameters = torch.tensor(diameters, dtype=torch.float)
    diameters = utils.norm_zscore(diameters)

    return torch.stack([lengths, diameters], dim=-1)


def _batchify_edge_index(edge_index_single: torch.Tensor, num_nodes: int, batch_size: int) -> torch.Tensor:
    """
    Build a disjoint-union edge_index for B identical graphs by offsetting node indices.
    edge_index_single: (2, E)
    return: (2, E*B)
    """
    E = edge_index_single.size(1)
    edge_index = edge_index_single.repeat(1, batch_size)  # (2, E*B)
    offset = (torch.arange(batch_size, device=edge_index_single.device).repeat_interleave(E) * num_nodes)  # (E*B,)
    return edge_index + offset.unsqueeze(0)


class LeakDetector(nn.Module):
    """
    input features: (B, L_det, S)
    tfeat:    (B, L_det, 9)
    logits:   (B,) + (B, num_pipes)
    """
    def __init__(
        self,
        inp_path: str | Path,
        sensor_node_ids: Sequence[str], pipe_ids_in_order: Sequence[str], include_links: Sequence[str] = ("PIPES", "PUMPS", "VALVES"),
        sensor_hidden: int = 64, node_hidden: int = 64, gnn_layers: int = 6, head_hidden: int = 256, dropout: float = 0.1,
        use_time: bool = True, use_node_static: bool = False, use_pipe_static: bool = False, use_jk: str = "none",
        input_mode: str = "residual",
        triple_channels: Sequence[str] = ("obs", "pred", "residual"),
        triple_channel_scales: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()

        if input_mode not in ("residual", "triple"):
            raise ValueError(f"Unsupported input_mode: {input_mode}")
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

        self.pipe_ends = torch.tensor(self.graph.pipe_ends, dtype=torch.long)  # (P,2)
        self.edge_index_single = self.graph.edge_index  # (2,E)

        self.sensor_node_ids = list(sensor_node_ids)
        self.sensor_node_idx = torch.tensor([self.node_to_idx[n] for n in self.sensor_node_ids], dtype=torch.long)

        # load static attributes
        self.use_node_static = bool(use_node_static)
        self.use_pipe_static = bool(use_pipe_static)

        self.node_static_dim = 3  # coordinate_x, coordinate_y, degrees
        if self.use_node_static:
            node_static = _load_node_attribute(inp_path, self.node_names, self.node_to_idx, self.graph.link_endpoints)
        else:
            node_static = torch.zeros(len(self.node_names), self.node_static_dim, dtype=torch.float)
        self.pipe_static_dim = 2  # length, diameter
        if self.use_pipe_static:
            pipe_static = _load_pipe_attribute(inp_path, self.pipe_ids, self.pipe_to_idx)
        else:
            pipe_static = torch.zeros(len(self.pipe_ids), self.pipe_static_dim, dtype=torch.float)
        
        self.register_buffer("node_static", node_static)  # (N, node_static_dim)
        self.register_buffer("pipe_static", pipe_static)  # (P, pipe_static_dim)

        # layers and operations
        self.sensor_encoder = SharedSensorGRUEncoder(hidden_size=sensor_hidden, use_time=use_time, signal_dim=self.signal_dim)
        
        self.dynamic_to_node = nn.Linear(sensor_hidden + 1, node_hidden)   # (sensor_hidden + mask) -> node_hidden
        self.static_to_node = nn.Linear(self.node_static_dim, node_hidden) # (node_static) -> node_hidden

        if use_jk not in ("none", "concat"):
            raise ValueError(f"Unsupported jk mode: {use_jk}")
        self.use_jk = use_jk
        self.gnn_layers = int(gnn_layers)
        self.convs = nn.ModuleList(
            [GCNConv(node_hidden, node_hidden, add_self_loops=True, normalize=True) for _ in range(gnn_layers)]
        )
        self.dropout = nn.Dropout(dropout)

        if self.use_jk == "concat":
            head_node_dim = node_hidden * self.gnn_layers
        else:
            head_node_dim = node_hidden
        append_dim = self.pipe_static_dim if self.use_pipe_static else 0
        self.edge_head = EdgeHead(head_node_dim, pipe_static_dim=append_dim, hidden_dim=head_hidden, dropout=dropout)
        self.det_head = DetectionHead(head_node_dim, hidden_dim=head_hidden, dropout=dropout)


    def forward(self, *, residual: torch.Tensor = None, obs: torch.Tensor = None, pred: torch.Tensor = None, tfeat: torch.Tensor = None):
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
            x_sig = torch.stack(feats, dim=-1)  # (B, L, S, C)
            base = src[self.triple_channels[0]]
        else:
            if residual is None:
                raise ValueError("residual is required when input_mode='residual'")
            x_sig = residual.unsqueeze(-1)  # (B, L, S, 1)
            base = residual

        B, L, S = base.shape
        device = base.device
        N = len(self.node_names)

        # Encode sensors -> (B, S, d_s)
        h_s = self.sensor_encoder(x_sig, tfeat)

        # Init node features: zeros then scatter sensor embeddings
        h0 = torch.zeros(B, N, h_s.shape[-1], device=device, dtype=base.dtype)
        idx = self.sensor_node_idx.to(device)
        h0[:, idx, :] = h_s

        # project to node_hidden
        mask = torch.zeros(N, 1, device=device, dtype=base.dtype)
        mask[idx, 0] = 1.0
        mask = mask.unsqueeze(0).expand(B, -1, -1)  # (B, N, 1)
        in_dyn = torch.cat([h0, mask], dim=-1)      # (B, N, sensor_hidden + 1)
        h_dyn = self.dynamic_to_node(in_dyn)        # (B, N, node_hidden)

        in_sta = self.node_static.unsqueeze(0).expand(B, -1, -1)  # (B, N, node_static_dim)
        h_sta = self.static_to_node(in_sta)                       # (B, N, node_hidden)

        h = F.relu(h_dyn + h_sta)  # (B, N, node_hidden)
        h = self.dropout(h)

        # PyG style
        x = h.reshape(B * N, -1)  # (B*N, D)

        edge_index_single = self.edge_index_single.to(device)
        edge_index = _batchify_edge_index(edge_index_single, num_nodes=N, batch_size=B)

        xs = []
        for conv in self.convs:
            x_new = conv(x, edge_index)
            x_new = F.relu(x_new)
            x_new = self.dropout(x_new)
            x = x_new
            xs.append(x)
        
        # Jumping Knowledge
        if self.use_jk == "concat":
            x_out = torch.cat(xs, dim=-1)  # (B*N, gnn_layers * node_hidden)
        else:
            x_out = xs[-1]                 # (B*N, node_hidden)

        # Back to (B, N, -1)
        h_nodes = x_out.view(B, N, -1)
        # Pipe logits
        ends = self.pipe_ends.to(device)
        u = ends[:, 0]
        v = ends[:, 1]
        h_u = h_nodes[:, u, :]
        h_v = h_nodes[:, v, :]
        if self.use_pipe_static:
            pipe_static_bt = self.pipe_static.unsqueeze(0).expand(B, -1, -1)
            pipe_logits = self.edge_head(h_u, h_v, pipe_static_bt)
        else:
            pipe_logits = self.edge_head(h_u, h_v)  # (B, P)

        # Detection logit with global pooling
        batch = torch.arange(B, device=device).repeat_interleave(N)  # (B*N,)
        pooled = global_mean_pool(x_out, batch)  # (B,D)
        det_logit = self.det_head(pooled)  # (B,)

        return {"pipe_logits": pipe_logits, "det_logit": det_logit}