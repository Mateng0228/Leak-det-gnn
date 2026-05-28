"""
Time-anchored trend-aware adaptive pressure predictor for WDS/WDN sensors.

Model goal
----------
Given a history of observed sensor pressures and time features, predict the
expected next-step pressure under the current known state S, i.e. without any
unknown new leak event.

Core design
-----------
  1. Time/static baseline branch provides an expected pressure anchor.
  2. Historical pressure enters the trend encoder only through derived channels:
       dev = x - P_base_hist
       dx  = first difference of x
       cum = x - x_window_start
  3. A multi-channel reliability gate controls dev/dx/cum separately.
  4. A shared per-sensor TCN encodes gated trend features.
  5. A topology-biased sensor attention layer fuses sensor tokens.
  6. A lightweight adapter and correction head produce a short-term correction.
  7. Final prediction = baseline_target + correction, followed by sensor-wise affine.

Input shapes
------------
  x_hist      : [B, L, N]
  time_hist   : [B, L, F_t]
  time_target : [B, F_t]  (optional; defaults to time_hist[:, -1])
  sensor_static : [N, F_s] (optional if registered at init)
  topology_bias : [N, N] or [num_heads, N, N] (optional if registered at init)

Output
------
  pred : [B, N] by default, or a dict with diagnostics when return_dict=True.
"""
from __future__ import annotations
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import utils


# -----------------------------------------------------------------------------
# Predictor static/topology feature helpers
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
# Predictor ablation helpers
# -----------------------------------------------------------------------------
def _parse_trend_channels(channels: str | Sequence[str]) -> List[str]:
    """Normalize trend channel specification for ablation experiments.

    Supported channels are:
      - dev: x_hist - p_base_hist
      - dx : first difference of x_hist
      - cum: x_hist - x_hist[:, :1]
    """
    if isinstance(channels, str):
        parts = [x.strip().lower() for x in channels.split(",") if x.strip()]
    else:
        parts = [str(x).strip().lower() for x in channels]
    if not parts:
        raise ValueError("trend_channels must contain at least one channel")
    valid = {"dev", "dx", "cum"}
    bad = [x for x in parts if x not in valid]
    if bad:
        raise ValueError(f"Unknown trend_channels={bad}; valid={sorted(valid)}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"Duplicate trend_channels are not allowed: {parts}")
    return parts


# -----------------------------------------------------------------------------
# TCN building blocks
# -----------------------------------------------------------------------------
class CausalConv1d(nn.Module):
    """1D causal convolution: output at time t depends only on <= t inputs."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (int(kernel_size) - 1) * int(dilation)
        self.conv = nn.Conv1d(in_ch, out_ch, int(kernel_size), dilation=int(dilation), padding=self.pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.pad > 0:
            y = y[..., :-self.pad]
        return y


class TCNBlock(nn.Module):
    """Residual dilated TCN block with LayerNorm, ReLU and dropout."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.dropout = nn.Dropout(float(dropout))
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        y = self.conv1(x).transpose(1, 2)  # [B, L, C]
        y = self.norm1(y)
        y = F.relu(y)
        y = self.dropout(y).transpose(1, 2)

        y = self.conv2(y).transpose(1, 2)
        y = self.norm2(y)
        y = F.relu(y)
        y = self.dropout(y).transpose(1, 2)
        return x + y


# -----------------------------------------------------------------------------
# Baseline branch
# -----------------------------------------------------------------------------
class TimeStaticBaseline(nn.Module):
    """Predict a time/static pressure anchor for every sensor.

    The shared trunk learns time/static pressure patterns.
    The sensor-wise affine parameters are intentionally exposed as light state-adaptation parameters.
    """

    def __init__(
        self,
        *,
        num_sensors: int,
        time_dim: int,
        sensor_static_dim: int = 0,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        sensor_static: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_sensors = int(num_sensors)
        self.time_dim = int(time_dim)
        self.sensor_static_dim = int(sensor_static_dim)
        self.embed_dim = int(embed_dim)

        self.sensor_id_emb = nn.Parameter(torch.zeros(self.num_sensors, self.embed_dim))
        nn.init.normal_(self.sensor_id_emb, mean=0.0, std=0.02)

        if self.sensor_static_dim > 0:
            self.static_proj = nn.Sequential(
                nn.Linear(self.sensor_static_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
            )
        else:
            self.static_proj = None

        # Fuse learnable sensor identity embedding and projected static attributes.
        self.sensor_fusion = nn.Sequential(
            nn.LayerNorm(2 * self.embed_dim),
            nn.Linear(2 * self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

        self.time_proj = nn.Sequential(
            nn.Linear(self.time_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

        # Fuse time embedding and sensor embedding before pressure anchor prediction.
        self.time_sensor_fusion = nn.Sequential(
            nn.LayerNorm(2 * self.embed_dim),
            nn.Linear(2 * self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )

        # State-adaptation parameters for the baseline level.
        self.baseline_scale = nn.Parameter(torch.ones(self.num_sensors))
        self.baseline_bias = nn.Parameter(torch.zeros(self.num_sensors))

        if sensor_static is not None:
            self.register_buffer("sensor_static", torch.as_tensor(sensor_static, dtype=torch.float32), persistent=False)
        else:
            self.sensor_static = None

    def _resolve_sensor_static(self, sensor_static: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.sensor_static_dim <= 0:
            return torch.empty(self.num_sensors, 0, device=device, dtype=dtype)
        if sensor_static is None:
            sensor_static = self.sensor_static
        if sensor_static is None:
            return torch.zeros(self.num_sensors, self.sensor_static_dim, device=device, dtype=dtype)
        sensor_static = sensor_static.to(device=device, dtype=dtype)
        if sensor_static.shape != (self.num_sensors, self.sensor_static_dim):
            raise ValueError(f"sensor_static must have shape {(self.num_sensors, self.sensor_static_dim)}, got {tuple(sensor_static.shape)}")
        return sensor_static

    def sensor_embedding(self, sensor_static: Optional[torch.Tensor], *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        sensor_id_emb = self.sensor_id_emb.to(device=device, dtype=dtype)
        if self.static_proj is not None:
            st = self._resolve_sensor_static(sensor_static, device, dtype)
            static_emb = self.static_proj(st)
        else:
            static_emb = torch.zeros_like(sensor_id_emb)
        sensor_feat = torch.cat([sensor_id_emb, static_emb], dim=-1)
        return self.sensor_fusion(sensor_feat)  # [N, E]

    def _fuse_time_sensor_2d(self, t_emb: torch.Tensor, sensor_emb: torch.Tensor) -> torch.Tensor:
        # t_emb: [B,E], sensor_emb: [N,E] -> [B,N,E]
        B = t_emb.shape[0]
        N = sensor_emb.shape[0]
        joint_in = torch.cat([ t_emb[:, None, :].expand(B, N, self.embed_dim), sensor_emb[None, :, :].expand(B, N, self.embed_dim)], dim=-1)
        return self.time_sensor_fusion(joint_in)

    def _fuse_time_sensor_3d(self, t_emb: torch.Tensor, sensor_emb: torch.Tensor) -> torch.Tensor:
        # t_emb: [B,L,E], sensor_emb: [N,E] -> [B,L,N,E]
        B, L, _ = t_emb.shape
        N = sensor_emb.shape[0]
        joint_in = torch.cat([t_emb[:, :, None, :].expand(B, L, N, self.embed_dim), sensor_emb[None, None, :, :].expand(B, L, N, self.embed_dim)], dim=-1)
        return self.time_sensor_fusion(joint_in)

    def forward(self, time_feat: torch.Tensor, sensor_static: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return baseline pressure. time_feat can be [B,F] or [B,L,F]. Output is [B,N] or [B,L,N]. """

        if time_feat.ndim not in (2, 3):
            raise ValueError(f"time_feat must be [B,F] or [B,L,F], got {tuple(time_feat.shape)}")

        device, dtype = time_feat.device, time_feat.dtype
        sensor_emb = self.sensor_embedding(sensor_static, device=device, dtype=dtype)  # [N,E]

        if time_feat.ndim == 2:
            t_emb = self.time_proj(time_feat)  # [B,E]
            joint = self._fuse_time_sensor_2d(t_emb, sensor_emb)  # [B,N,E]
            raw = self.head(joint).squeeze(-1)  # [B,N]
            return raw * self.baseline_scale[None, :].to(device=device, dtype=dtype) + self.baseline_bias[None, :].to(device=device, dtype=dtype)

        t_emb = self.time_proj(time_feat)  # [B,L,E]
        joint = self._fuse_time_sensor_3d(t_emb, sensor_emb)  # [B,L,N,E]
        raw = self.head(joint).squeeze(-1)  # [B,L,N]
        return raw * self.baseline_scale[None, None, :].to(device=device, dtype=dtype) + self.baseline_bias[None, None, :].to(device=device, dtype=dtype)

    def set_shared_trainable(self, trainable: bool) -> None:
        for module in (self.static_proj, self.sensor_fusion, self.time_proj, self.time_sensor_fusion, self.head):
            if module is None:
                continue
            for p in module.parameters():
                p.requires_grad = bool(trainable)

        self.sensor_id_emb.requires_grad = bool(trainable)

    def set_state_trainable(self, trainable: bool) -> None:
        self.baseline_scale.requires_grad = bool(trainable)
        self.baseline_bias.requires_grad = bool(trainable)


# -----------------------------------------------------------------------------
# Reliability gate
# -----------------------------------------------------------------------------
class MultiChannelReliabilityGate(nn.Module):
    """Point-wise multi-channel gate for dev/dx/cum trend features.

    It returns [g_dev, g_dx, g_cum] in [gate_min, 1], shape [B,L,N,3].
    """

    def __init__(
        self,
        *,
        time_dim: int,
        sensor_static_dim: int = 0,
        hidden_dim: int = 64,
        gate_min: float = 0.3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.time_dim = int(time_dim)
        self.sensor_static_dim = int(sensor_static_dim)
        self.gate_min = float(gate_min)
        if not (0.0 <= self.gate_min < 1.0):
            raise ValueError("gate_min must be in [0, 1)")
        in_dim = 3 + self.time_dim + self.sensor_static_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 3),
        )

    def forward(
        self,
        dev: torch.Tensor,
        dx: torch.Tensor,
        cum: torch.Tensor,
        time_hist: torch.Tensor,
        sensor_static: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if dev.shape != dx.shape or dev.shape != cum.shape:
            raise ValueError(f"dev/dx/cum shape mismatch: {tuple(dev.shape)}, {tuple(dx.shape)}, {tuple(cum.shape)}")
        if dev.ndim != 3:
            raise ValueError(f"dev must be [B,L,N], got {tuple(dev.shape)}")
        B, L, N = dev.shape
        if time_hist.shape[:2] != (B, L):
            raise ValueError(f"time_hist must have first dims {(B,L)}, got {tuple(time_hist.shape)}")

        parts = [dev[..., None], dx[..., None], cum[..., None]]
        time_b = time_hist[:, :, None, :].expand(B, L, N, time_hist.shape[-1])
        parts.append(time_b)
        if self.sensor_static_dim > 0:
            if sensor_static is None:
                st = torch.zeros(N, self.sensor_static_dim, device=dev.device, dtype=dev.dtype)
            else:
                st = sensor_static.to(device=dev.device, dtype=dev.dtype)
                if st.shape != (N, self.sensor_static_dim):
                    raise ValueError(f"sensor_static must have shape {(N,self.sensor_static_dim)}, got {tuple(st.shape)}")
            parts.append(st[None, None, :, :].expand(B, L, N, self.sensor_static_dim))
        feat = torch.cat(parts, dim=-1)
        logits = self.net(feat)
        return self.gate_min + (1.0 - self.gate_min) * torch.sigmoid(logits)


# -----------------------------------------------------------------------------
# Shared per-sensor trend TCN
# -----------------------------------------------------------------------------
class SharedTrendTCN(nn.Module):
    """A shared temporal encoder applied independently to each sensor."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_channels: int = 128,
        kernel_size: int = 3,
        num_blocks: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_channels = int(hidden_channels)
        self.input_proj = nn.Conv1d(self.input_dim, self.hidden_channels, kernel_size=1)
        self.tcn_blocks = nn.ModuleList(
            [TCNBlock(self.hidden_channels, int(kernel_size), dilation=2**i, dropout=float(dropout)) for i in range(int(num_blocks))]
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: [B,L,N,C] -> tokens [B,N,D]."""
        if feat.ndim != 4:
            raise ValueError(f"feat must be [B,L,N,C], got {tuple(feat.shape)}")
        B, L, N, C = feat.shape
        x = feat.permute(0, 2, 3, 1).contiguous().view(B * N, C, L)  # [B*N,C,L]
        h = self.input_proj(x)
        for block in self.tcn_blocks:
            h = block(h)
        h_last = h[:, :, -1].view(B, N, self.hidden_channels)
        return h_last


# -----------------------------------------------------------------------------
# Sensor-level attention with optional topology bias
# -----------------------------------------------------------------------------
class TopologyBiasedSensorAttention(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        gamma_init: float = 0.0,
        topology_bias_scale_init: float = 1.0,
        topology_bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        if self.dim % self.num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, 3 * self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(self.dim)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.topology_bias_scale = nn.Parameter(torch.tensor(float(topology_bias_scale_init)))
        if topology_bias is not None:
            self.register_buffer("topology_bias", torch.as_tensor(topology_bias, dtype=torch.float32), persistent=False)
        else:
            self.topology_bias = None

    def _resolve_bias(self, topology_bias: Optional[torch.Tensor], *, N: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if topology_bias is None:
            topology_bias = self.topology_bias
        if topology_bias is None:
            return None
        b = topology_bias.to(device=device, dtype=dtype)
        if b.shape == (N, N):
            b = b[None, None, :, :]  # [1,1,N,N]
        elif b.shape == (self.num_heads, N, N):
            b = b[None, :, :, :]  # [1,H,N,N]
        else:
            raise ValueError(f"topology_bias must have shape {(N,N)} or {(self.num_heads,N,N)}, got {tuple(b.shape)}")
        return b

    def forward(self, h: torch.Tensor, topology_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        if h.ndim != 3:
            raise ValueError(f"h must be [B,N,D], got {tuple(h.shape)}")
        B, N, D = h.shape
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B,H,N,d]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        bias = self._resolve_bias(topology_bias, N=N, device=h.device, dtype=h.dtype)
        if bias is not None:
            logits = logits + self.topology_bias_scale.to(dtype=h.dtype, device=h.device) * bias
        attn = torch.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out)
        return self.norm(h + self.gamma.to(dtype=h.dtype, device=h.device) * out)


class BottleneckAdapter(nn.Module):
    def __init__(self, dim: int, adapter_dim: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        adapter_dim = int(adapter_dim) if adapter_dim is not None else max(1, int(dim) // 4)
        self.net = nn.Sequential(
            nn.LayerNorm(int(dim)),
            nn.Linear(int(dim), adapter_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(adapter_dim, int(dim)),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.net(h)


# -----------------------------------------------------------------------------
# Main predictor
# -----------------------------------------------------------------------------
class TimeAnchoredTrendAdaptivePredictor(nn.Module):
    """Time-anchored trend-aware state-adaptive predictor."""

    def __init__(
        self,
        *,
        num_sensors: int,
        time_dim: int = 9,
        sensor_static_dim: int = 3,
        hidden_channels: int = 128,
        baseline_embed_dim: int = 64,
        baseline_hidden_dim: int = 128,
        gate_hidden_dim: int = 64,
        tcn_kernel_size: int = 3,
        tcn_num_blocks: int = 4,
        attention_heads: int = 4,
        adapter_dim: Optional[int] = None,
        dropout: float = 0.1,
        gate_min: float = 0.3,
        attention_gamma_init: float = 0.0,
        topology_bias_scale_init: float = 1.0,
        correction_scale_init: float = 1.0,
        prediction_mode: str = "baseline_corr",
        attention_mode: str = "topology",
        gate_mode: str = "learned",
        trend_channels: str | Sequence[str] = "dev,dx,cum",
        sensor_static: Optional[torch.Tensor] = None,
        topology_bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_sensors = int(num_sensors)
        self.time_dim = int(time_dim)
        self.sensor_static_dim = int(sensor_static_dim)
        self.hidden_channels = int(hidden_channels)
        self.prediction_mode = str(prediction_mode).lower().strip()
        if self.prediction_mode not in {"baseline_corr", "persistence"}:
            raise ValueError("prediction_mode must be one of {'baseline_corr', 'persistence'}")
        self.attention_mode = str(attention_mode).lower().strip()
        if self.attention_mode not in {"topology", "plain", "none"}:
            raise ValueError("attention_mode must be one of {'topology', 'plain', 'none'}")
        self.gate_mode = str(gate_mode).lower().strip()
        if self.gate_mode not in {"learned", "ones"}:
            raise ValueError("gate_mode must be one of {'learned', 'ones'}")
        self.trend_channels = _parse_trend_channels(trend_channels)

        if sensor_static is not None:
            sensor_static = torch.as_tensor(sensor_static, dtype=torch.float32)
            if sensor_static.shape != (self.num_sensors, self.sensor_static_dim):
                raise ValueError(f"sensor_static must have shape {(self.num_sensors, self.sensor_static_dim)}, got {tuple(sensor_static.shape)}")
            self.register_buffer("sensor_static", sensor_static, persistent=False)
        else:
            self.sensor_static = None

        self.baseline = TimeStaticBaseline(
            num_sensors=self.num_sensors,
            time_dim=self.time_dim,
            sensor_static_dim=self.sensor_static_dim,
            embed_dim=int(baseline_embed_dim),
            hidden_dim=int(baseline_hidden_dim),
            dropout=float(dropout),
            sensor_static=sensor_static,
        )
        self.gate = MultiChannelReliabilityGate(
            time_dim=self.time_dim,
            sensor_static_dim=self.sensor_static_dim,
            hidden_dim=int(gate_hidden_dim),
            gate_min=float(gate_min),
            dropout=float(dropout),
        )

        trend_input_dim = len(self.trend_channels) + self.time_dim + self.sensor_static_dim
        self.trend_tcn = SharedTrendTCN(
            input_dim=trend_input_dim,
            hidden_channels=self.hidden_channels,
            kernel_size=int(tcn_kernel_size),
            num_blocks=int(tcn_num_blocks),
            dropout=float(dropout),
        )
        self.sensor_attention = TopologyBiasedSensorAttention(
            dim=self.hidden_channels,
            num_heads=int(attention_heads),
            dropout=float(dropout),
            gamma_init=float(attention_gamma_init),
            topology_bias_scale_init=float(topology_bias_scale_init),
            topology_bias=topology_bias,
        )
        self.state_adapter = BottleneckAdapter(self.hidden_channels, adapter_dim=adapter_dim, dropout=float(dropout))
        self.correction_head = nn.Sequential(
            nn.LayerNorm(self.hidden_channels),
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_channels, 1),
        )
        self.correction_scale = nn.Parameter(torch.tensor(float(correction_scale_init)))

        # Final sensor-wise observation calibration parameters.
        self.sensor_affine_scale = nn.Parameter(torch.ones(self.num_sensors))
        self.sensor_affine_bias = nn.Parameter(torch.zeros(self.num_sensors))

    # -------------------------- feature helpers --------------------------
    def _resolve_sensor_static(self, sensor_static: Optional[torch.Tensor], *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.sensor_static_dim <= 0:
            return torch.empty(self.num_sensors, 0, device=device, dtype=dtype)
        if sensor_static is None:
            sensor_static = self.sensor_static
        if sensor_static is None:
            return torch.zeros(self.num_sensors, self.sensor_static_dim, device=device, dtype=dtype)
        sensor_static = sensor_static.to(device=device, dtype=dtype)
        if sensor_static.shape != (self.num_sensors, self.sensor_static_dim):
            raise ValueError(f"sensor_static must have shape {(self.num_sensors, self.sensor_static_dim)}, got {tuple(sensor_static.shape)}")
        return sensor_static

    @staticmethod
    def _first_difference(x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        return dx

    @staticmethod
    def _cum_change(x: torch.Tensor) -> torch.Tensor:
        return x - x[:, :1, :]

    def _make_trend_input(
        self,
        *,
        dev: torch.Tensor,
        dx: torch.Tensor,
        cum: torch.Tensor,
        gates: torch.Tensor,
        time_hist: torch.Tensor,
        sensor_static: torch.Tensor,
    ) -> torch.Tensor:
        B, L, N = dev.shape
        channel_map = {
            "dev": (dev, 0),
            "dx": (dx, 1),
            "cum": (cum, 2),
        }
        gated_channels: List[torch.Tensor] = []
        for name in self.trend_channels:
            value, gate_idx = channel_map[name]
            gated_channels.append(gates[..., gate_idx] * value)
        gated = torch.stack(gated_channels, dim=-1)  # [B,L,N,C_trend]
        time_b = time_hist[:, :, None, :].expand(B, L, N, self.time_dim)
        if self.sensor_static_dim > 0:
            static_b = sensor_static[None, None, :, :].expand(B, L, N, self.sensor_static_dim)
            return torch.cat([gated, time_b, static_b], dim=-1)
        return torch.cat([gated, time_b], dim=-1)

    # -------------------------- forward --------------------------
    def forward(
        self,
        x_hist: torch.Tensor,
        time_hist: torch.Tensor,
        time_target: Optional[torch.Tensor] = None,
        *,
        sensor_static: Optional[torch.Tensor] = None,
        topology_bias: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        if x_hist.ndim != 3:
            raise ValueError(f"x_hist must be [B,L,N], got {tuple(x_hist.shape)}")
        if time_hist.ndim != 3:
            raise ValueError(f"time_hist must be [B,L,F], got {tuple(time_hist.shape)}")
        B, L, N = x_hist.shape
        if N != self.num_sensors:
            raise ValueError(f"x_hist has N={N}, expected {self.num_sensors}")
        if time_hist.shape[0] != B or time_hist.shape[1] != L or time_hist.shape[2] != self.time_dim:
            raise ValueError(f"time_hist shape mismatch, got {tuple(time_hist.shape)}, expected [B,L,{self.time_dim}]")
        if time_target is None:
            time_target = time_hist[:, -1, :]
        if time_target.shape != (B, self.time_dim):
            raise ValueError(f"time_target must have shape {(B,self.time_dim)}, got {tuple(time_target.shape)}")

        st = self._resolve_sensor_static(sensor_static, device=x_hist.device, dtype=x_hist.dtype)

        # Baseline anchor
        p_base_hist = self.baseline(time_hist, st)      # [B,L,N]
        p_base_target = self.baseline(time_target, st)  # [B,N]

        # Derived pressure channels
        dev = x_hist - p_base_hist
        dx = self._first_difference(x_hist)
        cum = self._cum_change(x_hist)

        if self.gate_mode == "learned":
            gates = self.gate(dev, dx, cum, time_hist, st)  # [B,L,N,3]
        elif self.gate_mode == "ones":
            gates = torch.ones(B, L, N, 3, device=x_hist.device, dtype=x_hist.dtype)
        else:
            raise RuntimeError(f"Unhandled gate_mode={self.gate_mode}")
        trend_input = self._make_trend_input(dev=dev, dx=dx, cum=cum, gates=gates, time_hist=time_hist, sensor_static=st)

        h = self.trend_tcn(trend_input)  # [B,N,D]
        if self.attention_mode == "topology":
            h = self.sensor_attention(h, topology_bias=topology_bias)
        elif self.attention_mode == "plain":
            h = self.sensor_attention(h, topology_bias=None)
        elif self.attention_mode == "none":
            pass
        else:
            raise RuntimeError(f"Unhandled attention_mode={self.attention_mode}")
        h = self.state_adapter(h)
        corr = self.correction_head(h).squeeze(-1) * self.correction_scale.to(device=x_hist.device, dtype=x_hist.dtype)
        if self.prediction_mode == "baseline_corr":
            pred_anchor = p_base_target
        elif self.prediction_mode == "persistence":
            pred_anchor = x_hist[:, -1, :]
        else:
            raise RuntimeError(f"Unhandled prediction_mode={self.prediction_mode}")
        pred_raw = pred_anchor + corr
        pred = pred_raw * self.sensor_affine_scale[None, :].to(device=x_hist.device, dtype=x_hist.dtype) + self.sensor_affine_bias[None, :].to(device=x_hist.device, dtype=x_hist.dtype)

        if not return_dict:
            return pred
        return {
            "pred": pred,
            "pred_raw": pred_raw,
            "p_base": p_base_target,
            "pred_anchor": pred_anchor,
            "corr": corr,
            "p_base_hist": p_base_hist,
            "dev": dev,
            "dx": dx,
            "cum": cum,
            "gates": gates,
        }

    # -------------------------- adaptation modes --------------------------
    @staticmethod
    def _set_module_trainable(module: nn.Module, trainable: bool) -> None:
        for p in module.parameters():
            p.requires_grad = bool(trainable)

    def _set_all_trainable(self, trainable: bool) -> None:
        for p in self.parameters():
            p.requires_grad = bool(trainable)

    def set_adapt_mode(
        self,
        mode: str,
        *,
        train_adapter_in_calibration: bool = False,
        last_n_tcn_blocks: int = 1,
    ) -> None:
        """Set trainable parameters for common training/adaptation stages.

        Modes
        -----
        full:
            Train all modules. Intended for large-scale pretraining.
        state_adapter:
            Freeze trend TCN and baseline shared trunk. Train baseline state affine,
            reliability gate, sensor attention, state adapter, correction head and final sensor affine.
        state_head:
            More conservative state adaptation: train baseline state affine, correction head and final sensor affine only.
        calibration:
            Observation calibration: train baseline state affine and final sensor affine; optionally train state adapter.
        last_blocks:
            state_adapter + additionally unfreeze the last N TCN blocks.
        """
        m = str(mode).lower().strip()
        if m == "full":
            self._set_all_trainable(True)
            return

        # Start from frozen.
        self._set_all_trainable(False)

        if m == "state_adapter":
            self.baseline.set_state_trainable(True)
            self._set_module_trainable(self.gate, True)
            self._set_module_trainable(self.sensor_attention, True)
            self._set_module_trainable(self.state_adapter, True)
            self._set_module_trainable(self.correction_head, True)
            self.correction_scale.requires_grad = True
            self.sensor_affine_scale.requires_grad = True
            self.sensor_affine_bias.requires_grad = True
            return

        if m == "state_head":
            self.baseline.set_state_trainable(True)
            self._set_module_trainable(self.correction_head, True)
            self.correction_scale.requires_grad = True
            self.sensor_affine_scale.requires_grad = True
            self.sensor_affine_bias.requires_grad = True
            return

        if m == "calibration":
            self.baseline.set_state_trainable(True)
            self.sensor_affine_scale.requires_grad = True
            self.sensor_affine_bias.requires_grad = True
            if bool(train_adapter_in_calibration):
                self._set_module_trainable(self.state_adapter, True)
            return

        if m == "last_blocks":
            self.set_adapt_mode("state_adapter")
            n = max(0, int(last_n_tcn_blocks))
            if n > 0:
                for block in self.trend_tcn.tcn_blocks[-n:]:
                    self._set_module_trainable(block, True)
            return

        raise ValueError(f"Unknown adapt mode: {mode}")

    def trainable_parameter_summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {"trainable": 0, "frozen": 0, "total": 0}
        for p in self.parameters():
            n = int(p.numel())
            out["total"] += n
            if p.requires_grad:
                out["trainable"] += n
            else:
                out["frozen"] += n
        return out


# -----------------------------------------------------------------------------
# Loss
# -----------------------------------------------------------------------------
class AdaptivePredictorLoss(nn.Module):
    """Composite loss for ``TimeAnchoredTrendAdaptivePredictor``.

    Expected model output is the dictionary returned by ``model(..., return_dict=True)``.
    A plain tensor output is also accepted and treated as the final prediction.

    Components
    ----------
    pred:
        Supervise final prediction against ``batch[target_key]``.
    base:
        Lightly supervise the time/static baseline anchor against the same target.
        This discourages the correction branch from learning the entire pressure level.
    corr:
        L2 regularization on the correction term.
    gate_clean:
        On clean/stable samples, softly encourage gates to stay open.
    gate_smooth:
        Optional temporal smoothness regularization on gates.

    Notes
    -----
    ``bucket_weights`` can reweight samples by their dataset bucket, e.g.
    {"clean": 1.0, "cross_onset": 1.0, "post_onset": 1.0, "stable": 1.0}.
    """

    def __init__(
        self,
        *,
        target_key: str = "y",
        pred_key: str = "pred",
        base_key: str = "p_base",
        corr_key: str = "corr",
        gates_key: str = "gates",
        bucket_key: str = "bucket",
        loss_type: str = "huber",
        huber_delta: float = 1.0,
        lambda_pred: float = 1.0,
        lambda_base: float = 0.2,
        lambda_corr: float = 1e-4,
        lambda_gate_clean: float = 1e-2,
        lambda_gate_smooth: float = 0.0,
        bucket_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.target_key = str(target_key)
        self.pred_key = str(pred_key)
        self.base_key = str(base_key)
        self.corr_key = str(corr_key)
        self.gates_key = str(gates_key)
        self.bucket_key = str(bucket_key)
        self.loss_type = str(loss_type).lower().strip()
        self.huber_delta = float(huber_delta)
        self.lambda_pred = float(lambda_pred)
        self.lambda_base = float(lambda_base)
        self.lambda_corr = float(lambda_corr)
        self.lambda_gate_clean = float(lambda_gate_clean)
        self.lambda_gate_smooth = float(lambda_gate_smooth)
        self.bucket_weights = {str(k): float(v) for k, v in (bucket_weights or {}).items()}
        if self.huber_delta <= 0:
            raise ValueError("huber_delta must be positive")
        if self.loss_type not in {"huber", "smooth_l1", "mse", "l1"}:
            raise ValueError(f"Unknown loss_type={loss_type}")

    def _as_output_dict(self, model_out: Any) -> Dict[str, torch.Tensor]:
        if isinstance(model_out, dict):
            return model_out
        if torch.is_tensor(model_out):
            return {self.pred_key: model_out}
        raise TypeError(f"model_out must be a tensor or dict, got {type(model_out)!r}")

    def _pointwise_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type in {"huber", "smooth_l1"}:
            err = pred - target
            abs_err = err.abs()
            beta = torch.as_tensor(self.huber_delta, device=pred.device, dtype=pred.dtype)
            return torch.where(abs_err < beta, 0.5 * err.pow(2) / beta, abs_err - 0.5 * beta)
        if self.loss_type == "mse":
            return (pred - target).pow(2)
        if self.loss_type == "l1":
            return (pred - target).abs()
        raise RuntimeError(f"Unhandled loss_type={self.loss_type}")

    def _bucket_list(self, batch: Dict[str, Any], B: int) -> Optional[list[str]]:
        buckets = batch.get(self.bucket_key)
        if buckets is None:
            return None
        if isinstance(buckets, str):
            out = [buckets]
        elif isinstance(buckets, (list, tuple)):
            out = [str(x) for x in buckets]
        else:
            try:
                out = [str(x) for x in list(buckets)]
            except Exception:
                return None
        if len(out) != B:
            return None
        return out

    def _sample_weights(self, batch: Dict[str, Any], *, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        weights = torch.ones(B, device=device, dtype=dtype)
        if not self.bucket_weights:
            return weights
        buckets = self._bucket_list(batch, B)
        if buckets is None:
            return weights
        vals = [float(self.bucket_weights.get(b, 1.0)) for b in buckets]
        return torch.tensor(vals, device=device, dtype=dtype)

    @staticmethod
    def _weighted_mean(per_sample: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        denom = weights.sum().clamp_min(1e-12)
        return (per_sample * weights).sum() / denom

    def _prediction_term(self, pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        point = self._pointwise_loss(pred, target)
        per_sample = point.reshape(point.shape[0], -1).mean(dim=1)
        return self._weighted_mean(per_sample, weights)

    def _gate_clean_term(self, gates: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        B = int(gates.shape[0])
        buckets = self._bucket_list(batch, B)
        per_sample = (1.0 - gates).pow(2).reshape(B, -1).mean(dim=1)
        if buckets is None:
            return per_sample.mean()
        mask_vals = [1.0 if b in {"clean", "stable"} else 0.0 for b in buckets]
        mask = torch.tensor(mask_vals, device=gates.device, dtype=gates.dtype)
        if float(mask.sum().item()) <= 0.0:
            return gates.new_tensor(0.0)
        return (per_sample * mask).sum() / mask.sum().clamp_min(1e-12)

    def _gate_smooth_term(self, gates: torch.Tensor) -> torch.Tensor:
        if gates.ndim < 3 or gates.shape[1] <= 1:
            return gates.new_tensor(0.0)
        return (gates[:, 1:] - gates[:, :-1]).pow(2).mean()

    def forward(self, model_out: Any, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        out = self._as_output_dict(model_out)
        if self.pred_key not in out:
            raise KeyError(f"model_out does not contain pred_key={self.pred_key!r}")
        if self.target_key not in batch:
            raise KeyError(f"batch does not contain target_key={self.target_key!r}")

        pred = out[self.pred_key]
        target = batch[self.target_key].to(device=pred.device, dtype=pred.dtype)
        if pred.shape != target.shape:
            raise ValueError(f"Prediction/target shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")

        B = int(pred.shape[0])
        weights = self._sample_weights(batch, B=B, device=pred.device, dtype=pred.dtype)

        loss_pred = self._prediction_term(pred, target, weights)
        zero = pred.new_tensor(0.0)

        loss_base = zero
        if self.lambda_base != 0.0 and self.base_key in out and out[self.base_key] is not None:
            p_base = out[self.base_key]
            if p_base.shape != target.shape:
                raise ValueError(f"Base/target shape mismatch: {tuple(p_base.shape)} vs {tuple(target.shape)}")
            loss_base = self._prediction_term(p_base, target, weights)

        loss_corr = zero
        if self.lambda_corr != 0.0 and self.corr_key in out and out[self.corr_key] is not None:
            corr = out[self.corr_key]
            loss_corr = corr.pow(2).mean()

        loss_gate_clean = zero
        loss_gate_smooth = zero
        if self.gates_key in out and out[self.gates_key] is not None:
            gates = out[self.gates_key]
            if self.lambda_gate_clean != 0.0:
                loss_gate_clean = self._gate_clean_term(gates, batch)
            if self.lambda_gate_smooth != 0.0:
                loss_gate_smooth = self._gate_smooth_term(gates)

        total = (
            self.lambda_pred * loss_pred
            + self.lambda_base * loss_base
            + self.lambda_corr * loss_corr
            + self.lambda_gate_clean * loss_gate_clean
            + self.lambda_gate_smooth * loss_gate_smooth
        )

        return {
            "loss": total,
            "loss_pred": loss_pred.detach(),
            "loss_base": loss_base.detach(),
            "loss_corr": loss_corr.detach(),
            "loss_gate_clean": loss_gate_clean.detach(),
            "loss_gate_smooth": loss_gate_smooth.detach(),
            "lambda_pred": pred.new_tensor(self.lambda_pred),
            "lambda_base": pred.new_tensor(self.lambda_base),
            "lambda_corr": pred.new_tensor(self.lambda_corr),
            "lambda_gate_clean": pred.new_tensor(self.lambda_gate_clean),
            "lambda_gate_smooth": pred.new_tensor(self.lambda_gate_smooth),
        }


# Backward-friendly alias.
AdaptivePredictor = TimeAnchoredTrendAdaptivePredictor
