"""
run_pipeline.py
Closed-loop WDS pipeline runner for pipeline_generation.py datasets.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.datasets import make_time_features
from src.models.lightweight_predictor import LightweightTCNPredictor
from src.models.detector import LeakDetector


# -----------------------------------------------------------------------------
# Fixed script paths / default adaptation templates
# -----------------------------------------------------------------------------

SCRIPT_CANDIDATES = {
    "calibrate": ["scripts/calibrate_known_state.py"],
    "normal_generation": ["src/data_gen/normal_generation.py"],
    "train_predictor": ["scripts/train_lightweight_predictor.py"],
    "inc_leak_generation": ["src/data_gen/inc_leak_generation.py"],
    "train_detector": ["scripts/train_detector.py"],
}


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------

def now() -> str:
    return pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def parse_duration(s: str | pd.Timedelta) -> pd.Timedelta:
    if isinstance(s, pd.Timedelta):
        return s
    s = str(s).strip().lower()
    if s.endswith("min"):
        return pd.Timedelta(minutes=float(s[:-3]))
    if s.endswith("h"):
        return pd.Timedelta(hours=float(s[:-1]))
    if s.endswith("d"):
        return pd.Timedelta(days=float(s[:-1]))
    if s.endswith("m") and s[:-1].replace(".", "", 1).isdigit():
        return pd.Timedelta(minutes=float(s[:-1]))
    return pd.Timedelta(s)


def parse_csv_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def sanitize_id(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_") or "item"


def pick_device(device: str) -> torch.device:
    if str(device) == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        used = []
        for i in range(torch.cuda.device_count()):
            free_mem, total_mem = torch.cuda.mem_get_info(i)
            used.append(total_mem - free_mem)
        return torch.device(f"cuda:{int(np.argmin(used))}")
    return torch.device(str(device))


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return obj


def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: str | Path, obj: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return int(default)
        return int(x)
    except Exception:
        return int(default)


def resolve_script_path(kind: str) -> Path:
    candidates = SCRIPT_CANDIDATES[kind]
    here = Path(__file__).resolve().parent
    cwd = Path.cwd()
    for rel in candidates:
        p = cwd / rel
        if p.exists():
            return p
    for rel in candidates:
        p = here / Path(rel).name
        if p.exists():
            return p
    # Return first canonical path for clear error messages / command logging.
    return cwd / candidates[0]


def copy_file(src: str | Path, dst: str | Path, *, overwrite: bool = True) -> Path:
    src_p = Path(src)
    dst_p = Path(dst)
    if not src_p.exists():
        raise FileNotFoundError(f"source file not found: {src_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if dst_p.exists() and not overwrite:
        raise FileExistsError(f"destination exists: {dst_p}")
    shutil.copy2(src_p, dst_p)
    return dst_p


def remove_dir(path: str | Path, *, keep: bool, quiet: bool = False) -> None:
    p = Path(path)
    if keep or not p.exists():
        return
    if not p.is_dir():
        raise ValueError(f"Refusing to remove non-directory path: {p}")
    shutil.rmtree(p)
    if not quiet:
        print(f"{now()} [CLEANUP] removed {p}")


def run_command(cmd: List[str], *, log_dir: Path, name: str, quiet: bool = False) -> Dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not quiet:
        print(f"{now()} [CMD] {name}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    dt = time.time() - t0
    (log_dir / f"{name}.cmd.json").write_text(json.dumps(cmd, ensure_ascii=False, indent=2), encoding="utf-8")
    (log_dir / f"{name}.stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (log_dir / f"{name}.stderr.txt").write_text(proc.stderr, encoding="utf-8")
    info = {"name": name, "cmd": cmd, "returncode": int(proc.returncode), "elapsed_sec": float(dt)}
    if not quiet:
        print(f"{now()} [CMD] {name} done rc={proc.returncode} elapsed={dt:.1f}s")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {name}, rc={proc.returncode}; see {log_dir}")
    return info


# -----------------------------------------------------------------------------
# Scenario IO
# -----------------------------------------------------------------------------

def read_pressure_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"pressure CSV not found: {p}")
    df = pd.read_csv(p)
    if df.shape[1] < 2:
        raise ValueError(f"pressure CSV must contain datetime + sensors: {p}")
    ts = pd.to_datetime(df.iloc[:, 0], utc=False, errors="raise")
    vals = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    vals.index = pd.DatetimeIndex(ts)
    vals.columns = [str(c) for c in df.columns[1:]]
    return vals.astype(float).sort_index()


def load_true_events(scenario_dir: str | Path) -> List[Dict[str, Any]]:
    obj = load_json(Path(scenario_dir) / "events.json")
    events = obj.get("events", [])
    if not isinstance(events, list):
        raise ValueError("events.json must contain list field 'events'")
    out = []
    for i, ev in enumerate(events, start=1):
        e = dict(ev)
        e.setdefault("event_id", f"E{i:03d}")
        e["pipe_id"] = str(e["pipe_id"])
        e["start_datetime"] = str(pd.Timestamp(e["start_datetime"]))
        e["end_datetime"] = str(pd.Timestamp(e.get("end_datetime", obj.get("end_datetime"))))
        e["leak_diameter_m"] = float(e["leak_diameter_m"])
        out.append(e)
    out.sort(key=lambda x: pd.Timestamp(x["start_datetime"]))
    return out


def infer_dataset_seed(scenario_dir: str | Path, fallback: int) -> int:
    meta_path = Path(scenario_dir) / "meta.json"
    if not meta_path.exists():
        return int(fallback)
    try:
        meta = load_json(meta_path)
        pg = meta.get("pipeline_generation", {})
        if isinstance(pg, dict) and "seed" in pg:
            return int(pg["seed"])
        cm = meta.get("config_meta", {})
        if isinstance(cm, dict) and "random_seed" in cm:
            return int(cm["random_seed"])
    except Exception:
        return int(fallback)
    return int(fallback)


# -----------------------------------------------------------------------------
# INP pipe order and distance oracle
# -----------------------------------------------------------------------------

def load_pipe_ids_from_inp(inp_path: str | Path) -> List[str]:
    pipe_ids: List[str] = []
    current_section: Optional[str] = None
    with Path(inp_path).open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current_section = line[1:-1].strip().upper()
                continue
            if current_section == "PIPES":
                toks = line.split()
                if toks:
                    pipe_ids.append(str(toks[0]))
    if not pipe_ids:
        raise ValueError(f"No pipe ids found in [PIPES] section: {inp_path}")
    return pipe_ids


def _parse_epanet_links_with_length(inp_path: str | Path, eps: float = 0.1) -> Dict[str, Tuple[str, str, float]]:
    links: Dict[str, Tuple[str, str, float]] = {}
    current_section: Optional[str] = None
    with Path(inp_path).open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current_section = line[1:-1].strip().upper()
                continue
            toks = line.split()
            if current_section == "PIPES" and len(toks) >= 4:
                try:
                    length = float(toks[3])
                except Exception:
                    length = 1.0
                links[str(toks[0])] = (str(toks[1]), str(toks[2]), float(length))
            elif current_section in {"PUMPS", "VALVES"} and len(toks) >= 3:
                links[str(toks[0])] = (str(toks[1]), str(toks[2]), float(eps))
    return links


def _dijkstra(adj: List[List[Tuple[int, float]]], start: int) -> np.ndarray:
    n = len(adj)
    dist = np.full(n, np.inf, dtype=np.float64)
    dist[int(start)] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, int(start))]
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


class PipeDistanceOracle:
    def __init__(self, inp_path: str | Path, pipe_ids_in_order: Sequence[str], eps: float = 0.1) -> None:
        self.pipe_ids_in_order = [str(x) for x in pipe_ids_in_order]
        self.pipe_to_idx = {pid: i for i, pid in enumerate(self.pipe_ids_in_order)}
        links_all = _parse_epanet_links_with_length(inp_path, eps=float(eps))
        if not links_all:
            raise ValueError("No links parsed from inp; cannot compute distance metrics")
        node_set = set()
        for n1, n2, _length in links_all.values():
            node_set.add(n1)
            node_set.add(n2)
        self.node_names = sorted(node_set)
        self.node_to_idx = {n: i for i, n in enumerate(self.node_names)}
        self.node_adj: List[List[Tuple[int, float]]] = [[] for _ in range(len(self.node_names))]
        for _lid, (n1, n2, length) in links_all.items():
            u = self.node_to_idx[n1]
            v = self.node_to_idx[n2]
            w = float(length) if np.isfinite(float(length)) else 1.0
            self.node_adj[u].append((v, w))
            self.node_adj[v].append((u, w))
        self.pipe_ends = np.zeros((len(self.pipe_ids_in_order), 2), dtype=np.int32)
        self.pipe_len = np.zeros((len(self.pipe_ids_in_order),), dtype=np.float32)
        for i, pid in enumerate(self.pipe_ids_in_order):
            if pid not in links_all:
                raise ValueError(f"pipe_id {pid!r} not found in inp links")
            n1, n2, length = links_all[pid]
            self.pipe_ends[i, 0] = self.node_to_idx[n1]
            self.pipe_ends[i, 1] = self.node_to_idx[n2]
            self.pipe_len[i] = float(length) if np.isfinite(float(length)) else 1.0
        self.node_dist_cache: Dict[int, np.ndarray] = {}

    def _node_dists(self, start: int) -> np.ndarray:
        start = int(start)
        if start not in self.node_dist_cache:
            self.node_dist_cache[start] = _dijkstra(self.node_adj, start)
        return self.node_dist_cache[start]

    def pipe_distance(self, p: int, q: int) -> float:
        if int(p) == int(q):
            return 0.0
        up, vp = int(self.pipe_ends[p, 0]), int(self.pipe_ends[p, 1])
        uq, vq = int(self.pipe_ends[q, 0]), int(self.pipe_ends[q, 1])
        d_up = self._node_dists(up)
        d_vp = self._node_dists(vp)
        dmin = min(float(d_up[uq]), float(d_up[vq]), float(d_vp[uq]), float(d_vp[vq]))
        return float(dmin + 0.5 * float(self.pipe_len[p]) + 0.5 * float(self.pipe_len[q]))

    def pipe_distance_by_id(self, pipe_a: str, pipe_b: str) -> float:
        if str(pipe_a) not in self.pipe_to_idx or str(pipe_b) not in self.pipe_to_idx:
            return float("nan")
        return self.pipe_distance(self.pipe_to_idx[str(pipe_a)], self.pipe_to_idx[str(pipe_b)])


# -----------------------------------------------------------------------------
# Model loading and online inference
# -----------------------------------------------------------------------------

def load_predictor(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any], List[str], np.ndarray, np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_family = str(ckpt.get("model_family", ckpt.get("arch", ""))).lower()
    if model_family != "lightweight_tcn":
        raise ValueError(f"Only lightweight_tcn predictor checkpoints are supported, got {model_family!r}")
    model_config = dict(ckpt.get("model_config", {}))
    if not model_config:
        raise ValueError("predictor checkpoint missing model_config")
    model = LightweightTCNPredictor(**model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    sensor_ids = [str(x) for x in ckpt["sensor_ids"]]
    mean = np.asarray(ckpt.get("standardizer_mean"), dtype=np.float32)
    std = np.asarray(ckpt.get("standardizer_std"), dtype=np.float32)
    if mean.size != len(sensor_ids) or std.size != len(sensor_ids):
        raise ValueError("predictor checkpoint standardizer shape does not match sensor_ids")
    return model, ckpt, sensor_ids, mean, std


def load_detector(
    ckpt_path: str | Path,
    inp_path: str | Path,
    *,
    sensor_ids: Sequence[str],
    device: torch.device,
    args: argparse.Namespace,
) -> Tuple[LeakDetector, Dict[str, Any], List[str]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_args = dict(ckpt.get("args", {}) or {})

    ckpt_sensor_ids = ckpt.get("sensor_ids", None)
    if ckpt_sensor_ids is None or len(ckpt_sensor_ids) == 0:
        raise ValueError("detector checkpoint missing non-empty sensor_ids")
    ckpt_sensor_ids = [str(x) for x in ckpt_sensor_ids]
    if ckpt_sensor_ids != list(map(str, sensor_ids)):
        raise ValueError("sensor_ids mismatch between predictor checkpoint and detector checkpoint")

    pipe_ids_raw = ckpt.get("pipe_ids_in_order", None)
    if pipe_ids_raw is None or len(pipe_ids_raw) == 0:
        raise ValueError("detector checkpoint missing non-empty pipe_ids_in_order; cannot map pipe logits safely")
    pipe_ids = [str(x) for x in pipe_ids_raw]
    inp_pipe_ids = set(load_pipe_ids_from_inp(inp_path))
    missing_pipe_ids = [pid for pid in pipe_ids if pid not in inp_pipe_ids]
    if missing_pipe_ids:
        raise ValueError(f"detector pipe_ids_in_order contains pipes not found in INP [PIPES]: {missing_pipe_ids[:10]}")

    def cfg(name: str, default: Any) -> Any:
        return ckpt_args.get(name, getattr(args, name, default))

    detector = LeakDetector(
        inp_path=str(inp_path),
        sensor_node_ids=ckpt_sensor_ids,
        pipe_ids_in_order=pipe_ids,
        sensor_hidden=int(cfg("dt_sensor_hidden", 128)),
        pipe_hidden=int(cfg("dt_pipe_hidden", 128)),
        refine_layers=int(cfg("dt_refine_layers", 2)),
        head_hidden=int(cfg("dt_head_hidden", 384)),
        dropout=float(cfg("dt_dropout", 0.1)),
        input_mode=str(cfg("dt_input_mode", "residual")),
        triple_channels=str(cfg("dt_triple_channels", "obs,pred,residual")),
        triple_channel_scales=cfg("dt_triple_channel_scales", None),
        num_heads=int(cfg("dt_num_heads", 4)),
        pe_dim=int(cfg("dt_pe_dim", 16)),
        anchor_k=int(cfg("dt_anchor_k", 6)),
    )
    state = ckpt.get("model_state", ckpt)
    detector.load_state_dict(state)
    detector.to(device)
    detector.eval()
    return detector, ckpt, pipe_ids


def find_tensor_by_keys(out: Any, keys: Sequence[str]) -> Optional[torch.Tensor]:
    if isinstance(out, dict):
        for k in keys:
            if k in out and torch.is_tensor(out[k]):
                return out[k]
    return None


def extract_pipe_logits(out: Any, *, num_pipes: int) -> torch.Tensor:
    if not isinstance(out, dict) or "pipe_logits" not in out or not torch.is_tensor(out["pipe_logits"]):
        raise KeyError("detector output must contain tensor key 'pipe_logits'")
    logits = out["pipe_logits"].detach()
    if logits.dim() != 2:
        raise ValueError(f"pipe_logits must have shape (B,P), got {tuple(logits.shape)}")
    if int(logits.shape[1]) != int(num_pipes):
        raise ValueError(f"pipe_logits width={logits.shape[1]} does not match num_pipes={num_pipes}")
    return logits


def extract_det_logits(out: Any) -> torch.Tensor:
    if not isinstance(out, dict) or "det_logit" not in out or not torch.is_tensor(out["det_logit"]):
        raise KeyError("detector output must contain tensor key 'det_logit'")
    det_logit = out["det_logit"].detach()
    if det_logit.dim() == 2 and int(det_logit.shape[1]) == 1:
        det_logit = det_logit[:, 0]
    elif det_logit.dim() != 1:
        raise ValueError(f"det_logit must have shape (B,) or (B,1), got {tuple(det_logit.shape)}")
    return det_logit


def extract_severity_values(out: Any, *, severity_scale: float, severity_output_mode: str) -> torch.Tensor:
    if not isinstance(out, dict) or "severity_pred" not in out or not torch.is_tensor(out["severity_pred"]):
        raise KeyError("detector output must contain tensor key 'severity_pred'")
    sev = out["severity_pred"].detach()
    if sev.dim() == 2 and int(sev.shape[1]) == 1:
        sev = sev[:, 0]
    elif sev.dim() != 1:
        raise ValueError(f"severity_pred must have shape (B,) or (B,1), got {tuple(sev.shape)}")

    vals = sev.to(dtype=torch.float64)
    mode = str(severity_output_mode).lower()
    if mode == "normalized":
        vals = torch.clamp(vals, 0.0, 1.0) * float(severity_scale)
    elif mode == "m3h":
        vals = torch.clamp(vals, min=0.0)
    else:
        raise ValueError("severity_output_mode must be normalized or m3h")
    return vals


def build_predictor_outputs_from_segment(
    predictor: nn.Module,
    noisy_seg: torch.Tensor,
    time_seg: torch.Tensor,
    l_pred: int,
    l_det: int,
    device: torch.device,
) -> torch.Tensor:
    if noisy_seg.dim() == 2:
        noisy_seg = noisy_seg.unsqueeze(0)
        time_seg = time_seg.unsqueeze(0)
        squeeze_back = True
    else:
        squeeze_back = False
    bsz, seg_len, n_sensor = noisy_seg.shape
    if seg_len != int(l_pred) + int(l_det):
        raise ValueError(f"segment length mismatch: got {seg_len}, expected {int(l_pred)+int(l_det)}")
    noisy_seg = noisy_seg.to(device)
    time_seg = time_seg.to(device)
    xs = []
    ts = []
    for kk in range(int(l_det)):
        k = int(l_pred) + kk
        xs.append(noisy_seg[:, k - int(l_pred): k, :])
        ts.append(time_seg[:, k - int(l_pred): k, :])
    x = torch.cat(xs, dim=0)
    tfeat = torch.cat(ts, dim=0)
    y_hat = predictor(x, tfeat, return_dict=False)
    if isinstance(y_hat, dict):
        y_hat = y_hat["pred"]
    if y_hat.dim() != 2:
        raise ValueError(f"Predictor output must have shape (B,N), got {tuple(y_hat.shape)}")
    if int(y_hat.shape[1]) != int(n_sensor):
        raise ValueError(f"Predictor output sensor dimension mismatch: got {y_hat.shape[1]}, expected {n_sensor}")
    pred = y_hat.view(int(l_det), bsz, n_sensor).transpose(0, 1).contiguous()
    return pred.squeeze(0) if squeeze_back else pred


@torch.no_grad()
def run_detector_at_index(
    *,
    predictor: nn.Module,
    detector: LeakDetector,
    obs_std: np.ndarray,
    time_feat: np.ndarray,
    timestamps: pd.DatetimeIndex,
    t_idx: int,
    l_pred: int,
    l_det: int,
    pipe_ids_in_order: Sequence[str],
    device: torch.device,
    severity_scale: float,
    severity_output_mode: str,
    topk_for_debug: int = 30,
) -> Dict[str, Any]:
    seg_len = int(l_pred) + int(l_det)
    if int(t_idx) < seg_len - 1:
        raise ValueError("t_idx is too early for detector segment")
    sl = slice(int(t_idx) - seg_len + 1, int(t_idx) + 1)
    noisy_seg = torch.from_numpy(np.asarray(obs_std[sl], dtype=np.float32)).unsqueeze(0).to(device)
    time_seg = torch.from_numpy(np.asarray(time_feat[sl], dtype=np.float32)).unsqueeze(0).to(device)
    obs_seq = noisy_seg[:, int(l_pred):, :]
    pred_seq = build_predictor_outputs_from_segment(predictor, noisy_seg, time_seg, l_pred=int(l_pred), l_det=int(l_det), device=device)
    residual = obs_seq - pred_seq.to(device)
    tfeat = time_seg[:, int(l_pred):, :]
    if getattr(detector, "input_mode", "residual") == "triple":
        inputs = {"obs": obs_seq.to(device), "pred": pred_seq.to(device), "residual": residual.to(device), "tfeat": tfeat.to(device)}
    else:
        inputs = {"residual": residual.to(device), "tfeat": tfeat.to(device)}
    out = detector.forward(**inputs)
    pipe_logits = extract_pipe_logits(out, num_pipes=len(pipe_ids_in_order))
    det_logits = extract_det_logits(out)
    sev_vals = extract_severity_values(out, severity_scale=float(severity_scale), severity_output_mode=str(severity_output_mode))
    if int(pipe_logits.shape[0]) != 1 or int(det_logits.shape[0]) != 1 or int(sev_vals.shape[0]) != 1:
        raise ValueError(
            f"run_detector_at_index expects a single-sample batch, got "
            f"pipe_logits={tuple(pipe_logits.shape)}, det_logit={tuple(det_logits.shape)}, severity={tuple(sev_vals.shape)}"
        )
    pipe_probs = torch.softmax(pipe_logits.detach(), dim=1)
    pipe_probs = pipe_probs[0].detach().cpu().numpy().astype(np.float64)
    det_prob = float(torch.sigmoid(det_logits[0]).item())
    sev_val = float(sev_vals[0].item())

    order = np.argsort(-pipe_probs)
    top_n = min(int(topk_for_debug), len(pipe_ids_in_order))
    top_pipes = [str(pipe_ids_in_order[int(i)]) for i in order[:top_n]]
    top_probs = [float(pipe_probs[int(i)]) for i in order[:top_n]]
    return {
        "t_idx": int(t_idx),
        "window_end_time": str(pd.Timestamp(timestamps[int(t_idx)])),
        "pipe_probs": pipe_probs,
        "det_prob": float(det_prob),
        "severity_m3h": float(sev_val),
        "top1_pipe": top_pipes[0] if top_pipes else "",
        "top_pipes": top_pipes,
        "top_probs": top_probs,
    }


def collect_detector_windows(
    *,
    predictor: nn.Module,
    detector: LeakDetector,
    obs_std: np.ndarray,
    time_feat: np.ndarray,
    timestamps: pd.DatetimeIndex,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    l_pred: int,
    l_det: int,
    stride: int,
    max_windows: int,
    pipe_ids_in_order: Sequence[str],
    device: torch.device,
    severity_scale: float,
    severity_output_mode: str,
    topk_for_debug: int,
) -> List[Dict[str, Any]]:
    seg_len = int(l_pred) + int(l_det)
    idx = np.where((timestamps >= pd.Timestamp(start_time)) & (timestamps < pd.Timestamp(end_time)))[0].astype(np.int64)
    idx = idx[idx >= seg_len - 1]
    if idx.size == 0:
        return []
    idx = idx[:: max(1, int(stride))]
    if int(max_windows) > 0 and idx.size > int(max_windows):
        pick = np.linspace(0, idx.size - 1, int(max_windows)).round().astype(np.int64)
        idx = idx[pick]
    out = []
    for t in idx.tolist():
        out.append(run_detector_at_index(
            predictor=predictor,
            detector=detector,
            obs_std=obs_std,
            time_feat=time_feat,
            timestamps=timestamps,
            t_idx=int(t),
            l_pred=int(l_pred),
            l_det=int(l_det),
            pipe_ids_in_order=pipe_ids_in_order,
            device=device,
            severity_scale=float(severity_scale),
            severity_output_mode=str(severity_output_mode),
            topk_for_debug=int(topk_for_debug),
        ))
    return out


def build_detector_event_from_windows(
    *,
    event_datetime: pd.Timestamp,
    windows: Sequence[Dict[str, Any]],
    pipe_ids_in_order: Sequence[str],
    topk: int,
    severity_aggregation: str,
) -> Dict[str, Any]:
    if not windows:
        raise ValueError("Cannot build detector_event_json from empty aggregation windows")
    probs = np.stack([np.asarray(w["pipe_probs"], dtype=np.float64) for w in windows], axis=0)
    mean_probs = probs.mean(axis=0)
    top_idx = np.argsort(-mean_probs)[: int(topk)]
    candidates = [
        {"pipe_id": str(pipe_ids_in_order[int(i)]), "rank": int(rank), "softmax": float(mean_probs[int(i)])}
        for rank, i in enumerate(top_idx, start=1)
    ]
    sev = np.asarray([float(w["severity_m3h"]) for w in windows], dtype=np.float64)
    if str(severity_aggregation).lower() == "mean":
        q_pred = float(np.nanmean(sev))
    elif str(severity_aggregation).lower() == "median":
        q_pred = float(np.nanmedian(sev))
    else:
        raise ValueError("severity_aggregation must be mean or median")
    q_pred = max(q_pred, 1e-6)
    return {
        "event_datetime": str(pd.Timestamp(event_datetime)),
        "target_flow_m3h": float(q_pred),
        "candidates": candidates,
        "detector_debug": {
            "aggregation_n_windows": int(len(windows)),
            "aggregation_first_time": str(windows[0]["window_end_time"]),
            "aggregation_last_time": str(windows[-1]["window_end_time"]),
            "severity_aggregation": str(severity_aggregation),
            "severity_pred_mean_m3h": float(np.nanmean(sev)),
            "severity_pred_median_m3h": float(np.nanmedian(sev)),
        },
    }


# -----------------------------------------------------------------------------
# Adaptation command builders
# -----------------------------------------------------------------------------

def build_calibration_cmd(
    *,
    args: argparse.Namespace,
    dataset_seed: int,
    state_json: Path,
    detector_event_json: Path,
    observed_csv: Path,
    output_state_json: Path,
    candidate_scores_csv: Path,
    event_dir: Path,
) -> List[str]:
    script = resolve_script_path("calibrate")
    return [
        sys.executable, "-u", str(script),
        "--config", str(args.config),
        "--state_json", str(state_json),
        "--detector_event_json", str(detector_event_json),
        "--observed_pressure_csv", str(observed_csv),
        "--output_json", str(output_state_json),
        "--candidate_scores_csv", str(candidate_scores_csv),
        "--work_dir", str(event_dir / "calib_work"),
        "--overwrite",
        "--probe_pre", "1h",
        "--calib_window_mode", "duration",
        "--calib_offset", "15min",
        "--calib_duration", "2h",
        "--rolling_steps", "3",
        "--sim_noise_mode", "config_noise",
        "--seed", str(int(dataset_seed)),
        "--diameter_scale_min", "0.5",
        "--diameter_scale_max", "1.5",
        "--num_diameter_grid", "30",
        "--selection_tie_rel_tol", "0.05",
        "--num_workers", "20",
        "--default_discharge_coeff", "0.75",
        "--severity_ref_head_m", "40.0",
        "--min_head_m", "1.0",
    ]


def build_normal_generation_cmd(*, args: argparse.Namespace, state_json: Path, predictor_data_dir: Path, seed: int) -> List[str]:
    script = resolve_script_path("normal_generation")
    return [
        sys.executable, "-u", str(script),
        "--config", str(args.config),
        "--output_root", str(predictor_data_dir),
        "--known_state", str(state_json),
        "--n_scenarios", "200",
        "--duration_list", "14d",
        "--num_workers", str(int(args.data_gen_num_workers)),
        "--groups_per_shard", "100",
        "--seed", str(int(seed)),
    ]


def build_train_predictor_cmd(
    *,
    args: argparse.Namespace,
    predictor_data_dir: Path,
    init_predictor_ckpt: Path,
    predictor_out_dir: Path,
    suffix: str,
    seed: int,
) -> List[str]:
    script = resolve_script_path("train_predictor")
    return [
        sys.executable, "-u", str(script),
        "--data_path", str(predictor_data_dir),
        "--checkpoint", str(init_predictor_ckpt),
        "--train_scene_count", "160",
        "--val_scene_count", "20",
        "--test_scene_count", "20",
        "--sampling_mode", "epoch_random",
        "--samples_per_epoch", "100000",
        "--eval_stride", "4",
        "--loss_type", "mse",
        "--best_metric", "rmse",
        "--lr", "5e-5",
        "--save_dir", str(predictor_out_dir),
        "--best_suffix", str(suffix),
        "--epochs", "30",
        "--seed", str(int(seed)),
    ]


def build_inc_leak_generation_cmd(*, args: argparse.Namespace, state_json: Path, detector_data_dir: Path, seed: int) -> List[str]:
    script = resolve_script_path("inc_leak_generation")
    return [
        sys.executable, "-u", str(script),
        "--config", str(args.config),
        "--output_root", str(detector_data_dir),
        "--known_state", str(state_json),
        "--new_pipe_sample_ratio", "1.0",
        "--new_per_pipe", "8",
        "--pre_list", "12h",
        "--post_list", "24h",
        "--num_workers", str(int(args.data_gen_num_workers)),
        "--groups_per_shard", "1024",
        "--seed", str(int(seed)),
    ]


def build_train_detector_main_cmd(
    *,
    args: argparse.Namespace,
    detector_data_dir: Path,
    predictor_ckpt: Path,
    init_detector_ckpt: Path,
    detector_out_dir: Path,
    seed: int,
) -> List[str]:
    script = resolve_script_path("train_detector")
    return [
        sys.executable, "-u", str(script),
        "--data_root", str(detector_data_dir),
        "--predictor_ckpt", str(predictor_ckpt),
        "--init_detector_ckpt", str(init_detector_ckpt),
        "--inp_path", str(args.inp_path),
        "--residual_sources", "predictor",
        "--precompute_predictor",
        "--train_scene_count", "5",
        "--val_scene_count", "2",
        "--test_scene_count", "1",
        "--leak_samples_per_scene", "30",
        "--noleak_samples_per_scene", "15",
        "--eval_stride", "8",
        "--test_stride", "8",
        "--select_metric", "success_at_300",
        "--out_dir", str(detector_out_dir),
        "--epochs", "5",
        "--lr", "5e-5",
        "--seed", str(int(seed)),
    ]


def build_train_detector_severity_cmd(
    *,
    args: argparse.Namespace,
    detector_data_dir: Path,
    predictor_ckpt: Path,
    init_detector_ckpt: Path,
    detector_out_dir: Path,
    seed: int,
) -> List[str]:
    script = resolve_script_path("train_detector")
    return [
        sys.executable, "-u", str(script),
        "--data_root", str(detector_data_dir),
        "--predictor_ckpt", str(predictor_ckpt),
        "--init_detector_ckpt", str(init_detector_ckpt),
        "--inp_path", str(args.inp_path),
        "--out_dir", str(detector_out_dir),
        "--residual_sources", "predictor",
        "--precompute_predictor",
        "--severity_calibrate",
        "--train_scene_count", "5",
        "--val_scene_count", "2",
        "--test_scene_count", "1",
        "--leak_samples_per_scene", "60",
        "--noleak_samples_per_scene", "0",
        "--det_weight", "0.0",
        "--loc_weight", "0.0",
        "--severity_weight", "1.0",
        "--eval_stride", "8",
        "--test_stride", "8",
        "--select_metric", "severity_mae_m3h",
        "--epochs", "10",
        "--lr", "5e-5",
        "--seed", str(int(seed)),
    ]


def adapt_after_event(
    *,
    args: argparse.Namespace,
    run_log_path: Path,
    event_dir: Path,
    state_idx: int,
    state_json: Path,
    current_predictor_ckpt: Path,
    current_detector_ckpt: Path,
    checkpoints_dir: Path,
    dataset_seed: int,
) -> Tuple[Path, Path, List[Dict[str, Any]]]:
    commands: List[Dict[str, Any]] = []
    logs_dir = event_dir / "logs"

    # 1) Predictor data generation.
    predictor_data_dir = event_dir / "predictor_data"
    cmd = build_normal_generation_cmd(args=args, state_json=state_json, predictor_data_dir=predictor_data_dir, seed=dataset_seed)
    commands.append(run_command(cmd, log_dir=logs_dir, name="01_normal_generation", quiet=bool(args.quiet)))
    append_jsonl(run_log_path, {"time": now(), "type": "adapt", "state_idx": state_idx, "step": "normal_generation", "dir": str(predictor_data_dir)})

    # 2) Predictor fine-tuning.
    predictor_out_dir = event_dir / "predictor_fit"
    predictor_suffix = f"state_{state_idx:03d}"
    cmd = build_train_predictor_cmd(
        args=args,
        predictor_data_dir=predictor_data_dir,
        init_predictor_ckpt=current_predictor_ckpt,
        predictor_out_dir=predictor_out_dir,
        suffix=predictor_suffix,
        seed=dataset_seed,
    )
    commands.append(run_command(cmd, log_dir=logs_dir, name="02_train_predictor", quiet=bool(args.quiet)))
    updated_predictor_src = predictor_out_dir / f"best_{predictor_suffix}.pt"
    updated_predictor_ckpt = copy_file(updated_predictor_src, checkpoints_dir / f"predictor_{state_idx:03d}.pt")
    append_jsonl(run_log_path, {"time": now(), "type": "adapt", "state_idx": state_idx, "step": "train_predictor", "ckpt": str(updated_predictor_ckpt)})
    remove_dir(predictor_data_dir, keep=bool(args.keep_adaptation_data), quiet=bool(args.quiet))

    if not bool(args.adapt_detector):
        commands_path = event_dir / "commands.json"
        save_json(commands_path, {"commands": commands})
        return updated_predictor_ckpt, current_detector_ckpt, commands

    # 3) Detector data generation.
    detector_data_dir = event_dir / "detector_data"
    cmd = build_inc_leak_generation_cmd(args=args, state_json=state_json, detector_data_dir=detector_data_dir, seed=dataset_seed)
    commands.append(run_command(cmd, log_dir=logs_dir, name="03_inc_leak_generation", quiet=bool(args.quiet)))
    append_jsonl(run_log_path, {"time": now(), "type": "adapt", "state_idx": state_idx, "step": "inc_leak_generation", "dir": str(detector_data_dir)})

    # 4) Detector main fine-tuning.
    detector_out_dir = event_dir / "detector_fit"
    cmd = build_train_detector_main_cmd(
        args=args,
        detector_data_dir=detector_data_dir,
        predictor_ckpt=updated_predictor_ckpt,
        init_detector_ckpt=current_detector_ckpt,
        detector_out_dir=detector_out_dir,
        seed=dataset_seed,
    )
    commands.append(run_command(cmd, log_dir=logs_dir, name="04_train_detector", quiet=bool(args.quiet)))
    updated_detector_src = detector_out_dir / "best_predictor.ckpt"

    if bool(args.adapt_detector_severity):
        # 5) Detector severity-head calibration.
        detector_sev_dir = event_dir / "detector_severity_fit"
        cmd = build_train_detector_severity_cmd(
            args=args,
            detector_data_dir=detector_data_dir,
            predictor_ckpt=updated_predictor_ckpt,
            init_detector_ckpt=updated_detector_src,
            detector_out_dir=detector_sev_dir,
            seed=dataset_seed,
        )
        commands.append(run_command(cmd, log_dir=logs_dir, name="05_train_detector_severity", quiet=bool(args.quiet)))
        updated_detector_src = detector_sev_dir / "best_predictor.ckpt"

    updated_detector_ckpt = copy_file(updated_detector_src, checkpoints_dir / f"detector_{state_idx:03d}.ckpt")
    append_jsonl(run_log_path, {"time": now(), "type": "adapt", "state_idx": state_idx, "step": "train_detector", "ckpt": str(updated_detector_ckpt)})
    remove_dir(detector_data_dir, keep=bool(args.keep_adaptation_data), quiet=bool(args.quiet))
    commands_path = event_dir / "commands.json"
    save_json(commands_path, {"commands": commands})
    return updated_predictor_ckpt, updated_detector_ckpt, commands


# -----------------------------------------------------------------------------
# Event matching / metrics
# -----------------------------------------------------------------------------

def _f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f = float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f


def evaluate_events(
    *,
    true_events: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    distance_oracle: PipeDistanceOracle,
    success_radii_m: Sequence[float],
    match_radius_m: float,
    early_tolerance: pd.Timedelta,
    late_tolerance: pd.Timedelta,
    topk_values: Sequence[int] = (1, 5, 10, 20),
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    true_list = [dict(e) for e in true_events]
    pred_list = [dict(e) for e in pred_events]
    matched_true: set[int] = set()
    match_rows: List[Dict[str, Any]] = []

    for pi, pred in sorted(enumerate(pred_list), key=lambda x: pd.Timestamp(x[1].get("trigger_time", x[1].get("event_datetime_used")))):
        pred_time = pd.Timestamp(pred.get("trigger_time", pred.get("event_datetime_used")))
        pred_pipe = str(pred.get("selected_pipe_id", ""))
        best_ti = None
        best_key = None
        best_dist = float("nan")
        for ti, true in enumerate(true_list):
            if ti in matched_true:
                continue
            start = pd.Timestamp(true["start_datetime"])
            if pred_time < start - early_tolerance or pred_time > start + late_tolerance:
                continue
            d = distance_oracle.pipe_distance_by_id(str(true["pipe_id"]), pred_pipe)
            if not np.isfinite(d) or d > float(match_radius_m):
                continue
            delay_abs = abs((pred_time - start).total_seconds())
            key = (delay_abs, float(d))
            if best_key is None or key < best_key:
                best_key = key
                best_ti = ti
                best_dist = float(d)
        if best_ti is not None:
            matched_true.add(best_ti)
            true = true_list[best_ti]
            delay_h = (pred_time - pd.Timestamp(true["start_datetime"])).total_seconds() / 3600.0
            pred_d = safe_float(pred.get("selected_diameter_m"), default=float("nan"))
            true_d = safe_float(true.get("leak_diameter_m"), default=float("nan"))
            diam_rel = abs(pred_d - true_d) / max(abs(true_d), 1e-12) if np.isfinite(pred_d) and np.isfinite(true_d) else float("nan")
            row = {
                "matched": True,
                "match_reason": "time_and_space",
                "true_event_id": str(true.get("event_id", f"E{best_ti+1:03d}")),
                "true_pipe_id": str(true["pipe_id"]),
                "true_start_datetime": str(pd.Timestamp(true["start_datetime"])),
                "true_diameter_m": true_d,
                "pred_event_id": str(pred.get("event_id", f"det_{pi+1:03d}")),
                "pred_pipe_id": pred_pipe,
                "trigger_time": str(pred_time),
                "pred_diameter_m": pred_d,
                "delay_h": float(delay_h),
                "pipe_distance_m": float(best_dist),
                "exact_match": bool(pred_pipe == str(true["pipe_id"])),
                "diameter_rel_error": float(diam_rel),
            }
            for radius in success_radii_m:
                row[f"event_success_at_{int(radius)}"] = bool(best_dist <= float(radius))
            match_rows.append(row)
        else:
            match_rows.append({
                "matched": False,
                "match_reason": "unmatched_prediction",
                "true_event_id": "",
                "true_pipe_id": "",
                "true_start_datetime": "",
                "true_diameter_m": float("nan"),
                "pred_event_id": str(pred.get("event_id", f"det_{pi+1:03d}")),
                "pred_pipe_id": pred_pipe,
                "trigger_time": str(pred_time),
                "pred_diameter_m": safe_float(pred.get("selected_diameter_m"), default=float("nan")),
                "delay_h": float("nan"),
                "pipe_distance_m": float("nan"),
                "exact_match": False,
                "diameter_rel_error": float("nan"),
            })

    for ti, true in enumerate(true_list):
        if ti not in matched_true:
            match_rows.append({
                "matched": False,
                "match_reason": "missed_true_event",
                "true_event_id": str(true.get("event_id", f"E{ti+1:03d}")),
                "true_pipe_id": str(true["pipe_id"]),
                "true_start_datetime": str(pd.Timestamp(true["start_datetime"])),
                "true_diameter_m": safe_float(true.get("leak_diameter_m"), default=float("nan")),
                "pred_event_id": "",
                "pred_pipe_id": "",
                "trigger_time": "",
                "pred_diameter_m": float("nan"),
                "delay_h": float("nan"),
                "pipe_distance_m": float("nan"),
                "exact_match": False,
                "diameter_rel_error": float("nan"),
            })

    df = pd.DataFrame(match_rows)
    tp = int((df["matched"] == True).sum()) if len(df) else 0
    fp = int((df["match_reason"] == "unmatched_prediction").sum()) if len(df) else 0
    fn = int((df["match_reason"] == "missed_true_event").sum()) if len(df) else 0
    precision, recall, f1 = _f1(tp, fp, fn)
    metrics: Dict[str, Any] = {
        "num_true_events": int(len(true_list)),
        "num_pred_events": int(len(pred_list)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
    }
    matched_df = df[df.get("matched", False).astype(bool)] if len(df) else pd.DataFrame()
    if len(matched_df):
        delays = pd.to_numeric(matched_df["delay_h"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        dists = pd.to_numeric(matched_df["pipe_distance_m"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        diam = pd.to_numeric(matched_df["diameter_rel_error"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        metrics.update({
            "delay_mean_h": float(np.mean(delays)) if delays.size else float("nan"),
            "delay_median_h": float(np.median(delays)) if delays.size else float("nan"),
            "delay_p90_h": float(np.quantile(delays, 0.9)) if delays.size else float("nan"),
            "event_exact_acc": float(np.mean(matched_df["exact_match"].astype(bool))) if "exact_match" in matched_df else float("nan"),
            "event_ATD": float(np.mean(dists)) if dists.size else float("nan"),
            "diam_rel_mean": float(np.mean(diam)) if diam.size else float("nan"),
            "diam_rel_median": float(np.median(diam)) if diam.size else float("nan"),
            "diam_rel_p90": float(np.quantile(diam, 0.9)) if diam.size else float("nan"),
        })
    else:
        metrics.update({
            "delay_mean_h": float("nan"),
            "delay_median_h": float("nan"),
            "delay_p90_h": float("nan"),
            "event_exact_acc": float("nan"),
            "event_ATD": float("nan"),
            "diam_rel_mean": float("nan"),
            "diam_rel_median": float("nan"),
            "diam_rel_p90": float("nan"),
        })
    for radius in success_radii_m:
        col = f"event_success_at_{int(radius)}"
        if len(df) and col in df.columns:
            # Event-level success uses true-event denominator.
            metrics[f"event_success_{int(radius)}"] = float(df[col].fillna(False).astype(bool).sum() / max(len(true_list), 1))
        else:
            metrics[f"event_success_{int(radius)}"] = 0.0

    # Window-level diagnostics on matched predicted events.
    window_rows: List[Dict[str, Any]] = []
    pred_by_id = {str(p.get("event_id")): p for p in pred_list}
    for _, mr in matched_df.iterrows() if len(matched_df) else []:
        pred = pred_by_id.get(str(mr["pred_event_id"]))
        if not pred:
            continue
        true_pipe = str(mr["true_pipe_id"])
        for w in pred.get("aggregation_windows", []) or []:
            top1 = str(w.get("top1_pipe", ""))
            top_pipes = [str(x) for x in w.get("top_pipes", [])]
            dist = distance_oracle.pipe_distance_by_id(true_pipe, top1) if top1 else float("nan")
            wr = {"distance_m": dist}
            for k in topk_values:
                wr[f"accuracy_{k}"] = bool(true_pipe in top_pipes[: int(k)])
            for radius in success_radii_m:
                wr[f"success_at_{int(radius)}"] = bool(np.isfinite(dist) and dist <= float(radius))
            window_rows.append(wr)
    if window_rows:
        wdf = pd.DataFrame(window_rows)
        metrics["window_n"] = int(len(wdf))
        metrics["window_ATD"] = float(pd.to_numeric(wdf["distance_m"], errors="coerce").mean())
        for k in topk_values:
            metrics[f"window_accuracy_{k}"] = float(wdf[f"accuracy_{k}"].astype(float).mean())
        for radius in success_radii_m:
            metrics[f"window_success_{int(radius)}"] = float(wdf[f"success_at_{int(radius)}"].astype(float).mean())
    else:
        metrics["window_n"] = 0
        metrics["window_ATD"] = float("nan")
        for k in topk_values:
            metrics[f"window_accuracy_{k}"] = float("nan")
        for radius in success_radii_m:
            metrics[f"window_success_{int(radius)}"] = float("nan")

    return metrics, df


# -----------------------------------------------------------------------------
# CLI / main loop
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run closed-loop leak detection/localization pipeline on one pipeline_generation scenario")
    ap.add_argument("--scenario_dir", type=str, required=True, help="directory containing sensors.csv, events.json, meta.json")
    ap.add_argument("--config", type=str, required=True, help="simulation config YAML used by generation/adaptation/calibration")
    ap.add_argument("--inp_path", type=str, required=True, help="EPANET INP path")
    ap.add_argument("--run_dir", type=str, required=True, help="output directory for this pipeline run")
    ap.add_argument("--init_predictor_ckpt", type=str, required=True)
    ap.add_argument("--init_detector_ckpt", type=str, required=True)
    ap.add_argument("--initial_state_json", type=str, default=None, help="optional initial known_state; omitted means empty")

    # Online detector parameters.
    ap.add_argument("--l_pred", type=int, default=36)
    ap.add_argument("--l_det", type=int, default=36)
    ap.add_argument("--online_window_stride", type=int, default=1)
    ap.add_argument("--det_threshold", type=float, default=0.5)
    ap.add_argument("--trigger_window_count", type=int, default=6)
    ap.add_argument("--trigger_min_hits", type=int, default=4)
    ap.add_argument("--event_aggregation_duration", type=str, default="60min")
    ap.add_argument("--aggregation_stride", type=int, default=1)
    ap.add_argument("--max_aggregation_windows", type=int, default=32)
    ap.add_argument("--cooldown_duration", type=str, default="6h")
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--max_events", type=int, default=0, help="<=0 means no explicit limit")

    # Detector output interpretation.
    ap.add_argument("--severity_scale", type=float, default=32.0)
    ap.add_argument("--severity_output_mode", type=str, default="normalized", choices=["normalized", "m3h"])
    ap.add_argument("--severity_aggregation", type=str, default="median", choices=["median", "mean"])

    # Adaptation control.
    ap.add_argument("--adapt_detector", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--adapt_detector_severity", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keep_adaptation_data", action="store_true", default=False, help="keep generated predictor/detector adaptation datasets for debugging")
    ap.add_argument("--data_gen_num_workers", type=int, default=24, help="num_workers for normal_generation and inc_leak_generation")

    # Event-level evaluation.
    ap.add_argument("--event_match_radius_m", type=float, default=300.0)
    ap.add_argument("--event_match_late_tolerance", type=str, default="24h")
    ap.add_argument("--event_match_early_tolerance", type=str, default="30min")
    ap.add_argument("--success_radii_m", type=str, default="50,100,300")

    # Fallback detector hyperparameters if ckpt args are missing.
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

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--quiet", action="store_true", default=False)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if int(args.data_gen_num_workers) <= 0:
        raise ValueError("--data_gen_num_workers must be positive")
    set_seed(args.seed)
    scenario_dir = Path(args.scenario_dir)
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()) and not bool(args.overwrite):
        raise FileExistsError(f"run_dir exists and is not empty: {run_dir}. Use --overwrite.")
    run_dir.mkdir(parents=True, exist_ok=True)

    events_dir = run_dir / "events"
    states_dir = run_dir / "states"
    ckpt_dir = run_dir / "checkpoints"
    for d in (events_dir, states_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)
    run_log_path = run_dir / "run_log.jsonl"
    if run_log_path.exists() and bool(args.overwrite):
        run_log_path.unlink()

    dataset_seed = infer_dataset_seed(scenario_dir, fallback=int(args.seed))
    success_radii = parse_csv_floats(args.success_radii_m)
    device = pick_device(args.device)
    if not args.quiet:
        print(f"{now()} scenario_dir={scenario_dir} run_dir={run_dir} device={device} dataset_seed={dataset_seed}")

    # Save run config early.
    save_json(run_dir / "run_config.json", {
        "args": vars(args),
        "dataset_seed": int(dataset_seed),
        "script_paths": {k: str(resolve_script_path(k)) for k in SCRIPT_CANDIDATES},
    })

    # Known state and initial checkpoints.
    state0 = {"state_id": "empty", "known_leaks": []}
    state_000 = states_dir / "state_000.json"
    if args.initial_state_json:
        copy_file(args.initial_state_json, state_000)
    else:
        save_json(state_000, state0)
    current_state_json = state_000
    current_predictor_ckpt = copy_file(args.init_predictor_ckpt, ckpt_dir / "predictor_000.pt")
    current_detector_ckpt = copy_file(args.init_detector_ckpt, ckpt_dir / "detector_000.ckpt")

    # Load data and true events.
    observed_df = read_pressure_csv(scenario_dir / "sensors.csv")
    true_events = load_true_events(scenario_dir)
    timestamps = pd.DatetimeIndex(observed_df.index)
    if len(timestamps) == 0:
        raise ValueError("empty sensors.csv")

    def load_current_models() -> Tuple[nn.Module, LeakDetector, List[str], np.ndarray, np.ndarray, List[str]]:
        predictor, _pckpt, sensor_ids, std_mean, std_std = load_predictor(current_predictor_ckpt, device)
        missing = [s for s in sensor_ids if s not in observed_df.columns]
        if missing:
            raise ValueError(f"sensors.csv missing predictor sensors: {missing[:10]}")
        detector, _dckpt, pipe_ids = load_detector(current_detector_ckpt, args.inp_path, sensor_ids=sensor_ids, device=device, args=args)
        return predictor, detector, sensor_ids, std_mean, std_std, pipe_ids

    predictor, detector, sensor_ids, std_mean, std_std, pipe_ids_in_order = load_current_models()
    expected_sensor_ids = list(sensor_ids)
    expected_pipe_ids = list(pipe_ids_in_order)
    distance_oracle = PipeDistanceOracle(args.inp_path, pipe_ids_in_order)
    obs_phys = observed_df.loc[:, expected_sensor_ids].to_numpy(dtype=np.float32)
    time_feat = make_time_features(timestamps).astype(np.float32)

    def rebuild_standardized(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return ((obs_phys - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)

    obs_std = rebuild_standardized(std_mean, std_std)

    detected_events: List[Dict[str, Any]] = []
    trigger_buffer: Deque[Dict[str, Any]] = deque(maxlen=int(args.trigger_window_count))
    seg_len = int(args.l_pred) + int(args.l_det)
    stride = max(1, int(args.online_window_stride))
    t_idx = seg_len - 1
    t0 = time.time()

    while t_idx < len(timestamps):
        res = run_detector_at_index(
            predictor=predictor,
            detector=detector,
            obs_std=obs_std,
            time_feat=time_feat,
            timestamps=timestamps,
            t_idx=int(t_idx),
            l_pred=int(args.l_pred),
            l_det=int(args.l_det),
            pipe_ids_in_order=pipe_ids_in_order,
            device=device,
            severity_scale=float(args.severity_scale),
            severity_output_mode=str(args.severity_output_mode),
            topk_for_debug=max(int(args.topk), 30),
        )
        trigger_buffer.append(res)
        append_jsonl(run_log_path, {
            "time": now(),
            "type": "window",
            "window_end_time": res["window_end_time"],
            "det_prob": float(res["det_prob"]),
            "top1_pipe": res["top1_pipe"],
            "severity_m3h": float(res["severity_m3h"]),
        })

        high = [w for w in trigger_buffer if float(w["det_prob"]) >= float(args.det_threshold)]
        if len(trigger_buffer) >= int(args.trigger_window_count) and len(high) >= int(args.trigger_min_hits):
            event_idx = len(detected_events) + 1
            first_high = min(high, key=lambda w: int(w["t_idx"]))
            event_datetime = pd.Timestamp(first_high["window_end_time"])
            event_dir = events_dir / f"event_{event_idx:03d}"
            event_dir.mkdir(parents=True, exist_ok=True)
            if not args.quiet:
                print(f"{now()} [TRIGGER] event_{event_idx:03d} event_datetime={event_datetime} det_prob={first_high['det_prob']:.4f}")

            agg_start = event_datetime
            agg_end = event_datetime + parse_duration(args.event_aggregation_duration)
            windows = collect_detector_windows(
                predictor=predictor,
                detector=detector,
                obs_std=obs_std,
                time_feat=time_feat,
                timestamps=timestamps,
                start_time=agg_start,
                end_time=agg_end,
                l_pred=int(args.l_pred),
                l_det=int(args.l_det),
                stride=int(args.aggregation_stride),
                max_windows=int(args.max_aggregation_windows),
                pipe_ids_in_order=pipe_ids_in_order,
                device=device,
                severity_scale=float(args.severity_scale),
                severity_output_mode=str(args.severity_output_mode),
                topk_for_debug=max(int(args.topk), 30),
            )
            if not windows:
                append_jsonl(run_log_path, {"time": now(), "type": "trigger_skipped", "reason": "no_aggregation_windows", "event_datetime": str(event_datetime)})
                t_idx += stride
                continue
            detector_event = build_detector_event_from_windows(
                event_datetime=event_datetime,
                windows=windows,
                pipe_ids_in_order=pipe_ids_in_order,
                topk=int(args.topk),
                severity_aggregation=str(args.severity_aggregation),
            )
            detector_event_json = event_dir / "detector_event.json"
            save_json(detector_event_json, detector_event)

            calibrated_state_json = event_dir / "calibrated_state.json"
            candidate_scores_csv = event_dir / "candidate_scores.csv"
            cmd = build_calibration_cmd(
                args=args,
                dataset_seed=dataset_seed,
                state_json=current_state_json,
                detector_event_json=detector_event_json,
                observed_csv=scenario_dir / "sensors.csv",
                output_state_json=calibrated_state_json,
                candidate_scores_csv=candidate_scores_csv,
                event_dir=event_dir,
            )
            cal_cmd_info = run_command(cmd, log_dir=event_dir / "logs", name="00_calibrate", quiet=bool(args.quiet))
            state_idx = event_idx
            current_state_json = copy_file(calibrated_state_json, states_dir / f"state_{state_idx:03d}.json")
            calibrated_state = load_json(current_state_json)
            new_leak = (calibrated_state.get("known_leaks", []) or [{}])[-1]
            selected_pipe = str(new_leak.get("pipe_id", ""))
            selected_d = safe_float(new_leak.get("leak_diameter_m"), default=float("nan"))

            predictor_ckpt_before = current_predictor_ckpt
            detector_ckpt_before = current_detector_ckpt
            commands = [cal_cmd_info]
            current_predictor_ckpt, current_detector_ckpt, adapt_commands = adapt_after_event(
                args=args,
                run_log_path=run_log_path,
                event_dir=event_dir,
                state_idx=state_idx,
                state_json=current_state_json,
                current_predictor_ckpt=predictor_ckpt_before,
                current_detector_ckpt=detector_ckpt_before,
                checkpoints_dir=ckpt_dir,
                dataset_seed=dataset_seed,
            )
            commands.extend(adapt_commands)
            save_json(event_dir / "commands.json", {"commands": commands})

            event_record = {
                "event_id": f"det_{event_idx:03d}",
                "trigger_time": str(event_datetime),
                "event_datetime_used": str(event_datetime),
                "aggregation_start": str(agg_start),
                "aggregation_end": str(agg_end),
                "aggregation_n_windows": int(len(windows)),
                "detector_event_json": str(detector_event_json),
                "calibrated_state_json": str(current_state_json),
                "candidate_scores_csv": str(candidate_scores_csv),
                "selected_pipe_id": selected_pipe,
                "selected_diameter_m": selected_d,
                "state_json": str(current_state_json),
                "predictor_ckpt": str(current_predictor_ckpt),
                "detector_ckpt": str(current_detector_ckpt),
                "aggregation_windows": [
                    {k: v for k, v in w.items() if k not in {"pipe_probs"}}
                    for w in windows
                ],
            }
            detected_events.append(event_record)
            save_json(run_dir / "detected_events.json", {"events": detected_events})
            append_jsonl(run_log_path, {"time": now(), "type": "event_done", **{k: v for k, v in event_record.items() if k != "aggregation_windows"}})

            if int(args.max_events) > 0 and len(detected_events) >= int(args.max_events):
                if not args.quiet:
                    print(f"{now()} max_events reached: {args.max_events}")
                break

            # Reload updated models and standardizer. Sensor / pipe order must stay stable.
            predictor, detector, sensor_ids, std_mean, std_std, pipe_ids_in_order = load_current_models()
            if list(sensor_ids) != expected_sensor_ids:
                raise ValueError("updated predictor sensor_ids differ from the initial predictor sensor_ids")
            if list(pipe_ids_in_order) != expected_pipe_ids:
                raise ValueError("updated detector pipe_ids_in_order differ from the initial detector pipe_ids_in_order")
            obs_std = rebuild_standardized(std_mean, std_std)

            # Cooldown and continue.
            resume_time = max(agg_end, event_datetime + parse_duration(args.cooldown_duration))
            next_idx = np.where(timestamps >= resume_time)[0]
            if next_idx.size == 0:
                break
            t_idx = int(next_idx[0])
            trigger_buffer.clear()
            if not args.quiet:
                print(f"{now()} [COOLDOWN] resume_time={timestamps[t_idx]}")
            continue

        t_idx += stride

    save_json(run_dir / "detected_events.json", {"events": detected_events})

    metrics, matches_df = evaluate_events(
        true_events=true_events,
        pred_events=detected_events,
        distance_oracle=distance_oracle,
        success_radii_m=success_radii,
        match_radius_m=float(args.event_match_radius_m),
        early_tolerance=parse_duration(args.event_match_early_tolerance),
        late_tolerance=parse_duration(args.event_match_late_tolerance),
    )
    metrics["elapsed_sec"] = float(time.time() - t0)
    save_json(run_dir / "metrics.json", metrics)
    matches_df.to_csv(run_dir / "event_matches.csv", index=False)

    print("[DONE]")
    print(f"  run_dir: {run_dir}")
    print(f"  detected_events: {len(detected_events)}")
    print(f"  event_precision={metrics['event_precision']:.4f} event_recall={metrics['event_recall']:.4f} event_f1={metrics['event_f1']:.4f}")
    print(f"  event_succ@300={metrics.get('event_success_300', float('nan')):.4f} delay_med_h={metrics.get('delay_median_h', float('nan')):.3f}")
    print(f"  diam_rel_med={metrics.get('diam_rel_median', float('nan')):.4f} event_ATD={metrics.get('event_ATD', float('nan')):.2f}")
    print(f"  window_ATD={metrics.get('window_ATD', float('nan')):.2f} window_succ@300={metrics.get('window_success_300', float('nan')):.4f}")
    print(f"  metrics_json: {run_dir / 'metrics.json'}")
    print(f"  event_matches_csv: {run_dir / 'event_matches.csv'}")


if __name__ == "__main__":
    main()
