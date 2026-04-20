'''
python -u -m models.test_classify \
  --data_root data/simulate/L-TOWN-A/leakage/dataset_sc48 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --pipe_a p395 --pipe_b p42 \
  --residual_source predictor --oracle_sensor_source gt \
  --train_scenes_per_pipe 36 \
  --n_offsets 10 --C 100 --seed 101
'''
from __future__ import annotations
import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
for _p in (_THIS_DIR, _PARENT_DIR):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
from .datasets import ScenarioStore, SensorStandardizer
from .predictor import NormalPredictorTCN, NormalPredictorGRU



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


def _filter_ok(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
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
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def build_predictor_residual_sequence_from_segment(
    predictor: nn.Module,
    noisy_seg: torch.Tensor,
    time_seg: torch.Tensor,
    l_pred: int,
    l_det: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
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
    targets = []
    for kk in range(l_det):
        k = l_pred + kk
        xs.append(noisy_seg[:, k - l_pred : k, :])
        xt.append(time_seg[:, k - l_pred : k, :])
        targets.append(noisy_seg[:, k, :])

    x = torch.cat(xs, dim=0)
    tfeat = torch.cat(xt, dim=0)
    y_noisy = torch.cat(targets, dim=0)

    y_hat = predictor(x, tfeat)
    if y_hat.dim() == 3:
        y_hat = y_hat[:, -1, :]

    residual = y_noisy - y_hat
    residual = residual.view(l_det, bsz, s).transpose(0, 1).contiguous()
    if squeeze_back:
        residual = residual.squeeze(0)
    return residual


def read_leak_flow_activation_idx(data_root: Path, scenario_id: str, pipe_id: str, q0: float) -> Tuple[int, int]:
    flow_path = data_root / scenario_id / "leak_flow_m3h.csv"
    df_q = pd.read_csv(flow_path, index_col=0, parse_dates=True)
    if pipe_id not in df_q.columns:
        raise ValueError(f"{pipe_id} not found in {flow_path}")
    q = df_q[pipe_id].to_numpy(dtype=np.float32)
    active = q > float(q0)
    if not np.any(active):
        raise ValueError(f"{scenario_id} has no active leak over q0={q0}")
    tau = int(np.argmax(active))
    return tau, len(q)


@dataclass
class PairSample:
    scenario_id: str
    paired_scenario_id: str
    pipe_id: str
    label: int
    t_idx: int
    bucket: str
    feature: np.ndarray


def select_pipe_rows(manifest_rows: Sequence[Dict[str, Any]], pipe_id: str) -> List[Dict[str, Any]]:
    out = []
    for r in manifest_rows:
        if str(r.get("kind", "")).lower() != "leak":
            continue
        if str(r.get("pipe_id", "")) != str(pipe_id):
            continue
        out.append(r)
    return out


def split_rows_by_scene(rows: Sequence[Dict[str, Any]], train_scenes: int, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = list(rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    if len(rows) <= train_scenes:
        raise ValueError(f"Need > train_scenes rows for a non-empty test split, got {len(rows)}")
    return rows[:train_scenes], rows[train_scenes:]


def candidate_t_indices(
    *,
    tau: int,
    T: int,
    l_pred: int,
    residual_steps: int,
    bucket: str,
    early_hours: float,
    step_min: int,
) -> np.ndarray:
    min_t = l_pred + residual_steps - 1
    early_steps = int(round(float(early_hours) * (60.0 / float(step_min))))
    early_end = tau + max(early_steps, 1)

    def _range(a: int, b: int) -> np.ndarray:
        a2 = max(a, min_t)
        b2 = min(b, T)
        if b2 <= a2:
            return np.array([], dtype=np.int64)
        return np.arange(a2, b2, dtype=np.int64)

    bucket = str(bucket).lower()
    if bucket == "early":
        return _range(tau, early_end)
    if bucket == "late":
        return _range(early_end, T)
    if bucket == "active":
        return _range(tau, T)
    raise ValueError(f"Unknown bucket={bucket}")


def choose_offsets(cand: np.ndarray, n_offsets: int, rng: np.random.Generator) -> np.ndarray:
    if cand.size == 0:
        return cand
    if n_offsets < 0 or n_offsets >= cand.size:
        return cand.copy()
    idx = rng.choice(cand.size, size=int(n_offsets), replace=False)
    return np.sort(cand[idx].astype(np.int64))


def build_oracle_feature(
    *,
    leak_data,
    base_data,
    t: int,
    feature_mode: str,
    residual_steps: int,
    oracle_sensor_source: str,
) -> np.ndarray:
    if oracle_sensor_source == "gt":
        leak_arr = leak_data.gt
        base_arr = base_data.gt
    elif oracle_sensor_source == "noisy":
        leak_arr = leak_data.noisy
        base_arr = base_data.noisy
    else:
        raise ValueError(f"Unknown oracle_sensor_source={oracle_sensor_source}")

    if feature_mode == "point":
        feat = leak_arr[t] - base_arr[t]
    elif feature_mode == "window":
        sl = slice(t - residual_steps + 1, t + 1)
        feat = (leak_arr[sl] - base_arr[sl]).reshape(-1)
    else:
        raise ValueError(f"Unknown feature_mode={feature_mode}")
    return feat.astype(np.float32, copy=False)


@torch.no_grad()
def build_predictor_feature(
    *,
    predictor: nn.Module,
    device: torch.device,
    leak_data,
    t: int,
    l_pred: int,
    residual_steps: int,
    feature_mode: str,
) -> np.ndarray:
    seg_len = l_pred + residual_steps
    sl = slice(t - seg_len + 1, t + 1)
    leak_noisy_seg = torch.from_numpy(leak_data.noisy[sl]).unsqueeze(0).to(device)
    time_seg = torch.from_numpy(leak_data.time_feat[sl]).unsqueeze(0).to(device)

    residual = build_predictor_residual_sequence_from_segment(
        predictor,
        leak_noisy_seg,
        time_seg,
        l_pred=l_pred,
        l_det=residual_steps,
        device=device,
    )

    if feature_mode == "point":
        feat = residual[0, -1, :].detach().cpu().numpy()
    elif feature_mode == "window":
        feat = residual[0].reshape(-1).detach().cpu().numpy()
    else:
        raise ValueError(f"Unknown feature_mode={feature_mode}")
    return feat.astype(np.float32, copy=False)


def build_samples_for_rows(
    *,
    rows: Sequence[Dict[str, Any]],
    label: int,
    data_root: Path,
    store: ScenarioStore,
    rng: np.random.Generator,
    q0: float,
    bucket: str,
    n_offsets: int,
    l_pred: int,
    residual_steps: int,
    step_min: int,
    early_hours: float,
    feature_mode: str,
    residual_source: str,
    oracle_sensor_source: str,
    predictor: Optional[nn.Module],
    device: torch.device,
) -> List[PairSample]:
    samples: List[PairSample] = []
    for r in rows:
        sid = str(r["scenario_id"])
        paired_id = str(r["paired_scenario_id"])
        pipe_id = str(r["pipe_id"])

        leak_data = store.get(sid)
        base_data = store.get(paired_id)

        if leak_data.noisy.shape != base_data.noisy.shape:
            raise ValueError(f"Shape mismatch between leak={sid} and baseline={paired_id}")
        if not leak_data.timestamps.equals(base_data.timestamps):
            raise ValueError(f"Timestamp mismatch between leak={sid} and baseline={paired_id}")

        tau, T = read_leak_flow_activation_idx(data_root, sid, pipe_id, q0=q0)
        cand = candidate_t_indices(
            tau=tau, T=T, l_pred=l_pred, residual_steps=residual_steps,
            bucket=bucket, early_hours=early_hours, step_min=step_min,
        )
        chosen = choose_offsets(cand, n_offsets=n_offsets, rng=rng)

        for t in chosen.tolist():
            if residual_source == "oracle":
                feat = build_oracle_feature(
                    leak_data=leak_data, base_data=base_data, t=int(t),
                    feature_mode=feature_mode, residual_steps=residual_steps,
                    oracle_sensor_source=oracle_sensor_source,
                )
            elif residual_source == "predictor":
                if predictor is None:
                    raise ValueError("predictor is required when residual_source='predictor'")
                feat = build_predictor_feature(
                    predictor=predictor, device=device, leak_data=leak_data, t=int(t),
                    l_pred=l_pred, residual_steps=residual_steps, feature_mode=feature_mode,
                )
            else:
                raise ValueError(f"Unknown residual_source={residual_source}")

            samples.append(
                PairSample(
                    scenario_id=sid,
                    paired_scenario_id=paired_id,
                    pipe_id=pipe_id,
                    label=int(label),
                    t_idx=int(t),
                    bucket=str(bucket).lower(),
                    feature=feat,
                )
            )
    return samples


def stack_xy(samples: Sequence[PairSample]) -> Tuple[np.ndarray, np.ndarray]:
    if not samples:
        raise ValueError("No samples to stack.")
    X = np.stack([s.feature for s in samples], axis=0)
    y = np.asarray([s.label for s in samples], dtype=np.int64)
    return X, y


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pairwise separability test on oracle-paired localization data")
    ap.add_argument("--data_root", type=str, required=True, help="oracle-paired dataset root")
    ap.add_argument("--predictor_ckpt", type=str, required=True, help="predictor ckpt for stats (and predictor residual if used)")
    ap.add_argument("--pipe_a", type=str, required=True)
    ap.add_argument("--pipe_b", type=str, required=True)

    ap.add_argument("--residual_source", type=str, default="oracle", choices=["oracle", "predictor"])
    ap.add_argument("--oracle_sensor_source", type=str, default="gt", choices=["gt", "noisy"], help="used only when residual_source=oracle")
    ap.add_argument("--feature_mode", type=str, default="point", choices=["point", "window"])
    ap.add_argument("--window_steps", type=int, default=36)
    ap.add_argument("--bucket", type=str, default="active", choices=["active", "early", "late"])
    ap.add_argument("--n_offsets", type=int, default=6, help="random offsets per scene; use -1 for all valid offsets")
    ap.add_argument("--train_scenes_per_pipe", type=int, default=2)

    ap.add_argument("--l_pred", type=int, default=36)
    ap.add_argument("--step_min", type=int, default=5)
    ap.add_argument("--early_hours", type=float, default=6.0)
    ap.add_argument("--q0", type=float, default=1e-6)

    ap.add_argument("--kernel", type=str, default="linear", choices=["linear", "rbf"])
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--gamma", type=str, default="scale")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--cache_size", type=int, default=1024)
    ap.add_argument("--quiet", action="store_true")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)

    manifest = _filter_ok(_read_manifest_jsonl(Path(args.data_root) / "manifest.jsonl"))
    rows_a = select_pipe_rows(manifest, args.pipe_a)
    rows_b = select_pipe_rows(manifest, args.pipe_b)
    if len(rows_a) == 0 or len(rows_b) == 0:
        raise RuntimeError(f"Missing leak rows for pipe_a={args.pipe_a} ({len(rows_a)}) or pipe_b={args.pipe_b} ({len(rows_b)})")

    train_a, test_a = split_rows_by_scene(rows_a, train_scenes=args.train_scenes_per_pipe, seed=args.seed + 11)
    train_b, test_b = split_rows_by_scene(rows_b, train_scenes=args.train_scenes_per_pipe, seed=args.seed + 29)

    predictor, predictor_ckpt = load_predictor(args.predictor_ckpt, device)
    sensor_ids: List[str] = list(predictor_ckpt["sensor_ids"])
    std_mean = predictor_ckpt.get("standardizer_mean", None)
    std_std = predictor_ckpt.get("standardizer_std", None)
    if std_mean is None or std_std is None:
        raise ValueError("predictor ckpt missing standardizer_mean / standardizer_std")
    stdzr = SensorStandardizer(mean=np.asarray(std_mean, dtype=np.float32), std=np.asarray(std_std, dtype=np.float32))

    store = ScenarioStore(args.data_root, sensor_ids=sensor_ids, standardizer=stdzr, cache_size=args.cache_size)
    residual_steps = 1 if args.feature_mode == "point" else int(args.window_steps)
    rng_train = np.random.default_rng(args.seed + 101)
    rng_test = np.random.default_rng(args.seed + 202)
    predictor_used = predictor if args.residual_source == "predictor" else None
    data_root = Path(args.data_root)

    train_samples: List[PairSample] = []
    train_samples.extend(
        build_samples_for_rows(
            rows=train_a, label=0, data_root=data_root, store=store, rng=rng_train,
            q0=args.q0, bucket=args.bucket, n_offsets=args.n_offsets,
            l_pred=args.l_pred, residual_steps=residual_steps, step_min=args.step_min, early_hours=args.early_hours,
            feature_mode=args.feature_mode, residual_source=args.residual_source,
            oracle_sensor_source=args.oracle_sensor_source, predictor=predictor_used, device=device,
        )
    )
    train_samples.extend(
        build_samples_for_rows(
            rows=train_b, label=1, data_root=data_root, store=store, rng=rng_train,
            q0=args.q0, bucket=args.bucket, n_offsets=args.n_offsets,
            l_pred=args.l_pred, residual_steps=residual_steps, step_min=args.step_min, early_hours=args.early_hours,
            feature_mode=args.feature_mode, residual_source=args.residual_source,
            oracle_sensor_source=args.oracle_sensor_source, predictor=predictor_used, device=device,
        )
    )

    test_samples: List[PairSample] = []
    test_samples.extend(
        build_samples_for_rows(
            rows=test_a, label=0, data_root=data_root, store=store, rng=rng_test,
            q0=args.q0, bucket=args.bucket, n_offsets=args.n_offsets,
            l_pred=args.l_pred, residual_steps=residual_steps, step_min=args.step_min, early_hours=args.early_hours,
            feature_mode=args.feature_mode, residual_source=args.residual_source,
            oracle_sensor_source=args.oracle_sensor_source, predictor=predictor_used, device=device,
        )
    )
    test_samples.extend(
        build_samples_for_rows(
            rows=test_b, label=1, data_root=data_root, store=store, rng=rng_test,
            q0=args.q0, bucket=args.bucket, n_offsets=args.n_offsets,
            l_pred=args.l_pred, residual_steps=residual_steps, step_min=args.step_min, early_hours=args.early_hours,
            feature_mode=args.feature_mode, residual_source=args.residual_source,
            oracle_sensor_source=args.oracle_sensor_source, predictor=predictor_used, device=device,
        )
    )

    X_train, y_train = stack_xy(train_samples)
    X_test, y_test = stack_xy(test_samples)

    clf = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel=args.kernel, C=float(args.C), gamma=args.gamma))])
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))

    if args.quiet:
        print(f"{test_acc:.4f}")
        return

    print("=== Oracle Pair Supplementary Pairwise Test ===")
    print(f"pipe_a={args.pipe_a} pipe_b={args.pipe_b}")
    print(f"residual_source={args.residual_source}")
    if args.residual_source == "oracle":
        print(f"oracle_sensor_source={args.oracle_sensor_source}")
    print(f"feature_mode={args.feature_mode}")
    if args.feature_mode == "window":
        print(f"window_steps={residual_steps}")
    print(f"bucket={args.bucket} n_offsets={args.n_offsets}")
    print(f"train_scenes_per_pipe={args.train_scenes_per_pipe}")
    print(f"train_rows(pipe_a/pipe_b)={len(train_a)}/{len(train_b)}")
    print(f"test_rows(pipe_a/pipe_b)={len(test_a)}/{len(test_b)}")
    print(f"samples(train/test)={len(train_samples)}/{len(test_samples)}")
    print(f"feature_dim={X_train.shape[1]}")
    print(f"test_accuracy={test_acc:.4f}")


if __name__ == "__main__":
    main()
