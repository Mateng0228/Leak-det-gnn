"""Lightweight pressure Predictor for WDS residual generation.

Expected forward inputs:
    x_hist:      [B, L, N]
    time_hist:   [B, L, T]
    time_target: [B, T], optional and currently unused by default
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Small building blocks
# -----------------------------------------------------------------------------
class CausalConv1d(nn.Module):
    """1D causal convolution over time.

    Input/output shape: [B, C, L].  Output at time t depends only on inputs up to t.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = int(kernel_size - 1) * int(dilation)
        self.conv = nn.Conv1d(
            int(in_channels),
            int(out_channels),
            kernel_size=int(kernel_size),
            dilation=int(dilation),
            padding=self.pad,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.pad > 0:
            y = y[..., :-self.pad]
        return y


class ConvBottleneckAdapter(nn.Module):
    """Small Conv1d bottleneck adapter initialized near identity.

    The module returns a residual update with shape [B, C, L].
    The final projection is zero-initialized so inserting adapters does not change the initial function before training.
    """

    def __init__(self, channels: int, adapter_dim: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        self.channels = int(channels)
        self.adapter_dim = int(adapter_dim)
        if self.adapter_dim <= 0:
            self.down = None
            self.up = None
            self.dropout = nn.Identity()
        else:
            self.down = nn.Conv1d(self.channels, self.adapter_dim, kernel_size=1)
            self.up = nn.Conv1d(self.adapter_dim, self.channels, kernel_size=1)
            self.dropout = nn.Dropout(float(dropout))
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.down is None or self.up is None:
            return torch.zeros_like(x)
        return self.up(self.dropout(F.gelu(self.down(x))))


class TCNBlock(nn.Module):
    """Residual TCN block with optional bottleneck adapter."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
        adapter_dim: int = 0,
    ) -> None:
        super().__init__()
        channels = int(channels)
        self.conv1 = CausalConv1d(channels, channels, kernel_size=int(kernel_size), dilation=int(dilation))
        self.conv2 = CausalConv1d(channels, channels, kernel_size=int(kernel_size), dilation=int(dilation))
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(float(dropout))
        self.adapter = ConvBottleneckAdapter(channels, adapter_dim=int(adapter_dim), dropout=float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        y = self.conv1(x).transpose(1, 2)  # [B, L, C]
        y = self.norm1(y)
        y = F.gelu(y)
        y = self.dropout(y).transpose(1, 2)

        y = self.conv2(y).transpose(1, 2)
        y = self.norm2(y)
        y = F.gelu(y)
        y = self.dropout(y).transpose(1, 2)

        z = x + y
        z = z + self.adapter(z)
        return z


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class LightweightTCNPredictor(nn.Module):
    """Simple TCN pressure predictor with lightweight adaptation hooks.

    Parameters
    ----------
    output_mode:
        ``absolute``: ``pred_raw = head(h)``.
        ``delta``: ``pred_raw = x_last + delta_scale * head(h)``. This is a simple persistence-anchored variant for ablation.
    use_sensor_calibration:
        If true, apply per-sensor affine calibration after the raw prediction:
        ``pred = pred_raw * scale + bias``. The parameters are initialized as identity and can be fine-tuned alone.
    adapter_dim:
        If positive, each TCN block contains a zero-initialized bottleneck adapter. 
        Adapter-only adaptation can be enabled via ``set_adapt_mode``.
    """

    def __init__(
        self,
        *,
        num_sensors: int,
        time_dim: int = 9,
        hidden_channels: int = 128,
        kernel_size: int = 3,
        num_blocks: int = 4,
        dropout: float = 0.1,
        output_mode: str = "absolute",
        adapter_dim: int = 0,
        use_sensor_calibration: bool = True,
        delta_scale_init: float = 1.0,
        sensor_static: Optional[torch.Tensor] = None,
        topology_bias: Optional[torch.Tensor] = None,
        **unused_kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_sensors = int(num_sensors)
        self.time_dim = int(time_dim)
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)
        self.num_blocks = int(num_blocks)
        self.dropout_p = float(dropout)
        self.adapter_dim = int(adapter_dim)
        self.use_sensor_calibration = bool(use_sensor_calibration)

        self.output_mode = str(output_mode).lower().strip()
        if self.output_mode not in {"absolute", "delta"}:
            raise ValueError("output_mode must be one of {'absolute', 'delta'}")

        # Kept only to make this class tolerant to training/load wrappers that pass these arguments for other Predictor families.
        self.sensor_static = sensor_static
        self.topology_bias = topology_bias
        self.unused_kwargs = dict(unused_kwargs)

        in_channels = self.num_sensors + self.time_dim
        self.input_proj = nn.Conv1d(in_channels, self.hidden_channels, kernel_size=1)
        self.tcn_blocks = nn.ModuleList([
            TCNBlock(
                self.hidden_channels,
                kernel_size=self.kernel_size,
                dilation=2 ** i,
                dropout=self.dropout_p,
                adapter_dim=self.adapter_dim,
            )
            for i in range(self.num_blocks)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_channels),
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_channels, self.num_sensors),
        )

        self.delta_scale = nn.Parameter(torch.tensor(float(delta_scale_init)))
        self.sensor_affine_scale = nn.Parameter(torch.ones(self.num_sensors))
        self.sensor_affine_bias = nn.Parameter(torch.zeros(self.num_sensors))
        if not self.use_sensor_calibration:
            self.sensor_affine_scale.requires_grad = False
            self.sensor_affine_bias.requires_grad = False

    def _validate_inputs(self, x_hist: torch.Tensor, time_hist: torch.Tensor) -> None:
        if x_hist.ndim != 3:
            raise ValueError(f"x_hist must have shape [B,L,N], got {tuple(x_hist.shape)}")
        if time_hist.ndim != 3:
            raise ValueError(f"time_hist must have shape [B,L,T], got {tuple(time_hist.shape)}")
        B, L, N = x_hist.shape
        if N != self.num_sensors:
            raise ValueError(f"x_hist has N={N}, expected {self.num_sensors}")
        if time_hist.shape[0] != B or time_hist.shape[1] != L or time_hist.shape[2] != self.time_dim:
            raise ValueError(f"time_hist shape mismatch, got {tuple(time_hist.shape)}, expected [B,L,{self.time_dim}]")

    def encode(self, x_hist: torch.Tensor, time_hist: torch.Tensor) -> torch.Tensor:
        """Return the last TCN hidden state [B, hidden_channels]."""
        self._validate_inputs(x_hist, time_hist)
        feat = torch.cat([x_hist, time_hist], dim=-1)  # [B,L,N+T]
        h = self.input_proj(feat.transpose(1, 2))      # [B,H,L]
        for block in self.tcn_blocks:
            h = block(h)
        return h[:, :, -1]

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
        del time_target, sensor_static, topology_bias  # Interface compatibility; intentionally unused.
        h_last = self.encode(x_hist, time_hist)
        head_out = self.head(h_last)
        x_last = x_hist[:, -1, :]

        if self.output_mode == "absolute":
            delta = None
            pred_raw = head_out
        elif self.output_mode == "delta":
            delta = head_out * self.delta_scale.to(device=x_hist.device, dtype=x_hist.dtype)
            pred_raw = x_last + delta
        else:
            raise RuntimeError(f"Unhandled output_mode={self.output_mode}")

        if self.use_sensor_calibration:
            scale = self.sensor_affine_scale[None, :].to(device=x_hist.device, dtype=x_hist.dtype)
            bias = self.sensor_affine_bias[None, :].to(device=x_hist.device, dtype=x_hist.dtype)
            pred = pred_raw * scale + bias
        else:
            pred = pred_raw

        if not return_dict:
            return pred
        return {
            "pred": pred,
            "pred_raw": pred_raw,
            "head_out": head_out,
            "delta": delta,
            "x_last": x_last,
            "hidden": h_last,
            "sensor_affine_scale": self.sensor_affine_scale,
            "sensor_affine_bias": self.sensor_affine_bias,
        }

    # -------------------------- adaptation modes --------------------------
    @staticmethod
    def _set_module_trainable(module: nn.Module, trainable: bool) -> None:
        for p in module.parameters():
            p.requires_grad = bool(trainable)

    def _set_all_trainable(self, trainable: bool) -> None:
        for p in self.parameters():
            p.requires_grad = bool(trainable)
        if not self.use_sensor_calibration:
            self.sensor_affine_scale.requires_grad = False
            self.sensor_affine_bias.requires_grad = False

    def _set_calibration_trainable(self, trainable: bool) -> None:
        if self.use_sensor_calibration:
            self.sensor_affine_scale.requires_grad = bool(trainable)
            self.sensor_affine_bias.requires_grad = bool(trainable)

    def _set_adapters_trainable(self, trainable: bool) -> None:
        for block in self.tcn_blocks:
            self._set_module_trainable(block.adapter, bool(trainable))

    def set_adapt_mode(
        self,
        mode: str,
        *,
        train_adapter_in_calibration: bool = False,
        last_n_tcn_blocks: int = 1,
    ) -> None:
        """Set trainable parameters for pretraining or lightweight adaptation.

        Supported modes
        ---------------
        full:
            Train all parameters.
        calibration:
            Freeze the predictor and train only per-sensor affine calibration.
        adapter / state_adapter:
            Freeze the core TCN, train adapters, output head and calibration.
        head / state_head:
            Train only output head and calibration.
        last_blocks:
            Same as adapter mode, plus unfreeze the last N TCN blocks.
        """
        m = str(mode).lower().strip()
        if m == "full":
            self._set_all_trainable(True)
            return

        self._set_all_trainable(False)

        if m == "calibration":
            self._set_calibration_trainable(True)
            if bool(train_adapter_in_calibration):
                self._set_adapters_trainable(True)
            return

        if m in {"adapter", "state_adapter"}:
            self._set_adapters_trainable(True)
            self._set_module_trainable(self.head, True)
            self.delta_scale.requires_grad = self.output_mode == "delta"
            self._set_calibration_trainable(True)
            return

        if m in {"head", "state_head"}:
            self._set_module_trainable(self.head, True)
            self.delta_scale.requires_grad = self.output_mode == "delta"
            self._set_calibration_trainable(True)
            return

        if m == "last_blocks":
            self.set_adapt_mode("adapter")
            n = max(0, int(last_n_tcn_blocks))
            if n > 0:
                for block in self.tcn_blocks[-n:]:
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
class LightweightPredictorLoss(nn.Module):
    """Simple prediction loss for ``LightweightTCNPredictor``.

    The main term supervises ``pred`` against ``batch[target_key]``.
    Optional regularizers are intentionally lightweight:
      - ``lambda_delta`` penalizes delta magnitude when output_mode='delta'.
      - ``lambda_calibration`` keeps sensor affine calibration near identity.
    """

    def __init__(
        self,
        *,
        target_key: str = "y",
        pred_key: str = "pred",
        delta_key: str = "delta",
        bucket_key: str = "bucket",
        loss_type: str = "huber",
        huber_delta: float = 1.0,
        lambda_pred: float = 1.0,
        lambda_delta: float = 0.0,
        lambda_calibration: float = 0.0,
        bucket_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.target_key = str(target_key)
        self.pred_key = str(pred_key)
        self.delta_key = str(delta_key)
        self.bucket_key = str(bucket_key)
        self.loss_type = str(loss_type).lower().strip()
        self.huber_delta = float(huber_delta)
        self.lambda_pred = float(lambda_pred)
        self.lambda_delta = float(lambda_delta)
        self.lambda_calibration = float(lambda_calibration)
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

    def _bucket_list(self, batch: Dict[str, Any], B: int) -> Optional[List[str]]:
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

    @staticmethod
    def _calibration_term(out: Dict[str, torch.Tensor], pred: torch.Tensor) -> torch.Tensor:
        scale = out.get("sensor_affine_scale")
        bias = out.get("sensor_affine_bias")
        if scale is None or bias is None:
            return pred.new_tensor(0.0)
        scale = scale.to(device=pred.device, dtype=pred.dtype)
        bias = bias.to(device=pred.device, dtype=pred.dtype)
        return (scale - 1.0).pow(2).mean() + bias.pow(2).mean()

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

        loss_delta = zero
        delta = out.get(self.delta_key)
        if self.lambda_delta != 0.0 and delta is not None:
            loss_delta = delta.pow(2).mean()

        loss_calibration = zero
        if self.lambda_calibration != 0.0:
            loss_calibration = self._calibration_term(out, pred)

        total = self.lambda_pred * loss_pred + self.lambda_delta * loss_delta + self.lambda_calibration * loss_calibration
        return {
            "loss": total,
            "loss_pred": loss_pred.detach(),
            "loss_delta": loss_delta.detach(),
            "loss_calibration": loss_calibration.detach(),
            "lambda_pred": pred.new_tensor(self.lambda_pred),
            "lambda_delta": pred.new_tensor(self.lambda_delta),
            "lambda_calibration": pred.new_tensor(self.lambda_calibration),
        }


# Backward-friendly aliases within this module.
LightweightPredictor = LightweightTCNPredictor
SimpleTCNPredictor = LightweightTCNPredictor
