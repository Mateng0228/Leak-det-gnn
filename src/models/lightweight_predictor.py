"""Lightweight pressure Predictor for WDS residual generation.

Inputs:
    x_hist:    [B, L, N]
    time_hist: [B, L, T]
Output:
    pred:      [B, N]
"""
from __future__ import annotations
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """1D causal convolution over time.

    Input/output shape: [B, C, L]. Output at time t depends only on inputs up to and including t.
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


class TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        channels = int(channels)
        self.conv1 = CausalConv1d(channels, channels, int(kernel_size), dilation=int(dilation))
        self.conv2 = CausalConv1d(channels, channels, int(kernel_size), dilation=int(dilation))
        self.dropout = nn.Dropout(float(dropout))
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        y = self.conv1(x).transpose(1, 2)  # [B, L, C]
        y = self.norm1(y)
        y = F.relu(y)
        y = self.dropout(y).transpose(1, 2)  # [B, C, L]

        y = self.conv2(y).transpose(1, 2)
        y = self.norm2(y)
        y = F.relu(y)
        y = self.dropout(y).transpose(1, 2)

        return x + y


class LightweightTCNPredictor(nn.Module):
    def __init__(
        self,
        *,
        num_sensors: int,
        time_dim: int = 9,
        hidden_channels: int = 128,
        kernel_size: int = 3,
        num_blocks: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_sensors = int(num_sensors)
        self.time_dim = int(time_dim)
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)
        self.num_blocks = int(num_blocks)
        self.dropout_p = float(dropout)

        in_channels = self.num_sensors + self.time_dim
        self.input_proj = nn.Conv1d(in_channels, self.hidden_channels, kernel_size=1)
        self.tcn = nn.Sequential(*[
            TCNBlock(self.hidden_channels, self.kernel_size, 2 ** i, self.dropout_p)
            for i in range(self.num_blocks)
        ])
        self.head = nn.Linear(self.hidden_channels, self.num_sensors)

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
        feat = torch.cat([x_hist, time_hist], dim=-1)  # [B, L, N+T]
        h = self.input_proj(feat.transpose(1, 2))      # [B, H, L]
        h = self.tcn(h)                                # [B, H, L]
        return h[:, :, -1]                             # [B, H]

    def forward(self, x_hist: torch.Tensor, time_hist: torch.Tensor, *, return_dict: bool = False) -> torch.Tensor | Dict[str, torch.Tensor]:
        h_last = self.encode(x_hist, time_hist)
        pred = self.head(h_last)
        if not return_dict:
            return pred
        return {"pred": pred, "hidden": h_last}

    def set_adapt_mode(self, mode: str, **_: Any) -> None:
        """Keep a small training-script hook; only full training is supported."""
        m = str(mode).lower().strip()
        if m != "full":
            raise ValueError("LightweightTCNPredictor v2 only supports adapt_mode='full'.")
        for p in self.parameters():
            p.requires_grad = True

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


class LightweightPredictorLoss(nn.Module):
    """Simple prediction loss for the lightweight TCN predictor."""

    def __init__(
        self,
        *,
        target_key: str = "y",
        pred_key: str = "pred",
        loss_type: str = "mse",
        huber_delta: float = 1.0
    ) -> None:
        super().__init__()
        self.target_key = str(target_key)
        self.pred_key = str(pred_key)
        self.loss_type = str(loss_type).lower().strip()
        self.huber_delta = float(huber_delta)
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

        loss = self._pointwise_loss(pred, target).mean()
        return {"loss": loss}


# Backward-friendly aliases within this module.
LightweightPredictor = LightweightTCNPredictor
SimpleTCNPredictor = LightweightTCNPredictor
