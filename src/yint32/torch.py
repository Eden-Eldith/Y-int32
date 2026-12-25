"""PyTorch inference interface for P. C. O'Brien's Y-int32."""
from __future__ import annotations

import copy
import torch
from torch import nn
from .core import RADIX as R, HALF, code_limits, split as np_split


def split(q: torch.Tensor, bias: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    code_limits(bias)
    if q.is_floating_point() or q.is_complex() or q.dtype == torch.bool:
        raise TypeError("integer codes required")
    a_np, b_np = np_split(q.detach().cpu().numpy(), bias=bias)
    return torch.from_numpy(a_np).to(q.device), torch.from_numpy(b_np).to(q.device)


def join_float(a: torch.Tensor, b: torch.Tensor, bias: int = 0) -> torch.Tensor:
    code_limits(bias)
    if a.dtype != torch.int32 or b.dtype != torch.int32 or a.shape != b.shape:
        raise TypeError("matching int32 planes required")
    return a.double() * float(R) + (b.double() + float(bias))


class YInt32Tensor:
    """One contiguous pair of signed int32 planes with scalar or per-row multipliers."""

    def __init__(self, a: torch.Tensor, b: torch.Tensor, scale=1.0, bias: int = 0):
        code_limits(bias)
        if a.shape != b.shape or a.dtype != torch.int32 or b.dtype != torch.int32 or not a.ndim:
            raise TypeError("matching non-scalar int32 planes required")
        self.stack = torch.cat((a, b), dim=0)
        self.bias = int(bias)
        self.scale = torch.as_tensor(scale, device=a.device, dtype=torch.float64)
        if not ((self.scale > 0) & torch.isfinite(self.scale)).all():
            raise ValueError("positive finite multiplier required")

    @property
    def a(self) -> torch.Tensor:
        return self.stack[: self.stack.shape[0] // 2]

    @property
    def b(self) -> torch.Tensor:
        return self.stack[self.stack.shape[0] // 2 :]

    def values(self) -> torch.Tensor:
        return join_float(self.a, self.b, self.bias) / self.scale

    @classmethod
    def quantize(cls, x: torch.Tensor, scale=None, *, bias: int = 0, per_row: bool = True) -> "YInt32Tensor":
        lo, hi = code_limits(bias)
        x64 = x.detach().double()
        hi_safe = float(hi) * (1.0 - 2.0 ** -51)
        if scale is None:
            p = x64.abs().amax(dim=-1, keepdim=True) if per_row else x64.abs().amax()
            scale = torch.where(p > 0, hi_safe / p, torch.ones_like(p))
        scale = torch.as_tensor(scale, dtype=torch.float64, device=x64.device)
        q = torch.round(x64 * scale)
        if not ((q >= float(lo)) & (q <= float(hi))).all():
            raise OverflowError("quantisation would clip")
        a, b = split(q.to(torch.int64), bias=bias)
        return cls(a, b, scale, bias)


class YLinear32(nn.Module):
    """Inference-only Y-int32 linear layer storing two signed int32 planes."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, code_bias: int = 0):
        super().__init__()
        code_limits(code_bias)
        self.in_features = in_features
        self.out_features = out_features
        self.code_bias = int(code_bias)
        self.register_buffer("weight_ab", torch.zeros((2 * out_features, in_features), dtype=torch.int32))
        self.weight_b.fill_(-self.code_bias if self.code_bias == 0 else -HALF)
        self.register_buffer("weight_scale", torch.ones(out_features, dtype=torch.float64))
        self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float64) if bias else None)

    @property
    def weight_a(self) -> torch.Tensor:
        return self.weight_ab[: self.out_features]

    @property
    def weight_b(self) -> torch.Tensor:
        return self.weight_ab[self.out_features :]

    @classmethod
    def from_float(cls, layer: nn.Linear, *, scale=None, per_row: bool = True, code_bias: int = 0) -> "YLinear32":
        w = YInt32Tensor.quantize(layer.weight, scale, bias=code_bias, per_row=per_row)
        model = cls(layer.in_features, layer.out_features, layer.bias is not None, code_bias=code_bias).to(
            layer.weight.device
        )
        model.weight_ab.copy_(w.stack)
        model.weight_scale.copy_(w.scale.reshape(-1))
        if layer.bias is not None:
            model.bias.copy_(layer.bias.detach())
        return model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x64 = x.detach().double()
        both = x64 @ self.weight_ab.double().t()
        a_dot, b_dot = both.chunk(2, dim=-1)
        num = a_dot * float(R) + b_dot
        if self.code_bias:
            num = num + float(self.code_bias) * x64.sum(dim=-1, keepdim=True)
        out = num / self.weight_scale
        if self.bias is not None:
            out = out + self.bias
        return out.to(x.dtype)


def convert(model: nn.Module, *, inplace: bool = False, **options) -> nn.Module:
    if isinstance(model, nn.Linear):
        return YLinear32.from_float(model, **options)
    if not inplace:
        model = copy.deepcopy(model)
    for name, child in model.named_children():
        setattr(model, name, convert(child, inplace=True, **options))
    return model
