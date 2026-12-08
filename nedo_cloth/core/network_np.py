"""CPU NeDO LearnedOptimizer in NumPy (multithreaded BLAS). Same math as network_wp / official torch."""
from __future__ import annotations

import math

import numpy as np

MIN_LOG_SCALE = -20.0
TINY = float(np.finfo(np.float32).tiny)


def _erf(x):
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    r = t * np.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
        + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
        + t * (-0.82215223 + t * 0.17087277)))))))))
    return np.where(x >= 0, 1.0 - r, r - 1.0)


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80, 80)))


def _ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    d = x - m
    v = (d * d).mean(-1, keepdims=True)
    return d / np.sqrt(v + 1e-5) * g + b


def _soft(v):
    return 10.0 * np.tanh(v / 10.0)


class NumpyLearnedOptimizer:
    def __init__(self, weights, config):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.depth = int(config.get("depth", 1))
        self.initial_scale = float(config.get("initial_scale", 1e-4))
        self._graph = None

    def _mean(self, values, row_ptr, nbr):
        sums = np.add.reduceat(values[nbr], row_ptr[:-1], axis=0)
        return sums / np.diff(row_ptr)[:, None].astype(np.float32)

    def forward(self, gradient, last_grad, last_update, log_scale, pinned, free_count, row_ptr, nbr, update_out):
        """All arguments are NumPy views (Warp CPU arrays share memory); results written in place."""
        w = self.w
        mask = pinned[:, None] != 0
        raw = np.where(mask, 0.0, gradient).astype(np.float32)
        peak = float(np.abs(raw).max()) if raw.size else 0.0
        scaled = raw / (peak if peak > 0 else 1.0)
        mean_sq = float((scaled * scaled).sum()) / max(free_count * 3, 1)
        rms = max(peak * math.sqrt(max(mean_sq, TINY)), TINY)
        us = np.maximum(np.exp(log_scale[0]), TINY)
        feats = np.concatenate([
            _soft(raw / rms),
            _soft(np.where(mask, 0.0, last_grad) / rms),
            _soft(np.where(mask, 0.0, last_update) / us),
        ], 1).astype(np.float32)
        h = _silu(feats @ w["input_encoder.0.weight"].T + w["input_encoder.0.bias"])
        h = h @ w["input_encoder.2.weight"].T + w["input_encoder.2.bias"]
        for b in range(self.depth):
            p = f"blocks.{b}."
            m = self._mean(_ln(h, w[p + "norm1.weight"], w[p + "norm1.bias"]), row_ptr, nbr)
            h = h + m @ w[p + "projection.weight"].T + w[p + "projection.bias"]
            z = _gelu(_ln(h, w[p + "norm2.weight"], w[p + "norm2.bias"]) @ w[p + "mlp.0.weight"].T + w[p + "mlp.0.bias"])
            h = h + z @ w[p + "mlp.2.weight"].T + w[p + "mlp.2.bias"]
        normed = _ln(h, w["output_norm.weight"], w["output_norm.bias"])
        d = _silu(normed @ w["direction_head.0.weight"].T + w["direction_head.0.bias"])
        direction = np.tanh(d @ w["direction_head.2.weight"].T + w["direction_head.2.bias"])
        pooled = normed.mean(0, keepdims=True)
        s = _silu(pooled @ w["scale_head.0.weight"].T + w["scale_head.0.bias"])
        ctrl = 2.0 * np.tanh((s @ w["scale_head.2.weight"].T + w["scale_head.2.bias"]) / 2.0) - 1.0
        new_ls = np.maximum(log_scale[0] + ctrl[0], MIN_LOG_SCALE).astype(np.float32)
        log_scale[0] = new_ls
        update_out[:] = np.exp(new_ls)[None] * direction
        last_grad[:] = raw
