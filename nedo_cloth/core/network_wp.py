"""NeDO LearnedOptimizer (graph neural optimizer) implemented as NVIDIA Warp kernels.

Mirrors nedo/nn/network.py from the official NeDO release (Apache-2.0) exactly, including the
exact (erf-based) GELU used by torch.nn.GELU, so the pretrained checkpoint behaves as trained.
Everything stays on the Warp device (CUDA when available) with no host round-trips.
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

MIN_LOG_SCALE = -20.0
TINY = float(np.finfo(np.float32).tiny)

wp.set_module_options({"enable_backward": False})

ACT_NONE = wp.constant(0)
ACT_SILU = wp.constant(1)
ACT_GELU = wp.constant(2)


@wp.func
def erf_f(x: float):
    # Abramowitz & Stegun 7.1.26 refined (W. J. Cody style rational), |error| < 1.2e-7.
    z = wp.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    r = t * wp.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
        + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
        + t * (-0.82215223 + t * 0.17087277)))))))))
    result = 1.0 - r
    if x < 0.0:
        result = -result
    return result


@wp.func
def activate(v: float, act: int):
    if act == 1:
        return v / (1.0 + wp.exp(-wp.clamp(v, -80.0, 80.0)))
    if act == 2:
        return 0.5 * v * (1.0 + erf_f(v * 0.7071067811865476))
    return v


@wp.func
def soft_clip(v: wp.vec3):
    return wp.vec3(10.0 * wp.tanh(v[0] / 10.0), 10.0 * wp.tanh(v[1] / 10.0), 10.0 * wp.tanh(v[2] / 10.0))


@wp.kernel
def _clear_stats(stats: wp.array[float], pooled: wp.array[float]):
    i = wp.tid()
    if i < stats.shape[0]:
        stats[i] = 0.0
    if i < pooled.shape[0]:
        pooled[i] = 0.0


@wp.kernel
def _mask_and_peak(gradient: wp.array[wp.vec3], pinned: wp.array[wp.int32],
                   raw: wp.array[wp.vec3], stats: wp.array[float]):
    i = wp.tid()
    g = gradient[i]
    if pinned[i] != 0:
        g = wp.vec3(0.0)
    raw[i] = g
    m = wp.max(wp.abs(g[0]), wp.max(wp.abs(g[1]), wp.abs(g[2])))
    wp.atomic_max(stats, 0, m)


@wp.kernel
def _sum_sq(raw: wp.array[wp.vec3], stats: wp.array[float]):
    i = wp.tid()
    peak = stats[0]
    if peak <= 0.0:
        peak = 1.0
    s = raw[i] / peak
    wp.atomic_add(stats, 1, wp.dot(s, s))


@wp.kernel
def _finish_rms(stats: wp.array[float], free_count: float, tiny: float):
    # stats: [peak, sumsq, rms]
    peak = stats[0]
    mean_square = stats[1] / wp.max(free_count, 1.0)
    stats[2] = wp.max(peak * wp.sqrt(wp.max(mean_square, tiny)), tiny)


@wp.kernel
def _encode_input(raw: wp.array[wp.vec3], last_grad: wp.array[wp.vec3], last_update: wp.array[wp.vec3],
                  pinned: wp.array[wp.int32], log_scale: wp.array[wp.vec3], stats: wp.array[float],
                  w: wp.array2d[float], b: wp.array[float], tiny: float, out: wp.array2d[float]):
    i, j = wp.tid()
    rms = stats[2]
    ls = log_scale[0]
    us = wp.vec3(wp.max(wp.exp(ls[0]), tiny), wp.max(wp.exp(ls[1]), tiny), wp.max(wp.exp(ls[2]), tiny))
    lg = last_grad[i]
    lu = last_update[i]
    if pinned[i] != 0:
        lg = wp.vec3(0.0)
        lu = wp.vec3(0.0)
    f0 = soft_clip(raw[i] / rms)
    f1 = soft_clip(lg / rms)
    f2 = soft_clip(wp.cw_div(lu, us))
    acc = b[j]
    for k in range(3):
        acc += w[j, k] * f0[k] + w[j, 3 + k] * f1[k] + w[j, 6 + k] * f2[k]
    out[i, j] = activate(acc, 1)


@wp.kernel
def _linear(x: wp.array2d[float], w: wp.array2d[float], b: wp.array[float], act: int,
            residual: wp.array2d[float], out: wp.array2d[float]):
    # w is stored transposed (in, out) so neighbouring threads (j) read neighbouring weights.
    i, j = wp.tid()
    acc = b[j]
    for k in range(x.shape[1]):
        acc += x[i, k] * w[k, j]
    acc = activate(acc, act)
    if residual.shape[0] > 0:
        acc += residual[i, j]
    out[i, j] = acc


@wp.kernel
def _layer_norm(x: wp.array2d[float], gamma: wp.array[float], beta: wp.array[float], out: wp.array2d[float]):
    i = wp.tid()
    width = x.shape[1]
    mean = float(0.0)
    for k in range(width):
        mean += x[i, k]
    mean = mean / float(width)
    var = float(0.0)
    for k in range(width):
        d = x[i, k] - mean
        var += d * d
    inv = 1.0 / wp.sqrt(var / float(width) + 1.0e-5)
    for k in range(width):
        out[i, k] = (x[i, k] - mean) * inv * gamma[k] + beta[k]


@wp.kernel
def _neighbor_mean(x: wp.array2d[float], row_ptr: wp.array[wp.int32], neighbors: wp.array[wp.int32],
                   out: wp.array2d[float]):
    i, j = wp.tid()
    start = row_ptr[i]
    end = row_ptr[i + 1]
    acc = float(0.0)
    for e in range(start, end):
        acc += x[neighbors[e], j]
    out[i, j] = acc / float(wp.max(end - start, 1))


@wp.kernel
def _direction_head(h: wp.array2d[float], w2: wp.array2d[float], b2: wp.array[float],
                    direction: wp.array[wp.vec3]):
    i = wp.tid()
    out = wp.vec3(b2[0], b2[1], b2[2])
    for k in range(h.shape[1]):
        v = h[i, k]
        out = out + wp.vec3(w2[0, k] * v, w2[1, k] * v, w2[2, k] * v)
    direction[i] = wp.vec3(wp.tanh(out[0]), wp.tanh(out[1]), wp.tanh(out[2]))


@wp.kernel
def _pool(normed: wp.array2d[float], inv_n: float, pooled: wp.array[float]):
    i, j = wp.tid()
    wp.atomic_add(pooled, j, normed[i, j] * inv_n)


@wp.kernel
def _scale_hidden(pooled: wp.array[float], w0: wp.array2d[float], b0: wp.array[float], hidden: wp.array[float]):
    j = wp.tid()
    acc = b0[j]
    for k in range(pooled.shape[0]):
        acc += w0[j, k] * pooled[k]
    hidden[j] = activate(acc, 1)


@wp.kernel
def _scale_head(pooled: wp.array[float], w2: wp.array2d[float], b2: wp.array[float], hidden: wp.array[float],
                log_scale: wp.array[wp.vec3], min_log: float):
    width = pooled.shape[0]
    ls = log_scale[0]
    new_ls = wp.vec3(0.0)
    for c in range(3):
        acc = b2[c]
        for k in range(width):
            acc += w2[c, k] * hidden[k]
        controller = 2.0 * wp.tanh(acc / 2.0) - 1.0
        new_ls[c] = wp.max(ls[c] + controller, min_log)
    log_scale[0] = new_ls


@wp.kernel
def _apply_scale(direction: wp.array[wp.vec3], log_scale: wp.array[wp.vec3], update: wp.array[wp.vec3]):
    i = wp.tid()
    ls = log_scale[0]
    update[i] = wp.cw_mul(wp.vec3(wp.exp(ls[0]), wp.exp(ls[1]), wp.exp(ls[2])), direction[i])


_EMPTY = {}


def _empty2d(device):
    key = str(device)
    if key not in _EMPTY:
        _EMPTY[key] = wp.zeros((0, 0), dtype=float, device=device)
    return _EMPTY[key]


class WarpLearnedOptimizer:
    """Holds the pretrained weights on device and evaluates one optimizer step."""

    def __init__(self, weights: dict, config: dict, device):
        self.device = wp.get_device(device)
        self.width = int(config.get("width", 96))
        self.depth = int(config.get("depth", 1))
        self.initial_scale = float(config.get("initial_scale", 1e-4))

        def arr(name):
            a = np.asarray(weights[name], dtype=np.float32)
            # Linear layers run through _linear use transposed (in, out) weights.
            if a.ndim == 2 and name not in self._untransposed:
                a = a.T
            return wp.array(np.ascontiguousarray(a), dtype=float, device=device)

        self._untransposed = {"input_encoder.0.weight", "direction_head.2.weight",
                              "scale_head.0.weight", "scale_head.2.weight"}
        self.w = {name: arr(name) for name in weights}
        self._buffers = None
        self._graph = None
        self._graph_key = None
        self.use_graph = True

    def _ensure(self, n):
        if self._buffers is not None and self._buffers["n"] == n:
            return self._buffers
        d, W = self.device, self.width
        self._buffers = {
            "n": n,
            "raw": wp.zeros(n, dtype=wp.vec3, device=d),
            "h": wp.zeros((n, W), dtype=float, device=d),
            "a": wp.zeros((n, W), dtype=float, device=d),
            "b": wp.zeros((n, W), dtype=float, device=d),
            "wide": wp.zeros((n, 4 * W), dtype=float, device=d),
            "direction": wp.zeros(n, dtype=wp.vec3, device=d),
            "stats": wp.zeros(3, dtype=float, device=d),
            "pooled": wp.zeros(W, dtype=float, device=d),
            "hidden": wp.zeros(W, dtype=float, device=d),
        }
        return self._buffers

    def initial_log_scale(self):
        v = math.log(self.initial_scale)
        return wp.array([wp.vec3(v, v, v)], dtype=wp.vec3, device=self.device)

    def forward(self, gradient, last_grad, last_update, log_scale, pinned, free_count, row_ptr, neighbors,
                update_out):
        """Computes update_out; updates last_grad (raw gradient) and log_scale in place.

        last_update is read here; the caller overwrites it with the realized step afterwards
        (matching Solver.evaluate_update in the official code).
        """
        args = (gradient, last_grad, last_update, log_scale, pinned, free_count, row_ptr, neighbors, update_out)
        n = gradient.shape[0]
        self._ensure(n)
        _empty2d(self.device)
        if self.use_graph and self.device.is_cuda:
            key = tuple(id(a) for a in args[:5]) + (free_count, id(row_ptr), id(neighbors), id(update_out), n)
            if self._graph is None or self._graph_key != key:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._forward(*args)
                self._graph, self._graph_key = capture.graph, key
            wp.capture_launch(self._graph)
            return
        self._forward(*args)

    def _forward(self, gradient, last_grad, last_update, log_scale, pinned, free_count, row_ptr, neighbors,
                 update_out):
        n = gradient.shape[0]
        B = self._buffers
        d, W, w = self.device, self.width, self.w
        empty = _empty2d(d)
        wp.launch(_clear_stats, max(3, W), inputs=[B["stats"], B["pooled"]], device=d)
        wp.launch(_mask_and_peak, n, inputs=[gradient, pinned, B["raw"], B["stats"]], device=d)
        wp.launch(_sum_sq, n, inputs=[B["raw"], B["stats"]], device=d)
        wp.launch(_finish_rms, 1, inputs=[B["stats"], float(free_count * 3), TINY], device=d)
        wp.launch(_encode_input, (n, W), inputs=[B["raw"], last_grad, last_update, pinned, log_scale, B["stats"],
                                                 w["input_encoder.0.weight"], w["input_encoder.0.bias"], TINY,
                                                 B["a"]], device=d)
        wp.launch(_linear, (n, W), inputs=[B["a"], w["input_encoder.2.weight"], w["input_encoder.2.bias"],
                                           ACT_NONE, empty, B["h"]], device=d)
        for blk in range(self.depth):
            p = f"blocks.{blk}."
            wp.launch(_layer_norm, n, inputs=[B["h"], w[p + "norm1.weight"], w[p + "norm1.bias"], B["a"]], device=d)
            wp.launch(_neighbor_mean, (n, W), inputs=[B["a"], row_ptr, neighbors, B["b"]], device=d)
            # h = h + projection(mean)
            wp.launch(_linear, (n, W), inputs=[B["b"], w[p + "projection.weight"], w[p + "projection.bias"],
                                               ACT_NONE, B["h"], B["a"]], device=d)
            wp.copy(B["h"], B["a"])
            wp.launch(_layer_norm, n, inputs=[B["h"], w[p + "norm2.weight"], w[p + "norm2.bias"], B["b"]], device=d)
            wp.launch(_linear, (n, 4 * W), inputs=[B["b"], w[p + "mlp.0.weight"], w[p + "mlp.0.bias"],
                                                   ACT_GELU, empty, B["wide"]], device=d)
            wp.launch(_linear, (n, W), inputs=[B["wide"], w[p + "mlp.2.weight"], w[p + "mlp.2.bias"],
                                               ACT_NONE, B["h"], B["a"]], device=d)
            wp.copy(B["h"], B["a"])
        wp.launch(_layer_norm, n, inputs=[B["h"], w["output_norm.weight"], w["output_norm.bias"], B["a"]], device=d)
        wp.launch(_linear, (n, W), inputs=[B["a"], w["direction_head.0.weight"], w["direction_head.0.bias"],
                                           ACT_SILU, empty, B["b"]], device=d)
        wp.launch(_direction_head, n, inputs=[B["b"], w["direction_head.2.weight"], w["direction_head.2.bias"],
                                              B["direction"]], device=d)
        wp.launch(_pool, (n, W), inputs=[B["a"], 1.0 / float(n), B["pooled"]], device=d)
        wp.launch(_scale_hidden, W, inputs=[B["pooled"], w["scale_head.0.weight"], w["scale_head.0.bias"],
                                            B["hidden"]], device=d)
        wp.launch(_scale_head, 1, inputs=[B["pooled"], w["scale_head.2.weight"], w["scale_head.2.bias"], B["hidden"],
                                          log_scale, MIN_LOG_SCALE], device=d)
        wp.launch(_apply_scale, n, inputs=[B["direction"], log_scale, update_out], device=d)
        wp.copy(last_grad, B["raw"])
