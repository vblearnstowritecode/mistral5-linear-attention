"""
Gated DeltaProduct (Mistral 5 Linear Attention) — From Scratch.

Compares three fixed-size whiteboard (recurrent state) mechanisms:
  1. BasicLinearAttention : only adds new (key, value) pairs; never erases.
  2. GatedDeltaNet        : whole-board gate (alpha) + 1 erase-before-write step.
  3. GatedDeltaProduct    : whole-board gate (alpha) + n_h chained erase-before-write
                            steps per token (Mistral 5 uses n_h = 3).

All three store memory in a fixed (d_k, d_v) matrix S — independent of sequence length.
"""

from __future__ import annotations
import numpy as np


def _normalize(vec: np.ndarray) -> np.ndarray:
    """Scale a key vector to unit length so dot-product lookup reads the exact stored value."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.astype(np.float64)
    return (vec / norm).astype(np.float64)


class BasicLinearAttention:
    """
    Whiteboard that ONLY adds:
        S_new = S_old + outer(k, v)
    Reading with query q:
        output = q @ S
    """

    def __init__(self, d_k: int, d_v: int) -> None:
        self.d_k = d_k
        self.d_v = d_v
        self.state = np.zeros((d_k, d_v), dtype=np.float64)

    def reset(self) -> None:
        self.state.fill(0.0)

    def write(self, key: np.ndarray, value: np.ndarray) -> None:
        # Toy example: state=[4, 0], key=[1, 0], value=9 -> state becomes [13, 0] (bug!)
        k = _normalize(np.asarray(key, dtype=np.float64))
        v = np.asarray(value, dtype=np.float64)
        self.state = self.state + np.outer(k, v)

    def read(self, query: np.ndarray) -> np.ndarray:
        q = _normalize(np.asarray(query, dtype=np.float64))
        return q @ self.state


class GatedDeltaNet:
    """
    Whole-board forget gate (alpha in [0, 1]) + ONE Delta erase-before-write step per token:
        1. Fade/wipe whole board : S = alpha * S
        2. Peek at old value     : old_v = k @ S
        3. Compute gap (delta)   : delta = v - old_v
        4. Add only the gap      : S = S + beta * outer(k, delta)
    """

    def __init__(self, d_k: int, d_v: int) -> None:
        self.d_k = d_k
        self.d_v = d_v
        self.state = np.zeros((d_k, d_v), dtype=np.float64)

    def reset(self) -> None:
        self.state.fill(0.0)

    def write(
        self,
        key: np.ndarray,
        value: np.ndarray,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> None:
        # Toy example: state=[4, 7], key=[1, 0], value=9, alpha=1, beta=1
        #   old_v = 4 -> delta = 9 - 4 = +5 -> state = [4+5, 7] = [9, 7]
        k = _normalize(np.asarray(key, dtype=np.float64))
        v = np.asarray(value, dtype=np.float64)

        self.state = float(alpha) * self.state
        old_v = k @ self.state
        delta = v - old_v
        self.state = self.state + float(beta) * np.outer(k, delta)

    def read(self, query: np.ndarray) -> np.ndarray:
        q = _normalize(np.asarray(query, dtype=np.float64))
        return q @ self.state


class GatedDeltaProduct:
    """
    Mistral 5's Gated DeltaProduct (GDP):
    Whole-board forget gate (alpha), followed by n_h chained Delta steps per token
    (Mistral 5 Nano uses n_h = 3 Householder/Delta steps per token).

    Same exact (d_k, d_v) whiteboard size in memory — zero extra VRAM —
    but one token can cleanly update up to n_h directions at once.
    """

    def __init__(self, d_k: int, d_v: int, n_h: int = 3) -> None:
        self.d_k = d_k
        self.d_v = d_v
        self.n_h = n_h
        self.state = np.zeros((d_k, d_v), dtype=np.float64)

    def reset(self) -> None:
        self.state.fill(0.0)

    def write(
        self,
        keys: list[np.ndarray],
        values: list[np.ndarray],
        alpha: float = 1.0,
        betas: list[float] | None = None,
    ) -> None:
        if len(keys) != len(values):
            raise ValueError("keys and values must have the same length")
        if len(keys) > self.n_h:
            raise ValueError(f"Got {len(keys)} sub-edits, but n_h={self.n_h}")

        if betas is None:
            betas = [1.0] * len(keys)

        # Step 1: Whole-board forget gate (once per token)
        self.state = float(alpha) * self.state

        # Step 2: Chain up to n_h erase-before-write Delta edits in a row
        for key, value, beta in zip(keys, values, betas):
            k = _normalize(np.asarray(key, dtype=np.float64))
            v = np.asarray(value, dtype=np.float64)
            old_v = k @ self.state
            delta = v - old_v
            self.state = self.state + float(beta) * np.outer(k, delta)

    def read(self, query: np.ndarray) -> np.ndarray:
        q = _normalize(np.asarray(query, dtype=np.float64))
        return q @ self.state


def memory_footprint_mb(
    seq_len: int,
    arch: str,
    bytes_per_elem: int = 2,
) -> float:
    """
    Compute exact per-user KV-cache + recurrent-state memory (in MB, FP16/BF16 = 2 bytes)
    for three 44-layer architectures at any context length (1k -> 1M tokens):

      - 'standard_44l'    : 44 full-attention layers, 8 KV heads, head_dim=128
      - 'swa_hybrid_3to1' : 33 Sliding-Window layers (window=2048) + 11 Global layers,
                            2 KV heads, head_dim=128 (Muse-Glimmer style)
      - 'mistral5_nano'   : 36 Gated DeltaProduct layers (24 heads, d_k=128, d_v=64, fixed!)
                            + 8 Sparse 1-KV-head attention layers (1 KV head, head_dim=128)
    """
    mb = 1024.0 * 1024.0

    if arch == "standard_44l":
        # 2 (K and V) * layers * kv_heads * head_dim * seq_len * bytes
        total_bytes = 2 * 44 * 8 * 128 * seq_len * bytes_per_elem
        return total_bytes / mb

    if arch == "swa_hybrid_3to1":
        swa_tokens = min(seq_len, 2048)
        swa_bytes = 2 * 33 * 2 * 128 * swa_tokens * bytes_per_elem
        global_bytes = 2 * 11 * 2 * 128 * seq_len * bytes_per_elem
        return (swa_bytes + global_bytes) / mb

    if arch == "mistral5_nano":
        # 36 GDP layers: fixed state per layer = 24 heads * 128 * 64 (never grows!)
        gdp_bytes = 36 * 24 * 128 * 64 * bytes_per_elem
        # 8 Sparse MQA layers: 1 KV head, head_dim=128
        mqa_bytes = 2 * 8 * 1 * 128 * seq_len * bytes_per_elem
        return (gdp_bytes + mqa_bytes) / mb

    raise ValueError(f"Unknown arch: {arch}")
