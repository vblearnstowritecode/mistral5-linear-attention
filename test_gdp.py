"""Exhaustive unit tests for Gated DeltaProduct from scratch."""

import numpy as np
from gated_deltaproduct import (
    BasicLinearAttention,
    GatedDeltaNet,
    GatedDeltaProduct,
    memory_footprint_mb,
)


def _check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"PASS: {name}")
    else:
        print(f"FAIL: {name} -- {detail}")
        raise AssertionError(f"{name}: {detail}")


def test_basic_linear_attention_pileup_bug() -> None:
    """Shows the exact bug Basic Linear Attention has: 4 + 9 = 13 instead of 9."""
    board = BasicLinearAttention(d_k=2, d_v=1)
    k1 = np.array([1.0, 0.0])
    board.write(k1, np.array([4.0]))
    board.write(k1, np.array([9.0]))
    got = float(board.read(k1)[0])
    _check("Basic Linear Attention pileup (4 + 9 = 13)", abs(got - 13.0) < 1e-9, f"got {got}")


def test_delta_rule_exact_overwrite() -> None:
    """Shows Delta Rule erases 4 before writing 9, leaving Slot 2 (7) untouched."""
    board = GatedDeltaNet(d_k=2, d_v=1)
    k1 = np.array([1.0, 0.0])
    k2 = np.array([0.0, 1.0])
    board.write(k1, np.array([4.0]))
    board.write(k2, np.array([7.0]))
    board.write(k1, np.array([9.0]))
    got1 = float(board.read(k1)[0])
    got2 = float(board.read(k2)[0])
    _check("Delta Rule exact overwrite (4 -> 9, slot 2 stays 7)",
           abs(got1 - 9.0) < 1e-9 and abs(got2 - 7.0) < 1e-9,
           f"got ({got1}, {got2})")


def test_beta_zero_leaves_board_untouched() -> None:
    """Edge case: beta=0 (filler word like 'the') should not alter the board."""
    board = GatedDeltaNet(d_k=2, d_v=1)
    k1 = np.array([1.0, 0.0])
    board.write(k1, np.array([4.0]), alpha=1.0, beta=1.0)
    board.write(k1, np.array([999.0]), alpha=1.0, beta=0.0)
    got = float(board.read(k1)[0])
    _check("beta=0 skips filler token", abs(got - 4.0) < 1e-9, f"got {got}")


def test_alpha_zero_wipes_board() -> None:
    """Edge case: alpha=0 (new document) wipes all prior slots cleanly."""
    board = GatedDeltaNet(d_k=2, d_v=1)
    k1 = np.array([1.0, 0.0])
    k2 = np.array([0.0, 1.0])
    board.write(k1, np.array([4.0]))
    board.write(k2, np.array([7.0]))
    # New document starts: alpha=0 wipes slot 1 & slot 2, writes 12 to slot 1
    board.write(k1, np.array([12.0]), alpha=0.0, beta=1.0)
    got1 = float(board.read(k1)[0])
    got2 = float(board.read(k2)[0])
    _check("alpha=0 wipes prior document cleanly",
           abs(got1 - 12.0) < 1e-9 and abs(got2 - 0.0) < 1e-9,
           f"got ({got1}, {got2})")


def test_all_zero_inputs_safe() -> None:
    """Edge case: zero key / zero value does not produce NaN."""
    board = GatedDeltaProduct(d_k=4, d_v=2, n_h=3)
    z_k = np.zeros(4)
    z_v = np.zeros(2)
    board.write([z_k], [z_v], alpha=1.0, betas=[1.0])
    out = board.read(z_k)
    _check("All-zero inputs produce finite zeros (no NaN)",
           np.all(np.isfinite(out)) and np.allclose(out, 0.0))


def test_negative_values_and_repeated_overwrites() -> None:
    """Edge case: negative values and 20 sequential overwrites stay exact."""
    board = GatedDeltaNet(d_k=4, d_v=2)
    k = np.array([0.0, 1.0, 0.0, 0.0])
    for step in range(-10, 10):
        board.write(k, np.array([float(step), float(-2 * step)]))
    got = board.read(k)
    expected = np.array([9.0, -18.0])
    _check("Negative values + 20 overwrites stay exact",
           np.allclose(got, expected, atol=1e-9),
           f"got {got}, expected {expected}")


def test_gdp_3_edits_in_one_token_beats_rank1() -> None:
    """Core Mistral 5 advantage: 1 token updates 3 orthogonal slots cleanly."""
    k1 = np.array([1.0, 0.0, 0.0, 0.0])
    k2 = np.array([0.0, 1.0, 0.0, 0.0])
    k3 = np.array([0.0, 0.0, 1.0, 0.0])

    # Pre-populate both boards with old values [10, 20, 30]
    gdp = GatedDeltaProduct(d_k=4, d_v=1, n_h=3)
    gdp.write([k1, k2, k3], [np.array([10.0]), np.array([20.0]), np.array([30.0])])

    # One single token updates all 3 slots to [1, 2, 3]
    gdp.write([k1, k2, k3], [np.array([1.0]), np.array([2.0]), np.array([3.0])])
    got = [float(gdp.read(k)[0]) for k in (k1, k2, k3)]
    _check("Gated DeltaProduct (n_h=3) updates 3 slots in 1 token exactly",
           np.allclose(got, [1.0, 2.0, 3.0], atol=1e-9),
           f"got {got}")


def test_state_shape_never_grows() -> None:
    """Fixed-size memory invariant: after 500 tokens, state shape is unchanged."""
    gdp = GatedDeltaProduct(d_k=8, d_v=4, n_h=3)
    rng = np.random.default_rng(42)
    for _ in range(500):
        keys = [rng.normal(size=8) for _ in range(3)]
        vals = [rng.normal(size=4) for _ in range(3)]
        gdp.write(keys, vals, alpha=0.98, betas=[0.5, 0.5, 0.5])
    _check("State shape stays (8, 4) after 500 tokens", gdp.state.shape == (8, 4))


def test_memory_scaling_order() -> None:
    """At 1M tokens, Mistral 5 Nano uses drastically less KV/state memory than Standard 44L."""
    std = memory_footprint_mb(1_048_576, "standard_44l")
    swa = memory_footprint_mb(1_048_576, "swa_hybrid_3to1")
    nano = memory_footprint_mb(1_048_576, "mistral5_nano")
    _check("Memory at 1M tokens: Mistral 5 Nano < SWA Hybrid < Standard 44L",
           nano < swa < std,
           f"nano={nano:.1f}MB, swa={swa:.1f}MB, std={std:.1f}MB")


if __name__ == "__main__":
    tests = [
        test_basic_linear_attention_pileup_bug,
        test_delta_rule_exact_overwrite,
        test_beta_zero_leaves_board_untouched,
        test_alpha_zero_wipes_board,
        test_all_zero_inputs_safe,
        test_negative_values_and_repeated_overwrites,
        test_gdp_3_edits_in_one_token_beats_rank1,
        test_state_shape_never_grows,
        test_memory_scaling_order,
    ]
    for fn in tests:
        fn()
    print(f"\nAll {len(tests)}/{len(tests)} tests PASSED!")
