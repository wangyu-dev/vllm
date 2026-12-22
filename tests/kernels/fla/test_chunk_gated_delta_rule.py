# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mid-sequence checkpoints of the FLA chunked gated delta rule.

Align-mode prefix caching stores these snapshots as the state of a cache block
inside the prefill, so a wrong one is served silently on a later prefix hit.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from vllm.triton_utils import triton
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs a GPU",
)

NUM_K_HEADS, NUM_V_HEADS, HEAD_DIM = 2, 4, 128


def _run(inputs, seq_lens, **kwargs):
    q, k, v, g, beta = inputs
    cu_seqlens = torch.tensor([0, *seq_lens]).cumsum(0).to(torch.int32)
    return chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        **kwargs,
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_checkpoints_are_states_at_their_offsets(
    state_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row n of the buffer is sequence n's final state cut at its offset.

    Only offsets on the 64-token chunk grid strictly inside a sequence are
    stored: 0 means none, 128 is the whole 128-token sequence and 100 is off
    the grid, and their rows are left untouched. Storing checkpoints leaves the
    outputs and final states unchanged.
    """
    torch.set_default_device(current_platform.device_type)
    set_random_seed(0)
    seq_lens = [300, 50, 257, 128, 200, 192]
    offsets = [128, 0, 256, 128, 100, 64]
    stored = [0, 2, 5]
    num_tokens = sum(seq_lens)
    q, k = (
        F.normalize(
            torch.randn(1, num_tokens, NUM_K_HEADS, HEAD_DIM), dim=-1
        ).bfloat16()
        for _ in range(2)
    )
    v = torch.randn(1, num_tokens, NUM_V_HEADS, HEAD_DIM).bfloat16()
    g = F.logsigmoid(torch.randn(1, num_tokens, NUM_V_HEADS))
    beta = torch.sigmoid(torch.randn(1, num_tokens, NUM_V_HEADS))
    inputs = (q, k, v, g, beta)
    initial_state = 0.1 * torch.randn(len(seq_lens), NUM_V_HEADS, HEAD_DIM, HEAD_DIM)
    initial_state[2] = 0

    snapshots = torch.full_like(initial_state, 7.0, dtype=state_dtype)
    o, final_state = _run(
        inputs,
        seq_lens,
        initial_state=initial_state,
        checkpoint_state=snapshots,
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32),
    )

    autotuner = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
    monkeypatch.setattr(autotuner, "configs", [autotuner.best_config])
    monkeypatch.setattr(autotuner, "cache", {})
    monkeypatch.setattr(autotuner, "cache_results", False)
    o_ref, final_ref = _run(inputs, seq_lens, initial_state=initial_state)
    torch.testing.assert_close(o, o_ref, atol=0, rtol=0)
    torch.testing.assert_close(final_state, final_ref, atol=0, rtol=0)
    skipped = [i for i in range(len(seq_lens)) if i not in stored]
    assert (snapshots[skipped] == 7.0).all()
    starts = [0, *torch.tensor(seq_lens).cumsum(0).tolist()]
    for i in stored:
        start, offset = starts[i], offsets[i]
        _, expected = _run(
            tuple(x[:, start : start + offset] for x in inputs),
            [offset],
            initial_state=initial_state[i : i + 1],
        )
        torch.testing.assert_close(
            snapshots[i], expected[0].to(state_dtype), atol=0, rtol=0
        )


def test_checkpoints_reject_a_noncontiguous_output_buffer():
    """input_guard must not redirect checkpoint writes into a temporary copy."""
    torch.set_default_device(current_platform.device_type)
    q = torch.zeros(1, 128, NUM_K_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros(1, 128, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 128, NUM_V_HEADS)
    snapshots = torch.empty(1, NUM_V_HEADS, HEAD_DIM, HEAD_DIM + 8)[..., :HEAD_DIM]
    with pytest.raises(ValueError, match="contiguous"):
        _run(
            (q, q, v, g, g),
            [128],
            checkpoint_state=snapshots,
            checkpoint_offsets=torch.tensor([64], dtype=torch.int32),
        )


def test_offset_checkpoint_metadata_reuses_warmed_kernel(monkeypatch):
    """A decode prefix makes the prefill metadata an offset view."""
    torch.set_default_device(current_platform.device_type)
    q = torch.zeros(1, 257, NUM_K_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros(1, 257, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 257, NUM_V_HEADS)
    metadata = {
        "cu_seqlens": torch.tensor([0, 257], dtype=torch.int32),
        "checkpoint_offsets": torch.tensor([128], dtype=torch.int32),
    }
    snapshots = torch.empty(1, NUM_V_HEADS, HEAD_DIM, HEAD_DIM)

    def run():
        return chunk_gated_delta_rule(
            q, q, v, g, g, checkpoint_state=snapshots, **metadata
        )

    expected, _ = run()
    expected_snapshot = snapshots.clone()
    for name, tensor in metadata.items():
        view = tensor.new_empty(tensor.numel() + 1)[1:]
        view.copy_(tensor)
        metadata[name] = view
    compiled = []

    def record_compile(**kwargs):
        compiled.append(getattr(kwargs.get("fn"), "name", None))

    monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", record_compile)
    actual, _ = run()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(snapshots, expected_snapshot, atol=0, rtol=0)
    assert "chunk_gated_delta_rule_fwd_kernel_h_blockdim64" not in compiled


def test_chunk_gated_delta_rule_valid_query_lens_varlen() -> None:
    """Varlen padded rows match unpadded reference and respect valid_T bounds."""
    torch.set_default_device(current_platform.device_type)
    set_random_seed(0)

    t_row = 192  # 3 chunks of 64
    raw_valid_lens = [0, 13, 64, 75, 128, 130, 192, 250, -5]
    num_seqs = len(raw_valid_lens)
    total_tokens = num_seqs * t_row

    q, k = (
        F.normalize(
            torch.randn(1, total_tokens, NUM_K_HEADS, HEAD_DIM), dim=-1
        ).bfloat16()
        for _ in range(2)
    )
    v = torch.randn(1, total_tokens, NUM_V_HEADS, HEAD_DIM).bfloat16()
    g = F.logsigmoid(torch.randn(1, total_tokens, NUM_V_HEADS))
    beta = torch.sigmoid(torch.randn(1, total_tokens, NUM_V_HEADS))

    # Contract: padded positions in q, k, v, beta, and raw g are zeroed.
    for i, raw_len in enumerate(raw_valid_lens):
        clamped = max(0, min(raw_len, t_row))
        start = i * t_row
        if clamped < t_row:
            q[:, start + clamped : start + t_row].zero_()
            k[:, start + clamped : start + t_row].zero_()
            v[:, start + clamped : start + t_row].zero_()
            g[:, start + clamped : start + t_row].zero_()
            beta[:, start + clamped : start + t_row].zero_()

    initial_state = 0.1 * torch.randn(num_seqs, NUM_V_HEADS, HEAD_DIM, HEAD_DIM)
    cu_seqlens = torch.arange(0, num_seqs + 1, dtype=torch.int32) * t_row
    valid_query_lens = torch.tensor(raw_valid_lens, dtype=torch.int32)

    # Verify checkpoint offsets strictly below valid_T:
    # seq 2 has valid_len=64 with offset=64 -> must NOT store;
    # seq 3 has valid_len=75 with offset=64 -> MUST store;
    # seq 5 has valid_len=130 with offset=128 -> MUST store.
    checkpoint_offsets = torch.tensor(
        [64, 64, 64, 64, 128, 128, 128, 64, 64], dtype=torch.int32
    )
    snapshots = torch.full_like(initial_state, 7.0)

    o, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        checkpoint_state=snapshots,
        checkpoint_offsets=checkpoint_offsets,
        valid_query_lens=valid_query_lens,
    )

    stored_indices = {3, 5, 6, 7}
    for i, raw_len in enumerate(raw_valid_lens):
        clamped = max(0, min(raw_len, t_row))
        start = i * t_row
        if clamped == 0:
            torch.testing.assert_close(
                final_state[i], initial_state[i], atol=0, rtol=0
            )
            assert (o[:, start : start + t_row] == 0).all()
            assert (snapshots[i] == 7.0).all()
            continue

        ref_o, ref_state = _run(
            (
                q[:, start : start + clamped].contiguous(),
                k[:, start : start + clamped].contiguous(),
                v[:, start : start + clamped].contiguous(),
                g[:, start : start + clamped].contiguous(),
                beta[:, start : start + clamped].contiguous(),
            ),
            [clamped],
            initial_state=initial_state[i : i + 1],
        )
        torch.testing.assert_close(
            o[:, start : start + clamped], ref_o, atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            final_state[i], ref_state[0], atol=1e-3, rtol=1e-3
        )

        # Full-padded tail chunks hit chunk_o's early-return zero store.
        first_padded_chunk = ((clamped + 63) // 64) * 64
        if first_padded_chunk < t_row:
            assert (o[:, start + first_padded_chunk : start + t_row] == 0).all()

        if i in stored_indices:
            offset = int(checkpoint_offsets[i])
            _, expected_ckpt = _run(
                (
                    q[:, start : start + offset].contiguous(),
                    k[:, start : start + offset].contiguous(),
                    v[:, start : start + offset].contiguous(),
                    g[:, start : start + offset].contiguous(),
                    beta[:, start : start + offset].contiguous(),
                ),
                [offset],
                initial_state=initial_state[i : i + 1],
            )
            torch.testing.assert_close(
                snapshots[i], expected_ckpt[0], atol=1e-3, rtol=1e-3
            )
        else:
            assert (snapshots[i] == 7.0).all()


def test_chunk_gated_delta_rule_valid_query_lens_non_varlen() -> None:
    """Non-varlen [B, T, H, K] padded batches match unpadded reference."""
    torch.set_default_device(current_platform.device_type)
    set_random_seed(1)

    B, T = 4, 192
    valid_lens = [0, 19, 64, 150]
    q, k = (
        F.normalize(torch.randn(B, T, NUM_K_HEADS, HEAD_DIM), dim=-1).bfloat16()
        for _ in range(2)
    )
    v = torch.randn(B, T, NUM_V_HEADS, HEAD_DIM).bfloat16()
    g = F.logsigmoid(torch.randn(B, T, NUM_V_HEADS))
    beta = torch.sigmoid(torch.randn(B, T, NUM_V_HEADS))

    for b_idx, vlen in enumerate(valid_lens):
        if vlen < T:
            q[b_idx, vlen:].zero_()
            k[b_idx, vlen:].zero_()
            v[b_idx, vlen:].zero_()
            g[b_idx, vlen:].zero_()
            beta[b_idx, vlen:].zero_()

    initial_state = 0.1 * torch.randn(B, NUM_V_HEADS, HEAD_DIM, HEAD_DIM)
    valid_query_lens = torch.tensor(valid_lens, dtype=torch.int32)

    o, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        valid_query_lens=valid_query_lens,
    )

    for b_idx, vlen in enumerate(valid_lens):
        if vlen == 0:
            torch.testing.assert_close(
                final_state[b_idx], initial_state[b_idx], atol=0, rtol=0
            )
            assert (o[b_idx] == 0).all()
            continue
        ref_o, ref_state = chunk_gated_delta_rule(
            q=q[b_idx : b_idx + 1, :vlen].contiguous(),
            k=k[b_idx : b_idx + 1, :vlen].contiguous(),
            v=v[b_idx : b_idx + 1, :vlen].contiguous(),
            g=g[b_idx : b_idx + 1, :vlen].contiguous(),
            beta=beta[b_idx : b_idx + 1, :vlen].contiguous(),
            initial_state=initial_state[b_idx : b_idx + 1],
            output_final_state=True,
        )
        torch.testing.assert_close(o[b_idx, :vlen], ref_o[0], atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(
            final_state[b_idx], ref_state[0], atol=1e-3, rtol=1e-3
        )
        first_padded_chunk = ((vlen + 63) // 64) * 64
        if first_padded_chunk < T:
            assert (o[b_idx, first_padded_chunk:] == 0).all()


def test_chunk_gated_delta_rule_valid_query_lens_validation() -> None:
    torch.set_default_device(current_platform.device_type)
    q = torch.zeros(1, 128, NUM_K_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.zeros(1, 128, NUM_V_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    g = torch.zeros(1, 128, NUM_V_HEADS)
    cu_seqlens = torch.tensor([0, 64, 128], dtype=torch.int32)
    with pytest.raises(ValueError, match="valid_query_lens must have shape"):
        chunk_gated_delta_rule(
            q,
            q,
            v,
            g,
            g,
            cu_seqlens=cu_seqlens,
            valid_query_lens=torch.tensor([64], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="same device"):
        chunk_gated_delta_rule(
            q,
            q,
            v,
            g,
            g,
            cu_seqlens=cu_seqlens,
            valid_query_lens=torch.tensor([64, 64], dtype=torch.int32, device="cpu"),
        )
