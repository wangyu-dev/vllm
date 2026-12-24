# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.chunk import (
    chunk_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (
    fused_post_conv_prep,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID
from vllm.v1.worker.gpu import cudagraph_utils as cgu
from vllm.v1.worker.gpu.attn_utils import (
    get_padded_prefill_cudagraph_unsupported_backends,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    _extrapolate_full_graph_memory,
)
from vllm.v1.worker.gpu.input_batch import prepare_pos_seq_lens
from vllm.v1.worker.gpu.warmup import preserve_serving_state

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="requires CUDA or ROCm",
)


def _make_gdn_builder(
    *,
    device: torch.device,
    backend: str = "triton",
    use_replayssm: bool = False,
    enable_prefix_caching: bool = False,
    max_num_seqs: int = 8,
    builder_cls: type[GDNAttentionMetadataBuilder] = GDNAttentionMetadataBuilder,
) -> GDNAttentionMetadataBuilder:
    builder = object.__new__(builder_cls)
    builder.device = device
    builder.gdn_prefill_backend = backend
    builder.use_replayssm = use_replayssm
    builder.num_spec = 0
    builder.use_spec_decode = False
    builder.num_speculative_blocks = 0
    builder.kv_cache_spec = SimpleNamespace(
        block_size=16,
        mamba_block_size=16,
    )
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            mamba_cache_mode="none",
            use_replayssm=use_replayssm,
            use_kda_recoverssm=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )
    builder._prefill_cg_index_cache = {}
    builder.prefill_state_indices_buf = torch.zeros(
        (max_num_seqs,), dtype=torch.int32, device=device
    )
    builder.prefill_has_initial_state_buf = torch.zeros(
        (max_num_seqs,), dtype=torch.bool, device=device
    )
    builder.mamba_aligned_state_indices = None
    return builder


def _make_cg_manager(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cudagraph_mode: CUDAGraphMode,
    prefill_shapes: list[tuple[int, int]] | None,
    min_util: float = 0.5,
    max_num_seqs: int = 8,
    max_model_len: int = 512,
    max_num_batched_tokens: int = 1024,
    dp_size: int = 1,
) -> CudaGraphManager:
    monkeypatch.setattr(
        cgu,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(cgu, "is_breakable_cudagraph_enabled", lambda cfg: False)
    compilation_config = SimpleNamespace(
        cudagraph_mode=cudagraph_mode,
        prefill_cudagraph_capture_token_sizes=[128, 256, 512],
        decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
        max_cudagraph_capture_size=512,
        max_decode_cudagraph_capture_tokens=None,
        prefill_full_cudagraph_capture_shapes=prefill_shapes,
        prefill_full_cudagraph_min_utilization=min_util,
    )
    vllm_config = SimpleNamespace(
        compilation_config=compilation_config,
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=dp_size,
        ),
    )
    return CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cuda"),
        cudagraph_mode=cudagraph_mode,
        decode_query_lens={1: max_num_seqs},
    )


@pytest.mark.parametrize("has_initial_state", [False, True])
def test_causal_conv1d_padded_matches_unpadded_and_preserves_null_block(
    has_initial_state: bool,
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 64
    kernel_width = 4
    state_len = kernel_width - 1
    num_rows = 4
    row_len = 64
    # Covers: >state_len, <state_len, full row, and zero-length padded row.
    valid_lens = [37, 2, 64, 0]

    weight = torch.randn(dim, kernel_width, device=device, dtype=dtype) * 0.1
    bias = torch.randn(dim, device=device, dtype=dtype) * 0.1

    # Slot 0 is NULL_BLOCK_ID sentinel; slots 1..3 belong to active rows 0..2.
    sentinel_val = 123.0
    conv_states_init = torch.randn(5, dim, state_len, device=device, dtype=dtype) * 0.2
    conv_states_init[NULL_BLOCK_ID].fill_(sentinel_val)

    active_xs = [
        torch.randn(dim, vlen, device=device, dtype=dtype) * 0.2
        for vlen in valid_lens
        if vlen > 0
    ]
    x_unpadded = torch.cat(active_xs, dim=1).contiguous()
    qsl_unpadded = torch.tensor(
        [0, 37, 39, 103], dtype=torch.int32, device=device
    )
    cache_idx_unpadded = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    has_init_unpadded = torch.full(
        (3,), has_initial_state, dtype=torch.bool, device=device
    )
    conv_states_ref = conv_states_init.clone()
    out_ref = causal_conv1d_fn(
        x_unpadded.clone(),
        weight,
        bias,
        conv_states=conv_states_ref,
        query_start_loc=qsl_unpadded,
        cache_indices=cache_idx_unpadded,
        has_initial_state=has_init_unpadded,
        activation="silu",
    )

    # Construct rectangular (4, 64) padded input with noisy tail values.
    x_padded = torch.randn(dim, num_rows * row_len, device=device, dtype=dtype) * 5.0
    for r, x_r in enumerate(active_xs):
        x_padded[:, r * row_len : r * row_len + x_r.shape[1]].copy_(x_r)

    qsl_padded = torch.arange(
        0, (num_rows + 1) * row_len, row_len, dtype=torch.int32, device=device
    )
    cache_idx_padded = torch.tensor(
        [1, 2, 3, NULL_BLOCK_ID], dtype=torch.int32, device=device
    )
    has_init_padded = torch.tensor(
        [has_initial_state, has_initial_state, has_initial_state, False],
        dtype=torch.bool,
        device=device,
    )
    valid_lens_t = torch.tensor(valid_lens, dtype=torch.int32, device=device)
    conv_states_pad = conv_states_init.clone()
    out_pad = causal_conv1d_fn(
        x_padded.clone(),
        weight,
        bias,
        conv_states=conv_states_pad,
        query_start_loc=qsl_padded,
        cache_indices=cache_idx_padded,
        has_initial_state=has_init_padded,
        activation="silu",
        valid_query_lens=valid_lens_t,
    )

    offset = 0
    for r, vlen in enumerate(valid_lens):
        if vlen == 0:
            continue
        torch.testing.assert_close(
            out_pad[:, r * row_len : r * row_len + vlen],
            out_ref[:, offset : offset + vlen],
            rtol=1e-2,
            atol=1e-2,
        )
        offset += vlen

    torch.testing.assert_close(conv_states_pad[1:4], conv_states_ref[1:4])
    # Padded row with NULL_BLOCK_ID must not corrupt slot 0.
    assert torch.equal(
        conv_states_pad[NULL_BLOCK_ID],
        torch.full_like(conv_states_pad[NULL_BLOCK_ID], sentinel_val),
    )


@pytest.mark.parametrize("output_g_exp", [False, True])
@pytest.mark.parametrize("is_2d", [False, True])
def test_fused_post_conv_prep_padded_matches_unpadded_and_zeros_garbage(
    output_g_exp: bool,
    is_2d: bool,
) -> None:
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    H, K, HV, V = 4, 32, 8, 32
    qkv_dim = 2 * H * K + HV * V

    if is_2d:
        row_len = 64
        valid_lens = [37, 5, 64, 0]
        total_len = len(valid_lens) * row_len
        physical_row_length = row_len
    else:
        row_len = 64
        valid_lens = [37]
        total_len = row_len
        physical_row_length = None

    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(HV, device=device, dtype=dtype) * 0.1

    # Fill padded positions with NaN/Inf to verify valid_mask_t prevents leakage.
    mixed_qkv_pad = torch.full(
        (total_len, qkv_dim), float("nan"), device=device, dtype=dtype
    )
    a_pad = torch.full((total_len, HV), float("inf"), device=device, dtype=dtype)
    b_pad = torch.full((total_len, HV), float("nan"), device=device, dtype=dtype)

    ref_chunks = []
    for r, vlen in enumerate(valid_lens):
        if vlen == 0:
            continue
        qkv_r = torch.randn(vlen, qkv_dim, device=device, dtype=dtype) * 0.2
        a_r = torch.randn(vlen, HV, device=device, dtype=dtype) * 0.2
        b_r = torch.randn(vlen, HV, device=device, dtype=dtype) * 0.2
        start = r * row_len
        mixed_qkv_pad[start : start + vlen].copy_(qkv_r)
        a_pad[start : start + vlen].copy_(a_r)
        b_pad[start : start + vlen].copy_(b_r)
        ref_chunks.append((r, vlen, qkv_r, a_r, b_r))

    valid_lens_t = torch.tensor(valid_lens, dtype=torch.int32, device=device)
    q_p, k_p, v_p, g_p, beta_p = fused_post_conv_prep(
        mixed_qkv_pad,
        a_pad,
        b_pad,
        A_log,
        dt_bias,
        num_k_heads=H,
        head_k_dim=K,
        head_v_dim=V,
        apply_l2norm=True,
        output_g_exp=output_g_exp,
        valid_query_lens=valid_lens_t,
        physical_row_length=physical_row_length,
    )

    expected_pad_g = 1.0 if output_g_exp else 0.0
    for r, vlen in enumerate(valid_lens):
        start = r * row_len
        pad_slice = slice(start + vlen, start + row_len)
        if pad_slice.start < pad_slice.stop:
            assert torch.all(q_p[pad_slice] == 0)
            assert torch.all(k_p[pad_slice] == 0)
            assert torch.all(v_p[pad_slice] == 0)
            assert torch.all(beta_p[pad_slice] == 0)
            assert torch.all(g_p[pad_slice] == expected_pad_g)

    for r, vlen, qkv_r, a_r, b_r in ref_chunks:
        q_r, k_r, v_r, g_r, beta_r = fused_post_conv_prep(
            qkv_r,
            a_r,
            b_r,
            A_log,
            dt_bias,
            num_k_heads=H,
            head_k_dim=K,
            head_v_dim=V,
            apply_l2norm=True,
            output_g_exp=output_g_exp,
        )
        act = slice(r * row_len, r * row_len + vlen)
        torch.testing.assert_close(q_p[act], q_r)
        torch.testing.assert_close(k_p[act], k_r)
        torch.testing.assert_close(v_p[act], v_r)
        torch.testing.assert_close(g_p[act], g_r)
        torch.testing.assert_close(beta_p[act], beta_r)


@pytest.mark.parametrize("use_initial_state", [False, True])
def test_chunk_gated_delta_rule_padded_matches_unpadded(
    use_initial_state: bool,
) -> None:
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    H, K, V = 4, 64, 64
    num_rows = 4
    row_len = 128  # 2 chunks of 64
    # Partial chunk 0, partial chunk 1, full row, and zero-length padded row.
    valid_lens = [37, 91, 128, 0]

    q_pad = torch.zeros(1, num_rows * row_len, H, K, device=device, dtype=dtype)
    k_pad = torch.zeros(1, num_rows * row_len, H, K, device=device, dtype=dtype)
    v_pad = torch.zeros(1, num_rows * row_len, H, V, device=device, dtype=dtype)
    g_pad = torch.zeros(1, num_rows * row_len, H, device=device, dtype=torch.float32)
    beta_pad = torch.zeros(1, num_rows * row_len, H, device=device, dtype=dtype)

    qs_u, ks_u, vs_u, gs_u, betas_u = [], [], [], [], []
    for r, vlen in enumerate(valid_lens):
        if vlen == 0:
            continue
        q_r = torch.nn.functional.normalize(
            torch.randn(vlen, H, K, device=device, dtype=dtype), dim=-1
        )
        k_r = torch.nn.functional.normalize(
            torch.randn(vlen, H, K, device=device, dtype=dtype), dim=-1
        )
        v_r = torch.randn(vlen, H, V, device=device, dtype=dtype) * 0.2
        g_r = -torch.rand(vlen, H, device=device, dtype=torch.float32) * 0.5
        beta_r = torch.sigmoid(torch.randn(vlen, H, device=device, dtype=dtype))
        s = r * row_len
        q_pad[0, s : s + vlen].copy_(q_r)
        k_pad[0, s : s + vlen].copy_(k_r)
        v_pad[0, s : s + vlen].copy_(v_r)
        g_pad[0, s : s + vlen].copy_(g_r)
        beta_pad[0, s : s + vlen].copy_(beta_r)
        qs_u.append(q_r)
        ks_u.append(k_r)
        vs_u.append(v_r)
        gs_u.append(g_r)
        betas_u.append(beta_r)

    q_u = torch.cat(qs_u, dim=0).unsqueeze(0).contiguous()
    k_u = torch.cat(ks_u, dim=0).unsqueeze(0).contiguous()
    v_u = torch.cat(vs_u, dim=0).unsqueeze(0).contiguous()
    g_u = torch.cat(gs_u, dim=0).unsqueeze(0).contiguous()
    beta_u = torch.cat(betas_u, dim=0).unsqueeze(0).contiguous()
    cu_u = torch.tensor([0, 37, 128, 256], dtype=torch.int32, device=device)

    init_u = (
        torch.randn(3, H, K, V, device=device, dtype=torch.float32) * 0.1
        if use_initial_state
        else None
    )
    o_ref, state_ref = chunk_gated_delta_rule(
        q_u,
        k_u,
        v_u,
        g_u,
        beta_u,
        initial_state=init_u.clone() if init_u is not None else None,
        output_final_state=True,
        cu_seqlens=cu_u,
        use_qk_l2norm_in_kernel=False,
    )

    init_pad = None
    if use_initial_state:
        init_pad = torch.zeros(num_rows, H, K, V, device=device, dtype=torch.float32)
        init_pad[:3].copy_(init_u)
        init_pad[3].fill_(0.5)

    cu_pad = torch.arange(
        0, (num_rows + 1) * row_len, row_len, dtype=torch.int32, device=device
    )
    valid_lens_t = torch.tensor(valid_lens, dtype=torch.int32, device=device)
    o_pad, state_pad = chunk_gated_delta_rule(
        q_pad,
        k_pad,
        v_pad,
        g_pad,
        beta_pad,
        initial_state=init_pad.clone() if init_pad is not None else None,
        output_final_state=True,
        cu_seqlens=cu_pad,
        use_qk_l2norm_in_kernel=False,
        valid_query_lens=valid_lens_t,
    )

    assert torch.isfinite(o_pad).all()
    assert torch.isfinite(state_pad).all()

    offset = 0
    for r, vlen in enumerate(valid_lens):
        if vlen == 0:
            continue
        torch.testing.assert_close(
            o_pad[0, r * row_len : r * row_len + vlen],
            o_ref[0, offset : offset + vlen],
            rtol=1e-2,
            atol=1e-2,
        )
        offset += vlen

    torch.testing.assert_close(state_pad[:3], state_ref, rtol=1e-2, atol=1e-2)
    # Padded tail chunk of row 0 ([64, 128)) and entire row 3 ([384, 512)) are zeroed.
    assert torch.all(o_pad[0, 64:128] == 0)
    assert torch.all(o_pad[0, 3 * row_len : 4 * row_len] == 0)
    # Zero-length row preserves initial state (or zeros if None).
    expected_pad_state = (
        init_pad[3]
        if init_pad is not None
        else torch.zeros(H, K, V, device=device, dtype=torch.float32)
    )
    torch.testing.assert_close(state_pad[3], expected_pad_state)


def test_block_tables_zero_tail_and_padded_slot_mapping() -> None:
    device = torch.device("cuda")
    block_size = 16
    block_tables = BlockTables(
        block_sizes=[block_size],
        max_num_reqs=4,
        max_num_batched_tokens=256,
        max_num_blocks_per_group=[8],
        device=device,
    )
    # Poison the full backing table and gather output buffer with stale block IDs.
    block_tables.block_tables[0].gpu.fill_(777777)
    block_tables.input_block_tables[0].fill_(999)

    # Req 0 has only 2 allocated blocks (32 tokens), req 1 has 4 blocks (64 tokens).
    block_tables.append_block_ids(req_index=0, new_block_ids=([5, 6],), overwrite=True)
    block_tables.append_block_ids(
        req_index=1, new_block_ids=([10, 11, 12, 13],), overwrite=True
    )
    block_tables.apply_staged_writes()

    idx_mapping = torch.tensor([0, 1, -1], dtype=torch.int32, device=device)
    gathered = block_tables.gather_block_tables(
        idx_mapping,
        num_reqs_padded=3,
        zero_tail=True,
    )
    bt0 = gathered[0]
    assert torch.equal(
        bt0[0], torch.tensor([5, 6, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    )
    assert torch.equal(
        bt0[1],
        torch.tensor([10, 11, 12, 13, 0, 0, 0, 0], dtype=torch.int32, device=device),
    )
    assert torch.equal(bt0[2], torch.zeros(8, dtype=torch.int32, device=device))

    # Rectangular (R=3, L=64) batch with valid_query_lens=[18, 64, 0].
    row_len = 64
    query_start_loc = torch.tensor([0, 64, 128, 192], dtype=torch.int32, device=device)
    valid_query_lens = torch.tensor([18, 64, 0], dtype=torch.int32, device=device)
    num_computed_tokens = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device)
    positions = torch.cat(
        [
            torch.cat(
                [
                    torch.arange(18, dtype=torch.int64, device=device),
                    torch.zeros(row_len - 18, dtype=torch.int64, device=device),
                ]
            ),
            torch.arange(row_len, dtype=torch.int64, device=device),
            torch.zeros(row_len, dtype=torch.int64, device=device),
        ]
    )
    slot_mappings = block_tables.compute_slot_mappings(
        idx_mapping=idx_mapping,
        query_start_loc=query_start_loc,
        positions=positions,
        num_tokens_padded=3 * row_len,
        valid_query_lens=valid_query_lens,
        num_computed_tokens=num_computed_tokens,
    )
    sm = slot_mappings[0]
    # Req 0: [0..15] -> block 5, [16..17] -> block 6 (valid), [18..31] -> block 6
    # (allocated partial tail written with finite K/V), [32..63] -> PAD_SLOT_ID.
    expected_r0_alloc = torch.cat(
        [
            5 * block_size + torch.arange(16, device=device),
            6 * block_size + torch.arange(16, device=device),
        ]
    )
    assert torch.equal(sm[:32], expected_r0_alloc)
    assert torch.all(sm[32:64] == PAD_SLOT_ID)
    # Req 1: all 64 tokens valid across blocks 10..13.
    expected_r1 = torch.cat(
        [b * block_size + torch.arange(16, device=device) for b in (10, 11, 12, 13)]
    )
    assert torch.equal(sm[64:128], expected_r1)
    # Req 2: padded row -> all PAD_SLOT_ID.
    assert torch.all(sm[128:192] == PAD_SLOT_ID)

    # Prefix-cache hit case: req 0 has num_computed=16 (block 5 cached),
    # valid_len=5 (tokens 16..20 in block 6). Tail [5..15] fills block 6;
    # [16..63] emits PAD_SLOT_ID; cached block 5 is never written.
    num_computed_apc = torch.tensor([16, 0, 0, 0], dtype=torch.int32, device=device)
    idx_apc = torch.tensor([0], dtype=torch.int32, device=device)
    qsl_apc = torch.tensor([0, 64], dtype=torch.int32, device=device)
    vql_apc = torch.tensor([5], dtype=torch.int32, device=device)
    pos_apc = torch.cat(
        [
            torch.arange(16, 21, dtype=torch.int64, device=device),
            torch.zeros(row_len - 5, dtype=torch.int64, device=device),
        ]
    )
    sm_apc = block_tables.compute_slot_mappings(
        idx_mapping=idx_apc,
        query_start_loc=qsl_apc,
        positions=pos_apc,
        num_tokens_padded=row_len,
        valid_query_lens=vql_apc,
        num_computed_tokens=num_computed_apc,
    )[0]
    assert torch.equal(sm_apc[:16], 6 * block_size + torch.arange(16, device=device))
    assert torch.all(sm_apc[16:64] == PAD_SLOT_ID)

    # Null block guard: if an allocated tail block ID is 0, never emit slot in block 0.
    block_tables.append_block_ids(req_index=0, new_block_ids=([5, 0],), overwrite=True)
    block_tables.apply_staged_writes()
    sm_null = block_tables.compute_slot_mappings(
        idx_mapping=idx_apc,
        query_start_loc=qsl_apc,
        positions=pos_apc,
        num_tokens_padded=row_len,
        valid_query_lens=vql_apc,
        num_computed_tokens=num_computed_apc,
    )[0]
    assert torch.all(sm_null[5:64] == PAD_SLOT_ID)


def test_gdn_builder_support_cache_identity_and_null_block_masking() -> None:
    device = torch.device("cuda")

    class _SubclassGDNBuilder(GDNAttentionMetadataBuilder):
        pass

    assert _make_gdn_builder(
        device=device, backend="triton", use_replayssm=False
    ).supports_padded_prefill_cudagraph()
    assert _make_gdn_builder(
        device=device, backend="flashinfer", use_replayssm=False
    ).supports_padded_prefill_cudagraph()
    assert not _make_gdn_builder(
        device=device, backend="aiter", use_replayssm=False
    ).supports_padded_prefill_cudagraph()
    assert not _make_gdn_builder(
        device=device, backend="triton", use_replayssm=True
    ).supports_padded_prefill_cudagraph()
    assert not _make_gdn_builder(
        device=device, backend="flashinfer", use_replayssm=True
    ).supports_padded_prefill_cudagraph()
    assert not _make_gdn_builder(
        device=device,
        backend="triton",
        use_replayssm=False,
        builder_cls=_SubclassGDNBuilder,
    ).supports_padded_prefill_cudagraph()

    builder = _make_gdn_builder(device=device, backend="triton", use_replayssm=False)
    num_reqs = 4
    row_len = 64
    qsl_cpu = torch.arange(0, (num_reqs + 1) * row_len, row_len, dtype=torch.int32)
    qsl_gpu = qsl_cpu.to(device)
    bt = torch.tensor([[3], [5], [7], [9]], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([64, 80, 64, 64], dtype=torch.int32, device=device)
    logical_seq_lens = torch.tensor([37, 80, 12, 0], dtype=torch.int32, device=device)
    valid_lens = torch.tensor([37, 64, 12, 0], dtype=torch.int32, device=device)
    common_meta = CommonAttentionMetadata(
        query_start_loc=qsl_gpu,
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=num_reqs * row_len,
        max_query_len=row_len,
        max_seq_len=128,
        block_table_tensor=bt,
        slot_mapping=torch.zeros(
            num_reqs * row_len, dtype=torch.int64, device=device
        ),
        valid_query_lens=valid_lens,
        logical_seq_lens=logical_seq_lens,
    )

    meta1 = builder.build_for_cudagraph_capture(common_meta)
    meta2 = builder.build(0, common_meta)

    # Index tables for (R, L) are cached by identity so captured graph pointers
    # stay valid across replays.
    assert (num_reqs, row_len) in builder._prefill_cg_index_cache
    assert meta1.chunk_indices is meta2.chunk_indices
    assert meta1.chunk_offsets is meta2.chunk_offsets
    assert meta1.batch_ptr is meta2.batch_ptr
    assert meta1.token_chunk_offset_ptr is meta2.token_chunk_offset_ptr
    assert (
        meta1.prefill_state_indices.data_ptr()
        == meta2.prefill_state_indices.data_ptr()
    )
    assert (
        meta1.prefill_has_initial_state.data_ptr()
        == meta2.prefill_has_initial_state.data_ptr()
    )

    # Row 3 has valid_query_len == 0 -> masked to NULL_BLOCK_ID and no initial state.
    assert torch.equal(
        meta2.prefill_state_indices,
        torch.tensor([3, 5, 7, NULL_BLOCK_ID], dtype=torch.int32, device=device),
    )
    # Row 1 has computed tokens (80 - 64 = 16 > 0), others have 0 computed tokens.
    assert torch.equal(
        meta2.prefill_has_initial_state,
        torch.tensor([False, True, False, False], dtype=torch.bool, device=device),
    )

    # update_block_table also preserves NULL_BLOCK_ID masking for padded rows.
    new_bt = torch.tensor([[11], [12], [13], [14]], dtype=torch.int32, device=device)
    updated = builder.update_block_table(meta2, new_bt, slot_mapping=torch.empty(0))
    assert torch.equal(
        updated.prefill_state_indices,
        torch.tensor([11, 12, 13, NULL_BLOCK_ID], dtype=torch.int32, device=device),
    )

    # FlashInfer GDN builder skips chunk metadata and caches conv1d tables.
    fi_builder = _make_gdn_builder(
        device=device, backend="flashinfer", use_replayssm=False
    )
    fi_meta1 = fi_builder.build_for_cudagraph_capture(common_meta)
    fi_meta2 = fi_builder.build(0, common_meta)
    assert fi_meta1.chunk_indices is None and fi_meta1.chunk_offsets is None
    assert fi_meta1.batch_ptr is fi_meta2.batch_ptr
    assert fi_meta1.token_chunk_offset_ptr is fi_meta2.token_chunk_offset_ptr
    assert torch.equal(
        fi_meta2.prefill_state_indices,
        torch.tensor([3, 5, 7, NULL_BLOCK_ID], dtype=torch.int32, device=device),
    )


def test_cudagraph_manager_prefill_shapes_dispatch_and_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shapes = [
        (1, 64),
        (1, 64),  # duplicate
        (4, 64),
        (4, 128),
        (16, 64),  # exceeds max_num_seqs=8 -> dropped
        (1, 1024),  # exceeds max_model_len=512 -> dropped
        (8, 256),  # exceeds max_num_batched_tokens=1024 -> dropped
    ]
    # NONE and PIECEWISE do not have full cudagraphs -> register nothing.
    for mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
        mgr_off = _make_cg_manager(
            monkeypatch,
            cudagraph_mode=mode,
            prefill_shapes=shapes,
        )
        assert mgr_off._prefill_full_descs == {}

    mgr = _make_cg_manager(
        monkeypatch,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        prefill_shapes=shapes,
        min_util=0.5,
        max_num_seqs=8,
        max_model_len=512,
        max_num_batched_tokens=1024,
    )
    mgr._graphs_captured = True
    descs = mgr._prefill_full_descs[0]
    assert [(d.num_reqs, d.uniform_token_count) for d in descs] == [
        (1, 64),
        (4, 64),
        (4, 128),
    ]
    assert all(d.is_padded_prefill and d.cg_mode == CUDAGraphMode.FULL for d in descs)

    # 1D padded pure prefill hits (1, 64).
    d1 = mgr.dispatch(
        num_tokens=40,
        num_reqs=1,
        uniform_token_count=40,
        num_active_loras=0,
        is_pure_prefill=True,
        prefill_max_query_len=40,
        prefill_max_computed_tokens=0,
    )
    assert d1.is_padded_prefill and (d1.num_reqs, d1.uniform_token_count) == (1, 64)

    # Heterogeneous 2D batch meeting min_util=0.5 hits (4, 64).
    d2 = mgr.dispatch(
        num_tokens=180,
        num_reqs=4,
        uniform_token_count=None,
        num_active_loras=0,
        is_pure_prefill=True,
        prefill_max_query_len=60,
        prefill_max_computed_tokens=0,
    )
    assert d2.is_padded_prefill and (d2.num_reqs, d2.uniform_token_count) == (4, 64)

    # Low utilization (100 / 512 < 0.5) falls back to non-padded-prefill graph.
    d_low_util = mgr.dispatch(
        num_tokens=100,
        num_reqs=4,
        uniform_token_count=None,
        num_active_loras=0,
        is_pure_prefill=True,
        prefill_max_query_len=90,
        prefill_max_computed_tokens=0,
    )
    assert not d_low_util.is_padded_prefill

    # Exceeding max_model_len with computed tokens + padded L falls back.
    d_max_len = mgr.dispatch(
        num_tokens=40,
        num_reqs=1,
        uniform_token_count=40,
        num_active_loras=0,
        is_pure_prefill=True,
        prefill_max_query_len=40,
        prefill_max_computed_tokens=480,
    )
    assert not d_max_len.is_padded_prefill

    # Non-pure-prefill (mixed/decode) never selects padded prefill graph.
    d_mixed = mgr.dispatch(
        num_tokens=40,
        num_reqs=1,
        uniform_token_count=None,
        num_active_loras=0,
        is_pure_prefill=False,
        prefill_max_query_len=40,
        prefill_max_computed_tokens=0,
    )
    assert not d_mixed.is_padded_prefill


def test_split_full_graph_memory_extrapolation_and_unsupported_backend_check() -> None:
    # Decode FULL graphs (10 total, 2 MB per extra graph) and prefill FULL
    # graphs (3 total, 50 MB per extra graph) extrapolate independently so
    # prefill deltas are not multiplied across decode graphs.
    decode_samples = [10 << 20, 2 << 20]
    prefill_samples = [100 << 20, 50 << 20]
    decode_est = _extrapolate_full_graph_memory(decode_samples, total_graphs=10)
    prefill_est = _extrapolate_full_graph_memory(prefill_samples, total_graphs=3)
    assert decode_est == (10 << 20) + 9 * (2 << 20)
    assert prefill_est == (100 << 20) + 2 * (50 << 20)
    assert decode_est + prefill_est < _extrapolate_full_graph_memory(
        prefill_samples, total_graphs=13
    )

    device = torch.device("cuda")
    gdn_triton = _make_gdn_builder(device=device, backend="triton")
    gdn_fi = _make_gdn_builder(device=device, backend="flashinfer")
    gdn_aiter = _make_gdn_builder(device=device, backend="aiter")
    full_attn_ok = SimpleNamespace(supports_padded_prefill_cudagraph=lambda: True)

    group_ok = SimpleNamespace(
        backend=GDNAttentionBackend,
        layer_names=["linear_attn.0"],
        metadata_builders=[gdn_triton],
        get_metadata_builder=lambda idx=0: gdn_triton,
    )
    group_fi_ok = SimpleNamespace(
        backend=GDNAttentionBackend,
        layer_names=["linear_attn.0"],
        metadata_builders=[gdn_fi],
        get_metadata_builder=lambda idx=0: gdn_fi,
    )
    group_fa = SimpleNamespace(
        backend=Mock(__name__="FlashInferBackend"),
        layer_names=["self_attn.3"],
        metadata_builders=[full_attn_ok],
        get_metadata_builder=lambda idx=0: full_attn_ok,
    )
    group_bad = SimpleNamespace(
        backend=GDNAttentionBackend,
        layer_names=["linear_attn.0"],
        metadata_builders=[gdn_aiter],
        get_metadata_builder=lambda idx=0: gdn_aiter,
    )
    assert (
        get_padded_prefill_cudagraph_unsupported_backends([[group_ok], [group_fa]])
        == []
    )
    assert (
        get_padded_prefill_cudagraph_unsupported_backends([[group_fi_ok], [group_fa]])
        == []
    )
    unsupported = get_padded_prefill_cudagraph_unsupported_backends(
        [[group_bad], [group_fa]]
    )
    assert len(unsupported) == 1
    assert unsupported[0][0] == "GDNAttentionBackend"


def test_flashinfer_gdn_prefill_padded_cudagraph_capture_replay() -> None:
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_gdn

    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_reqs = 4
    row_len = 64
    total_padded = num_reqs * row_len
    num_k_heads = 4
    num_v_heads = 8
    head_dim = 128
    key_dim = num_k_heads * head_dim
    value_dim = num_v_heads * head_dim

    valid_lens = [37, 64, 15, 0]
    has_init = [True, False, True, False]
    state_slots = [1, 2, 3, NULL_BLOCK_ID]
    num_slots = 6

    conv_unpad = []
    a_unpad = []
    b_unpad = []
    for vlen in valid_lens:
        if vlen > 0:
            conv_unpad.append(
                torch.randn(vlen, 2 * key_dim + value_dim, device=device, dtype=dtype)
                * 0.2
            )
            a_unpad.append(torch.randn(vlen, num_v_heads, device=device, dtype=dtype) * 0.2)
            b_unpad.append(torch.randn(vlen, num_v_heads, device=device, dtype=dtype) * 0.2)

    A_log = torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(num_v_heads, device=device, dtype=dtype) * 0.1

    # Unpadded eager reference (real requests only).
    real_conv = torch.cat(conv_unpad, dim=0)
    real_a = torch.cat(a_unpad, dim=0)
    real_b = torch.cat(b_unpad, dim=0)
    real_lens = [l for l in valid_lens if l > 0]
    real_cu = torch.tensor(
        [0, *torch.tensor(real_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    q_ref, k_ref, v_ref, g_ref, beta_ref = fused_post_conv_prep(
        conv_output=real_conv,
        a=real_a,
        b=real_b,
        A_log=A_log,
        dt_bias=dt_bias,
        num_k_heads=num_k_heads,
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        output_g_exp=True,
    )
    ssm_ref = torch.randn(
        num_slots, num_v_heads, head_dim, head_dim, device=device, dtype=torch.float32
    ) * 0.1
    sentinel_0 = ssm_ref[NULL_BLOCK_ID].clone()
    ssm_cg = ssm_ref.clone()

    real_slots = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    real_has_init = torch.tensor([True, False, True], dtype=torch.bool, device=device)
    read_ref = torch.where(real_has_init, real_slots, -1)
    out_ref, _ = fi_gdn(
        q=q_ref,
        k=k_ref,
        v=v_ref,
        g=g_ref,
        beta=beta_ref,
        initial_state=ssm_ref,
        output_final_state=True,
        cu_seqlens=real_cu,
        use_qk_l2norm_in_kernel=False,
        use_cp=False,
        output_state=ssm_ref,
        state_indices=read_ref,
        output_state_indices=real_slots,
    )

    # Build padded rectangular inputs with garbage in padded positions.
    conv_pad = torch.full(
        (total_padded, 2 * key_dim + value_dim), 1e3, device=device, dtype=dtype
    )
    a_pad = torch.full((total_padded, num_v_heads), 50.0, device=device, dtype=dtype)
    b_pad = torch.full((total_padded, num_v_heads), 50.0, device=device, dtype=dtype)
    real_idx = 0
    for r, vlen in enumerate(valid_lens):
        if vlen > 0:
            s = r * row_len
            conv_pad[s : s + vlen] = conv_unpad[real_idx]
            a_pad[s : s + vlen] = a_unpad[real_idx]
            b_pad[s : s + vlen] = b_unpad[real_idx]
            real_idx += 1

    # Persistent static buffers for CUDA graph capture & replay.
    cu_pad = torch.arange(0, (num_reqs + 1) * row_len, row_len, dtype=torch.int32, device=device)
    vql_buf = torch.tensor([row_len] * num_reqs, dtype=torch.int32, device=device)
    state_idx_buf = torch.tensor([4, 4, 4, 4], dtype=torch.int32, device=device)
    has_init_buf = torch.zeros(num_reqs, dtype=torch.bool, device=device)
    conv_buf = torch.zeros_like(conv_pad)
    a_buf = torch.zeros_like(a_pad)
    b_buf = torch.zeros_like(b_pad)
    out_buf = torch.empty(total_padded, num_v_heads, head_dim, device=device, dtype=dtype)

    def _step():
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=conv_buf,
            a=a_buf,
            b=b_buf,
            A_log=A_log,
            dt_bias=dt_bias,
            num_k_heads=num_k_heads,
            head_k_dim=head_dim,
            head_v_dim=head_dim,
            output_g_exp=True,
            valid_query_lens=vql_buf,
            physical_row_length=row_len,
        )
        is_valid_slot = state_idx_buf != NULL_BLOCK_ID
        read_indices = torch.where(has_init_buf & is_valid_slot, state_idx_buf, -1)
        write_indices = torch.where(is_valid_slot, state_idx_buf, -1)
        fi_gdn(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=ssm_cg,
            output_final_state=True,
            cu_seqlens=cu_pad,
            use_qk_l2norm_in_kernel=False,
            use_cp=False,
            output=out_buf,
            output_state=ssm_cg,
            state_indices=read_indices,
            output_state_indices=write_indices,
        )

    # Warmup & capture CUDA graph.
    _step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    torch.cuda.synchronize()

    # Restore clean ssm state, populate real padded inputs, and replay graph.
    ssm_cg.copy_(ssm_ref)
    # Reset slots 1, 2, 3 to pre-ref initial values from ssm_cg copy:
    # rebuild initial state deterministically instead.
    torch.manual_seed(42)
    # Re-create exact pre-run initial state by cloning before ref run above.
    ssm_init = ssm_ref.clone()
    ssm_init[1] = torch.randn_like(ssm_init[1]) * 0.1
    ssm_init[2] = torch.randn_like(ssm_init[2]) * 0.1
    ssm_init[3] = torch.randn_like(ssm_init[3]) * 0.1
    ssm_init[NULL_BLOCK_ID] = sentinel_0
    ssm_ref2 = ssm_init.clone()
    ssm_cg.copy_(ssm_init)
    out_ref2, _ = fi_gdn(
        q=q_ref,
        k=k_ref,
        v=v_ref,
        g=g_ref,
        beta=beta_ref,
        initial_state=ssm_ref2,
        output_final_state=True,
        cu_seqlens=real_cu,
        use_qk_l2norm_in_kernel=False,
        use_cp=False,
        output_state=ssm_ref2,
        state_indices=read_ref,
        output_state_indices=real_slots,
    )

    conv_buf.copy_(conv_pad)
    a_buf.copy_(a_pad)
    b_buf.copy_(b_pad)
    vql_buf.copy_(torch.tensor(valid_lens, dtype=torch.int32, device=device))
    state_idx_buf.copy_(torch.tensor(state_slots, dtype=torch.int32, device=device))
    has_init_buf.copy_(torch.tensor(has_init, dtype=torch.bool, device=device))
    g.replay()
    torch.cuda.synchronize()

    # Verify valid outputs and final states match unpadded eager reference.
    offset = 0
    for r, vlen in enumerate(valid_lens):
        if vlen > 0:
            s = r * row_len
            torch.testing.assert_close(
                out_buf[s : s + vlen],
                out_ref2[offset : offset + vlen],
                rtol=1e-2,
                atol=1e-2,
            )
            offset += vlen
    for slot in (1, 2, 3):
        torch.testing.assert_close(ssm_cg[slot], ssm_ref2[slot], rtol=1e-3, atol=1e-3)
    # Sentinel NULL_BLOCK_ID state must be bit-for-bit untouched by padded row.
    assert torch.equal(ssm_cg[NULL_BLOCK_ID], sentinel_0)


def test_prepare_pos_seq_lens_fused_is_padding_and_padded_rows() -> None:
    device = torch.device("cuda")
    num_reqs = 2
    num_reqs_padded = 4
    uniform_len = 8
    max_reqs = 6
    total_padded = num_reqs_padded * uniform_len

    idx_mapping = torch.tensor([0, 2], dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device=device)
    num_computed = torch.tensor([10, 99, 4, 0, 0, 0], dtype=torch.int32, device=device)
    valid_query_lens = torch.tensor([5, 8, 99, 99, 99, 99], dtype=torch.int32, device=device)
    pos = torch.full((total_padded,), 777, dtype=torch.int64, device=device)
    seq_lens = torch.full((max_reqs,), 777, dtype=torch.int32, device=device)
    logical_seq_lens = torch.full((max_reqs,), 777, dtype=torch.int32, device=device)
    is_padding = torch.zeros((total_padded,), dtype=torch.bool, device=device)

    prepare_pos_seq_lens(
        idx_mapping=idx_mapping,
        query_start_loc=query_start_loc,
        num_computed_tokens=num_computed,
        pos=pos,
        seq_lens=seq_lens,
        valid_query_lens=valid_query_lens,
        logical_seq_lens=logical_seq_lens,
        num_reqs_padded=num_reqs_padded,
        uniform_query_len=uniform_len,
        is_padding=is_padding,
    )

    expected_pos = torch.tensor(
        [10, 11, 12, 13, 14, 0, 0, 0]
        + [4, 5, 6, 7, 8, 9, 10, 11]
        + [0] * 16,
        dtype=torch.int64,
        device=device,
    )
    expected_is_pad = torch.tensor(
        [False] * 5 + [True] * 3 + [False] * 8 + [True] * 16,
        dtype=torch.bool,
        device=device,
    )
    assert torch.equal(pos, expected_pos)
    assert torch.equal(is_padding, expected_is_pad)
    assert torch.equal(
        seq_lens, torch.tensor([18, 12, 8, 8, 0, 0], dtype=torch.int32, device=device)
    )
    assert torch.equal(
        logical_seq_lens,
        torch.tensor([15, 12, 0, 0, 0, 0], dtype=torch.int32, device=device),
    )
    assert torch.equal(
        valid_query_lens,
        torch.tensor([5, 8, 0, 0, 0, 0], dtype=torch.int32, device=device),
    )


def test_preserve_serving_state_zeros_null_blocks_on_exit() -> None:
    zero_calls = []
    kv_zero_calls = []
    runner = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={}),
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
        compilation_config=SimpleNamespace(
            prefill_full_cudagraph_capture_shapes=[(1, 64)]
        ),
        kv_block_zeroer=None,
        _zero_null_blocks=lambda: zero_calls.append(True),
        _remove_request=lambda req_id: None,
    )
    with preserve_serving_state(runner):
        assert runner.block_tables.redirect_writes_to_null_block is True
    assert runner.block_tables.redirect_writes_to_null_block is False
    assert len(zero_calls) == 1

    # When prefill_full_cudagraph_capture_shapes is empty, fall back to kv_block_zeroer.
    runner_default = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={}),
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
        compilation_config=SimpleNamespace(prefill_full_cudagraph_capture_shapes=None),
        kv_block_zeroer=SimpleNamespace(zero_block_ids=lambda ids: kv_zero_calls.append(ids)),
        _zero_null_blocks=lambda: zero_calls.append(True),
        _remove_request=lambda req_id: None,
    )
    with preserve_serving_state(runner_default):
        pass
    assert len(zero_calls) == 1
    assert kv_zero_calls == [[0]]


def test_flash_attn_max_num_splits_with_valid_query_lens() -> None:
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

    device = torch.device("cuda")
    builder = object.__new__(FlashAttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_sliding_window=lambda: None,
            max_model_len=2048,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(
            calculate_kv_scales=False,
            cache_dtype="auto",
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=2048,
            max_num_seqs=16,
        ),
    )
    builder.kv_cache_spec = SimpleNamespace(
        block_size=16,
        sliding_window=None,
    )
    builder.layer_names = ["attn.0"]
    builder.use_cascade = False
    builder.aot_schedule = False
    builder.aot_sliding_window = None
    builder.use_full_cuda_graph = True
    builder.max_cudagraph_size = 64  # smaller than num_actual_tokens=256
    builder.max_num_splits = 4
    builder.dcp_world_size = 1
    builder.pcp_world_size = 1
    builder.reorder_batch_threshold = None
    builder.fa_version = 3
    builder.max_num_seqs = 16
    builder.scheduler_metadata = None
    builder.supports_mm_prefix = False
    builder.use_doc_segments = False
    builder.rswa_window = None

    qsl_cpu = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32)
    common_meta = CommonAttentionMetadata(
        query_start_loc=qsl_cpu.to(device),
        query_start_loc_cpu=qsl_cpu,
        seq_lens=torch.tensor([64, 64, 64, 64], dtype=torch.int32, device=device),
        num_reqs=4,
        num_actual_tokens=256,
        max_query_len=64,
        max_seq_len=64,
        block_table_tensor=torch.ones((4, 8), dtype=torch.int32, device=device),
        slot_mapping=torch.arange(256, dtype=torch.int64, device=device),
        valid_query_lens=torch.tensor([40, 50, 64, 0], dtype=torch.int32, device=device),
        logical_seq_lens=torch.tensor([40, 50, 64, 0], dtype=torch.int32, device=device),
    )
    meta = builder.build(0, common_meta)
    assert meta.max_num_splits == 4

    # Without valid_query_lens and num_actual_tokens > max_cudagraph_size -> 0.
    common_meta_no_pad = CommonAttentionMetadata(
        query_start_loc=qsl_cpu.to(device),
        query_start_loc_cpu=qsl_cpu,
        seq_lens=torch.tensor([64, 64, 64, 64], dtype=torch.int32, device=device),
        num_reqs=4,
        num_actual_tokens=256,
        max_query_len=64,
        max_seq_len=64,
        block_table_tensor=torch.ones((4, 8), dtype=torch.int32, device=device),
        slot_mapping=torch.arange(256, dtype=torch.int64, device=device),
    )
    meta_no_pad = builder.build(0, common_meta_no_pad)
    assert meta_no_pad.max_num_splits == 0


def test_gdn_builder_flashinfer_output_state_indices_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from vllm.v1.attention.backends import gdn_attn
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    # Test signature helper directly with old vs new flashinfer signatures.
    fake_fi = types.ModuleType("flashinfer")
    fake_gp = types.ModuleType("flashinfer.gdn_prefill")

    def old_chunk_gdn(q, k, v, g, beta, state_indices=None):
        return q

    fake_gp.chunk_gated_delta_rule = old_chunk_gdn  # type: ignore[attr-defined]
    fake_fi.gdn_prefill = fake_gp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.gdn_prefill", fake_gp)
    assert gdn_attn._flashinfer_gdn_supports_output_state_indices() is False

    def new_chunk_gdn(
        q, k, v, g, beta, state_indices=None, output_state_indices=None
    ):
        return q

    fake_gp.chunk_gated_delta_rule = new_chunk_gdn  # type: ignore[attr-defined]
    assert gdn_attn._flashinfer_gdn_supports_output_state_indices() is True

    # Test builder gating with monkeypatched helper.
    builder = object.__new__(GDNAttentionMetadataBuilder)
    builder.gdn_prefill_backend = "flashinfer"
    builder.use_replayssm = False
    builder._fi_gdn_padded_prefill_supported = None
    monkeypatch.setattr(
        gdn_attn, "_flashinfer_gdn_supports_output_state_indices", lambda: False
    )
    assert builder.supports_padded_prefill_cudagraph() is False

    builder._fi_gdn_padded_prefill_supported = None
    monkeypatch.setattr(
        gdn_attn, "_flashinfer_gdn_supports_output_state_indices", lambda: True
    )
    assert builder.supports_padded_prefill_cudagraph() is True

    # Triton backend does not depend on flashinfer signature.
    builder.gdn_prefill_backend = "triton"
    builder._fi_gdn_padded_prefill_supported = None
    monkeypatch.setattr(
        gdn_attn, "_flashinfer_gdn_supports_output_state_indices", lambda: False
    )
    assert builder.supports_padded_prefill_cudagraph() is True


def test_worker_wake_up_zeros_null_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.worker import gpu_worker

    monkeypatch.setattr(gpu_worker, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(gpu_worker, "_bound_model_loader", lambda _runner: None)

    zero_calls: list[bool] = []
    sync_calls: list[bool] = []
    worker = object.__new__(gpu_worker.Worker)
    worker._sleep_mode_backend = SimpleNamespace(resume=lambda tags: None)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_nccl_comm_suspend=False)
    )
    worker.compilation_config = SimpleNamespace(
        prefill_full_cudagraph_capture_shapes=[(1, 64)]
    )
    worker.model_runner = SimpleNamespace(
        extensible_kv_cache=None,
        attn_groups=[["group0"]],
        _zero_null_blocks=lambda: zero_calls.append(True),
    )
    worker.synchronize_device = lambda: sync_calls.append(True)

    # tags=None wakes KV cache -> must zero null blocks.
    worker.wake_up(None)
    assert len(zero_calls) == 1
    assert len(sync_calls) == 1

    # tags=["kv_cache"] wakes KV cache -> must zero null blocks.
    worker.wake_up(["kv_cache"])
    assert len(zero_calls) == 2

    # tags=["weights"] does not wake KV cache -> skip zeroing.
    worker.wake_up(["weights"])
    assert len(zero_calls) == 2

    # Empty capture shapes -> skip zeroing.
    worker.compilation_config = SimpleNamespace(
        prefill_full_cudagraph_capture_shapes=None
    )
    worker.wake_up(None)
    assert len(zero_calls) == 2


def test_prepare_pos_seq_lens_populates_is_padding_for_padded_prefill() -> None:
    device = torch.device("cuda")
    num_reqs_padded = 4
    uniform_query_len = 8
    total_tokens = num_reqs_padded * uniform_query_len

    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device=device)
    num_computed_tokens = torch.tensor([10, 4], dtype=torch.int32, device=device)
    pos = torch.full((total_tokens,), -1, dtype=torch.int64, device=device)
    seq_lens = torch.full((6,), -1, dtype=torch.int32, device=device)
    logical_seq_lens = torch.full((6,), -1, dtype=torch.int32, device=device)
    valid_query_lens = torch.tensor([5, 8, 99, 99, 99, 99], dtype=torch.int32, device=device)
    is_padding = torch.zeros((total_tokens,), dtype=torch.bool, device=device)

    prepare_pos_seq_lens(
        idx_mapping=idx_mapping,
        query_start_loc=query_start_loc,
        num_computed_tokens=num_computed_tokens,
        pos=pos,
        seq_lens=seq_lens,
        valid_query_lens=valid_query_lens,
        logical_seq_lens=logical_seq_lens,
        num_reqs_padded=num_reqs_padded,
        uniform_query_len=uniform_query_len,
        is_padding=is_padding,
    )

    expected_is_padding = torch.tensor(
        # req 0: 5 valid + 3 pad
        [False] * 5 + [True] * 3
        # req 1: 8 valid + 0 pad
        + [False] * 8
        # padded req 2 & req 3: all pad
        + [True] * 16,
        dtype=torch.bool,
        device=device,
    )
    assert torch.equal(is_padding, expected_is_padding)


def test_flash_attn_supports_padded_prefill_cudagraph_uniform_batch_and_subclass(
    monkeypatch,
) -> None:
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

    class _SubBuilder(FlashAttentionMetadataBuilder):
        pass

    def _make_builder(cls):
        builder = object.__new__(cls)
        builder.vllm_config = None
        builder.kv_cache_spec = None
        builder.dcp_world_size = 1
        builder.use_doc_segments = False
        builder.mm_prefix_query_ranges_gpu = None
        return builder

    builder = _make_builder(FlashAttentionMetadataBuilder)
    for cg_support, expected in [
        (AttentionCGSupport.ALWAYS, True),
        (AttentionCGSupport.UNIFORM_BATCH, True),
        (AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE, False),
        (AttentionCGSupport.NEVER, False),
    ]:
        monkeypatch.setattr(
            FlashAttentionMetadataBuilder, "_cudagraph_support", cg_support
        )
        assert builder.supports_padded_prefill_cudagraph() is expected

    monkeypatch.setattr(
        FlashAttentionMetadataBuilder, "_cudagraph_support", AttentionCGSupport.ALWAYS
    )
    assert _make_builder(_SubBuilder).supports_padded_prefill_cudagraph() is False


def test_causal_conv1d_fn_zeros_output_for_null_block(monkeypatch) -> None:
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as cc1d

    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 128
    width = 4
    seq_len = 16
    num_seqs = 2

    x = torch.randn((num_seqs * seq_len, dim), device=device, dtype=dtype).transpose(
        0, 1
    )
    weight = torch.randn((dim, width), device=device, dtype=dtype)
    bias = torch.randn((dim,), device=device, dtype=dtype)
    conv_states = torch.zeros((4, dim, width - 1), device=device, dtype=dtype)
    query_start_loc = torch.tensor(
        [0, seq_len, 2 * seq_len], device=device, dtype=torch.int32
    )
    # Sequence 0 uses the null block (0); sequence 1 uses a valid state slot (2).
    cache_indices = torch.tensor([0, 2], device=device, dtype=torch.int32)
    has_initial_state = torch.tensor([False, False], device=device, dtype=torch.bool)

    # Force `torch.empty_like` inside `causal_conv1d_fn` to return NaN-filled memory
    # to simulate stale CUDA graph memory pool buffers.
    def _nan_empty_like(t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(t, float("nan"))

    monkeypatch.setattr(cc1d.torch, "empty_like", _nan_empty_like)

    out = cc1d.causal_conv1d_fn(
        x=x,
        weight=weight,
        bias=bias,
        conv_states=conv_states,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
    )
    assert torch.isfinite(out).all()
    assert torch.equal(out[:, :seq_len], torch.zeros_like(out[:, :seq_len]))
    assert torch.equal(conv_states[0], torch.zeros_like(conv_states[0]))
    assert out[:, seq_len:].abs().sum().item() > 0
