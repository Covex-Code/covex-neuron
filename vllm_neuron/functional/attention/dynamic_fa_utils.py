# SPDX-License-Identifier: Apache-2.0
"""Pure-Python helpers for dynamic Flash Attention tile eligibility."""

from __future__ import annotations

import os


def resolve_dynamic_fa_tile_size() -> int:
    """Resolve and validate the compiled dynamic-FA tile size from env (default 8192)."""
    tile = int(os.environ.get("COVEX_NKILIB_FA_TILE_SIZE", 8192))
    if tile < 512 or tile > 8192 or (tile & (tile - 1)) != 0:
        raise ValueError(
            f"COVEX_NKILIB_FA_TILE_SIZE must be a power of two in [512, 8192], got {tile}"
        )
    return tile


def should_enable_dynamic_fa(
    bs_local: int,
    q_heads: int,
    s_decode: int,
    s_ctx: int,
    fa_tile_size: int,
    lnc: int = 2,
    p_max: int = 128,
) -> bool:
    """Mirror nkilib ``attention_tkg_utils`` sharding and ``uses_flash_attention`` logic.

    Dynamic FA early exit in ``attention_tkg`` activates only when
    ``atp.use_fa`` is True (``s_prior_per_shard > fa_tile_size``) and
    ``s_prior_per_shard % fa_tile_size == 0``.
    """
    if bs_local <= 0 or q_heads <= 0 or s_decode <= 0 or s_ctx <= 0:
        return False
    if fa_tile_size < 512 or fa_tile_size > 8192 or (fa_tile_size & (fa_tile_size - 1)) != 0:
        return False

    batch_sharded = (
        lnc > 1
        and (bs_local % lnc == 0)
        and (bs_local * q_heads * s_decode >= p_max or s_ctx <= 2 * p_max)
    )
    sprior_n_prgs = 1 if (lnc <= 1 or batch_sharded or s_ctx < 2 * p_max) else lnc
    if s_ctx % sprior_n_prgs != 0:
        return False
    s_prior_per_shard = s_ctx // sprior_n_prgs
    return s_prior_per_shard > fa_tile_size and (s_prior_per_shard % fa_tile_size == 0)
