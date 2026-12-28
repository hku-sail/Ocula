"""Qwen3-VL vision on a warped read's canvas lattice.

Native pairs share one layout. Their stem uses the summed temporal kernel on the frame mean
plus the kernel difference on half the frame difference; equal frames match a repeated pair.
Qwen's own APE and RoPE are read at the canvas lattice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ocula.models.geometry import AnyLayout, Layout, lattice_twin

if TYPE_CHECKING:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLVisionModel,
        Qwen3VLVisionPatchMerger,
    )

TOWER_VERSION = "qwen3_lattice_tower_v1"


@dataclass
class TowerGeometry:
    """The geometry of a batch of observations, concatenated in patch order."""

    rope: Tensor  # (patches, 2) lattice centre (row, col) in the read's patch units
    ape: Tensor  # sparse (patches, side^2): bilinear APE weights at the centre
    cu_seqlens: Tensor  # (observations + 1,) int32 attention segments, one per observation
    tokens: list[int]  # Reader tokens per observation

    def to(
        self, device: torch.device | str, *, cpu_attention_metadata: bool = False
    ) -> TowerGeometry:
        return TowerGeometry(
            rope=self.rope.to(device),
            ape=self.ape.to(device),
            # SDPA/eager consume only lengths.tolist(). Keep metadata on CPU to avoid a device
            # synchronization at every layer; flash-attention still receives device metadata.
            cu_seqlens=self.cu_seqlens.to("cpu" if cpu_attention_metadata else device),
            tokens=self.tokens,
        )


def _table(values: np.ndarray, cells: int, side: int) -> np.ndarray:
    """Patch units q along an axis of `cells` patches -> APE table coordinates."""
    return values * (side - 1) / max(cells - 1, 1)


def _point_weights(points: np.ndarray, side: int) -> np.ndarray:
    """(n, side) weights of border-extended linear interpolation at table coordinates."""
    t = np.clip(points, 0, side - 1)[:, None]
    return np.maximum(0.0, 1.0 - np.abs(t - np.arange(side)[None]))


def frame_geometry(layout: Layout, side: int) -> dict[str, np.ndarray]:
    """One observation's patch centres q (row, col) in the read's patch units, each at its
    rectangle's midpoint, and their dense APE rows."""
    height, width = layout.size_hw
    rows, cols = layout.grid
    boxes = layout.patch_boxes()
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    q = np.stack([2 * rows * cy / height - 0.5, 2 * cols * cx / width - 0.5], -1)
    rows_t = _table(q[:, 0], 2 * rows, side)
    cols_t = _table(q[:, 1], 2 * cols, side)
    ape = np.einsum("pr,pc->prc", _point_weights(rows_t, side), _point_weights(cols_t, side))
    return dict(rope=q, ape=ape.reshape(len(q), -1))


def _sparse(dense: np.ndarray) -> Tensor:
    rows, cols = np.nonzero(dense)
    indices = torch.from_numpy(np.stack([rows, cols]))
    values = torch.from_numpy(dense[rows, cols]).float()
    return torch.sparse_coo_tensor(indices, values, dense.shape).coalesce()


def tower_geometry(layouts: Sequence[AnyLayout], side: int) -> TowerGeometry:
    """Canvas rotary positions and APE lookups, one attention segment per read."""
    parts = [frame_geometry(lattice_twin(layout), side) for layout in layouts]
    lengths = np.cumsum([layout.patches for layout in layouts])
    return TowerGeometry(
        rope=torch.from_numpy(np.concatenate([p["rope"] for p in parts])).float(),
        ape=_sparse(np.concatenate([p["ape"] for p in parts])),
        cu_seqlens=torch.tensor([0, *lengths.tolist()], dtype=torch.int32),
        tokens=[layout.tokens for layout in layouts],
    )


@dataclass
class TowerOutput:
    embeds: Tensor | None  # (tokens, out_hidden), absent in a Predictor-only execution
    deepstack: list[Tensor] | None  # Reader DeepStack outputs, absent with reader=False
    taps: dict[int, Tensor]  # block index -> (patches, hidden) block outputs


class FoveatedTower(nn.Module):
    """The stem around a Qwen3-VL vision tower, and its geometric forward. The wrapped tower
    stays registered in the model only."""

    _visual: Qwen3VLVisionModel

    def __init__(
        self,
        visual: Qwen3VLVisionModel,
        *,
        live_stem: bool = False,
        checkpointing: bool = False,
        gaze_checkpointing: bool | None = None,
        gaze_blocks: Sequence[int] = tuple(range(9, 15)),
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_visual", visual)  # owned by the model, not by this module
        hidden = visual.config.hidden_size
        weight = visual.patch_embed.proj.weight.detach().float()  # (D, C, T, P, P)
        self.stem = nn.Linear(weight[:, :, 0].numel() // hidden, hidden)
        bias = cast(Tensor, visual.patch_embed.proj.bias)
        with torch.no_grad():
            self.stem.weight.copy_(weight.sum(2).reshape(hidden, -1))
            self.stem.bias.copy_(bias.detach().float())
        self.stem.requires_grad_(False)
        # (2, hidden, C * P * P): the two temporal slices W0, W1, for native pairs
        slices = weight.permute(2, 0, 1, 3, 4).reshape(2, hidden, -1).clone()
        self.register_buffer("stem_slices", slices, persistent=False)
        self.side = round(visual.pos_embed.weight.shape[0] ** 0.5)
        self.checkpointing = checkpointing
        self.gaze_checkpointing = gaze_checkpointing
        self.live_stem = live_stem
        self.gaze_blocks = frozenset(gaze_blocks)

    @property
    def visual(self) -> Qwen3VLVisionModel:
        return self._visual

    def identity(self) -> dict:
        """The tower's entry in encoder contracts; saved contracts all record `pe` as None."""
        return dict(tower=TOWER_VERSION, pe=None)

    def geometry(self, layouts: Sequence[AnyLayout]) -> TowerGeometry:
        """Canvas RoPE and APE lookups of the reads."""
        return tower_geometry(layouts, self.side).to(
            self.stem.weight.device,
            cpu_attention_metadata=self.visual.config._attn_implementation in ("sdpa", "eager"),
        )

    def positions(self, geometry: TowerGeometry) -> Tensor:
        """APE interpolated from the original table at the lattice centres."""
        with torch.autocast(geometry.ape.device.type, enabled=False):
            return torch.sparse.mm(geometry.ape, self.visual.pos_embed.weight.float())

    def rotary(self, geometry: TowerGeometry) -> tuple[Tensor, Tensor]:
        """cos and sin of Qwen's [row | col] phases (duplicated) at the lattice centres."""
        inv_freq = cast(Tensor, self.visual.rotary_pos_emb.inv_freq).float()
        rope = geometry.rope.float()
        rows, cols = rope[:, :1] * inv_freq, rope[:, 1:] * inv_freq
        freqs = torch.cat([rows, cols], dim=-1)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    @staticmethod
    def _merge(merger: Qwen3VLVisionPatchMerger, hidden: Tensor) -> Tensor:
        if merger.use_postshuffle_norm:
            x = merger.norm(hidden.view(-1, merger.hidden_size))
        else:
            x = merger.norm(hidden).view(-1, merger.hidden_size)
        return merger.linear_fc2(merger.act_fn(merger.linear_fc1(x)))

    def forward(
        self,
        patches: Tensor,
        geometry: TowerGeometry,
        *,
        taps: Sequence[int] = (),
        reader: bool = True,
        second: Tensor,
        gradient_scope: str = "full",
    ) -> TowerOutput:
        """Read normalized patches in geometry order; each patch is the first frame of a native
        pair whose second frame's patch is at the same place in `second`. With reader=False, run
        only the blocks up to the deepest tap and skip the mergers."""
        if gradient_scope not in ("full", "gaze"):
            raise ValueError("invalid vision gradient scope")
        gaze_only = gradient_scope == "gaze"
        visual = self.visual
        requested = tuple(taps)
        depth = len(visual.blocks) if reader else max(requested) + 1
        with torch.autocast(geometry.ape.device.type, enabled=False):
            first, last = patches.flatten(1).float(), second.flatten(1).float()
            if self.live_stem:
                weight, bias = visual.patch_embed.proj.weight, visual.patch_embed.proj.bias
                if gaze_only:
                    weight, bias = weight.detach(), None if bias is None else bias.detach()
                # Same foveated patches, using live Qwen temporal kernels. Repeated
                # inputs need one projection; gradients reach both temporal slices.
                if patches is second:
                    stem = F.linear(
                        first,
                        weight.float().sum(2).flatten(1),
                        None if bias is None else bias.float(),
                    )
                else:
                    stem = F.linear(
                        first,
                        weight[:, :, 0].float().flatten(1),
                        None if bias is None else bias.float(),
                    )
                    stem = stem + F.linear(last, weight[:, :, 1].float().flatten(1))
            else:
                stem = self.stem((first + last) * 0.5) + F.linear(
                    (last - first) * 0.5, self.stem_slices[1] - self.stem_slices[0]
                )
            positions = self.positions(geometry)
            if gaze_only:
                positions = positions.detach()
            hidden = stem + positions
        hidden = hidden.to(visual.patch_embed.proj.weight.dtype)
        position_embeddings = self.rotary(geometry)
        deepstack_index = {layer: k for k, layer in enumerate(visual.deepstack_visual_indexes)}
        recompute = self.checkpointing
        if gaze_only and self.gaze_checkpointing is not None:
            recompute = self.gaze_checkpointing
        wanted = set(requested)
        captured, deepstack = {}, []
        for index, block in enumerate(visual.blocks):
            if index >= depth:
                break

            # Bind each block for activation-checkpoint recomputation.
            def run_block(h, *, active_block=block, active_index=index):
                if gaze_only and torch.is_grad_enabled():
                    # Keep gradients through the input, but only train selected adapters.
                    params = {
                        name: p
                        if active_index in self.gaze_blocks and "lora_" in name
                        else p.detach()
                        for name, p in active_block.named_parameters()
                    }
                    return torch.func.functional_call(
                        active_block,
                        params,
                        (h,),
                        {
                            "cu_seqlens": geometry.cu_seqlens,
                            "position_embeddings": position_embeddings,
                        },
                    )
                return active_block(
                    h, cu_seqlens=geometry.cu_seqlens, position_embeddings=position_embeddings
                )

            if recompute and torch.is_grad_enabled():
                hidden = cast(
                    Tensor,
                    checkpoint(
                        run_block,
                        hidden,
                        use_reentrant=False,
                    ),
                )
            else:
                hidden = run_block(hidden)
            if index in wanted:
                captured[index] = hidden
            if reader and index in deepstack_index:
                merger = cast(
                    "Qwen3VLVisionPatchMerger", visual.deepstack_merger_list[deepstack_index[index]]
                )
                deepstack.append(self._merge(merger, hidden))
        if not reader:
            return TowerOutput(None, None, captured)
        embeds = self._merge(visual.merger, hidden)
        return TowerOutput(embeds, deepstack, captured)
