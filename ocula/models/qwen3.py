"""Qwen3-VL read through the foveated sensor.

One vision-tower pass per observation (tower.py) serves both consumers of a read: the gaze
predictor gets block taps per Reader token, and the Reader gets the merger and DeepStack
embeddings, placed into the language model at the tokens' source positions on the read's own grid.
The Reader keeps Qwen3-VL's own input contract otherwise: its chat template, one `<t seconds>`
timestamp and vision block per observation, the multimodal rotary positions [t, h, w] with the
block's text cursor, and DeepStack; the attention mask is always given explicitly, since repeated
positions inside a block must not be read as packed sequences. A uniform read is the native model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ocula.models.geometry import AnyLayout, SensorConfig, render, sensor_layout
from ocula.models.tower import FoveatedTower, TowerGeometry
from ocula.utils import file_hash

if TYPE_CHECKING:
    from transformers import (
        DynamicCache,
        PreTrainedTokenizerFast,
        ProcessorMixin,
        Qwen3VLForConditionalGeneration,
    )

ENCODER_VERSION = "qwen3_foveated_v2"
READER_VERSION = "qwen3_embedded_reader_v1"
PATCHES_PER_TOKEN = 4  # 2 x 2 merge
TIMESTAMP_HZ = 100.0
VISION_BLOCK = "<|vision_start|><|video_pad|><|vision_end|>"
# An observation is a native pair of consecutive frames read at one shared gaze and
# layout (tower.py).
NATIVE_PAIR = "native_pair_shared_gaze_mean_difference_v1"
REPEATED_SINGLE = "repeated_single_frame_v1"


def load_qwen3(
    weights: Path | str, device: torch.device | str = "cuda"
) -> tuple[Qwen3VLForConditionalGeneration, ProcessorMixin]:
    """The frozen model (bf16, sdpa, eval) and its processor."""
    import av.logging
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(weights)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        weights, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    # transformers imports torchvision.io, which routes FFmpeg logs through Python; a decoder thread
    # logging while a container closes then deadlocks on the GIL. None is PyAV's own default.
    av.logging.set_level(None)
    cast(nn.Module, model).to(device).eval().requires_grad_(False)
    return model, processor


def weights_identity(weights: Path | str, *, distributed: bool = True) -> str:
    """A digest of every weight shard and processor file of a local checkpoint, computed once on
    rank 0 and broadcast when distributed verification is enabled and initialized."""
    distributed = distributed and torch.distributed.is_initialized()
    identity = [None]
    if not distributed or torch.distributed.get_rank() == 0:
        suffixes = {".safetensors", ".json", ".txt", ".jinja", ".model"}
        paths = [
            path
            for path in sorted(Path(weights).iterdir())
            if path.is_file() and path.suffix in suffixes
        ]
        # hashlib releases the GIL, so the files are hashed in parallel and folded in name order.
        with ThreadPoolExecutor(max_workers=4) as pool:
            file_digests = list(pool.map(file_hash, paths))
        digest = hashlib.sha256()
        for path, file_digest in zip(paths, file_digests, strict=True):
            digest.update(path.name.encode() + b"\0")
            digest.update(bytes.fromhex(file_digest))
        identity = [digest.hexdigest()]
    if distributed:
        torch.distributed.broadcast_object_list(identity, src=0)
    return identity[0]


@dataclass
class Observation:
    """One native pair read at one gaze: the predictor's features and the Reader's tokens."""

    features: Tensor | None  # (n, taps * hidden) mean over the token's patches
    deep: Tensor | None  # (n, 4, taps * hidden) tap-block patches
    xy: Tensor  # (n, 2) token centres, source-normalized
    extent: Tensor  # (n, 2) token width and height, source-normalized
    fixation: Tensor  # (2,) the gaze the observation was read at
    layout: AnyLayout
    embeds: Tensor | None  # (n, out_hidden) Reader tokens, absent for Predictor-only reads
    deepstack: tuple[Tensor, ...] | None  # Reader DeepStack layers, absent for Predictor-only reads

    @property
    def tokens(self) -> int:
        return len(self.xy)

    @property
    def fovea(self) -> bool:
        return self.layout.fovea

    def cpu(self) -> Observation:
        """A detached copy on the CPU."""

        def move(value: Tensor | None) -> Tensor | None:
            return None if value is None else value.detach().cpu()

        return replace(
            self,
            features=move(self.features),
            deep=move(self.deep),
            embeds=move(self.embeds),
            deepstack=None if self.deepstack is None else tuple(move(d) for d in self.deepstack),
        )


@dataclass
class PreparedRead:
    """Sampled pixels and geometry, without learned features or an autograd graph.

    Reusable only for the identical images/layout during the current forward.
    Learned stem, positional embeddings and vision blocks run afresh on every read.
    """

    patches: Tensor
    second: Tensor
    geometry: TowerGeometry
    layouts: tuple[AnyLayout, ...]
    fixations: tuple[Tensor, ...]


class FoveatedEncoder:
    """Read native pairs through the sensor and the vision tower: each observation is a
    (2, 3, H, W) pair of consecutive frames read at one layout. With `reader_outputs` False a read
    computes only the predictor's taps (no Reader mergers)."""

    def __init__(
        self,
        model: Qwen3VLForConditionalGeneration,
        tower: FoveatedTower,
        sensor: SensorConfig,
        *,
        weights_id: str | None = None,
        tap_blocks: tuple[int, ...] = (24, 18),
        reader_outputs: bool = True,
        observation_unit: str = NATIVE_PAIR,
        pair_input: str = "native",
    ) -> None:
        self.model, self.tower, self.sensor, self.weights_id = model, tower, sensor, weights_id
        self.tap_blocks = tuple(tap_blocks)
        self.reader_outputs = reader_outputs
        if observation_unit not in (NATIVE_PAIR, REPEATED_SINGLE):
            raise ValueError(f"unsupported observation_unit: {observation_unit}")
        if pair_input not in ("native", "copy_first"):
            raise ValueError(f"unsupported pair_input: {pair_input}")
        self.observation_unit = observation_unit
        self.pair_input = pair_input

    @property
    def device(self) -> torch.device:
        return self.tower.stem.weight.device

    def identity(self) -> dict:
        """What a checkpoint trained through this encoder depends on: the sensor, the tower, the
        taps and the weights."""
        record = dict(
            encoder=ENCODER_VERSION,
            sensor=asdict(self.sensor),
            tower=self.tower.identity(),
            pe_id=None,  # a field of every saved contract
            tap_blocks=list(self.tap_blocks),
            weights=self.weights_id,
            dtype=str(self.model.model.visual.patch_embed.proj.weight.dtype),
        )
        adapter_id = getattr(self.model, "_ocula_vision_lora_id", None)
        if adapter_id is not None:
            record["vision_lora_id"] = adapter_id
        record["observation_unit"] = self.observation_unit
        if self.pair_input != "native":
            record["pair_input"] = self.pair_input
        return record

    def layout(
        self, size_hw: tuple[int, int], fixation: Tensor | Sequence[float], fovea: bool
    ) -> AnyLayout:
        gaze = fixation.tolist() if torch.is_tensor(fixation) else list(fixation)
        return sensor_layout(size_hw, gaze, fovea, self.sensor)

    def encode_frames(
        self,
        frames: Sequence[Tensor],
        layouts: Sequence[AnyLayout],
        fixations: Sequence[Tensor],
        *,
        taps: bool = True,
    ) -> list[Observation]:
        """Read several observations in one tower pass, one attention segment each. Gradients
        follow the caller's grad mode; the outputs stay on the encoder's device."""
        prepared = self.prepare_frames(frames, layouts, fixations)
        return self.encode_prepared(prepared, taps=taps)

    def prepare_frames(
        self, frames: Sequence[Tensor], layouts: Sequence[AnyLayout], fixations: Sequence[Tensor]
    ) -> PreparedRead:
        """Share sampled pixels across reads without retaining learned features."""
        if not frames or len(frames) != len(fixations):
            raise ValueError("expected one fixation per frame")
        repeated = self.observation_unit == REPEATED_SINGLE or self.pair_input == "copy_first"
        pairs = list(zip(frames, layouts, strict=True))
        if any(not ((f.ndim == 4 and len(f) == 2) or (repeated and f.ndim == 3)) for f, _ in pairs):
            raise ValueError("expected a frame pair or a repeated single frame")
        patches = torch.cat(
            [render((f if f.ndim == 3 else f[0]).to(self.device), lay) for f, lay in pairs]
        )
        second = (
            patches
            if repeated
            else torch.cat([render(f[1].to(self.device), lay) for f, lay in pairs])
        )
        return PreparedRead(
            patches, second, self.tower.geometry(layouts), tuple(layouts), tuple(fixations)
        )

    def encode_prepared(
        self,
        prepared: PreparedRead,
        *,
        taps: bool = True,
        gradient_scope: str = "full",
        reader_outputs: bool | None = None,
    ) -> list[Observation]:
        """Compute fresh features with independent readout and gradient settings."""
        layouts, fixations = prepared.layouts, prepared.fixations
        blocks = self.tap_blocks if taps else ()
        read = self.reader_outputs if reader_outputs is None else reader_outputs
        out = self.tower(
            prepared.patches,
            prepared.geometry,
            taps=blocks,
            reader=read,
            second=prepared.second,
            gradient_scope=gradient_scope,
        )
        observations, start = [], 0
        for layout, fixation in zip(layouts, fixations, strict=True):
            tokens = slice(start, start + layout.tokens)
            patch = slice(PATCHES_PER_TOKEN * tokens.start, PATCHES_PER_TOKEN * tokens.stop)
            features = deep = None
            if taps:
                deep = torch.cat([out.taps[b][patch] for b in self.tap_blocks], -1).float()
                deep = deep.reshape(-1, PATCHES_PER_TOKEN, deep.shape[-1])
                features = deep.mean(1)
            observations.append(
                Observation(
                    features=features,
                    deep=deep,
                    xy=torch.from_numpy(layout.token_centres()).float(),
                    extent=torch.from_numpy(layout.token_extents()).float(),
                    fixation=torch.as_tensor(fixation).detach().float().cpu().clone(),
                    layout=layout,
                    embeds=None if out.embeds is None else out.embeds[tokens],
                    deepstack=None
                    if out.deepstack is None
                    else tuple(d[tokens] for d in out.deepstack),
                )
            )
            start = tokens.stop
        return observations

    @torch.no_grad()
    def encode(self, frame: Tensor, fixation: Tensor, fovea: bool) -> Observation:
        """Read one native pair at `fixation`, detached and on the CPU."""
        layout = self.layout((int(frame.shape[-2]), int(frame.shape[-1])), fixation, fovea)
        return self.encode_frames([frame], [layout], [fixation])[0].cpu()


def timestamp_text(stamp: float) -> str:
    """The processor's timestamp of an observation given as the one-group video [i, i] at
    TIMESTAMP_HZ: the mean time of the group, to 0.1 s."""
    index = round(float(stamp) * TIMESTAMP_HZ)
    return f"<{index / TIMESTAMP_HZ:.1f} seconds>"


@dataclass
class Prefix:
    """The views-only prefix: chat header, then each observation's timestamp and block."""

    ids: list[int]
    positions: Tensor  # (4, L) float: text axis, then the multimodal t, h, w
    visual: Tensor  # (L,) bool: the visual tokens, observation by observation
    next_position: int  # the text cursor after the last block


class EmbeddedReader:
    """Qwen3-VL answering from encoded observations (Observation.embeds and .deepstack)."""

    def __init__(self, model: Qwen3VLForConditionalGeneration, processor: ProcessorMixin) -> None:
        self.model, self.processor = model, processor
        self.tokenizer: PreTrainedTokenizerFast = cast(Any, processor).tokenizer
        self.video_token = model.config.video_token_id

    @property
    def device(self) -> torch.device:
        return self.model.lm_head.weight.device

    def _template(self, frames: int, prompt: str) -> str:
        content = [{"type": "video"} for _ in range(frames)] + [{"type": "text", "text": prompt}]
        template = cast(Any, self.processor).apply_chat_template
        return template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )

    def prefix(self, observations: Sequence[Observation], stamps: Sequence[float]) -> Prefix:
        """Token ids and positions of the observations' prefix, through the last vision block."""
        parts = self._template(len(observations), "").split(VISION_BLOCK)
        if len(parts) != len(observations) + 1:
            raise ValueError("the chat template did not place one vision block per frame")
        text = parts[0]
        for k, stamp in enumerate(stamps):
            text += (
                timestamp_text(stamp) + VISION_BLOCK + (parts[k + 1] if k + 1 < len(stamps) else "")
            )
        compact = cast(list[int], self.tokenizer(text)["input_ids"])
        if compact.count(self.video_token) != len(observations):
            raise ValueError("the tokenizer split a vision block")
        ids, rows, frame, cursor = [], [], 0, 0
        for token in compact:
            if token != self.video_token:
                ids.append(token)
                rows.append(np.full(3, float(cursor)))
                cursor += 1
                continue
            # the tokens' source centres on the read's grid: the native positions for a uniform read
            layout = observations[frame].layout
            grid_rows, grid_cols = layout.grid
            centres = layout.token_centres()  # (n, 2) as (x, y)
            block = np.empty((layout.tokens, 3))
            block[:, 0] = cursor
            block[:, 1] = cursor + grid_rows * centres[:, 1] - 0.5
            block[:, 2] = cursor + grid_cols * centres[:, 0] - 0.5
            ids.extend([self.video_token] * layout.tokens)
            rows.extend(block)
            cursor += max(grid_rows, grid_cols)
            frame += 1
        positions = torch.from_numpy(np.stack(rows, axis=1)).float()
        return Prefix(
            ids=ids,
            positions=torch.cat([positions[:1], positions]),
            visual=torch.tensor(ids) == self.video_token,
            next_position=cursor,
        )

    def suffix_ids(self, prompt: str) -> list[int]:
        """Token ids after the last vision block: the prompt and the generation header."""
        tail = self._template(1, prompt).split(VISION_BLOCK, 1)[1]
        return self.tokenizer.encode(tail, add_special_tokens=False)

    @staticmethod
    def _text_positions(start: int, count: int) -> Tensor:
        return torch.arange(start, start + count, dtype=torch.float32)[None].expand(4, -1)

    def _embeddings(
        self, ids: Sequence[int], visual: Tensor, observations: Sequence[Observation]
    ) -> tuple[Tensor, list[Tensor]]:
        """Input embeddings with the observations' tokens in place, and the DeepStack inputs."""
        language = self.model.model.language_model
        device = self.device
        embeds = language.embed_tokens(torch.tensor(ids, device=device))
        tokens = torch.cat([cast(Tensor, o.embeds).to(device) for o in observations]).to(
            embeds.dtype
        )
        deepstack = [
            torch.cat(
                [cast(tuple[Tensor, ...], o.deepstack)[k].to(device) for o in observations]
            ).to(embeds.dtype)
            for k in range(len(cast(tuple[Tensor, ...], observations[0].deepstack)))
        ]
        embeds = embeds.masked_scatter(visual.to(device)[:, None], tokens)
        return embeds, deepstack

    def _language(
        self,
        embeds: Tensor,
        positions: Tensor,
        visual: Tensor | None,
        deepstack: list[Tensor] | None,
        *,
        cache: object = None,
        start: int = 0,
    ) -> Tensor:
        """Final-norm hidden states; the attention mask is always explicit."""
        device = embeds.device
        length = embeds.shape[0]
        return self.model.model.language_model(
            inputs_embeds=embeds[None],
            position_ids=positions.to(device)[:, None],
            attention_mask=torch.ones(1, start + length, dtype=torch.long, device=device),
            past_key_values=cache,
            use_cache=cache is not None,
            cache_position=torch.arange(start, start + length, device=device),
            visual_pos_masks=None if deepstack is None else cast(Tensor, visual).to(device)[None],
            deepstack_visual_embeds=deepstack,
        ).last_hidden_state[0]

    def query_hidden_states(
        self,
        observations: Sequence[Observation],
        stamps: Sequence[float],
        prompt: str,
        query_token_id: int,
        *,
        count: int,
    ) -> Tensor:
        """Return final hidden states at reserved query slots, preserving multi-view RoPE."""
        if len(observations) != len(stamps) or not observations:
            raise ValueError("need one timestamp per observation")
        prefix = self.prefix(observations, stamps)
        suffix = self.suffix_ids(prompt)
        ids = prefix.ids + suffix
        rows = [i for i, token in enumerate(ids) if token == query_token_id]
        if count < 1 or len(rows) != count:
            raise ValueError(f"expected {count} query tokens, got {len(rows)}")
        visual = torch.cat([prefix.visual, torch.zeros(len(suffix), dtype=torch.bool)])
        positions = torch.cat(
            [prefix.positions, self._text_positions(prefix.next_position, len(suffix))], 1
        )
        embeds, deepstack = self._embeddings(ids, visual, observations)
        return self._language(embeds, positions, visual, deepstack)[rows]

    def _head(self, hidden: Tensor, rows: Tensor) -> Tensor:
        """fp32 logits of vocabulary `rows`. The model's bf16 logits are spaced 0.125 apart near
        25; these differ from them by 0.02 in an answer's log-probability on average (max 0.11)."""
        weight = self.model.lm_head.weight
        with torch.autocast(weight.device.type, enabled=False):
            return F.linear(hidden.float(), weight[rows.to(weight.device)].float())

    def option_logits(
        self,
        observations: Sequence[Observation],
        stamps: Sequence[float],
        prompt: str,
        answer_ids: Tensor,
        *,
        return_stats: bool = False,
    ) -> Tensor | tuple[Tensor, dict]:
        """The answer letters' fp32 logits from one full forward (no cache, differentiable in the
        observations' embeddings); with `return_stats`, also the input costs of this forward
        (every token: chat, timestamps, blocks, prompt)."""
        prefix = self.prefix(observations, stamps)
        tokens = self.suffix_ids(prompt)
        ids = prefix.ids + tokens
        visual = torch.cat([prefix.visual, torch.zeros(len(tokens), dtype=torch.bool)])
        positions = torch.cat(
            [prefix.positions, self._text_positions(prefix.next_position, len(tokens))], 1
        )
        embeds, deepstack = self._embeddings(ids, visual, observations)
        hidden = self._language(embeds, positions, visual, deepstack)
        logits = self._head(hidden[-1], answer_ids)
        if not return_stats:
            return logits
        count = sum(o.tokens for o in observations)
        return logits, dict(
            prefix_tokens=len(ids),
            visual_tokens=count,
            nonvisual_tokens=len(ids) - count,
            vit_patches=PATCHES_PER_TOKEN * count,
            frames=len(observations),
            fovea_frames=sum(o.fovea for o in observations),
            source_timestamps=len(set(map(float, stamps))),
        )

    def _cached_prefix(
        self, observations: Sequence[Observation], stamps: Sequence[float]
    ) -> tuple[Prefix, DynamicCache]:
        from transformers import DynamicCache

        if not observations or len(observations) != len(stamps):
            raise ValueError("observations and stamps must be non-empty and equal length")
        prefix = self.prefix(observations, stamps)
        embeds, deepstack = self._embeddings(prefix.ids, prefix.visual, observations)
        cache = DynamicCache()
        self._language(embeds, prefix.positions, prefix.visual, deepstack, cache=cache)
        return prefix, cache

    def _cached_text(
        self, tokens: Sequence[int], prefix: Prefix, cache: DynamicCache, offset: int = 0
    ) -> Tensor:
        """Last hidden state after appending text at its logical RoPE and physical KV positions."""
        ids = torch.tensor(tokens, device=self.device)
        query = self.model.model.language_model.embed_tokens(ids)
        positions = self._text_positions(prefix.next_position + offset, len(tokens))
        return self._language(
            query, positions, None, None, cache=cache, start=len(prefix.ids) + offset
        )[-1]

    @torch.no_grad()
    def answer(
        self,
        observations: Sequence[Observation],
        stamps: Sequence[float],
        queries: Sequence[tuple[str, Tensor]],
    ) -> list[Tensor]:
        """Read the observations once and answer every query, (prompt, letter token ids), with the
        letters' logits from the cached prefix. Only the tokens after the last vision block are
        recomputed per query, at the positions of one full forward.
        """
        prefix, cache = self._cached_prefix(observations, stamps)
        results = []
        for prompt, answer_ids in queries:
            hidden = self._cached_text(self.suffix_ids(prompt), prefix, cache)
            cache.crop(len(prefix.ids))
            results.append(self._head(hidden, answer_ids))
        return results

    @torch.no_grad()
    def generate(
        self,
        observations: Sequence[Observation],
        stamps: Sequence[float],
        prompt: str,
        *,
        max_new_tokens: int = 128,
        eos_token_id: int | Sequence[int] | None = None,
        return_logits: bool = False,
    ) -> tuple[str, list[int]] | tuple[str, list[int], list[Tensor]]:
        """Greedy open-ended decoding from pre-encoded observations with an isolated KV cache.

        Prefills the foveated visual prefix (4-row M-RoPE coordinates and DeepStack) once, then
        advances logical M-RoPE coordinates and physical KV indices separately for text tokens.
        """
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens < 1
        ):
            raise ValueError("max_new_tokens must be a positive integer")
        prefix, cache = self._cached_prefix(observations, stamps)
        tokens = self.suffix_ids(prompt)
        hidden = self._cached_text(tokens, prefix, cache)
        if eos_token_id is None:
            eos_token_id = self.model.generation_config.eos_token_id
        stop_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
        generated: list[int] = []
        step_logits: list[Tensor] = []
        for step in range(max_new_tokens):
            logits = self.model.lm_head(hidden).float()
            if return_logits:
                step_logits.append(logits.detach().cpu())
            token = int(logits.argmax())
            if token in stop_ids:
                break
            generated.append(token)
            if step + 1 == max_new_tokens:
                break
            hidden = self._cached_text([token], prefix, cache, offset=len(tokens) + step)

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if return_logits:
            return text, generated, step_logits
        return text, generated
