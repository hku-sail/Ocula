"""Synchronous three-camera sensing and language-conditioned action queries."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from ocula.models.geometry import resize_frames
from ocula.models.predictor import PredictorState
from ocula.models.qwen3 import REPEATED_SINGLE, EmbeddedReader, Observation
from ocula.robotics.contracts import CAMERAS
from ocula_vla.model.action_head import MLPActionHead

if TYPE_CHECKING:
    from ocula.rollout import AcquisitionLoop

ACTION_TOKEN = "<|fim_pad|>"
HORIZON = 50


class OculaVLAInterface(nn.Module):
    """Keep gaze independent of the instruction."""

    def __init__(
        self,
        loop: AcquisitionLoop,
        processor,
        input_resize_hw: tuple[int, int],
    ):
        super().__init__()
        encoder = loop.encoder
        if encoder.observation_unit != REPEATED_SINGLE or encoder.pair_input != "copy_first":
            raise ValueError("expected repeated single-frame inputs")
        if loop.nominal_dt != 0.6 or loop.decode_mode != "greedy":
            raise ValueError("expected nominal_dt=0.6 and greedy decoding")
        if not encoder.tower.live_stem:
            raise ValueError("the policy requires the trained visual stem")
        self.input_resize_hw = input_resize_hw
        self.model = encoder.model
        self.tower = encoder.tower
        self.loop = loop
        self.reader = EmbeddedReader(self.model, processor)
        ids = processor.tokenizer.encode(ACTION_TOKEN, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("the tokenizer must encode the action marker as one token")
        self.action_token_id = ids[0]

    def read(
        self,
        images: Tensor,
        points: list[Tensor],
        *,
        reader_outputs: bool,
        gradient_scope: str,
        taps: bool = True,
    ) -> list[Observation]:
        if images.ndim != 4 or images.shape[0] != len(CAMERAS) or images.shape[-1] != 3:
            raise ValueError("expected three HWC RGB views")
        frames = resize_frames(images.permute(0, 3, 1, 2), self.input_resize_hw)
        encoder = self.loop.encoder
        layouts = [encoder.layout(self.input_resize_hw, p, True) for p in points]
        with torch.autocast(encoder.device.type, enabled=False):
            prepared = encoder.prepare_frames(list(frames), layouts, points)
        return encoder.encode_prepared(
            prepared, reader_outputs=reader_outputs, gradient_scope=gradient_scope, taps=taps
        )

    def observe(
        self,
        images: Tensor,
        states: tuple[PredictorState, ...] | None,
        *,
        tick: int,
        read_actions: bool,
    ) -> tuple[list[Observation], tuple[PredictorState, ...]]:
        """Read with the previous gaze and predict the gaze for the next tick."""
        if states is None:
            states = tuple(self.loop.initial_state() for _ in CAMERAS)
        points = [s.fixation.detach().cpu() for s in states]
        predictor = self.loop.predictor
        updated = []
        with torch.autocast(predictor.device.type, enabled=False):
            obs = self.read(images, points, reader_outputs=read_actions, gradient_scope="full")
            for view, state in zip(obs, states, strict=True):
                out, memory, visits = predictor(
                    view, state, dt=0.6 if tick else 0.0, horizon=0.6, elapsed=tick * 0.6
                )
                action = predictor.decide(out, state)
                updated.append(predictor.advance(state, action, memory, visits))
        return obs, tuple(updated)

    def action_queries(self, observations: list[Observation], instruction: str) -> Tensor:
        if ACTION_TOKEN in instruction:
            raise ValueError("reserved action marker in instruction")
        prompt = (
            instruction + f" Predict the next {HORIZON} robot actions: " + ACTION_TOKEN * HORIZON
        )
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.reader.device.type == "cuda"
            else nullcontext()
        )
        with context:
            return self.reader.query_hidden_states(
                observations, [0.0] * len(CAMERAS), prompt, self.action_token_id, count=HORIZON
            )


class OculaVLA(nn.Module):
    """Trained vision, recurrent predictor, language backbone and continuous action head."""

    def __init__(self, interface: OculaVLAInterface):
        super().__init__()
        self.qwen_vl_interface = interface
        self.action_model = MLPActionHead(interface.model.config.text_config.hidden_size)

    def forward(
        self,
        images: Tensor,
        instruction: str,
        states: tuple[PredictorState, ...] | None,
        *,
        tick: int,
        replan: bool,
    ) -> tuple[tuple[PredictorState, ...], Tensor | None]:
        interface = self.qwen_vl_interface
        observations, updated = interface.observe(images, states, tick=tick, read_actions=replan)
        if not replan:
            return updated, None
        queries = interface.action_queries(observations, instruction)
        with torch.autocast(queries.device.type, enabled=False):
            dtype = next(self.action_model.parameters()).dtype
            block = self.action_model(queries[None].to(dtype))[0].float()
        return updated, block
