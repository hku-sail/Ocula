"""High-level single-video inference API for Ocula (MCQ and open-ended generation)."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import numpy as np
import torch
from torch import Tensor

from ocula.data.acquisition import Clip
from ocula.data.eval_protocol import (
    decodable,
    decoded_frames,
    pair_clip,
    parse_frames,
    sample_frames,
)
from ocula.data.mcq import mcq_inference_query, score_option_logits
from ocula.data.source_clock import decode_grouped, inspect_video
from ocula.models import geometry
from ocula.models.geometry import SensorConfig, planned_raster, raster_plan, sensor_layout
from ocula.models.lora import load_vision_lora
from ocula.models.qwen3 import EmbeddedReader, Observation, load_qwen3, weights_identity
from ocula.models.tower import FoveatedTower
from ocula.rollout import AcquisitionLoop
from ocula.training.predictor import loop_from_checkpoint
from ocula.utils import file_hash

DEFAULT_MODEL_ID = "Ocula-ASP/Ocula-Qwen3-VL-8B"

RELEASE_ALIASES: dict[str, str] = {
    "8b": "Ocula-ASP/Ocula-Qwen3-VL-8B",
    "4b": "Ocula-ASP/Ocula-Qwen3-VL-4B",
}

# The fast flow and raster functions are process-global while an observation runs.
_OBSERVE_LOCK = RLock()
_IDENTITY_SUFFIXES = {".safetensors", ".json", ".txt", ".jinja", ".model"}
_BASE_COMMON_FILES = (
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


@dataclass(frozen=True)
class ReleaseSpec:
    """Locked base-model, revision, file list, and SHA-256 contract for an official release."""

    repo_id: str
    base_model: str
    base_revision: str
    base_files: tuple[str, ...]
    base_identity: str
    vision_lora_sha256: str
    predictor_sha256: str


OFFICIAL_RELEASES: dict[str, ReleaseSpec] = {
    "Ocula-ASP/Ocula-Qwen3-VL-8B": ReleaseSpec(
        repo_id="Ocula-ASP/Ocula-Qwen3-VL-8B",
        base_model="Qwen/Qwen3-VL-8B-Instruct",
        base_revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        base_files=(
            *_BASE_COMMON_FILES,
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
        ),
        base_identity="3a5b3c410c6a4ad1a438ecd6f03568d8e891e530287ad0a2181ba569f9dbc6af",
        vision_lora_sha256="9d19e057f13573a8a897e71254bae9744772606f673ed3bf1be64bec1ddcd3b2",
        predictor_sha256="32e26c19ac5762f83cd24e1633eb7939a62c58f857eee1186750d003d6169c25",
    ),
    "Ocula-ASP/Ocula-Qwen3-VL-4B": ReleaseSpec(
        repo_id="Ocula-ASP/Ocula-Qwen3-VL-4B",
        base_model="Qwen/Qwen3-VL-4B-Instruct",
        base_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        base_files=(
            *_BASE_COMMON_FILES,
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ),
        base_identity="48c311a2c12b42d5da0caa8df8f5f685860b6889178a3184902faf32e2795646",
        vision_lora_sha256="ba2258f6cb6d4d1a8c0a4a9d9670af339f8d3b3b599c3d6913e6e65a7f50a0fc",
        predictor_sha256="105d3c26ab99316856bb9c61f42ce99958fbf9392db6b80daced4155796a5fc7",
    ),
}


@dataclass(frozen=True)
class StepFixation:
    """One observed pair step along a video's causal gaze trajectory."""

    step: int
    episode: int
    episode_step: int
    time: float
    fixation: tuple[float, float]
    fovea: bool
    reset: bool
    tokens: int
    frame_index: int


@dataclass
class VideoRepresentation:
    """Question-agnostic foveated video encoding reusable across multiple ask() calls."""

    video: str
    observations: list[Observation]
    stamps: list[float]
    fixations: list[StepFixation]
    frames: list[Tensor]  # native pairs (2, 3, H, W) uint8 for visualization
    sensor: SensorConfig
    frames_spec: str
    episode_frames: int
    runtime: str
    source_size: tuple[int, int]
    reader_identity: tuple[str, str | None] | None = None

    @property
    def visual_tokens(self) -> int:
        return sum(obs.tokens for obs in self.observations)


@dataclass
class GazeOutput:
    """Answer and gaze trajectory produced by OculaPipeline.ask() or __call__()."""

    answer: str
    question: str
    mode: str  # "mcq" or "open"
    fixations: list[StepFixation]
    visual_tokens: int
    representation: VideoRepresentation
    options: list[str] | None = None
    option_labels: list[str] | None = None
    option_logp_exact: dict[str, float] | None = None
    token_ids: list[int] | None = None


def resolve_pipeline_runtime(runtime: str, device: torch.device | str) -> str:
    """Resolve `runtime` ({auto, fast, reference}) for an active learned gaze pipeline."""
    if runtime not in ("auto", "fast", "reference"):
        raise ValueError(f"unknown runtime: {runtime!r}; expected auto, fast, or reference")
    is_cuda = torch.device(device).type == "cuda"
    if runtime == "fast" and not is_cuda:
        raise ValueError("runtime='fast' requires CUDA; use runtime='reference' on CPU")
    if runtime == "auto":
        return "fast" if is_cuda else "reference"
    return runtime


def _check_base_overrides(
    release: ReleaseSpec, base_model: str | Path | None, base_revision: str | None
) -> None:
    if base_revision is not None and base_revision != release.base_revision:
        raise ValueError(
            f"{release.repo_id} requires base_revision {release.base_revision!r}, "
            f"got {base_revision!r}"
        )
    if (
        base_model is not None
        and not Path(base_model).is_dir()
        and str(base_model) != release.base_model
    ):
        raise ValueError(
            f"{release.repo_id} requires base_model {release.base_model!r}, got {base_model!r}"
        )


def _snapshot_download(**kwargs) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def resolve_release(
    model_id: str | Path,
    *,
    base_model: str | Path | None = None,
    base_revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[ReleaseSpec, Path, Path]:
    """Identify the official 8B/4B release and verified (vision_lora, predictor) paths."""
    local = Path(model_id)
    if local.is_dir():
        lora_path, predictor_path = local / "vision_lora.pt", local / "predictor.pt"
        lora_sha, pred_sha = file_hash(lora_path), file_hash(predictor_path)
        lora = next(
            (s for s in OFFICIAL_RELEASES.values() if s.vision_lora_sha256 == lora_sha), None
        )
        predictor = next(
            (s for s in OFFICIAL_RELEASES.values() if s.predictor_sha256 == pred_sha), None
        )
        if lora is None and predictor is None:
            raise ValueError(f"unrecognized Ocula checkpoint pair in {local}")
        if lora is None or predictor != lora:
            raise ValueError(f"mismatched Ocula weights in {local}: {lora_sha}, {pred_sha}")
        release = lora
        _check_base_overrides(release, base_model, base_revision)
        return release, lora_path, predictor_path

    raw = str(model_id)
    repo = RELEASE_ALIASES.get(raw.lower(), raw)
    release = OFFICIAL_RELEASES.get(repo)
    if release is None:
        raise ValueError(
            f"unknown Ocula release {repo!r}; expected a local directory or one of "
            f"{sorted(OFFICIAL_RELEASES)}"
        )
    _check_base_overrides(release, base_model, base_revision)
    downloaded = Path(
        _snapshot_download(
            repo_id=release.repo_id,
            allow_patterns=["vision_lora.pt", "predictor.pt"],
            cache_dir=cache_dir,
        )
    )
    lora_path, predictor_path = downloaded / "vision_lora.pt", downloaded / "predictor.pt"
    if not lora_path.is_file() or not predictor_path.is_file():
        raise FileNotFoundError(f"incomplete Ocula release snapshot at {downloaded}")
    if file_hash(lora_path) != release.vision_lora_sha256:
        raise ValueError(f"{lora_path}: vision_lora SHA-256 mismatch for {release.repo_id}")
    if file_hash(predictor_path) != release.predictor_sha256:
        raise ValueError(f"{predictor_path}: predictor SHA-256 mismatch for {release.repo_id}")
    return release, lora_path, predictor_path


def verify_base_dir(base_dir: Path, release: ReleaseSpec) -> str:
    """Verify exact 14/12 identity files and weights_identity digest for `release`."""
    expected = set(release.base_files)
    missing = sorted(name for name in expected if not (base_dir / name).is_file())
    if missing:
        raise ValueError(
            f"{base_dir}: missing base model files for {release.base_model}: {missing}"
        )
    present = {
        path.name
        for path in base_dir.iterdir()
        if path.is_file() and path.suffix in _IDENTITY_SUFFIXES
    }
    if present != expected:
        extra = sorted(present - expected)
        raise ValueError(f"{base_dir}: unexpected identity files for {release.base_model}: {extra}")
    actual = weights_identity(base_dir, distributed=False)
    if actual != release.base_identity:
        raise ValueError(
            f"{base_dir}: weights_identity {actual} does not match {release.base_model} "
            f"({release.base_identity})"
        )
    return actual


@contextlib.contextmanager
def _observation_policy(loop: AcquisitionLoop, runtime: str) -> Iterator[AcquisitionLoop]:
    with _OBSERVE_LOCK, contextlib.ExitStack() as stack:
        planner = raster_plan
        if runtime == "fast":
            from ocula.runtime.fast import fast_runtime

            if loop.predictor.device.type == "cuda":
                stack.enter_context(torch.cuda.device(loop.predictor.device))
            fast = stack.enter_context(fast_runtime([loop]))
            loop, planner = fast.policy(loop), fast.sensor.raster_plan

        radial, raster = geometry.radial_layout, geometry.general_raster
        # Reuse recent gazes without retaining every device raster plan in a long video.
        plan = lru_cache(maxsize=8)(planner)

        def general_raster(frame, layout):
            return planned_raster(frame, plan(layout, frame.device))

        geometry.radial_layout = lru_cache(maxsize=8)(radial)
        geometry.general_raster = general_raster
        try:
            yield loop
        finally:
            geometry.radial_layout, geometry.general_raster = radial, raster


def _load_clip(video: str | Path, frames_spec: str) -> Clip:
    path = Path(video)
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {video}")
    media = str(path)
    pts = inspect_video(media)["pts"]
    legal = decodable(pts)
    indices = sample_frames(pts, legal, frames_spec)
    try:
        images = decode_grouped(media, [dict(frame_index=i, pts=pts[i]) for i in indices])
    except RuntimeError as error:
        if "missing frame_index" not in str(error):
            raise
        indices = sample_frames(pts, decoded_frames(media, pts, legal, None), frames_spec)
        images = decode_grouped(media, [dict(frame_index=i, pts=pts[i]) for i in indices])
    tensors = [
        torch.from_numpy(np.asarray(images.pop(i).convert("RGB")).transpose(2, 0, 1).copy())
        for i in indices
    ]
    return pair_clip(tensors, pts, indices, [])


class OculaPipeline:
    """Single-video Ocula pipeline: question-agnostic observe() + reusable MCQ/open-ended ask()."""

    def __init__(
        self,
        model,
        processor,
        loop: AcquisitionLoop,
        *,
        runtime: str = "auto",
        frames: str = "0.3s@256",
        episode_frames: int = 16,
    ) -> None:
        self._check_sampling(frames, episode_frames, loop.nominal_dt)
        if not loop.encoder.reader_outputs:
            raise ValueError("OculaPipeline requires an encoder with reader_outputs=True")
        self.model = model
        self.processor = processor
        self.loop = loop.eval().requires_grad_(False)
        self.reader = EmbeddedReader(model, processor)
        self.reader_identity = (
            loop.encoder.weights_id,
            getattr(model, "_ocula_vision_lora_id", None),
        )
        self.device = self.reader.device
        self.requested_runtime = runtime
        self.runtime = resolve_pipeline_runtime(runtime, self.device)
        self.frames = frames
        self.episode_frames = episode_frames

    @staticmethod
    def _check_sampling(
        frames_spec: str, episode_frames: int, nominal_dt: float | None = None
    ) -> None:
        if type(episode_frames) is not int or episode_frames < 2:
            raise ValueError("episode_frames must be an integer of at least 2")
        clock = parse_frames(frames_spec)[1]
        if clock is None:
            raise ValueError(f"frames must specify a clock as DTs@CAP, got {frames_spec!r}")
        if nominal_dt is not None and not math.isclose(2 * clock, nominal_dt):
            raise ValueError(
                f"frames={frames_spec!r} observation clock must match predictor nominal_dt={nominal_dt}s"
            )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def from_pretrained(
        cls,
        model_id: str | Path = DEFAULT_MODEL_ID,
        *,
        base_model: str | Path | None = None,
        base_revision: str | None = None,
        device: torch.device | str = "cuda",
        runtime: str = "auto",
        frames: str = "0.3s@256",
        episode_frames: int = 16,
        cache_dir: str | Path | None = None,
    ) -> OculaPipeline:
        """Load an official 8B or 4B Ocula release with full SHA-256 and base identity checks."""
        cls._check_sampling(frames, episode_frames)
        resolve_pipeline_runtime(runtime, device)
        release, lora_path, predictor_path = resolve_release(
            model_id, base_model=base_model, base_revision=base_revision, cache_dir=cache_dir
        )
        local_base = base_model is not None and Path(base_model).is_dir()
        if local_base:
            base_dir = Path(base_model)
        else:
            base_dir = Path(
                _snapshot_download(
                    repo_id=release.base_model,
                    revision=release.base_revision,
                    allow_patterns=list(release.base_files),
                    cache_dir=cache_dir,
                )
            )
        # A Hub cache can already contain extra templates/configs outside allow_patterns.
        with TemporaryDirectory(prefix="ocula-base-") as directory:
            view = Path(directory)
            for name in release.base_files:
                (view / name).symlink_to((base_dir / name).resolve())
            base_id = verify_base_dir(base_dir if local_base else view, release)
            model, processor = load_qwen3(view, device)
        load_vision_lora(model, lora_path, expected_base_identity=base_id)
        tower = FoveatedTower(model.model.visual).to(device).eval().requires_grad_(False)
        loop, _ = loop_from_checkpoint(
            predictor_path, model, tower, weights_id=base_id, device=device
        )
        return cls(
            model, processor, loop, runtime=runtime, frames=frames, episode_frames=episode_frames
        )

    # Persistent predictor graphs need versioned tensors across calls under either grad mode.
    @torch.inference_mode(False)
    @torch.no_grad()
    def observe(
        self,
        video: str | Path,
        *,
        frames: str | None = None,
        episode_frames: int | None = None,
    ) -> VideoRepresentation:
        """Run question-agnostic active perception over `video` and cache visual representations."""
        frames_spec = self.frames if frames is None else frames
        ep_len = self.episode_frames if episode_frames is None else episode_frames
        self._check_sampling(frames_spec, ep_len, self.loop.nominal_dt)
        clip = _load_clip(video, frames_spec)

        with _observation_policy(self.loop, self.runtime) as policy:
            observations: list[Observation] = []
            fixations: list[StepFixation] = []
            for ep_idx, start in enumerate(range(0, len(clip.frames), ep_len)):
                ep_frames = clip.frames[start : start + ep_len]
                ep_stamps = clip.stamps[start : start + ep_len]
                ep_numbers = clip.numbers[start : start + ep_len]
                if len(ep_frames) > 1:
                    ep_obs = policy.rollout(
                        ep_frames, ep_stamps, mode=self.loop.decode_mode
                    ).observations
                else:
                    frame = ep_frames[0]
                    layout = sensor_layout(
                        (int(frame.shape[-2]), int(frame.shape[-1])),
                        self.loop.prior,
                        self.loop.initial_fovea,
                        self.loop.encoder.sensor,
                    )
                    fix = torch.tensor(self.loop.prior, dtype=torch.float32)
                    ep_obs = self.loop.encoder.encode_frames(ep_frames, [layout], [fix], taps=False)
                for local_step, (obs, stamp, frame_index) in enumerate(
                    zip(ep_obs, ep_stamps, ep_numbers, strict=True)
                ):
                    if obs.embeds is None or obs.deepstack is None:
                        raise RuntimeError("observation is missing Reader embeds or deepstack")
                    observations.append(replace(obs, features=None, deep=None).cpu())
                    fixations.append(
                        StepFixation(
                            step=start + local_step,
                            episode=ep_idx,
                            episode_step=local_step,
                            time=float(stamp),
                            fixation=(float(obs.fixation[0]), float(obs.fixation[1])),
                            fovea=obs.fovea,
                            reset=local_step == 0,
                            tokens=obs.tokens,
                            frame_index=int(frame_index),
                        )
                    )

        height, width = int(clip.frames[0].shape[-2]), int(clip.frames[0].shape[-1])
        return VideoRepresentation(
            video=str(video),
            observations=observations,
            stamps=[float(t) for t in clip.stamps],
            fixations=fixations,
            frames=clip.frames,
            sensor=self.loop.encoder.sensor,
            frames_spec=frames_spec,
            episode_frames=ep_len,
            runtime=self.runtime,
            source_size=(height, width),
            reader_identity=self.reader_identity,
        )

    @torch.no_grad()
    def ask(
        self,
        representation: VideoRepresentation,
        question: str,
        options: Sequence[str] | None = None,
        *,
        max_new_tokens: int = 128,
    ) -> GazeOutput:
        """Answer a multiple-choice or open-ended question from an existing VideoRepresentation."""
        if representation.reader_identity not in (None, self.reader_identity):
            raise ValueError("video representation belongs to different Reader weights")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if options is not None:
            prompt, formatted, letters, answer_ids = mcq_inference_query(
                question, options, self.reader.tokenizer
            )
            logits = self.reader.answer(
                representation.observations, representation.stamps, [(prompt, answer_ids)]
            )[0]
            answer, exact = score_option_logits(logits, letters)
            details = dict(options=formatted, option_labels=letters, option_logp_exact=exact)
        else:
            answer, token_ids = self.reader.generate(
                representation.observations,
                representation.stamps,
                question,
                max_new_tokens=max_new_tokens,
            )
            details = dict(token_ids=token_ids)
        return GazeOutput(
            answer=answer,
            question=question,
            mode="open" if options is None else "mcq",
            fixations=representation.fixations,
            visual_tokens=representation.visual_tokens,
            representation=representation,
            **details,
        )

    def __call__(
        self,
        video: str | Path | VideoRepresentation,
        question: str,
        options: Sequence[str] | None = None,
        *,
        max_new_tokens: int = 128,
    ) -> GazeOutput:
        rep = video if isinstance(video, VideoRepresentation) else self.observe(video)
        return self.ask(rep, question, options=options, max_new_tokens=max_new_tokens)
