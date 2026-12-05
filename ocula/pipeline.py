"""High-level single-video inference API for Ocula (MCQ and open-ended generation)."""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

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
from ocula.models.qwen3 import EmbeddedReader, Observation, load_qwen3
from ocula.models.tower import FoveatedTower
from ocula.rollout import AcquisitionLoop
from ocula.training.predictor import loop_from_checkpoint, read_checkpoint
from ocula.utils import file_hash

if TYPE_CHECKING:
    from transformers import ProcessorMixin, Qwen3VLForConditionalGeneration

DEFAULT_MODEL_ID = "Ocula-ASP/Ocula-Qwen3-VL-8B"

RELEASE_ALIASES: dict[str, str] = {
    "8b": "Ocula-ASP/Ocula-Qwen3-VL-8B",
    "4b": "Ocula-ASP/Ocula-Qwen3-VL-4B",
}

# The fast flow and raster functions are process-global while an observation runs.
_OBSERVE_LOCK = RLock()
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
# What transformers reads to load a Qwen3-VL model and its processor from any other Hub base.
_BASE_PATTERNS = ("*.json", "*.safetensors", "*.txt", "*.jinja", "*.model")


@dataclass(frozen=True)
class ReleaseSpec:
    """An official release's Hub repository and the pinned base model its weights adapt."""

    repo_id: str
    base_model: str
    base_revision: str
    base_files: tuple[str, ...]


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
    ),
}
# The official release behind each predictor input width: two taps of the base's vision tower,
# 1152 wide in Qwen3-VL-8B and 1024 wide in Qwen3-VL-4B.
_RELEASE_BY_FEATURE_DIM = {2304: "Ocula-ASP/Ocula-Qwen3-VL-8B", 2048: "Ocula-ASP/Ocula-Qwen3-VL-4B"}


@dataclass(frozen=True)
class StepFixation:
    """One observed pair step along a video's causal gaze trajectory.

    Attributes:
        step: Index of the observation in the whole video.
        episode: Index of its episode, a run of `episode_frames` observations.
        episode_step: Index of the observation within its episode.
        time: Source timestamp of the pair's second frame, in seconds.
        fixation: Gaze point (x, y) in the unit square; (0.5, 0.5) is the frame centre.
        fovea: Whether the pair was read through the foveated warp (False: a uniform read).
        reset: Whether this is the episode's first observation, read before any decision.
        tokens: Number of visual tokens the observation gives the Reader.
        frame_index: Source index of the pair's first frame.
    """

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
    """Question-independent foveated video encoding reusable across multiple ask() calls.

    Attributes:
        video: Path of the observed video.
        observations: The Reader inputs (visual tokens and DeepStack features) of every
            observation, kept on the CPU.
        stamps: Timestamp of every observation, in seconds (as StepFixation.time).
        fixations: The gaze trajectory, one StepFixation per observation.
        frames: Every observed native pair as a (2, 3, H, W) uint8 tensor at the source
            resolution, kept only for visualization (export_comparison); ask() never reads them.
            They dominate the memory footprint: about 6 MiB per 1080p frame, so about 1.5 GiB
            at the default cap of 256 frames. Empty after observe(..., keep_frames=False).
        sensor: The sensor configuration the observations were read with.
        frames_spec: The frame sampling used, as "DTs@CAP".
        episode_frames: Observations per predictor episode.
        runtime: The resolved runtime, "fast" or "reference".
        source_size: (height, width) of the source frames.
        reader_identity: (base weights identity, vision adapter identity) of the Reader that
            encoded the observations; ask() refuses a representation from other weights.
    """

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
        """Visual tokens over all observations: the Reader's visual context length."""
        return sum(obs.tokens for obs in self.observations)


@dataclass
class GazeOutput:
    """Answer and gaze trajectory produced by OculaPipeline.ask() or __call__().

    Attributes:
        answer: The winning option letter ("A", "B", ...) in "mcq" mode; the generated text in
            "open" mode.
        question: The question asked.
        mode: "mcq" when options were given, otherwise "open".
        fixations: The video's gaze trajectory (representation.fixations).
        visual_tokens: Visual tokens the Reader was given (representation.visual_tokens).
        representation: The VideoRepresentation the answer was read from; pass it to ask()
            again to ask another question without observing the video again.
        options: The options as presented, labelled "A. ...", "B. ...", ... ("mcq" only).
        option_labels: The option letters, in order ("mcq" only).
        option_logp_exact: Log-probability of each option letter, normalized over the options
            and computed in float64 ("mcq" only).
        token_ids: The generated token ids ("open" only).
    """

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


def _snapshot_download(**kwargs) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def resolve_release(
    model_id: str | Path, *, cache_dir: str | Path | None = None
) -> tuple[ReleaseSpec | None, Path]:
    """(release, directory): the official release `model_id` names (None for a local directory)
    and the directory with its `vision_lora.pt` and `predictor.pt`, downloaded if needed."""
    directory, release = Path(model_id), None
    if not directory.is_dir():
        repo = RELEASE_ALIASES.get(str(model_id).lower(), str(model_id))
        release = OFFICIAL_RELEASES.get(repo)
        if release is None:
            raise ValueError(
                f"unknown Ocula release {repo!r}; expected a local checkpoint directory or one "
                f"of {sorted(OFFICIAL_RELEASES)}"
            )
        directory = Path(
            _snapshot_download(
                repo_id=release.repo_id,
                # config.json is the release manifest; requesting it lets the Hub count downloads.
                allow_patterns=["vision_lora.pt", "predictor.pt", "config.json"],
                cache_dir=cache_dir,
            )
        )
    for name in ("vision_lora.pt", "predictor.pt"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"{directory} has no {name}")
    return release, directory


def _paired_contract(lora_path: Path, predictor_path: Path) -> dict:
    """The predictor's contract, once the two checkpoints' own records show that they were
    trained together: the predictor read through this adapter, on the adapter's base model."""
    meta = torch.load(lora_path, map_location="cpu", weights_only=True)["meta"]
    contract = read_checkpoint(predictor_path)["contract"]
    adapter_id = contract["encoder"].get("vision_lora_id")
    if adapter_id is not None and adapter_id != file_hash(lora_path):
        raise ValueError(
            f"{predictor_path} was trained with another vision adapter than {lora_path}"
        )
    adapter_base, predictor_base = meta.get("base_identity"), contract["encoder"].get("weights")
    if adapter_base is not None and predictor_base is not None and adapter_base != predictor_base:
        raise ValueError(f"{lora_path} and {predictor_path} were trained on different base models")
    return contract


def _base_source(
    release: ReleaseSpec | None,
    directory: Path,
    contract: dict,
    base_model: str | Path | None,
    base_revision: str | None,
) -> tuple[str | Path, str | None]:
    """(base, revision): `base_model` when given; else the official release's base; else the
    "base_model" of the checkpoint directory's config.json; else the official base whose vision
    tower gives the predictor's input width."""
    if base_model is not None:
        return base_model, base_revision
    if release is None:
        manifest = directory / "config.json"
        config = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
        if config.get("base_model"):
            return config["base_model"], base_revision or config.get("base_revision")
        repo = _RELEASE_BY_FEATURE_DIM.get(contract["predictor"]["feature_dim"])
        if repo is None:
            raise ValueError(
                f"cannot tell which base model {directory} adapts: pass base_model=... (a local "
                'directory or Hub ID), or name it as "base_model" in the directory\'s config.json'
            )
        release = OFFICIAL_RELEASES[repo]
    return release.base_model, base_revision


def _check_tower(config_dir: Path, contract: dict, base: str | Path) -> None:
    """Refuse a base whose vision tower cannot feed the predictor, such as the 4B base under the
    8B release: its taps give len(tap_blocks) * vision_config.hidden_size features, and the
    predictor reads feature_dim."""
    config = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
    width = config["vision_config"]["hidden_size"]
    taps, expected = len(contract["encoder"]["tap_blocks"]), contract["predictor"]["feature_dim"]
    if taps * width != expected:
        raise ValueError(
            f"base model {base} has a {width}-wide vision tower, whose {taps} taps give "
            f"{taps * width} features, but the predictor reads {expected}; pass the base model "
            "the checkpoint was trained on as base_model=..."
        )


def _fetch_base(
    base: str | Path, revision: str | None, contract: dict, cache_dir: str | Path | None
) -> Path:
    """The base model's local directory, downloaded from the Hub if needed, once its config
    shows that its vision tower feeds the predictor."""
    if Path(base).is_dir():
        _check_tower(Path(base), contract, base)
        return Path(base)
    official = next((r for r in OFFICIAL_RELEASES.values() if r.base_model == str(base)), None)
    files = list(_BASE_PATTERNS if official is None else official.base_files)
    if official is not None and revision is None:
        revision = official.base_revision
    download = partial(
        _snapshot_download, repo_id=str(base), revision=revision, cache_dir=cache_dir
    )
    # The config alone decides whether the base fits, before gigabytes of weights are fetched.
    _check_tower(Path(download(allow_patterns=["config.json"])), contract, base)
    return Path(download(allow_patterns=files))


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
    """Single-video Ocula pipeline: question-independent observe() + reusable MCQ/open-ended ask().

    Example:
        pipe = OculaPipeline.from_pretrained("8B")
        rep = pipe.observe("assets/demo.mp4")
        out = pipe.ask(rep, "Where are the three people sitting?")
        print(out.answer, [step.fixation for step in out.fixations])
    """

    def __init__(
        self,
        model: Qwen3VLForConditionalGeneration,
        processor: ProcessorMixin,
        loop: AcquisitionLoop,
        *,
        runtime: str = "auto",
        frames: str = "0.3s@256",
        episode_frames: int = 16,
    ) -> None:
        """Wrap a loaded Reader model, its processor and a predictor loop; from_pretrained()
        builds all three."""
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
        """Load an official 8B or 4B Ocula release, or a local Ocula checkpoint directory.

        Before any base weights are downloaded or loaded, the vision adapter and the predictor
        must record that they were trained together, and the base model's vision tower must
        give the predictor's input width.

        Args:
            model_id: An official release's Hub ID, the alias "8B" or "4B" (any case), or a local
                directory with a `vision_lora.pt` and a `predictor.pt`, such as a copy of a
                release or a checkpoint you trained.
            base_model: The base Qwen3-VL model, as a local directory or a Hub ID. By default an
                official release uses its own base; a local directory uses the "base_model" of
                its optional config.json, else the official base (Qwen3-VL-8B or 4B) whose
                vision tower matches its predictor.
            base_revision: The base model's Hub revision. The official bases default to the
                revision the releases were trained on.
            device: The device to load onto.
            runtime: "auto" picks "fast" on CUDA and "reference" otherwise; "fast" needs CUDA.
            frames: Frame sampling as "DTs@CAP": the latest source frame at every DT-second tick,
                thinned evenly to at most CAP frames. Frames are read in pairs, so 2 * DT must
                equal the predictor's observation interval (0.6 s for the official releases).
            episode_frames: Observations per predictor episode (at least 2); each episode begins
                with the predictor's initial read.
            cache_dir: The Hugging Face Hub cache directory.

        Returns:
            A pipeline ready for observe() and ask().

        Raises:
            RuntimeError: `device` is a CUDA device but CUDA is not available; raised before
                anything is downloaded.
            ValueError: An invalid argument, an unknown release, a vision adapter and predictor
                that were not trained together, a local checkpoint whose base is unknown, or a
                base model whose vision tower does not match the predictor.
            FileNotFoundError: A checkpoint file is missing.
        """
        cls._check_sampling(frames, episode_frames)
        resolve_pipeline_runtime(runtime, device)
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"device={str(device)!r} needs CUDA, which is not available; pass device='cpu' "
                "to use the reference runtime"
            )
        release, directory = resolve_release(model_id, cache_dir=cache_dir)
        lora_path, predictor_path = directory / "vision_lora.pt", directory / "predictor.pt"
        contract = _paired_contract(lora_path, predictor_path)
        base, revision = _base_source(release, directory, contract, base_model, base_revision)
        model, processor = load_qwen3(_fetch_base(base, revision, contract, cache_dir), device)
        # The checkpoints carry their base's identity, so the base weights are never re-hashed.
        load_vision_lora(model, lora_path, expected_base_identity=None)
        tower = FoveatedTower(model.model.visual).to(device).eval().requires_grad_(False)
        loop, _ = loop_from_checkpoint(
            predictor_path, model, tower, weights_id=contract["encoder"]["weights"], device=device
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
        keep_frames: bool = True,
    ) -> VideoRepresentation:
        """Run question-independent active perception over `video` and cache visual representations.

        Args:
            video: Path of a video file.
            frames: Overrides the pipeline's frame sampling ("DTs@CAP") for this video.
            episode_frames: Overrides the pipeline's observations per episode for this video.
            keep_frames: Keep the observed source frames for export_comparison(). False frees
                their memory, about 6 MiB per 1080p frame, and leaves every answer unchanged.

        Returns:
            The video's representation; pass it to ask() for any number of questions.

        Raises:
            FileNotFoundError: `video` does not exist.
            ValueError: Invalid sampling arguments, or a video without decodable frames.
        """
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
            frames=clip.frames if keep_frames else [],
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
        """Answer a multiple-choice or open-ended question from an existing VideoRepresentation.

        Args:
            representation: The output of observe() by a pipeline with the same Reader weights.
            question: A non-empty question.
            options: 2 to 26 option texts for a multiple-choice question (an existing "A. " label
                is replaced), answered by the most probable option letter. Omit them for greedy
                open-ended generation.
            max_new_tokens: The generation budget in open-ended mode.

        Returns:
            The answer, with the representation's gaze trajectory.

        Raises:
            ValueError: The representation comes from other Reader weights, or the question or
                options are invalid.
        """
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
        """observe() `video`, unless it is already a VideoRepresentation, then ask() about it.

        Args:
            video: Path of a video file, or a VideoRepresentation from observe().
            question, options, max_new_tokens: As for ask().

        Returns:
            The answer, with the video's gaze trajectory.
        """
        rep = video if isinstance(video, VideoRepresentation) else self.observe(video)
        return self.ask(rep, question, options=options, max_new_tokens=max_new_tokens)
