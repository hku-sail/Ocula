"""OculaPipeline release identity checks, question-agnostic observation reuse, exact MCQ parity
with scripts/evaluate.py, and cached open-ended generation parity with full visual recomputation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

import ocula
from ocula import GazeOutput, OculaPipeline, StepFixation, VideoRepresentation
from ocula import pipeline as pl
from ocula.models.geometry import SensorConfig
from ocula.models.lora import add_vision_lora, save_vision_lora
from ocula.models.predictor import GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import EmbeddedReader, FoveatedEncoder, weights_identity
from ocula.models.tower import FoveatedTower
from ocula.rollout import AcquisitionLoop
from ocula.training.predictor import CHECKPOINT_KIND
from ocula.utils import atomic_save, file_hash
from scripts import evaluate
from tests.fakes import pairs, write_video


def _make_base_dir(root: Path, files: tuple[str, ...], tag: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in files:
        (root / name).write_text(f"{tag}:{name}\n", encoding="utf-8")
    return root


def _make_tiny_package(
    tmp_path: Path,
    tiny_qwen,
    *,
    tag: str,
    base_files: tuple[str, ...],
    override_lora_base_id: str | None = None,
    processor_dir: Path | None = None,
):
    model, _processor = tiny_qwen
    base_dir = _make_base_dir(tmp_path / f"base_{tag}", base_files, tag)
    if processor_dir is not None:
        from tests.conftest import PROCESSOR_FILES

        for name in PROCESSOR_FILES:
            (base_dir / name).unlink()
            (base_dir / name).symlink_to((processor_dir / name).resolve())
    base_id = weights_identity(base_dir)
    add_vision_lora(model, rank=2, alpha=4)
    pkg_dir = tmp_path / f"pkg_{tag}"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    lora_path = pkg_dir / "vision_lora.pt"
    save_vision_lora(
        model,
        lora_path,
        meta=dict(rank=2, alpha=4, base_identity=override_lora_base_id or base_id),
    )
    lora_sha = file_hash(lora_path)
    model._ocula_vision_lora_id = lora_sha
    tower = FoveatedTower(model.model.visual).eval()
    encoder = FoveatedEncoder(
        model,
        tower,
        SensorConfig(pixels=4096, alpha=0.43, radius=0.1),
        weights_id=base_id,
        tap_blocks=(2, 1),
    )
    predictor = GazePredictor(
        GazePredictorConfig(
            feature_dim=64, dim=16, heads=2, frequencies=2, memory_slots=2, visit_grid=4
        )
    ).eval()
    loop = AcquisitionLoop(predictor, encoder, nominal_dt=0.6, initial_read="centre_warp").eval()
    pred_path = pkg_dir / "predictor.pt"
    atomic_save(
        dict(kind=CHECKPOINT_KIND, contract=loop.contract(), state_dict=predictor.state_dict()),
        pred_path,
    )
    return dict(
        base_dir=base_dir,
        base_id=base_id,
        pkg_dir=pkg_dir,
        lora_path=lora_path,
        pred_path=pred_path,
        lora_sha=lora_sha,
        pred_sha=file_hash(pred_path),
    )


def test_package_exports_and_official_release_metadata():
    for symbol in ("OculaPipeline", "VideoRepresentation", "GazeOutput", "StepFixation"):
        assert hasattr(ocula, symbol)
    rel_8b = pl.OFFICIAL_RELEASES["Ocula-ASP/Ocula-Qwen3-VL-8B"]
    rel_4b = pl.OFFICIAL_RELEASES["Ocula-ASP/Ocula-Qwen3-VL-4B"]
    assert pl.DEFAULT_MODEL_ID == "Ocula-ASP/Ocula-Qwen3-VL-8B"
    assert pl.RELEASE_ALIASES["8b"] == "Ocula-ASP/Ocula-Qwen3-VL-8B"
    assert pl.RELEASE_ALIASES["4b"] == "Ocula-ASP/Ocula-Qwen3-VL-4B"
    assert rel_8b.base_model == "Qwen/Qwen3-VL-8B-Instruct" and len(rel_8b.base_files) == 14
    assert rel_4b.base_model == "Qwen/Qwen3-VL-4B-Instruct" and len(rel_4b.base_files) == 12
    assert rel_8b.base_revision != rel_4b.base_revision
    assert rel_8b.base_identity != rel_4b.base_identity


def test_from_pretrained_identifies_8b_4b_and_rejects_mismatches(tmp_path, tiny_qwen, monkeypatch):
    spec_8b = pl.OFFICIAL_RELEASES["Ocula-ASP/Ocula-Qwen3-VL-8B"]
    spec_4b = pl.OFFICIAL_RELEASES["Ocula-ASP/Ocula-Qwen3-VL-4B"]
    pkg_8b = _make_tiny_package(tmp_path, tiny_qwen, tag="8b", base_files=spec_8b.base_files)
    from transformers import Qwen3VLForConditionalGeneration

    fresh_model = Qwen3VLForConditionalGeneration(tiny_qwen[0].config).float().eval()
    fresh_model.set_attn_implementation("sdpa")
    pkg_4b = _make_tiny_package(
        tmp_path,
        (fresh_model, tiny_qwen[1]),
        tag="4b",
        base_files=spec_4b.base_files,
    )

    fake_releases = {
        "Ocula-ASP/Ocula-Qwen3-VL-8B": replace(
            spec_8b,
            base_identity=pkg_8b["base_id"],
            vision_lora_sha256=pkg_8b["lora_sha"],
            predictor_sha256=pkg_8b["pred_sha"],
        ),
        "Ocula-ASP/Ocula-Qwen3-VL-4B": replace(
            spec_4b,
            base_identity=pkg_4b["base_id"],
            vision_lora_sha256=pkg_4b["lora_sha"],
            predictor_sha256=pkg_4b["pred_sha"],
        ),
    }
    monkeypatch.setattr(pl, "OFFICIAL_RELEASES", fake_releases)

    resolved_8b, _, _ = pl.resolve_release(pkg_8b["pkg_dir"])
    resolved_4b, _, _ = pl.resolve_release(pkg_4b["pkg_dir"])
    assert resolved_8b.repo_id == "Ocula-ASP/Ocula-Qwen3-VL-8B"
    assert resolved_4b.repo_id == "Ocula-ASP/Ocula-Qwen3-VL-4B"

    renamed = tmp_path / "renamed"
    renamed.mkdir()
    (renamed / "vision_lora.pt").symlink_to(pkg_4b["lora_path"])
    (renamed / "step0010000.pt").symlink_to(pkg_4b["pred_path"])
    with pytest.raises(FileNotFoundError, match=r"predictor\.pt"):
        pl.resolve_release(renamed)

    # Mix-and-match (8B LoRA + 4B Predictor) must fail loudly.
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "vision_lora.pt").write_bytes(pkg_8b["lora_path"].read_bytes())
    (mixed_dir / "predictor.pt").write_bytes(pkg_4b["pred_path"].read_bytes())
    with pytest.raises(ValueError, match="mismatched Ocula weights"):
        pl.resolve_release(mixed_dir)

    # Unrecognized local pair must fail.
    unknown_dir = tmp_path / "unknown"
    unknown_dir.mkdir()
    (unknown_dir / "vision_lora.pt").write_bytes(b"unknown-lora")
    (unknown_dir / "predictor.pt").write_bytes(b"unknown-pred")
    with pytest.raises(ValueError, match="unrecognized Ocula checkpoint pair"):
        pl.resolve_release(unknown_dir)

    # Conflicting explicit base_model or base_revision must fail before any download.
    with pytest.raises(ValueError, match="requires base_model"):
        pl.resolve_release(pkg_8b["pkg_dir"], base_model="Qwen/Qwen3-VL-4B-Instruct")
    with pytest.raises(ValueError, match="requires base_revision"):
        pl.resolve_release(pkg_4b["pkg_dir"], base_revision=spec_8b.base_revision)
    with pytest.raises(ValueError, match="unknown Ocula release"):
        pl.resolve_release("Ocula-ASP/Ocula-Unknown")

    # CPU + runtime='fast' fails before any download or weight load.
    monkeypatch.setattr(pl, "_snapshot_download", lambda **_: pytest.fail("must not download"))
    with pytest.raises(ValueError, match="requires CUDA"):
        OculaPipeline.from_pretrained(pkg_8b["pkg_dir"], device="cpu", runtime="fast")

    # Base dir checks: missing file, extra identity file, and wrong digest all fail.
    bad_base = tmp_path / "bad_base"
    _make_base_dir(bad_base, spec_4b.base_files[:-1], "4b")
    with pytest.raises(ValueError, match="missing base model files"):
        pl.verify_base_dir(bad_base, fake_releases["Ocula-ASP/Ocula-Qwen3-VL-4B"])
    extra_base = tmp_path / "extra_base"
    _make_base_dir(extra_base, (*spec_4b.base_files, "extra.json"), "4b")
    with pytest.raises(ValueError, match="unexpected identity files"):
        pl.verify_base_dir(extra_base, fake_releases["Ocula-ASP/Ocula-Qwen3-VL-4B"])
    corrupt_base = _make_base_dir(tmp_path / "corrupt_4b", spec_4b.base_files, "tampered")
    with pytest.raises(ValueError, match="weights_identity"):
        pl.verify_base_dir(corrupt_base, fake_releases["Ocula-ASP/Ocula-Qwen3-VL-4B"])
    with pytest.raises(ValueError, match="missing base model files"):
        pl.verify_base_dir(pkg_8b["base_dir"], fake_releases["Ocula-ASP/Ocula-Qwen3-VL-4B"])

    # Full from_pretrained assembly via Hub snapshot_download with exact 12-file 4B allow_patterns.
    downloads = []

    def fake_download(**kwargs):
        downloads.append(kwargs)
        if kwargs["repo_id"] == "Ocula-ASP/Ocula-Qwen3-VL-4B":
            hub_pkg = tmp_path / "hub_4b"
            hub_pkg.mkdir(exist_ok=True)
            (hub_pkg / "vision_lora.pt").write_bytes(pkg_4b["lora_path"].read_bytes())
            (hub_pkg / "predictor.pt").write_bytes(pkg_4b["pred_path"].read_bytes())
            return str(hub_pkg)
        if kwargs["repo_id"] == "Ocula-ASP/Ocula-Qwen3-VL-8B":
            hub_pkg = tmp_path / "hub_8b"
            hub_pkg.mkdir(exist_ok=True)
            (hub_pkg / "vision_lora.pt").write_bytes(pkg_8b["lora_path"].read_bytes())
            (hub_pkg / "predictor.pt").write_bytes(pkg_8b["pred_path"].read_bytes())
            return str(hub_pkg)
        if kwargs["repo_id"] == "Qwen/Qwen3-VL-4B-Instruct":
            return str(pkg_4b["base_dir"])
        raise AssertionError(f"unexpected repo_id: {kwargs['repo_id']}")

    monkeypatch.setattr(pl, "_snapshot_download", fake_download)
    monkeypatch.setattr(
        pl,
        "load_qwen3",
        lambda weights, device: (
            Qwen3VLForConditionalGeneration(tiny_qwen[0].config).float().eval(),
            tiny_qwen[1],
        ),
    )
    pipe = OculaPipeline.from_pretrained(
        "Ocula-ASP/Ocula-Qwen3-VL-4B", device="cpu", runtime="reference"
    )
    assert pipe.runtime == "reference"
    assert len(downloads) == 2
    assert downloads[0]["allow_patterns"] == ["vision_lora.pt", "predictor.pt"]
    assert downloads[1]["revision"] == spec_4b.base_revision
    assert tuple(downloads[1]["allow_patterns"]) == spec_4b.base_files
    assert len(downloads[1]["allow_patterns"]) == 12

    # Shorthand "8B" and "4B" aliases resolve to canonical BixingWu/* Hub IDs.
    alias_8b, _, _ = pl.resolve_release("8B")
    alias_4b, _, _ = pl.resolve_release("4B")
    assert alias_8b.repo_id == "Ocula-ASP/Ocula-Qwen3-VL-8B"
    assert alias_4b.repo_id == "Ocula-ASP/Ocula-Qwen3-VL-4B"


@pytest.mark.parametrize("repo_id", list(pl.OFFICIAL_RELEASES))
def test_offline_from_pretrained_uses_custom_hub_cache(tmp_path, tiny_qwen, monkeypatch, repo_id):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import OfflineModeIsEnabled
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from tests.conftest import PROCESSOR

    def offline(*args, **kwargs):
        raise OfflineModeIsEnabled("offline test")

    monkeypatch.setattr(HfApi, "repo_info", offline)
    spec = pl.OFFICIAL_RELEASES[repo_id]
    package = _make_tiny_package(
        tmp_path, tiny_qwen, tag="offline", base_files=spec.base_files, processor_dir=PROCESSOR
    )
    spec = replace(
        spec,
        base_identity=package["base_id"],
        vision_lora_sha256=package["lora_sha"],
        predictor_sha256=package["pred_sha"],
    )
    monkeypatch.setattr(pl, "OFFICIAL_RELEASES", {repo_id: spec})
    cache = tmp_path / "nondefault"
    for repo, revision, source in (
        (repo_id, "1" * 40, package["pkg_dir"]),
        (spec.base_model, spec.base_revision, package["base_dir"]),
    ):
        root = cache / ("models--" + repo.replace("/", "--"))
        (root / "snapshots").mkdir(parents=True)
        (root / "snapshots" / revision).symlink_to(source, target_is_directory=True)
        if repo == repo_id:
            (root / "refs").mkdir()
            (root / "refs/main").write_text(revision)
    base = package["base_dir"]
    (base / "chat_template.jinja").write_text("wrong template")
    (base / "chat_templates").mkdir()
    (base / "chat_templates/extra.jinja").write_text("unverified")
    views = []

    def load_tiny(view, device):
        views.append(view)
        assert {p.name for p in view.iterdir()} == set(spec.base_files)
        return Qwen3VLForConditionalGeneration(tiny_qwen[0].config), AutoProcessor.from_pretrained(
            view, local_files_only=True
        )

    monkeypatch.setattr(pl, "load_qwen3", load_tiny)
    # Single-video loads may run on only one rank or use distinct per-rank local caches.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: pytest.fail("collective identity"))
    with torch.inference_mode():
        pipe = OculaPipeline.from_pretrained(repo_id, cache_dir=cache, device="cpu")
    assert all(not p.is_inference() for p in pipe.loop.predictor.parameters())
    assert pipe.runtime == "reference" and not views[-1].exists()
    assert pipe.reader.suffix_ids("What moves?")
    with pytest.raises(ValueError, match="unexpected identity files"):
        OculaPipeline.from_pretrained(repo_id, cache_dir=cache, base_model=base, device="cpu")
    (base / "chat_template.jinja").unlink()
    local_pipe = OculaPipeline.from_pretrained(
        repo_id, cache_dir=cache, base_model=base, device="cpu"
    )
    assert local_pipe.reader.suffix_ids("What moves?") == pipe.reader.suffix_ids("What moves?")
    (package["base_dir"] / spec.base_files[-1]).unlink()
    with pytest.raises(ValueError, match="missing base model files"):
        OculaPipeline.from_pretrained(repo_id, cache_dir=cache, device="cpu")


def test_from_pretrained_rejects_bad_lora_base_identity(tmp_path, tiny_qwen, monkeypatch):
    from transformers import Qwen3VLForConditionalGeneration

    spec_4b = pl.OFFICIAL_RELEASES["Ocula-ASP/Ocula-Qwen3-VL-4B"]
    fresh = Qwen3VLForConditionalGeneration(tiny_qwen[0].config).float().eval()
    pkg = _make_tiny_package(
        tmp_path,
        (fresh, tiny_qwen[1]),
        tag="bad_meta",
        base_files=spec_4b.base_files,
        override_lora_base_id="0" * 64,
    )
    fake_releases = {
        "Ocula-ASP/Ocula-Qwen3-VL-4B": replace(
            spec_4b,
            base_identity=pkg["base_id"],
            vision_lora_sha256=pkg["lora_sha"],
            predictor_sha256=pkg["pred_sha"],
        )
    }
    monkeypatch.setattr(pl, "OFFICIAL_RELEASES", fake_releases)
    monkeypatch.setattr(
        pl,
        "load_qwen3",
        lambda *_: (
            Qwen3VLForConditionalGeneration(tiny_qwen[0].config).float().eval(),
            tiny_qwen[1],
        ),
    )
    with pytest.raises(ValueError, match="another base model"):
        OculaPipeline.from_pretrained(
            pkg["pkg_dir"], base_model=pkg["base_dir"], device="cpu", runtime="reference"
        )


def test_observe_once_reuses_representation_with_zero_extra_vision_or_predictor_calls(
    tmp_path, tiny_stack, tiny_predictor
):
    _, reader = tiny_stack
    video = tmp_path / "clip.mp4"
    write_video(video, frames=20, size=64)  # 0.633s at 30fps -> 5 frames at 0.15s -> 3 pairs

    vit_calls = 0
    pred_calls = 0
    orig_tower = tiny_predictor.encoder.tower.forward
    orig_pred = tiny_predictor.predictor.forward

    def counted_tower(*args, **kwargs):
        nonlocal vit_calls
        vit_calls += 1
        return orig_tower(*args, **kwargs)

    def counted_pred(*args, **kwargs):
        nonlocal pred_calls
        pred_calls += 1
        return orig_pred(*args, **kwargs)

    tiny_predictor.encoder.tower.forward = counted_tower
    tiny_predictor.predictor.forward = counted_pred

    pipe = OculaPipeline(
        reader.model,
        reader.processor,
        tiny_predictor,
        runtime="auto",
        frames="0.15s@64",
        episode_frames=2,
    )
    assert pipe.runtime == "reference"
    rep = pipe.observe(video)
    assert isinstance(rep, VideoRepresentation)
    assert len(rep.observations) == 3 and len(rep.fixations) == 3
    assert all(isinstance(f, StepFixation) for f in rep.fixations)
    assert [f.reset for f in rep.fixations] == [True, False, True]
    assert all(o.embeds is not None and o.deepstack is not None for o in rep.observations)
    assert vit_calls == 3 and pred_calls == 2  # episode 0 has 2 steps, episode 1 is a singleton

    q1 = pipe.ask(rep, "What moves?", options=["A. ball", "B. box", "C. chair"])
    q2 = pipe.ask(rep, "What colour is it?", options=["red", "blue"])
    q3 = pipe.ask(rep, "Describe the scene briefly.", max_new_tokens=3)
    q4 = pipe(rep, "What moves?", options=["A. ball", "B. box", "C. chair"])

    assert vit_calls == 3 and pred_calls == 2  # zero extra visual or predictor calls
    assert isinstance(q1, GazeOutput) and q1.mode == "mcq" and q1.answer == q4.answer
    assert q1.option_logp_exact == q4.option_logp_exact
    assert q2.option_labels == ["A", "B"] and q2.options == ["A. red", "B. blue"]
    assert q3.mode == "open" and q3.token_ids is not None and len(q3.token_ids) <= 3

    with pytest.raises(ValueError, match="2 to 26"):
        pipe.ask(rep, "Invalid?", options=[])
    with pytest.raises(ValueError, match="2 to 26"):
        pipe.ask(rep, "Invalid?", options=["A. single"])


def test_fast_observation_cache_and_exception_restore(
    tmp_path, monkeypatch, tiny_predictor, tiny_stack, cpu_graphs
):
    from ocula.models import geometry

    _, reader = tiny_stack
    pipe = OculaPipeline(
        reader.model, reader.processor, tiny_predictor, frames="0.15s@64", episode_frames=2
    )
    pipe.runtime = "fast"  # The real scoped runtime with CPU eager predictor graphs.
    video = tmp_path / "fast.mp4"
    write_video(video, frames=20, size=64)
    originals = (geometry._flow, geometry.radial_layout, geometry.general_raster)
    with monkeypatch.context() as m:

        def fail(*args, **kwargs):
            assert not torch.is_grad_enabled()
            assert geometry._flow is not originals[0]
            raise RuntimeError("tower failure")

        m.setattr(tiny_predictor.encoder.tower, "forward", fail)
        with pytest.raises(RuntimeError, match="tower failure"):
            pipe.observe(video)
    assert originals == (geometry._flow, geometry.radial_layout, geometry.general_raster)
    with torch.inference_mode():
        rep = pipe.observe(video)
    assert originals == (geometry._flow, geometry.radial_layout, geometry.general_raster)
    assert all(t.device.type == "cpu" and t.dtype == torch.uint8 for t in rep.frames)
    assert all(o.deep is None and o.features is None for o in rep.observations)
    for obs in rep.observations:
        for tensor in (obs.embeds, *obs.deepstack):
            assert tensor.device.type == "cpu" and tensor.grad_fn is None
            assert not tensor.is_inference()
    first = pipe.ask(rep, "Which shape?", ["oval", "square"])
    pipe.ask(rep, "Describe it.", max_new_tokens=2)
    assert pipe.ask(rep, first.question, first.options).option_logp_exact == first.option_logp_exact
    with pytest.raises(ValueError, match="different Reader weights"):
        pipe.ask(replace(rep, reader_identity=("other", None)), first.question)


def test_overlapping_observations_restore_geometry_and_cuda_device(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event
    from types import SimpleNamespace

    from ocula.runtime import fast

    root_functions = pl.geometry.radial_layout, pl.geometry.general_raster
    device_stack = []

    @contextmanager
    def cuda_device(device):
        device_stack.append(device)
        try:
            yield
        finally:
            device_stack.pop()

    loop = SimpleNamespace(predictor=SimpleNamespace(device=torch.device("cuda:1")))

    @contextmanager
    def fast_runtime(loops):
        assert device_stack == [torch.device("cuda:1")] and loops == [loop]
        yield SimpleNamespace(
            policy=lambda original: original, sensor=SimpleNamespace(raster_plan=pl.raster_plan)
        )
        assert device_stack == [torch.device("cuda:1")]

    monkeypatch.setattr(torch.cuda, "device", cuda_device)
    monkeypatch.setattr(fast, "fast_runtime", fast_runtime)
    reached, entered = Event(), Event()

    def other_observation():
        reached.set()
        with pl._observation_policy(loop, "reference"):
            entered.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pl._observation_policy(loop, "fast"):
            future = pool.submit(other_observation)
            assert reached.wait(5) and not entered.wait(0.05)
        future.result(timeout=5)
    assert entered.is_set() and not device_stack
    assert root_functions == (pl.geometry.radial_layout, pl.geometry.general_raster)


def test_mcq_pipeline_matches_evaluate_bit_for_bit(tmp_path, tiny_stack, tiny_predictor):
    _, reader = tiny_stack
    tiny_predictor.initial_read = "centre_warp"
    video = tmp_path / "mcq.mp4"
    write_video(video, frames=20, size=64)

    question = "Which object appears in the video?"
    options = ["A. apple", "B. cup", "C. book", "D. phone"]
    pipe = OculaPipeline(
        reader.model,
        reader.processor,
        tiny_predictor,
        runtime="reference",
        frames="0.15s@64",
        episode_frames=2,
    )
    out = pipe(video, question=question, options=options)

    read_spec = "pair:0.15s@64:4096|ocula:0.26"
    reads = {read_spec: evaluate.parse_read(read_spec)}
    settings = evaluate.ReadSettings(tiny_predictor.encoder.sensor, "centre_warp", 2)
    loop = evaluate.Loop(
        tiny_predictor, 2, tiny_predictor.prior, initial_read="centre_warp", decode_mode="greedy"
    )
    encoders = {read_spec: (tiny_predictor.encoder, settings, loop, "ocula")}
    manifest_video = dict(
        bench="toy",
        video_id="mcq",
        media=str(video),
        records=[
            dict(
                question_uid="toy:mcq:0",
                question=question,
                options=options,
                answer="A",
                task_type="mcq",
                meta={},
            )
        ],
    )
    rep_reader = evaluate.ReportingReader(reader.model, reader.processor)
    with evaluate.memoize_geometry():
        row = evaluate.score_video(manifest_video, reads, rep_reader, encoders)[read_spec][0]

    assert out.answer == row["prediction"]
    assert out.option_labels == row["option_labels"]
    assert out.option_logp_exact == row["option_logp_exact"]
    assert out.visual_tokens == row["visual_tokens"]


def _full_visual_step_logits(
    reader: EmbeddedReader, observations, stamps, prompt: str, generated_so_far: list[int]
) -> torch.Tensor:
    """Reference uncached forward: recomputes full visual prefix + DeepStack + all text tokens."""
    prefix = reader.prefix(observations, stamps)
    text_ids = reader.suffix_ids(prompt) + list(generated_so_far)
    ids = prefix.ids + text_ids
    visual = torch.cat([prefix.visual, torch.zeros(len(text_ids), dtype=torch.bool)])
    positions = torch.cat(
        [prefix.positions, reader._text_positions(prefix.next_position, len(text_ids))], dim=1
    )
    embeds, deepstack = reader._embeddings(ids, visual, observations)
    hidden = reader._language(embeds, positions, visual, deepstack, cache=None, start=0)
    return reader.model.lm_head(hidden[-1]).float().detach().cpu()


def test_open_ended_cached_generation_matches_full_visual_recompute_and_eos(tiny_stack):
    encoder, reader = tiny_stack
    encoder.sensor = SensorConfig(pixels=4096, alpha=0.43, radius=0.1)
    clip_pairs = pairs(2, 128, 192, seed=5)
    observations = [
        encoder.encode(clip_pairs[0], torch.tensor([0.5, 0.5]), True),
        encoder.encode(clip_pairs[1], torch.tensor([0.3, 0.7]), True),
    ]
    stamps = [0.0, 0.6]
    assert len(observations[0].deepstack) == 3

    q1 = "What is happening in the foreground?"
    q2 = "Describe the background details."
    max_diff = 0.0
    first_ids = None

    for prompt in (q1, q2, q1):
        text, token_ids, cached_logits = reader.generate(
            observations, stamps, prompt, max_new_tokens=4, eos_token_id=[], return_logits=True
        )
        assert len(token_ids) == 4 and len(cached_logits) == 4
        if first_ids is None:
            first_ids = list(token_ids)
        elif prompt == q1:
            assert token_ids == first_ids
        ref_ids = []
        for step in range(4):
            ref_logits = _full_visual_step_logits(reader, observations, stamps, prompt, ref_ids)
            diff = float((cached_logits[step] - ref_logits).abs().max())
            max_diff = max(max_diff, diff)
            ref_tok = int(ref_logits.argmax())
            assert token_ids[step] == ref_tok
            ref_ids.append(ref_tok)
        assert text == reader.tokenizer.decode(ref_ids, skip_special_tokens=True)

    assert max_diff < 1e-5

    # EOS on the very first step stops immediately with empty token list and no decode step.
    first_step_token = first_ids[0]
    calls = 0
    orig_lang = reader._language

    def counted_lang(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_lang(*args, **kwargs)

    reader._language = counted_lang
    try:
        for eos_spec in (first_step_token, [999999, first_step_token]):
            calls = 0
            text, ids = reader.generate(
                observations, stamps, q1, max_new_tokens=4, eos_token_id=eos_spec
            )
            assert ids == [] and text == ""
            assert calls == 2  # prefix prefill + suffix prefill only, zero decode steps
        # EOS on step 2 stops after emitting 2 tokens.
        calls = 0
        text, ids = reader.generate(
            observations, stamps, q1, max_new_tokens=5, eos_token_id=first_ids[2]
        )
        assert ids == first_ids[:2]
        assert text == reader.tokenizer.decode(first_ids[:2], skip_special_tokens=True)
        assert calls == 4  # prefix + suffix + 2 single-token steps
    finally:
        reader._language = orig_lang

    # Invalid max_new_tokens rejected.
    for bad in (0, -2, True):
        with pytest.raises(ValueError, match="positive integer"):
            reader.generate(observations, stamps, q1, max_new_tokens=bad)

    # Exception mid-generation leaves reader and observations intact for subsequent questions.
    def boom(*_args, **_kwargs):
        raise RuntimeError("injected failure")

    reader._language = boom
    try:
        with pytest.raises(RuntimeError, match="injected failure"):
            reader.generate(observations, stamps, q2, max_new_tokens=2)
    finally:
        reader._language = orig_lang
    text_after, ids_after = reader.generate(
        observations, stamps, q1, max_new_tokens=4, eos_token_id=[]
    )
    assert ids_after == first_ids
    assert text_after == reader.tokenizer.decode(first_ids, skip_special_tokens=True)
