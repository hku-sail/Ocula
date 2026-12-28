"""OculaPipeline checkpoint loading, question-independent observation reuse, exact MCQ parity
with scripts/evaluate.py, and cached open-ended generation parity with full visual recomputation."""

from __future__ import annotations

import json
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
from ocula.visualize import export_comparison
from scripts import evaluate
from tests.fakes import pairs, write_video


def _make_base_dir(root: Path, files: tuple[str, ...], tag: str, config) -> Path:
    """Stand-in base files tagged by `tag`, with the tiny model's real config.json."""
    root.mkdir(parents=True, exist_ok=True)
    for name in files:
        (root / name).write_text(f"{tag}:{name}\n", encoding="utf-8")
    config.to_json_file(root / "config.json")
    return root


def _make_tiny_package(
    tmp_path: Path,
    tiny_qwen,
    *,
    tag: str,
    base_files: tuple[str, ...] = ("model.safetensors",),
    override_lora_base_id: str | None = None,
    processor_dir: Path | None = None,
):
    model, _processor = tiny_qwen
    base_dir = _make_base_dir(tmp_path / f"base_{tag}", base_files, tag, model.config)
    if processor_dir is not None:
        from tests.conftest import PROCESSOR_FILES

        for name in PROCESSOR_FILES:
            if name != "config.json":  # the tiny model's own config stays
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
    )


def _narrow_base(root: Path, width: int = 24) -> Path:
    """A base whose vision tower is too narrow for the tiny predictor, as the 4B base (1024 wide)
    is for the 8B predictor (2 taps of 1152)."""
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"vision_config": {"hidden_size": width}}))
    return root


def _tiny_loader(tiny_qwen, loaded: list[Path]):
    """A load_qwen3 stand-in that records the base directory it is given."""
    from transformers import Qwen3VLForConditionalGeneration

    def load(weights, device):
        loaded.append(Path(weights))
        model = Qwen3VLForConditionalGeneration(tiny_qwen[0].config).float().eval()
        return model, tiny_qwen[1]

    return load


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


def test_from_pretrained_without_cuda_fails_before_any_download(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pl, "_snapshot_download", lambda **_: pytest.fail("must not download"))
    with pytest.raises(RuntimeError, match="CUDA"):
        OculaPipeline.from_pretrained("8B")
    with pytest.raises(RuntimeError, match="CUDA"):
        OculaPipeline.from_pretrained("4B", device=torch.device("cuda"), runtime="fast")


def test_from_pretrained_loads_official_releases_and_rejects_mismatches(
    tmp_path, tiny_qwen, monkeypatch
):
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
    narrow = _narrow_base(tmp_path / "narrow")
    monkeypatch.setattr(pl, "_snapshot_download", lambda **_: pytest.fail("must not download"))
    monkeypatch.setattr(pl, "load_qwen3", lambda *_: pytest.fail("must not load a base"))

    renamed = tmp_path / "renamed"
    renamed.mkdir()
    (renamed / "vision_lora.pt").symlink_to(pkg_4b["lora_path"])
    (renamed / "step0010000.pt").symlink_to(pkg_4b["pred_path"])
    with pytest.raises(FileNotFoundError, match=r"predictor\.pt"):
        OculaPipeline.from_pretrained(renamed, device="cpu")

    # Mix-and-match (8B LoRA + 4B Predictor) fails on the checkpoints' own records.
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "vision_lora.pt").write_bytes(pkg_8b["lora_path"].read_bytes())
    (mixed_dir / "predictor.pt").write_bytes(pkg_4b["pred_path"].read_bytes())
    with pytest.raises(ValueError, match="another vision adapter"):
        OculaPipeline.from_pretrained(mixed_dir, base_model=pkg_4b["base_dir"], device="cpu")

    # A base whose vision tower cannot feed the predictor fails on its config alone.
    with pytest.raises(ValueError, match="24-wide vision tower"):
        OculaPipeline.from_pretrained(pkg_8b["pkg_dir"], base_model=narrow, device="cpu")
    with pytest.raises(ValueError, match="unknown Ocula release"):
        OculaPipeline.from_pretrained("Ocula-ASP/Ocula-Unknown", device="cpu")
    # CPU + runtime='fast' fails before any download or weight load.
    with pytest.raises(ValueError, match="requires CUDA"):
        OculaPipeline.from_pretrained(pkg_8b["pkg_dir"], device="cpu", runtime="fast")

    # Hub releases: the release files, then the base's config alone, then its pinned files.
    hub = {spec_8b.repo_id: pkg_8b["pkg_dir"], spec_4b.repo_id: pkg_4b["pkg_dir"]}
    bases = {spec_4b.base_model: pkg_4b["base_dir"]}
    downloads, loaded = [], []

    def fake_download(**kwargs):
        downloads.append(kwargs)
        return str({**hub, **bases}[kwargs["repo_id"]])

    monkeypatch.setattr(pl, "_snapshot_download", fake_download)
    monkeypatch.setattr(pl, "load_qwen3", _tiny_loader(tiny_qwen, loaded))
    pipe = OculaPipeline.from_pretrained(
        "Ocula-ASP/Ocula-Qwen3-VL-4B", device="cpu", runtime="reference"
    )
    assert pipe.runtime == "reference"
    assert loaded == [pkg_4b["base_dir"]]  # the snapshot itself, never hashed or copied
    assert pipe.reader_identity == (pkg_4b["base_id"], pkg_4b["lora_sha"])
    assert [d["repo_id"] for d in downloads] == [spec_4b.repo_id, *[spec_4b.base_model] * 2]
    assert downloads[0]["allow_patterns"] == ["vision_lora.pt", "predictor.pt", "config.json"]
    assert downloads[1]["allow_patterns"] == ["config.json"]
    assert {downloads[1]["revision"], downloads[2]["revision"]} == {spec_4b.base_revision}
    assert tuple(downloads[2]["allow_patterns"]) == spec_4b.base_files
    assert len(downloads[2]["allow_patterns"]) == 12

    # The 8B release over a too-narrow base stops before the base's weights are fetched.
    bases[spec_4b.base_model] = narrow
    downloads.clear()
    with pytest.raises(ValueError, match="24-wide vision tower"):
        OculaPipeline.from_pretrained("8B", base_model=spec_4b.base_model, device="cpu")
    assert [d["allow_patterns"] for d in downloads[1:]] == [["config.json"]]
    assert downloads[1]["revision"] == spec_4b.base_revision
    assert loaded == [pkg_4b["base_dir"]]

    # Shorthand "8B" and "4B" aliases resolve to the canonical Ocula-ASP/* Hub IDs.
    assert pl.resolve_release("8B") == (spec_8b, pkg_8b["pkg_dir"])
    assert pl.resolve_release("4b") == (spec_4b, pkg_4b["pkg_dir"])


@pytest.mark.parametrize("repo_id", list(pl.OFFICIAL_RELEASES))
def test_offline_from_pretrained_uses_custom_hub_cache(tmp_path, tiny_qwen, monkeypatch, repo_id):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import OfflineModeIsEnabled
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from ocula.models import lora, qwen3
    from tests.conftest import PROCESSOR

    def offline(*args, **kwargs):
        raise OfflineModeIsEnabled("offline test")

    monkeypatch.setattr(HfApi, "repo_info", offline)
    spec = pl.OFFICIAL_RELEASES[repo_id]
    package = _make_tiny_package(
        tmp_path, tiny_qwen, tag="offline", base_files=spec.base_files, processor_dir=PROCESSOR
    )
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
    loaded, hashed = [], []

    def load_tiny(weights, device):
        loaded.append(Path(weights))
        return Qwen3VLForConditionalGeneration(tiny_qwen[0].config), AutoProcessor.from_pretrained(
            weights, local_files_only=True
        )

    for module in (pl, lora, qwen3):

        def recording(path, _hash=module.file_hash):
            hashed.append(Path(path).name)
            return _hash(path)

        monkeypatch.setattr(module, "file_hash", recording)
    monkeypatch.setattr(pl, "load_qwen3", load_tiny)
    # Single-video loads may run on only one rank or use distinct per-rank local caches.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: pytest.fail("collective identity"))
    with torch.inference_mode():
        pipe = OculaPipeline.from_pretrained(repo_id, cache_dir=cache, device="cpu")
    assert all(not p.is_inference() for p in pipe.loop.predictor.parameters())
    assert pipe.runtime == "reference"
    # The cached base snapshot is loaded as it is; only the small adapter is ever hashed.
    assert loaded[0].resolve() == package["base_dir"].resolve()
    assert set(hashed) == {"vision_lora.pt"}
    assert pipe.reader.suffix_ids("What moves?")
    local_pipe = OculaPipeline.from_pretrained(
        repo_id, cache_dir=cache, base_model=package["base_dir"], device="cpu"
    )
    assert loaded[1] == package["base_dir"]
    assert local_pipe.reader.suffix_ids("What moves?") == pipe.reader.suffix_ids("What moves?")


def test_from_pretrained_loads_a_custom_local_checkpoint(tmp_path, tiny_qwen, monkeypatch):
    package = _make_tiny_package(tmp_path, tiny_qwen, tag="custom")
    run, base = package["pkg_dir"], package["base_dir"]
    loaded = []
    monkeypatch.setattr(pl, "_snapshot_download", lambda **_: pytest.fail("must not download"))
    monkeypatch.setattr(pl, "load_qwen3", _tiny_loader(tiny_qwen, loaded))

    # A training run's output: no config.json, and a predictor width no official base gives.
    with pytest.raises(ValueError, match=r"pass base_model="):
        OculaPipeline.from_pretrained(run, device="cpu")
    assert not loaded
    pipe = OculaPipeline.from_pretrained(run, base_model=base, device="cpu")
    assert pipe.reader_identity == (package["base_id"], package["lora_sha"])
    video = tmp_path / "clip.mp4"
    write_video(video, frames=20, size=64)
    out = pipe(video, "What moves?", options=["A. ball", "B. box"])
    assert out.answer in ("A", "B") and out.fixations
    (run / "config.json").write_text(json.dumps({"base_model": str(base)}))
    OculaPipeline.from_pretrained(run, device="cpu")
    assert loaded == [base, base]

    # A Hub base named by config.json: official bases default to their pinned revision, others
    # to the given revision with every file transformers reads.
    spec_4b = pl.OFFICIAL_RELEASES["Ocula-ASP/Ocula-Qwen3-VL-4B"]
    downloads = []

    def fake_download(**kwargs):
        downloads.append(kwargs)
        return str(base)

    monkeypatch.setattr(pl, "_snapshot_download", fake_download)
    for manifest, revision, files in (
        (dict(base_model=spec_4b.base_model), spec_4b.base_revision, list(spec_4b.base_files)),
        (dict(base_model="lab/qwen3-vl-tuned", base_revision="v2"), "v2", list(pl._BASE_PATTERNS)),
    ):
        downloads.clear()
        (run / "config.json").write_text(json.dumps(manifest))
        OculaPipeline.from_pretrained(run, device="cpu")
        assert [(d["repo_id"], d["revision"]) for d in downloads] == [
            (manifest["base_model"], revision)
        ] * 2
        assert downloads[1]["allow_patterns"] == files

    # Without base_model or config.json, an official predictor width names its official base.
    (run / "config.json").unlink()
    for width, spec in ((2304, "Ocula-ASP/Ocula-Qwen3-VL-8B"), (2048, spec_4b.repo_id)):
        contract = dict(predictor=dict(feature_dim=width), encoder={})
        base_model = pl.OFFICIAL_RELEASES[spec].base_model
        assert pl._base_source(None, run, contract, None, None) == (base_model, None)


def test_from_pretrained_rejects_an_adapter_trained_on_another_base(
    tmp_path, tiny_qwen, monkeypatch
):
    pkg = _make_tiny_package(tmp_path, tiny_qwen, tag="bad_meta", override_lora_base_id="0" * 64)
    monkeypatch.setattr(pl, "load_qwen3", lambda *_: pytest.fail("must not load a base"))
    with pytest.raises(ValueError, match="different base models"):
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


def test_observe_without_frames_answers_identically_and_refuses_to_visualize(
    tmp_path, tiny_stack, tiny_predictor
):
    _, reader = tiny_stack
    video = tmp_path / "clip.mp4"
    write_video(video, frames=20, size=64)
    pipe = OculaPipeline(
        reader.model, reader.processor, tiny_predictor, frames="0.15s@64", episode_frames=2
    )
    full = pipe.observe(video)
    lean = pipe.observe(video, keep_frames=False)
    assert len(full.frames) == len(full.observations) == 3 and lean.frames == []
    assert lean.fixations == full.fixations and lean.visual_tokens == full.visual_tokens
    options = ["A. ball", "B. box"]
    lean_out = pipe.ask(lean, "What moves?", options)
    assert lean_out.option_logp_exact == pipe.ask(full, "What moves?", options).option_logp_exact
    for source in (lean, lean_out):
        with pytest.raises(ValueError, match=r"observe\(\.\.\., keep_frames=True\)"):
            export_comparison(source)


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


@pytest.mark.parametrize(
    ("unit", "pair"),
    [
        ("repeated_single_frame_v1", "copy_first"),
        ("repeated_single_frame_v1", "native"),
        ("native_pair_shared_gaze_mean_difference_v1", "copy_first"),
    ],
)
def test_video_rejects_robot_pair(tmp_path, tiny_qwen, monkeypatch, unit, pair):
    package = _make_tiny_package(tmp_path, tiny_qwen, tag="robot")
    path = package["pred_path"]
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["contract"]["encoder"].update(observation_unit=unit, pair_input=pair)
    atomic_save(checkpoint, path)
    monkeypatch.setattr(pl, "load_qwen3", _tiny_loader(tiny_qwen, []))
    with pytest.raises(ValueError, match="native frame pairs"):
        OculaPipeline.from_pretrained(
            package["pkg_dir"], base_model=package["base_dir"], device="cpu"
        )
