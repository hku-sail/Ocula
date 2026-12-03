"""ocula.models.qwen3 on a tiny real Qwen3-VL (fp32, CPU): the embedded reader (native parity,
cache, positions) and the base-weights digest."""

import weakref

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ocula.data.mcq import answer_token_ids
from ocula.models.geometry import SensorConfig, uniform_raster
from ocula.models.qwen3 import TIMESTAMP_HZ, VISION_BLOCK, FoveatedEncoder, weights_identity
from tests.fakes import PROMPT, frames

STAMPS = [0.0, 1.2, 2.45]


SECOND = "Is the ball on grass? A yes B no. Answer with the letter."


def pair(frame):
    """A frame read as a native pair of itself: the official model's repeated frame."""
    return torch.stack([frame, frame])


def official_answers(reader, clip, observations, stamps, queries):
    """The stock Qwen3-VL path on the uniform rasters: the processor's video inputs and one full
    model forward per query."""
    processor, model = reader.processor, reader.model
    views = [
        uniform_raster(f, o.layout).permute(1, 2, 0).numpy()
        for f, o in zip(clip, observations, strict=True)
    ]
    metadata = []
    for stamp in stamps:
        index = round(float(stamp) * TIMESTAMP_HZ)
        metadata.append(
            dict(total_num_frames=index + 1, fps=TIMESTAMP_HZ, frames_indices=[index, index])
        )
    results = []
    for prompt, target in queries:
        content = [{"type": "video"} for _ in views] + [{"type": "text", "text": prompt}]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text],
            videos=[np.stack([v, v]) for v in views],
            video_metadata=metadata,
            do_sample_frames=False,
            do_resize=False,
            return_tensors="pt",
        )
        with torch.no_grad():
            hidden = model.model(**inputs, use_cache=False).last_hidden_state[0]
        results.append(reader._head(hidden[-1], target))
    return results


def test_a_uniform_reading_is_the_official_model(tiny_stack, tiny_qwen):
    encoder, reader = tiny_stack
    model, processor = tiny_qwen
    clip = frames(3, 150, 260, seed=1)
    observations = [encoder.encode(pair(f), torch.tensor([0.5, 0.5]), False) for f in clip]
    ids = answer_token_ids(processor.tokenizer, tuple("ABCD"))
    queries = [(PROMPT, ids), (SECOND, ids[:2])]
    official = official_answers(reader, clip, observations, STAMPS, queries)
    for a, b in zip(official, reader.answer(observations, STAMPS, queries), strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
    # token ids and the four position axes are the processor's and get_rope_index's
    views = [
        np.zeros((o.layout.grid[0] * 32, o.layout.grid[1] * 32, 3), np.uint8) for o in observations
    ]
    content = [{"type": "video"} for _ in views] + [{"type": "text", "text": PROMPT}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    metadata = [
        dict(total_num_frames=round(s * 100) + 1, fps=100.0, frames_indices=[round(s * 100)] * 2)
        for s in STAMPS
    ]
    inputs = processor(
        text=[text],
        videos=[np.stack([v, v]) for v in views],
        video_metadata=metadata,
        do_sample_frames=False,
        do_resize=False,
        return_tensors="pt",
    )
    prefix, suffix = reader.prefix(observations, STAMPS), reader.suffix_ids(PROMPT)
    assert prefix.ids + suffix == inputs["input_ids"][0].tolist()
    expected, _ = model.model.get_rope_index(
        inputs["input_ids"],
        video_grid_thw=inputs["video_grid_thw"],
        attention_mask=inputs["attention_mask"],
    )
    positions = torch.cat(
        [prefix.positions, reader._text_positions(prefix.next_position, len(suffix))], 1
    )
    assert torch.equal(positions[1:], expected[:, 0].float()) and torch.equal(
        positions[0], positions[1]
    )


def test_cached_answers_equal_full_forwards_and_repeat_exactly(tiny_stack, tiny_qwen):
    encoder, reader = tiny_stack
    _, processor = tiny_qwen
    observations = [
        encoder.encode(pair(f), torch.tensor([0.3, 0.7]), k > 0)
        for k, f in enumerate(frames(3, 150, 260, seed=1))
    ]
    ids = answer_token_ids(processor.tokenizer, tuple("ABCD"))
    queries = [(PROMPT, ids), (SECOND, ids[:2])]
    cached = reader.answer(observations, STAMPS, queries)
    with torch.no_grad():
        full = [
            reader.option_logits(observations, STAMPS, prompt, target) for prompt, target in queries
        ]
    for a, b in zip(cached, full, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
    for a, b in zip(cached, reader.answer(observations, STAMPS, queries), strict=True):
        assert torch.equal(a, b)
    assert cached[0].shape == (4,) and cached[1].shape == (2,)


def test_foveated_tokens_sit_at_their_source_centres_on_the_reads_grid(tiny_stack):
    encoder, reader = tiny_stack
    clip = frames(2, 150, 260, seed=1)
    for pixels in (16384, 4096):
        encoder.sensor = SensorConfig(pixels=pixels)
        observations = [
            encoder.encode(pair(f), torch.tensor([0.3, 0.7]), k > 0) for k, f in enumerate(clip)
        ]
        prefix = reader.prefix(observations, STAMPS[:2])
        visual = prefix.visual.nonzero().flatten()
        cursor_steps, start = [], 0
        for observation in observations:
            span = visual[start : start + observation.tokens]
            base = prefix.positions[1, span[0]]
            rows, cols = observation.layout.grid
            centres = torch.from_numpy(observation.layout.token_centres()).float()
            torch.testing.assert_close(prefix.positions[2, span], base + rows * centres[:, 1] - 0.5)
            torch.testing.assert_close(prefix.positions[3, span], base + cols * centres[:, 0] - 0.5)
            assert torch.all(prefix.positions[1, span] == base)
            cursor_steps.append(float(prefix.positions[1, span[-1] + 1] - base))  # the vision_end
            start += observation.tokens
        assert cursor_steps == [max(observations[0].layout.grid)] * 2
        assert torch.equal(prefix.positions[0], prefix.positions[1])
    assert not torch.equal(prefix.positions[2], prefix.positions[2].round())  # fractional rows


def test_the_explicit_mask_and_deepstack_are_both_needed(tiny_stack, tiny_qwen):
    encoder, reader = tiny_stack
    model, processor = tiny_qwen
    observations = [
        encoder.encode(pair(f), torch.tensor([0.3, 0.7]), k > 0)
        for k, f in enumerate(frames(3, 150, 260, seed=1))
    ]
    ids = answer_token_ids(processor.tokenizer, tuple("ABCD"))
    prefix = reader.prefix(observations, STAMPS)
    tokens = prefix.ids + reader.suffix_ids(PROMPT)
    visual = torch.cat(
        [prefix.visual, torch.zeros(len(tokens) - len(prefix.ids), dtype=torch.bool)]
    )
    positions = torch.cat(
        [
            prefix.positions,
            reader._text_positions(prefix.next_position, len(tokens) - len(prefix.ids)),
        ],
        1,
    )
    embeds, deepstack = reader._embeddings(tokens, visual, observations)
    with torch.no_grad():
        full = reader._head(reader._language(embeds, positions, visual, deepstack)[-1], ids)
        unmasked = model.model.language_model(  # as in training: no mask and no cache
            inputs_embeds=embeds[None],
            position_ids=positions[:, None],
            visual_pos_masks=visual[None],
            deepstack_visual_embeds=deepstack,
            use_cache=False,
        ).last_hidden_state[0, -1]
        flat = reader._head(reader._language(embeds, positions, None, None)[-1], ids)
    torch.testing.assert_close(
        full, reader.option_logits(observations, STAMPS, PROMPT, ids), atol=1e-6, rtol=0
    )
    assert (
        reader._head(unmasked, ids) - full
    ).abs().max() > 1e-4  # repeated positions read as packing
    assert (flat - full).abs().max() > 1e-4  # DeepStack carries information


def test_option_logits_backpropagate_into_the_tower_and_count_the_input(tiny_stack, tiny_qwen):
    encoder, reader = tiny_stack
    model, processor = tiny_qwen
    model.requires_grad_(False)
    first = model.model.visual.blocks[0].attn.qkv.weight.requires_grad_()
    clip = frames(2, 150, 260, seed=1)
    layouts = [
        encoder.layout(f.shape[-2:], torch.tensor([0.3, 0.7]), k > 0) for k, f in enumerate(clip)
    ]
    observations = encoder.encode_frames(
        [pair(f) for f in clip], layouts, [torch.tensor([0.3, 0.7])] * 2, taps=False
    )
    ids = answer_token_ids(processor.tokenizer, tuple("ABCD"))
    logits, stats = reader.option_logits(observations, STAMPS[:2], PROMPT, ids, return_stats=True)
    F.cross_entropy(logits[None], torch.tensor([2])).backward()
    assert torch.count_nonzero(first.grad) > 0
    assert stats["visual_tokens"] == sum(lay.tokens for lay in layouts)
    assert stats["prefix_tokens"] == len(reader.prefix(observations, STAMPS[:2]).ids) + len(
        reader.suffix_ids(PROMPT)
    )
    assert stats["fovea_frames"] == 1 and stats["vit_patches"] == 4 * stats["visual_tokens"]


def test_the_predictor_sees_the_true_layout_of_a_foveated_read(tiny_stack):
    encoder, _ = tiny_stack
    clip = frames(1, 240, 320, seed=1)
    fixation = torch.tensor([0.3, 0.6])
    observation = encoder.encode(pair(clip[0]), fixation, True)
    read = observation.layout
    assert read.fovea and torch.equal(observation.fixation, fixation)
    np.testing.assert_allclose(observation.xy.numpy(), read.token_centres(), atol=1e-6)
    np.testing.assert_allclose(observation.extent.numpy(), read.token_extents(), atol=1e-6)
    assert observation.features.shape == (read.tokens, 2 * 32)


def test_loading_qwen3_resets_the_pyav_log_level(monkeypatch):
    import av.logging
    import transformers

    from ocula.models.qwen3 import load_qwen3

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *_: "processor")
    monkeypatch.setattr(
        transformers.Qwen3VLForConditionalGeneration,
        "from_pretrained",
        lambda *_, **__: torch.nn.Linear(1, 1),
    )
    before = av.logging.get_level()
    try:
        av.logging.set_level(av.logging.INFO)
        load_qwen3("weights", "cpu")
        assert av.logging.get_level() is None
    finally:
        av.logging.set_level(before)


@pytest.fixture
def weights(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"example model bytes")
    (weights / "config.json").write_text('{"architecture":"example"}')
    (weights / "tokenizer.json").write_text('{"vocab":{}}')
    return weights


@pytest.mark.parametrize("change", ["overwrite", "add", "processor"])
def test_the_digest_follows_every_weight_and_processor_file(weights, change):
    original = weights_identity(weights)
    assert weights_identity(weights) == original
    if change == "overwrite":
        (weights / "model.safetensors").write_bytes(b"changed model bytes")
    elif change == "add":
        (weights / "model-2.safetensors").write_bytes(b"new shard")
    else:
        (weights / "tokenizer.json").write_text('{"vocab":{"new":1}}')
    assert weights_identity(weights) != original


def test_other_ranks_receive_rank_zero_digest(weights, monkeypatch):
    def broadcast(values, src):
        assert values == [None] and src == 0
        values[0] = "rank-0 digest"

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)
    assert weights_identity(weights / "missing") == "rank-0 digest"


def test_a_single_tap_keeps_reader_outputs_and_geometry(tiny_stack, monkeypatch):
    baseline, _ = tiny_stack
    encoder = FoveatedEncoder(
        baseline.model, baseline.tower, baseline.sensor, weights_id="tiny", tap_blocks=(1,)
    )
    captured = []
    original = encoder.tower.forward

    def forward(*args, **kwargs):
        captured.append(kwargs["taps"])
        return original(*args, **kwargs)

    monkeypatch.setattr(encoder.tower, "forward", forward)
    frame, gaze = torch.stack(frames(2)), torch.tensor([0.3, 0.6])
    reference = baseline.encode(frame, gaze, True)
    observation = encoder.encode(frame, gaze, True)
    assert captured[-1] == (1,)
    assert observation.features.shape == (observation.tokens, 32)
    assert observation.deep.shape == (observation.tokens, 4, 32)
    torch.testing.assert_close(observation.deep, reference.deep[..., 32:])
    torch.testing.assert_close(observation.features, observation.deep.mean(1))
    torch.testing.assert_close(observation.embeds, reference.embeds)
    assert len(observation.deepstack) == len(reference.deepstack)
    for actual, expected in zip(observation.deepstack, reference.deepstack, strict=True):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(observation.xy, reference.xy)
    torch.testing.assert_close(observation.extent, reference.extent)
    assert encoder.identity()["tap_blocks"] == [1]


def test_literal_vision_markup_is_preserved_in_the_chat_suffix(tiny_stack):
    _, reader = tiny_stack
    prompt = f"Explain {VISION_BLOCK} 中的符号 & <tag>."
    header = reader._template(1, "").partition(VISION_BLOCK)[0] + VISION_BLOCK
    expected = reader._template(1, prompt).removeprefix(header)
    assert prompt in expected
    assert reader.suffix_ids(prompt) == reader.tokenizer.encode(expected, add_special_tokens=False)


def test_generation_uses_the_configured_eos_with_an_empty_prompt(tiny_stack, monkeypatch):
    encoder, reader = tiny_stack
    obs = [encoder.encode(pair(frames(1)[0]), torch.tensor([0.3, 0.6]), True)]
    _, [first] = reader.generate(obs, [0.0], "", max_new_tokens=1, eos_token_id=[])
    monkeypatch.setattr(reader.model.config, "eos_token_id", first, raising=False)
    for stop, expected in [(None, [first]), (first, []), ([0, first], [])]:
        monkeypatch.setattr(reader.model.generation_config, "eos_token_id", stop)
        text, ids = reader.generate(obs, [0.0], "", max_new_tokens=1)
        assert ids == expected
        assert text == reader.tokenizer.decode(expected, skip_special_tokens=True)


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
def test_bfloat16_cached_decode_matches_full_forward_and_isolates_questions(tiny_stack, attention):
    encoder, reader = tiny_stack
    model = reader.model
    language = model.model.language_model
    model.set_attn_implementation(attention)
    obs = [encoder.encode(pair(frames(1)[0]), torch.tensor([0.3, 0.6]), True)]
    tensors = [v for v in vars(obs[0]).values() if torch.is_tensor(v)] + list(obs[0].deepstack)
    snapshots = [v.clone() for v in tensors]
    model.bfloat16()
    rope = torch.tensor([[139]])
    model.model.rope_deltas = rope
    prompt, stamps = "Describe the view.", [0.0]
    prefix = reader.prefix(obs, stamps)
    suffix = reader.suffix_ids(prompt)
    physical, logical = len(prefix.ids), prefix.next_position
    assert physical != logical
    calls = []
    prefill_buffers = []

    def trace(module, args, kw):
        assert not torch.is_grad_enabled()
        cache = kw["past_key_values"]
        start = cache.get_seq_length()
        n = kw["inputs_embeds"].shape[1]
        assert kw["inputs_embeds"].dtype == torch.bfloat16
        assert kw["attention_mask"].tolist() == [[1] * (start + n)]
        assert kw["cache_position"].tolist() == list(range(start, start + n))
        if start:
            assert all(ref() is None for ref in prefill_buffers)
            assert kw["visual_pos_masks"] is kw["deepstack_visual_embeds"] is None
            positions = torch.arange(logical + start - physical, logical + start - physical + n)
            assert torch.equal(kw["position_ids"], positions.expand(4, 1, -1))
        else:
            assert torch.equal(kw["position_ids"], prefix.positions[:, None])
            assert torch.equal(kw["visual_pos_masks"], prefix.visual[None])
            prefill_buffers[:] = [weakref.ref(t) for t in kw["deepstack_visual_embeds"]]
            assert len(kw["deepstack_visual_embeds"]) == len(obs[0].deepstack)
            assert all(t.dtype == torch.bfloat16 for t in kw["deepstack_visual_embeds"])
        calls.append((cache, n))

    query = [(PROMPT, answer_token_ids(reader.tokenizer, tuple("AB")))]
    with language.register_forward_pre_hook(trace, with_kwargs=True):
        before = reader.answer(obs, stamps, query)[0]
        _, generated, logits = reader.generate(
            obs, stamps, prompt, max_new_tokens=3, eos_token_id=[], return_logits=True
        )
        after = reader.answer(obs, stamps, query)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_amp = reader.answer(obs, stamps, query)[0]
    assert before.dtype == under_amp.dtype == torch.float32
    assert torch.equal(before, under_amp)
    assert torch.equal(before, after) and before.grad_fn is after.grad_fn is None
    assert len({id(cache) for cache, _ in calls}) == 3
    assert len({id(cache) for cache, _ in calls[2:-2]}) == 1
    assert [n for _, n in calls[2:-2]] == [physical, len(suffix), 1, 1]
    assert model.model.rope_deltas is rope and rope.item() == 139
    assert all(torch.equal(v, old) for v, old in zip(tensors, snapshots, strict=True))

    with torch.no_grad():
        for step, cached in enumerate(logits):
            text = suffix + generated[:step]
            ids = prefix.ids + text
            visual = torch.cat((prefix.visual, torch.zeros(len(text), dtype=torch.bool)))
            embeds = language.embed_tokens(torch.tensor(ids))
            embeds[visual] = obs[0].embeds.to(embeds)
            positions = torch.arange(logical, logical + len(text)).expand(4, -1)
            hidden = language(
                inputs_embeds=embeds[None],
                position_ids=torch.cat((prefix.positions, positions), dim=1)[:, None],
                attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                visual_pos_masks=visual[None],
                deepstack_visual_embeds=[t.to(embeds) for t in obs[0].deepstack],
                use_cache=False,
            ).last_hidden_state[0, -1]
            full = model.lm_head(hidden).float()
            assert cached.grad_fn is None and cached.dtype == torch.float32
            torch.testing.assert_close(cached, full, rtol=0, atol=0.005)
            assert generated[step] == int(full.argmax())
