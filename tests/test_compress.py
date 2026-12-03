"""Encode-then-compress reads on the tiny Qwen3-VL: identity, one map for every stream, positions."""

import numpy as np
import pytest
import torch

from ocula.data.mcq import answer_token_ids
from ocula.models.compress import Compression, compress, divprune_indices, encoded_layout, groups
from ocula.models.geometry import token_grid
from ocula.models.qwen3 import Observation
from tests.fakes import PROMPT, pairs

STAMPS = [0.0, 0.6, 1.2]
CENTRE = torch.tensor([0.5, 0.5])


def dense(encoder, clip, factor):
    layouts = [encoded_layout(tuple(f.shape[-2:]), 16384, factor) for f in clip]
    return encoder.encode_frames(clip, layouts, [CENTRE] * len(clip), taps=False)


def kept_rows(out, full):
    """Each kept token's row in the full observation, found by its source centre."""
    centres = full.layout.token_centres()
    return [
        int(np.flatnonzero((np.abs(centres - c) < 1e-9).all(1))[0])
        for c in out.layout.token_centres()
    ]


def test_parse_and_name():
    assert Compression.parse("x2") == Compression(2)
    assert Compression.parse("x4.pool2") == Compression(4, "pool", 2)
    spec = Compression.parse("x4.rand6.25")  # a decimal share round-trips
    assert spec == Compression(4, "rand", 6.25) and str(spec) == "x4.rand6.25"
    for name in ("x2.divprune25", "x2.evs50"):
        assert str(Compression.parse(name)) == name
    bad = (
        "x0",
        "x2.pool3",
        "x2.pool1",
        "x2.pool2.5",
        "x2.rand0",
        "x2.evs101",
        "x2.top25",
        "2.pool2",
    )
    for spec in bad:
        with pytest.raises(ValueError):
            Compression.parse(spec)


def test_the_encoded_grid_nests_the_reads_own():
    layout = encoded_layout((150, 260), 16384, 2)
    rows, cols = token_grid((150, 260), 16384)
    assert layout.grid == (2 * rows, 2 * cols) and not layout.fovea
    assert np.allclose(layout.xs, np.linspace(0, 260, 4 * cols + 1))


def test_keeping_every_token_is_the_plain_read(tiny_stack, tiny_qwen):
    encoder, reader = tiny_stack
    _, processor = tiny_qwen
    clip = pairs(3, 150, 260, seed=1)
    plain = [encoder.encode(f, CENTRE, False) for f in clip]
    ids = answer_token_ids(processor.tokenizer, tuple("ABCD"))
    queries = [(PROMPT, ids), ("Is the ball red? A yes B no.", ids[:2])]
    expected = reader.answer(plain, STAMPS, queries)
    for spec in ("x1", "x1.rand100", "x1.evs100"):
        out, receipt = compress(
            dense(encoder, clip, 1), Compression.parse(spec), key=("b", "v"), numbers=[0, 1, 2]
        )
        assert receipt["reader_tokens"] == receipt["encoded_tokens"] == [o.tokens for o in plain]
        a, b = reader.prefix(out, STAMPS), reader.prefix(plain, STAMPS)
        assert a.ids == b.ids and torch.equal(a.positions, b.positions)
        for x, y in zip(reader.answer(out, STAMPS, queries), expected, strict=True):
            assert torch.equal(x, y)


def test_pooling_averages_every_stream_with_one_map_and_places_the_groups(tiny_stack):
    encoder, reader = tiny_stack
    clip = pairs(3, 150, 260, seed=1)
    full = dense(encoder, clip, 2)
    members = groups(full[0].layout.grid, 2)
    centred, receipt = compress(full, Compression.parse("x2.pool2"))
    assert receipt["positions"] == "group_centre_encoded_grid"
    assert receipt["reader_tokens"] == [15] * 3
    for o, d in zip(centred, full, strict=True):
        torch.testing.assert_close(o.embeds, d.embeds[members].mean(1))
        for x, y in zip(o.deepstack, d.deepstack, strict=True):
            torch.testing.assert_close(x, y[members].mean(1))
    # the groups' centres on the encoded grid, the encoded block's cursor step
    prefix, encoded = reader.prefix(centred, STAMPS), reader.prefix(full, STAMPS)
    span = prefix.visual.nonzero().flatten()[:15]
    cursor = prefix.positions[1, span]
    rows, cols = np.divmod(np.arange(15), 5)
    assert torch.equal(prefix.positions[2, span] - cursor, torch.tensor(2.0 * rows + 0.5).float())
    assert torch.equal(prefix.positions[3, span] - cursor, torch.tensor(2.0 * cols + 0.5).float())
    assert prefix.next_position == encoded.next_position


@pytest.mark.parametrize("spec", ["x2.medoid2", "x2.rand25", "x2.evs50", "x2.evs25"])
def test_selections_keep_real_tokens_at_their_encoded_positions(tiny_stack, tiny_qwen, spec):
    encoder, reader = tiny_stack
    _, processor = tiny_qwen
    full = dense(encoder, pairs(3, 150, 260, seed=1), 2)
    out, receipt = compress(full, Compression.parse(spec), key=("b", "v"), numbers=[0, 9, 18])
    whole, kept = reader.prefix(full, STAMPS), reader.prefix(out, STAMPS)
    starts = [0, *np.cumsum([o.tokens for o in full])[:-1]]
    kept_positions = []
    for o, d, start in zip(out, full, starts, strict=True):
        rows = kept_rows(o, d)
        assert rows == sorted(rows)
        assert torch.equal(o.embeds, d.embeds[rows])
        for x, y in zip(o.deepstack, d.deepstack, strict=True):
            assert torch.equal(x, y[rows])
        kept_positions.append(whole.positions[:, whole.visual][:, [start + r for r in rows]])
    assert torch.equal(kept.positions[:, kept.visual], torch.cat(kept_positions, 1))
    assert kept.next_position == whole.next_position
    if spec == "x2.medoid2":
        members = groups(full[0].layout.grid, 2)
        tokens = full[0].embeds[members]
        cosine = torch.nn.functional.cosine_similarity(tokens, tokens.mean(1, keepdim=True), dim=-1)
        assert kept_rows(out[0], full[0]) == sorted(
            members[torch.arange(15), cosine.argmax(1)].tolist()
        )
    if spec == "x2.rand25":
        assert receipt["reader_tokens"] == [15] * 3
        again, _ = compress(full, Compression.parse(spec), key=("b", "v"), numbers=[0, 9, 18])
        assert all(torch.equal(a.embeds, b.embeds) for a, b in zip(again, out, strict=True))
    if spec == "x2.evs50":
        assert receipt["reader_tokens"][0] == 60 and sum(receipt["reader_tokens"]) == 90
        assert receipt["anchor_within_budget"]
    if spec == "x2.evs25":  # the anchor alone is over budget: later frames read empty
        assert receipt["reader_tokens"] == [60, 0, 0] and not receipt["anchor_within_budget"]
    ids = answer_token_ids(processor.tokenizer, tuple("ABCD"))
    assert len(reader.answer(out, STAMPS, [(PROMPT, ids)])[0]) == 4


def greedy_max_min(features, keep):
    """DivPrune by its definition: first the token farthest (cosine) from its nearest neighbour,
    then repeatedly the token farthest from every token already kept; first index on ties."""
    unit = torch.nn.functional.normalize(features.double(), dim=1)
    distance = (1 - unit @ unit.T).tolist()
    count = len(distance)
    nearest = [min(distance[i][j] for i in range(count) if i != j) for j in range(count)]
    kept = [max(range(count), key=nearest.__getitem__)]
    while len(kept) < keep:
        rest = [j for j in range(count) if j not in kept]
        kept.append(max(rest, key=lambda j: min(distance[i][j] for i in kept)))
    return sorted(kept)


def toy_observation(generator):
    layout = encoded_layout((96, 128), 96 * 128, 1)  # 3 x 4 tokens
    return Observation(
        features=None,
        deep=None,
        xy=torch.from_numpy(layout.token_centres()).float(),
        extent=torch.from_numpy(layout.token_extents()).float(),
        fixation=CENTRE,
        layout=layout,
        embeds=torch.randn(layout.tokens, 8, generator=generator),
        deepstack=(torch.randn(layout.tokens, 8, generator=generator),),
    )


def test_divprune_is_the_deterministic_greedy_max_min_cosine_selection():
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(20, 6, generator=generator)
    for keep in (1, 2, 7, 19):
        assert divprune_indices(features, keep).tolist() == greedy_max_min(features, keep)
    full = [toy_observation(generator) for _ in range(3)]
    for spec, keep in (("x1.divprune25", 3), ("x1.divprune50", 6)):
        out, receipt = compress(full, Compression.parse(spec))
        again, _ = compress(full, Compression.parse(spec))
        assert receipt["requested_reader_tokens"] == receipt["reader_tokens"] == [keep] * 3
        for o, a, d in zip(out, again, full, strict=True):
            rows = greedy_max_min(d.embeds, keep)
            assert kept_rows(o, d) == rows and kept_rows(a, d) == rows
            assert torch.equal(o.embeds, d.embeds[rows])
            assert torch.equal(o.deepstack[0], d.deepstack[0][rows])
