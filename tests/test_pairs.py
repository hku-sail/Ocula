"""Native pairs on the reader clock (ocula.data.pairs)."""

import torch

from ocula.data.acquisition import Clip
from ocula.data.pairs import pair_clip_drop_tail, pair_clip_repeat_tail, pair_contract
from tests.fakes import NUMBERS, STAMPS, frames


def test_a_paired_clip_reads_consecutive_frames():
    clip = Clip(frames(5), list(STAMPS[:5]), list(NUMBERS[:5]), [])
    native = pair_clip_drop_tail(clip)
    assert native.numbers == [0, 18] and native.stamps == [0.3, 0.9]
    assert torch.equal(native.frames[1], torch.stack([clip.frames[2], clip.frames[3]]))


def test_the_reader_repeats_an_odd_last_frame_as_its_own_pair():
    clip = Clip(frames(5), list(STAMPS[:5]), list(NUMBERS[:5]), [])
    native = pair_clip_repeat_tail(clip)
    assert native.numbers == [0, 18, 36] and native.stamps == [0.3, 0.9, 1.2]
    assert torch.equal(native.frames[1], torch.stack([clip.frames[2], clip.frames[3]]))
    assert torch.equal(native.frames[2], torch.stack([clip.frames[4], clip.frames[4]]))


def test_pair_contract_uses_nominal_dt_without_legacy_prefix():
    rows = [dict(frame_index=i, pts=0.3 * i) for i in range(5)]
    entry = dict(
        plan=dict(
            config=dict(reader_stride=1, observation_dt=0.3),
            selected=rows,
            reader_indices=list(range(5)),
        )
    )
    contract = pair_contract(entry, 16)
    assert contract["nominal_dt"] == 0.6
    assert contract["observation_unit"] == "native_pair"
    assert contract["source_observation_dt"] == 0.3
