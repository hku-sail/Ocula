"""The centre-reset placement ledger (scripts/data/derive_warp_placements.py)."""

import pytest

from ocula.data.pairs import pair_contract
from scripts.data.derive_warp_placements import derive_row


def test_placement_derivation_changes_only_resets_and_preserves_clock():
    rows = [dict(frame_index=i, pts=0.3 * i) for i in range(7)]
    entry = dict(
        video=["a", "v"],
        plan=dict(
            config=dict(reader_stride=1, observation_dt=0.3),
            selected=rows,
            reader_indices=list(range(7)),
        ),
    )
    contract = pair_contract(entry, 3)
    frames = {
        str(number): dict(g=1.0) if index % 3 == 0 else dict(x=0.2, y=0.7, g=0.0)
        for index, number in enumerate(contract["reader_frame_numbers"])
    }
    row = dict(
        video=entry["video"],
        frames=frames,
        trajectory_contract=contract,
        schema="old",
        checkpoint_sha256="original-checkpoint",
    )
    derived = derive_row(row, entry)
    assert derived["trajectory_contract"] == contract
    assert derived["frames"]["0"] == dict(x=0.5, y=0.5, g=0.0)
    assert derived["frames"]["6"] == dict(x=0.5, y=0.5, g=0.0)
    assert derived["frames"]["2"] == frames["2"]
    assert derived["checkpoint_sha256"] == "original-checkpoint"
    assert row["frames"]["0"] == dict(g=1.0)
    # A copied source tail inside an episode keeps the original proposal.
    row["trajectory_contract"] = pair_contract(entry, 16)
    row["frames"]["6"] = dict(x=0.3, y=0.8, g=0.0)
    derived = derive_row(row, entry)
    assert derived["frames"]["6"] == row["frames"]["6"]


@pytest.mark.parametrize("chunk", [0, -1, True, 2.5])
def test_invalid_episode_chunk_is_rejected_before_clock_derivation(chunk):
    with pytest.raises(ValueError, match="positive integer"):
        derive_row({"trajectory_contract": {"chunk": chunk}}, {})
