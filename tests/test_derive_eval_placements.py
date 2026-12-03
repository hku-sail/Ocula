"""Centre-reset placement proposals from a native-pair gaze export
(scripts/data/derive_eval_placements.py)."""

import pytest

from scripts.data.derive_eval_placements import derive_row


def test_derived_eval_proposals_preserve_acquisition_and_reject_incomplete_clock():
    row = dict(
        complete=True,
        exact_shared_loop=True,
        observation_unit="native_pair",
        chunk=2,
        sampling=dict(
            selected_indices=[0, 1, 2, 3, 4],
            selected_pts=[0.0, 0.3, 0.6, 0.9, 1.2],
            temporal_protocol_revision="half_open_strict_clock_v2",
        ),
        frames={"0": dict(g=1.0), "2": dict(x=0.25, y=0.75, g=0.0), "4": dict(g=1.0)},
        uniform_episode_frames=[0, 4],
        sensor=dict(alpha=0.26, radius=0.1, pixels=16384),
        source="ocula_predictor_v1",
        predictor_clock="exact_shared_loop_native_pair_v1",
    )
    derived = derive_row(row, chunk=2)
    assert derived["frames"]["2"] == row["frames"]["2"]
    assert derived["frames"]["0"] == derived["frames"]["4"] == dict(x=0.5, y=0.5, g=0.0)
    assert derived["sensor"] == row["sensor"] and not derived["closed_loop"]
    assert row["frames"]["0"] == dict(g=1.0)
    with pytest.raises(ValueError, match="missing"):
        derive_row(dict(row, frames={"0": dict(g=1.0), "4": dict(g=1.0)}), chunk=2)
