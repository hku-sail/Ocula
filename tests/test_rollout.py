"""The closed acquisition loop (ocula.rollout): first read, decided reads, causality and the
contract, the centre-warp first read, and the ranked IOR decoder it runs."""

import pytest
import torch

from ocula.models.predictor import GazePredictor
from ocula.rollout import AcquisitionLoop, RankedIOR
from tests.fakes import cells, frames, predictor, warp_predictor

STAMPS = [0.0, 1.2, 2.4, 3.6]


def test_first_frame_is_uniform_at_the_prior_and_each_decision_sets_the_next_read():
    with torch.no_grad():
        path = predictor().rollout(frames(), STAMPS)
    assert path.steps[0].fixation == (0.5, 0.5) and not path.steps[0].fovea
    for before, after in zip(path.steps, path.steps[1:]):
        assert before.action is not None
        assert after.fixation == tuple(before.action.fixation.tolist())
        assert after.fovea == before.action.fovea
    assert path.steps[-1].action is None and len(path.actions) == len(STAMPS) - 1
    assert len(path.distributions) == 3 and path.encoder_calls == len(STAMPS)


def test_greedy_mode_takes_the_most_probable_cell_at_its_median():
    path = predictor().rollout(frames(), STAMPS, mode="greedy")
    for t, action in enumerate(path.actions):
        distribution = path.distributions[t]
        assert action.fovea and action.cell == int(distribution.cell_log_probs.argmax())
        assert action.latent is not None
        assert torch.allclose(action.latent, distribution.mu[action.cell].detach().float())


def test_the_contract_names_the_prior_clock_predictor_and_encoder():
    model = predictor()
    contract = model.contract()
    assert contract["prior"] == [0.5, 0.5] and contract["nominal_dt"] == 0.3
    assert contract["predictor"]["routing"] == 7
    assert contract["encoder"] == model.encoder.identity()


def test_unknown_decode_modes_and_initial_reads_are_rejected():
    model = predictor()
    with pytest.raises(ValueError, match="decode_mode must be one of"):
        AcquisitionLoop(model.predictor, model.encoder, nominal_dt=0.3, decode_mode="ranked-ior")
    with pytest.raises(ValueError, match="initial_read must be one of"):
        AcquisitionLoop(model.predictor, model.encoder, nominal_dt=0.3, initial_read="center_warp")
    with pytest.raises(ValueError, match="mode must be one of"):
        model.rollout(frames(), STAMPS, mode="sample")


def test_the_predictor_is_told_the_interval_it_has_just_observed():
    stamps = [0.0, 0.3, 0.55, 0.9]
    model = predictor()
    seen = []
    forward = GazePredictor.forward

    def record(self, observation, state, **kwargs):
        seen.append(kwargs["horizon"])
        return forward(self, observation, state, **kwargs)

    model.predictor.forward = record.__get__(model.predictor)
    with torch.no_grad():
        model.rollout(frames(), stamps, mode="greedy")
    assert seen == pytest.approx([0.3, 0.3, 0.25, 0.35])  # the planned tick, then the last gap


def test_initial_warp_matches_state_visit_and_ior_history():
    model = warp_predictor()
    state = model.initial_state()
    assert state.last_action.tolist() == [0.5, 0.5, 1.0, 0.0]
    assert float(state.visits.sum()) == 1.0
    decoder = model.initial_decoder("ranked_ior")
    assert len(decoder.history) == 1
    assert decoder.history[0].tolist() == [0.5, 0.5]
    assert model.contract()["initial_read"] == "centre_warp"
    assert "initial_read" not in predictor().contract()
    with torch.no_grad():
        for _ in range(2):
            trajectory = model.rollout(frames(), [0.0, 0.6, 1.2, 1.8], mode="ranked_ior")
            assert all(step.fovea for step in trajectory.steps)
            assert trajectory.steps[0].fixation == (0.5, 0.5)
            assert trajectory.steps[-1].action is None


def test_ranked_ior_waits_for_dwell_and_clears_after_switch():
    c, out, _ = cells()
    state = c.initial_state(torch.tensor([0.1, 0.45]))
    decoder = RankedIOR(3, 0.1)
    for _ in range(3):
        action, switched = decoder.decide(c, out, state)
        assert not switched and action.cell == 0
    action, switched = decoder.decide(c, out, state)
    assert switched and action.cell == 1 and len(decoder.history) == 1 and decoder.switches == 1
    action, switched = decoder.decide(c, out, state)
    assert not switched and action.cell == 0


def test_ranked_ior_teacher_target_wins():
    c, out, _ = cells()
    state = c.initial_state(torch.tensor([0.1, 0.45]))
    decoder = RankedIOR(3, 0.1)
    decoder.history = [torch.tensor([0.1, 0.45])] * 3
    action, switched = decoder.decide(c, out, state, target=(0.1, 0.45))
    assert not switched and action.cell == 0


def test_ranked_ior_no_valid_point_falls_back():
    c, out, _ = cells()
    out["lower"][:] = torch.tensor([0.05, 0.4])
    decoder = RankedIOR(3, 0.1)
    state = c.initial_state(torch.tensor([0.1, 0.45]))
    decoder.history = [torch.tensor([0.1, 0.45])] * 3
    action, switched = decoder.decide(c, out, state)
    assert not switched and action.cell == 0
