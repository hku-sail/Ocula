"""Exercise the action codec and the transactional episode clock entirely on CPU."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ocula_vla import OculaVLAPolicy
from ocula_vla.normalization import TASKS_50, ActionNormalizer


def test_lazy_root():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys,ocula_vla; assert not {'torch','starVLA','deepspeed','sapien'} & sys.modules.keys()",
        ],
        check=True,
    )


@pytest.mark.parametrize("mode", ["q99", "min_max"])
def test_action_codec(mode):
    assert len(set(TASKS_50)) == 50
    low = np.arange(14, dtype=np.float32)
    high = low + 4
    stats = dict(min=low - 5, max=high + 5, q01=low, q99=high, norm_mode=mode)
    normalizer = ActionNormalizer(mode, stats)
    block = np.zeros((50, 14), dtype=np.float32)
    block[:, 0] = 3
    block[:, 7] = -3
    block[:, 6] = np.float32(0.49)
    block[:, 13] = np.nextafter(np.float32(0.49), np.float32(1))
    decoded = normalizer.denormalize(block)
    assert (decoded[:, 6] == 0).all() and (decoded[:, 13] == 1).all()
    assert (decoded[:, 0] == (8 if mode == "q99" else 23)).all()
    assert (decoded[:, 7] == (3 if mode == "q99" else -12)).all()
    block[:, [6, 13]] = [0, 1]
    np.testing.assert_array_equal(normalizer.normalize(decoded), block)
    with pytest.raises(ValueError, match="mode"):
        ActionNormalizer(mode, dict(stats, norm_mode="other"))
    with pytest.raises(ValueError, match="finite"):
        normalizer.normalize(np.full(14, np.nan))


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.events = []
        self.fail = False

    def forward(self, images, instruction, states, *, tick, replan):
        self.events.append((tick, replan, states is None))
        if self.fail:
            states[0].fixation.fill_(999)
            raise RuntimeError("failed read")
        n = 1 if states is None else states[0].fixation[0] + 1
        updated = tuple(
            SimpleNamespace(fixation=torch.tensor([float(n), float(i)])) for i in range(3)
        )
        return updated, torch.arange(50).float()[:, None].expand(50, 14) + n if replan else None


def test_continuous_clock_and_retries():
    model = Probe()
    codec = ActionNormalizer("min_max", dict(min=[-1] * 14, max=[1] * 14))
    policy = OculaVLAPolicy(model, codec, source_hw=(32, 32))
    images = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="reset"):
        policy.step(images, 0)
    policy.reset("lift")
    for n in range(154):
        images.fill(n)
        action = policy.step(images, n)
        assert action[0] == 1 + 4 * (n // 36) + n % 36
        assert policy.fixations[0, 0] == 1 + n // 9
        if n % 9 == 0:
            assert model.events[-1] == (min(n // 9, 15), n % 36 == 0, n == 0)
        action.fill(1234)
        assert policy.step(images, n)[0] != 1234
    assert len(model.events) == 18
    assert model.events[15:] == [(15, False, False), (15, True, False), (15, False, False)]
    for count in (152, 163, -1, False, 1.5):
        with pytest.raises(ValueError):
            policy.step(images, count)
    with pytest.raises(ValueError, match="retry"):
        policy.step(images + 1, 153)
    model.fail = True
    snapshot = policy.fixations
    with pytest.raises(RuntimeError, match="failed"):
        policy.step(images, 162)
    np.testing.assert_array_equal(policy.fixations, snapshot)
    model.fail = False
    policy.step(images, 162)
    policy.reset("another task")
    assert policy.fixations is None and policy.action_chunk is None
    assert policy.step(images, 0)[0] == 1
    assert model.events[-1] == (0, True, True)


def test_policy_contract_and_resolution():
    codec = ActionNormalizer("min_max", dict(min=[-1] * 14, max=[1] * 14))
    model = Probe()
    policy = OculaVLAPolicy(model, codec)
    assert policy.commands is None
    assert dict(policy.metadata) == dict(
        gaze_update_actions=9,
        execute_horizon=36,
        window_mode="continuous",
        source_hw=(720, 960),
        cameras=("cam_high", "cam_left_wrist", "cam_right_wrist"),
        gripper_threshold=0.49,
        action_norm_mode="min_max",
    )
    with pytest.raises(TypeError):
        policy.metadata["source_hw"] = (480, 640)
    policy.reset("lift")
    with pytest.raises(ValueError, match="source_hw"):
        policy.step(np.zeros((3, 480, 640, 3), np.uint8), 0)
    assert not model.events
    policy.step(np.zeros((3, 720, 960, 3), np.uint8), 0)
    assert policy.commands.shape == (50, 14)
    policy.commands.fill(999)
    assert policy.commands[0, 0] == 1
    for kwargs in (
        dict(execute_horizon=50),
        dict(execute_horizon=0),
        dict(window_mode="bad"),
        dict(source_hw=(-1, 5)),
    ):
        with pytest.raises(ValueError):
            OculaVLAPolicy(model, codec, **kwargs)
    model = Probe()
    policy = OculaVLAPolicy(model, codec, execute_horizon=18, window_mode="reset", source_hw=(8, 8))
    policy.reset("lift")
    for n in range(145):
        policy.step(np.full((3, 8, 8, 3), n, np.uint8), n)
    assert model.events[15:] == [(15, False, False), (0, False, True), (1, True, False)]
