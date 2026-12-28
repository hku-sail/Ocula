"""Exercise the actual localhost WebSocket transport and a small CPU policy."""

from __future__ import annotations

import json
import threading
from contextlib import closing, contextmanager

import numpy as np
import pytest
from websockets.sync.client import connect

from integrations.robotwin import protocol as wire
from integrations.robotwin.client import Client
from integrations.robotwin.rollout import load_config
from integrations.robotwin.server import serve_policy
from ocula_vla import OculaVLAPolicy
from ocula_vla.normalization import ActionNormalizer
from tests.vla.test_model import build_policy, statistics


@contextmanager
def listening(policy, config):
    with serve_policy(policy, "tiny", config) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.fixture
def policies(tiny_predictor, tiny_qwen):
    model = build_policy(tiny_predictor, tiny_qwen[1])
    normalizer = ActionNormalizer.from_statistics(statistics(), "q99")
    return OculaVLAPolicy(model, normalizer), OculaVLAPolicy(model, normalizer)


def test_websocket_0_to_153(policies, monkeypatch):
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")
    server, direct = policies
    cfg = load_config()
    direct.reset("lift")
    rng = np.random.default_rng(47)
    with listening(server, cfg) as url, closing(Client(url, cfg, "tiny")) as client:
        with pytest.raises(ValueError, match="handshake"):
            Client(url, cfg, "wrong")
        with pytest.raises(ValueError, match="handshake"):
            Client(url, dict(cfg, execute_horizon=18), "tiny")
        client.reset("lift")
        events = []
        original = client.request

        def track(message):
            if isinstance(message, bytes):
                header = json.loads(message.split(b"\n", 1)[0])
                events.append(header["ocula_action_count"])
            return original(message)

        monkeypatch.setattr(client, "request", track)
        with pytest.raises(ValueError, match="source_hw"):
            client.step(np.zeros((3, 480, 640, 3), np.uint8), 0)
        with pytest.raises(ValueError, match="expected action"):
            client.step(None, 1)
        for n in range(154):
            frames = None
            if n % 9 == 0:
                frames = rng.integers(0, 256, (3, 720, 960, 3), dtype=np.uint8)
                expected = direct.step(frames, n)
            else:
                expected = direct.commands[n % 36]
            actual = client.step(frames, n)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(client.fixations, direct.fixations)
            np.testing.assert_array_equal(client.commands, direct.commands)
        assert events == list(range(0, 154, 9))
        assert len([n for n in events if n % 36 == 0]) == 5
        print("0..153, 154 actions, 18 gaze events, 5 plans, exact commands and fixations", events)
        np.testing.assert_array_equal(client.step(frames, 153), actual)
        with pytest.raises(RuntimeError, match="retry"):
            client.step(frames + 1, 153)
        client.reset("new episode")
        direct.reset("new episode")
        assert client.commands is client.fixations is None
        np.testing.assert_array_equal(client.step(frames, 0), direct.step(frames, 0))
        np.testing.assert_array_equal(client.fixations, direct.fixations)


def test_wire_order_retry_failure_and_isolation(policies, monkeypatch):
    server, direct = policies
    cfg = load_config()
    frames = np.zeros((3, 720, 960, 3), np.uint8)
    with (
        listening(server, cfg) as url,
        connect(url, compression=None) as sock,
        closing(Client(url, cfg, "tiny")) as other,
    ):
        metadata = json.loads(sock.recv(timeout=10))

        def rpc(payload):
            sock.send(payload)
            return json.loads(sock.recv(timeout=15))

        def event(n, stream="episode"):
            return wire.pack(wire.header(stream, n, metadata), frames, metadata)

        assert not rpc(event(0))["ok"]
        assert rpc(wire.encode(dict(ocula_stream_id="episode", instruction="lift")))["ok"]
        assert not rpc(event(9))["ok"]
        assert not rpc(event(0, "other"))["ok"]
        assert not rpc(event(0)[:-3])["ok"]
        bad = dict(wire.header("episode", 0, metadata), ocula_event_id=False)
        assert not rpc(wire.pack(bad, frames, metadata))["ok"]
        first = rpc(event(0))
        assert first["ok"] and first == rpc(event(0))
        other.reset("a different instruction")
        other.step(frames + 1, 0)
        assert first == rpc(event(0))
        assert not rpc(event(18))["ok"]
        model = server.model

        def fail(*args, **kwargs):
            args[2][0].fixation.fill_(123)
            raise RuntimeError("injected error")

        with monkeypatch.context() as patch:
            patch.setattr(model, "forward", fail)
            assert "injected error" in rpc(event(9))["error"]
        assert first == rpc(event(0))
        direct.reset("lift")
        direct.step(frames, 0)
        direct.step(frames, 9)
        second = rpc(event(9))
        assert second["ok"] and second["data"]["commands"] is None
        np.testing.assert_array_equal(second["data"]["fixations"], direct.fixations)
        assert not rpc(event(0))["ok"]

        # Even invalid output after inference must leave the previous event retryable.
        assert rpc(event(18))["ok"]
        third = rpc(event(27))
        assert third["ok"]

        def invalid_commands(policy):
            # Corrupt the public response after step has committed on the candidate.
            commands = original_commands(policy)
            commands[0, 6] = 0.5
            return commands

        original_commands = OculaVLAPolicy.commands.fget
        with monkeypatch.context() as patch:
            patch.setattr(OculaVLAPolicy, "commands", property(invalid_commands))
            assert not rpc(event(36))["ok"]
        assert rpc(event(27)) == third
        assert rpc(event(36))["ok"]


def test_classic_task_process_with_live_policy(policies, tmp_path):
    """Use a stand-in classic entry point to exercise the simulation process and socket."""
    import subprocess
    import sys

    from integrations.robotwin.rollout import DEFAULT_CONFIG, journal, rows

    root = tmp_path / "classic"
    scripts = root / "script"
    scripts.mkdir(parents=True)
    (scripts / "__init__.py").write_text("")
    configs = root / "task_config"
    configs.mkdir()
    (configs / "_camera_config.yml").write_text("D435: {fovy: 37}")
    (configs / "demo_clean.yml").write_text("camera: {}\ndata_type: {}")
    (scripts / "eval_policy.py").write_text("""
import sys
import numpy as np
from pathlib import Path

class Env:
    step_lim=10
    plan_success=True
    def setup_demo(self,seed,**kwargs):
        assert seed==1337
        self.eval_success=False
        self.take_action_cnt=0
    def play_once(self): pass
    def check_success(self): return True
    def close_env(self,**kwargs): pass
    def set_instruction(self,instruction): assert instruction=="lift"
    def get_obs(self):
        return {"observation":{camera:{"rgb":np.zeros((720,960,3),np.uint8)} for camera in ("head_camera","left_camera","right_camera")}}
    def take_action(self,action,action_type):
        assert action_type=="qpos" and np.isfinite(action).all()
        self.take_action_cnt+=1
        self.eval_success=self.take_action_cnt==10

def class_decorator(name): return Env()

def main(settings):
    assert Path("task_config/ocula_clean_960x720.yml").is_file()
    assert get_camera_config("Ocula_D435_960x720")["w"]==960
    model=eval_function_decorator(settings["policy_name"],"get_model")(settings)
    assert eval_policy(settings["task_name"],class_decorator(settings["task_name"]),{},model,0,test_num=1)==(0,1)
    assert not {"torch","ocula","ocula_vla","starVLA"} & sys.modules.keys()
""")
    plan = tmp_path / "episode_manifest.jsonl"
    journal(
        plan, [dict(task="lift_pot", split="clean", episode_id=0, seed=1337, instruction="lift")]
    )
    output = tmp_path / "run"
    with listening(policies[0], load_config()) as url:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "integrations.robotwin.task",
                "--task",
                "lift_pot",
                "--split",
                "clean",
                "--robotwin-root",
                str(root),
                "--config",
                str(DEFAULT_CONFIG),
                "--output",
                str(output),
                "--manifest",
                str(plan),
                "--url",
                url,
                "--model-id",
                "tiny",
                "--robotwin-commit",
                "fixture",
                "--subset",
            ],
            check=True,
            timeout=60,
        )
    assert not list(output.glob("runtime-*"))
    (record,) = rows(output / "episodes.jsonl")
    assert record["robotwin_commit"] == "fixture"
    assert record["control_steps"] == 10 and record["success"] is True and record["seed"] == 1337
