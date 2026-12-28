"""Exercise the simulation boundary without importing a physics engine."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from integrations.robotwin import control, task
from integrations.robotwin.rollout import load_config, rows


def test_torch_free_simulator(tmp_path):
    probe = """
import sys
from pathlib import Path
from types import SimpleNamespace

blocked={"torch","ocula","ocula_vla","starVLA","sapien"}
class Guard:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0,Guard())
import numpy as np
from integrations.robotwin import client,protocol,task,control,rollout

cfg=rollout.load_config()
metadata=protocol.handshake({k:cfg[k] for k in protocol.POLICY_FIELDS} |
    dict(cameras=protocol.CAMERAS,gripper_threshold=0.49,action_norm_mode="q99"),"mini")
class Socket:
    def __init__(self):
        self.pending=metadata
        self.events=0
    def send(self,msg):
        if isinstance(msg,str):
            import json
            self.stream=json.loads(msg)["ocula_stream_id"]
            data={"ocula_stream_id":self.stream}
        else:
            event,pixels=protocol.unpack(msg,self.stream,metadata)
            self.events+=1
            assert pixels.shape==(3,720,960,3)
            assert list(pixels[:,0,0,0])==[0,1,2]
            data=dict(event=event,fixations=[[0.5,0.5]]*3,commands=np.zeros((50,14)).tolist() if self.events==1 else None)
        self.pending=dict(ok=True,data=data)
    def recv(self,timeout):
        return protocol.encode(self.pending)
socket=Socket()
client.connect=lambda *args,**kwargs:socket
model=client.Client("local",cfg,"mini")
model.reset("lift")
obs=dict(observation={k:dict(rgb=np.full((720,960,3),i,dtype=np.uint8)) for i,k in enumerate(client.VIEWS)})
env=SimpleNamespace(take_action_cnt=0,eval_success=False,step_lim=10)
def take(action,action_type):
    assert action_type=="qpos" and action.shape==(14,)
    env.take_action_cnt+=1
env.take_action=take
control.begin(env,"topp")
for n in range(10):
    control.advance(env,model.step(obs,n))
assert socket.events==2 and env.take_action_cnt==10
root=Path(sys.argv[1])
cfgs=root/"task_config"
cfgs.mkdir()
(cfgs/"_camera_config.yml").write_text("D435: {fovy: 37}")
(cfgs/"demo_clean.yml").write_text("camera: {}\\ndata_type: {}")
_,configs,cameras,name=task.prepare_runtime(root,root/"out","clean")
assert cameras[task.CAMERA]["w"]==960 and name=="ocula_clean_960x720"
assert not blocked.intersection(sys.modules)
print("blocked imports PASS: protocol, client, task, control, rollout")
"""
    subprocess.run([sys.executable, "-B", "-c", probe, str(tmp_path)], check=True)


def test_fixed_clock():
    arms = {"left": np.zeros(7), "right": np.zeros(7)}

    def set_arm(q, v, side):
        arms[side][:6] = q

    def set_gripper(value, side):
        arms[side][6] = value

    robot = SimpleNamespace(
        get_left_arm_jointState=lambda: arms["left"],
        get_right_arm_jointState=lambda: arms["right"],
        set_arm_joints=set_arm,
        set_gripper=set_gripper,
    )
    ticks = []
    scene = SimpleNamespace(get_timestep=lambda: 1 / 250, step=lambda: ticks.append(1))
    env = SimpleNamespace(
        robot=robot,
        scene=scene,
        take_action_cnt=0,
        eval_success=False,
        step_lim=9,
        crazy_random_light=True,
        check_success=lambda: False,
        _update_render=lambda: None,
    )
    control.begin(env, "fixed")
    for i in range(1, 10):
        control.advance(env, np.full(14, i))
        assert len(ticks) == i * 250 // 15
        assert env.crazy_random_light
    assert env._ocula_physics_ticks == 150 and np.all(arms["left"] == 9)
    scene.get_timestep = lambda: 1 / 240
    with pytest.raises(ValueError, match="250"):
        control.begin(env, "fixed")


def test_classic_driver_mount_and_expert_rejection(tmp_path):
    root = tmp_path / "sim"
    original = root / "task_config"
    original.mkdir(parents=True)
    raw = "D435: {fovy: 37, w: 640, h: 480}"
    (original / "_camera_config.yml").write_text(raw)
    (original / "demo_randomized.yml").write_text("camera: {}\ndata_type: {}")
    output = tmp_path / "result"
    _, configs, cameras, name = task.prepare_runtime(root, output, "random")
    assert (original / "_camera_config.yml").read_text() == raw
    patched = yaml.safe_load((configs / f"{name}.yml").read_text())
    assert patched["camera"]["wrist_camera_type"] == "Ocula_D435_960x720"
    assert patched["camera"]["head_camera_type"] == "Ocula_D435_960x720"
    assert cameras[task.CAMERA]["h"] == 720 and cameras["D435"]["h"] == 480
    row = dict(
        task="lift_pot", split="random", episode_id=7, seed=12345, instruction="lift this pot"
    )
    seen = []

    def setup(**settings):
        seen.append((settings["now_ep_num"], settings["seed"]))
        env.eval_success = False
        env.take_action_cnt = 0

    def take(action, action_type):
        env.take_action_cnt += 1
        env.eval_success = True

    env = SimpleNamespace(
        setup_demo=setup,
        play_once=lambda: None,
        plan_success=False,
        check_success=lambda: True,
        close_env=lambda **kw: None,
        set_instruction=lambda instruction: seen.append(instruction),
        step_lim=4,
        take_action=take,
        get_obs=lambda: None,
    )
    client = SimpleNamespace(
        metadata=dict(model_id="tiny", action_norm_mode="q99"),
        step=lambda obs, n: np.zeros(14),
        reset=seen.append,
    )
    with pytest.raises(RuntimeError, match="rejected manifest seed 12345"):
        task.episode(env, {}, client, row, "topp")
    assert seen == [(7, 12345)]
    env.plan_success = True

    def run(settings):
        assert settings["policy_name"] == "ocula_vla"
        assert settings["task_config"] == "ocula_random_960x720"
        model = driver.eval_function_decorator("ocula_vla", "get_model")({})
        assert driver.eval_policy(
            "lift_pot", driver.class_decorator("lift_pot"), {}, model, 0, test_num=1
        ) == (0, 1)

    driver = SimpleNamespace(main=run, class_decorator=lambda name: env)
    args = SimpleNamespace(output=output, model_id="tiny", task="lift_pot")
    task.evaluate(
        driver,
        client,
        args,
        load_config(),
        {("lift_pot", "random", 7): row},
        configs,
        cameras,
        name,
    )
    assert seen == [(7, 12345)] * 3 + [row["instruction"]] * 2
    result = next(rows(output / "episodes.jsonl"))
    assert result["seed"] == 12345 and result["success"] is True and result["control_steps"] == 1


@pytest.mark.parametrize("method", ["setup_demo", "play_once"])
def test_expert_screening_errors(method):
    closed = []

    def fail(**kwargs):
        raise RuntimeError("no plan")

    env = SimpleNamespace(
        setup_demo=lambda **kwargs: None,
        play_once=lambda: None,
        close_env=lambda: closed.append(True),
    )
    setattr(env, method, fail)
    with pytest.raises(
        task.ExpertRejectedError, match=r"expert screening failed for seed 42: .*no plan"
    ):
        task.episode(env, {}, None, dict(episode_id=3, seed=42), "fixed")
    assert closed == [True]
