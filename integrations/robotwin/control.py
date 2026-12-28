"""Classic TOPP and a synchronous 15 Hz command clock over 250 Hz physics."""

from __future__ import annotations

import math

import numpy as np


def qpos(values):
    target = np.asarray(values, dtype=np.float64)
    if target.shape != (14,) or not np.isfinite(target).all():
        raise ValueError("expected finite dual-arm qpos")
    return target


def begin(env, mode):
    if mode not in ("topp", "fixed"):
        raise ValueError("unknown control protocol")
    if mode == "fixed" and not math.isclose(env.scene.get_timestep(), 1 / 250, abs_tol=1e-8):
        raise ValueError("expected 250 Hz physics")
    env._ocula_control_mode = mode
    env._ocula_physics_ticks = 0
    env._ocula_eval_active = True


def advance(env, action):
    target = qpos(action)
    n = env.take_action_cnt
    if not env._ocula_eval_active or env.eval_success or n >= env.step_lim:
        raise RuntimeError("inactive episode")
    if env._ocula_control_mode == "topp":
        env.take_action(action, action_type="qpos")
        if env.take_action_cnt != n + 1:
            raise RuntimeError("TOPP did not execute exactly one command")
        return
    if env._ocula_physics_ticks != n * 250 // 15:
        raise RuntimeError("simulation clock diverged")
    robot = env.robot
    start = qpos(
        np.concatenate((robot.get_left_arm_jointState(), robot.get_right_arm_jointState()))
    )
    ticks = (n + 1) * 250 // 15 - env._ocula_physics_ticks
    velocity = (target - start) / (ticks / 250)
    env.take_action_cnt += 1
    for i in range(1, ticks + 1):
        cmd = start + (target - start) * (i / ticks)
        for side, j in (("left", 0), ("right", 7)):
            robot.set_arm_joints(cmd[j : j + 6], velocity[j : j + 6], side)
            robot.set_gripper(float(cmd[j + 6]), side)
        env.scene.step()
        env._ocula_physics_ticks += 1
        # Lighting randomization belongs to the next camera capture.
        lights = getattr(env, "crazy_random_light", False)
        env.crazy_random_light = False
        try:
            env._update_render()
        finally:
            env.crazy_random_light = lights
        if env.check_success():
            env.eval_success = True
            env.get_obs()
            break
    robot.set_arm_joints(robot.get_left_arm_jointState()[:6], np.zeros(6), "left")
    robot.set_arm_joints(robot.get_right_arm_jointState()[:6], np.zeros(6), "right")
