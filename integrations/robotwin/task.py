"""One classic RoboTwin task per simulation process. Keep simulator imports local."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sys
import tempfile
from contextlib import closing, suppress
from pathlib import Path

import yaml

from . import control
from .client import Client
from .rollout import ExpertRejectedError, load_config, manifest, run_cell

CAMERA = "Ocula_D435_960x720"


def prepare_runtime(root, output, split):
    if split not in ("clean", "random"):
        raise ValueError("invalid split")
    output.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix="runtime-", dir=output))
    try:
        return mount(runtime, root, split)
    except BaseException:
        shutil.rmtree(runtime)
        raise


def mount(runtime, root, split):
    for item in root.iterdir():
        if item.name not in ("task_config", "eval_result") and not runtime.is_relative_to(item):
            (runtime / item.name).symlink_to(item, target_is_directory=item.is_dir())
    source = root / "task_config"
    configs = runtime / "task_config"
    configs.mkdir()
    name = f"ocula_{split}_960x720"
    for item in source.iterdir():
        if item.name not in ("_camera_config.yml", f"{name}.yml"):
            (configs / item.name).symlink_to(item, target_is_directory=item.is_dir())
    cameras = yaml.safe_load((source / "_camera_config.yml").read_text())
    if float(cameras["D435"]["fovy"]) != 37:
        raise ValueError("expected D435 with 37 degree vertical FoV")
    cameras[CAMERA] = dict(cameras["D435"], w=960, h=720)
    (configs / "_camera_config.yml").write_text(yaml.safe_dump(cameras))
    template = "demo_clean" if split == "clean" else "demo_randomized"
    config = yaml.safe_load((source / f"{template}.yml").read_text())
    config["camera"].update(
        head_camera_type=CAMERA,
        wrist_camera_type=CAMERA,
        collect_head_camera=True,
        collect_wrist_camera=True,
    )
    config.update(render_freq=0, eval_video_log=False, collect_data=False)
    config["data_type"].update(rgb=True, qpos=True, pointcloud=False, depth=False)
    (configs / f"{name}.yml").write_text(yaml.safe_dump(config))
    return runtime, configs, cameras, name


def patch_config_paths(configs):
    for name, module in list(sys.modules.items()):
        if (name == "envs" or name.startswith("envs.") or name == "script.eval_policy") and hasattr(
            module, "CONFIGS_PATH"
        ):
            module.CONFIGS_PATH = str(configs) + "/"


def episode(env, settings, client, row, mode):
    setup = dict(
        settings, eval_mode=True, now_ep_num=row["episode_id"], seed=row["seed"], is_test=True
    )
    env._ocula_eval_active = False
    try:
        env.setup_demo(**setup)
        env.play_once()
    except Exception as error:
        # A partially initialized simulator may fail its own cleanup.
        with suppress(Exception):
            env.close_env()
        raise ExpertRejectedError(
            f"expert screening failed for seed {row['seed']}: {error!r}"
        ) from error
    try:
        if not env.plan_success or not env.check_success():
            raise ExpertRejectedError(f"expert rejected manifest seed {row['seed']}")
    finally:
        env.close_env()
    try:
        env.setup_demo(**setup)
        control.begin(env, mode)
        env.set_instruction(instruction=row["instruction"])
        client.reset(row["instruction"])
        while env.take_action_cnt < env.step_lim and not env.eval_success:
            # Preserve per-action camera and lighting updates. Only the boundary
            # frames leave this process.
            command = client.step(env.get_obs(), env.take_action_cnt)
            control.advance(env, command)
        return bool(env.eval_success), int(env.take_action_cnt)
    finally:
        env._ocula_eval_active = False
        frequency = int(settings.get("clear_cache_freq", 5))
        env.close_env(clear_cache=frequency > 0 and (row["episode_id"] + 1) % frequency == 0)


def evaluate(driver, client, args, config, expected, configs, cameras, name):
    """Mount the policy only inside this short-lived classic simulator process."""
    patch_config_paths(configs)
    driver.get_camera_config = lambda key: cameras[key]
    original = driver.class_decorator

    def factory(*args, **kwargs):
        env = original(*args, **kwargs)
        patch_config_paths(configs)
        return env

    driver.class_decorator = factory

    def hook(_name, function):
        return {"get_model": lambda *_args, **_kwargs: client, "reset_model": lambda *_: None}[
            function
        ]

    def rollout(task_name, env, settings, model, start_seed, *_args, **_kwargs):
        if task_name != args.task or model is not client:
            raise ValueError("unexpected simulator task or client")
        patch_config_paths(configs)
        env.suc = env.test_num = 0

        def execute(row):
            return episode(env, settings, client, row, config["control_protocol"])

        records = run_cell(
            expected, args.output / "episodes.jsonl", config, client.metadata, execute
        )
        env.test_num = len(records)
        env.suc = sum(row["success"] is True for row in records.values())
        return start_seed, env.suc

    driver.eval_function_decorator = hook
    driver.eval_policy = rollout
    driver.main(
        dict(
            task_name=args.task,
            task_config=name,
            ckpt_setting=args.model_id,
            seed=0,
            policy_name="ocula_vla",
            instruction_type="unseen",
            test_num=len(expected),
            policy_ckpt_path=args.model_id,
            source_resolution=config["source_hw"],
            execute_horizon=config["execute_horizon"],
            gaze_update_actions=config["gaze_update_actions"],
            control_protocol=config["control_protocol"],
            include_state=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("robotwin-root", "output", "config", "manifest"):
        parser.add_argument("--" + field, type=Path, required=True)
    for field in ("task", "split", "url", "model-id", "robotwin-commit"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--subset", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    plan = manifest(args.manifest, config, subset=args.subset)
    expected = {k: v for k, v in plan.items() if k[:2] == (args.task, args.split)}
    if not expected:
        raise ValueError("empty task selection")
    root = args.robotwin_root.resolve()
    args.output = args.output.resolve()
    runtime, configs, cameras, name = prepare_runtime(root, args.output, args.split)

    def terminate(*_):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, terminate)
    original = Path.cwd()
    try:
        sys.path.insert(0, str(root))
        os.chdir(runtime)
        os.environ["ROBOTWIN_EVAL_SAVE_ROOT"] = str(args.output / "simulator")
        from script import eval_policy as driver

        config["robotwin_commit"] = args.robotwin_commit
        with closing(Client(args.url, config, args.model_id)) as client:
            evaluate(driver, client, args, config, expected, configs, cameras, name)
    finally:
        os.chdir(original)
        shutil.rmtree(runtime)


if __name__ == "__main__":
    main()
