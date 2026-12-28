"""One policy clock per WebSocket connection, sharing read-only inference weights."""

from __future__ import annotations

import argparse
import inspect
import json
import threading
from copy import copy
from pathlib import Path

from websockets.sync.server import serve

from ocula_vla import OculaVLAPolicy

from . import protocol as wire
from .rollout import DEFAULT_CONFIG, load_config, model_identity


def serve_policy(policy: OculaVLAPolicy, model_id: str, config: dict, port=0):
    metadata = wire.handshake(policy.metadata, model_id)
    wire.validate_handshake(metadata, config, model_id)
    lock = threading.Lock()

    def session(socket):
        current = policy
        stream = None
        socket.send(wire.encode(metadata))
        for message in socket:
            # The public policy replaces its episode on success. Stage that replacement
            # on a shallow copy until every output is validated and serialized.
            candidate = copy(current)
            try:
                if isinstance(message, str):
                    reset = json.loads(message)
                    new_stream = wire.text(reset["ocula_stream_id"], "stream")
                    if new_stream == stream:
                        raise ValueError("reset requires a new stream")
                    candidate.reset(reset["instruction"])
                    data = {"ocula_stream_id": new_stream}
                else:
                    event, images = wire.unpack(message, stream, metadata)
                    with lock:
                        candidate.step(images, executed_actions=event["ocula_action_count"])
                        commands = candidate.commands if event["ocula_predict_action"] else None
                        data = dict(
                            event=event,
                            fixations=candidate.fixations.tolist(),
                            commands=None if commands is None else commands.tolist(),
                        )
                    wire.outputs(data, event)
                    new_stream = stream
                result = wire.encode(dict(ok=True, data=data))
                current, stream = candidate, new_stream
            except Exception as error:
                result = wire.encode(dict(ok=False, error=repr(error)))
            socket.send(result)

    options = (
        {"ping_interval": None} if "ping_interval" in inspect.signature(serve).parameters else {}
    )
    return serve(session, "127.0.0.1", port, compression=None, max_size=wire.MAX_MESSAGE, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-id", help="Require this policy fingerprint at startup")
    parser.add_argument("--ready", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    policy = OculaVLAPolicy.from_pretrained(
        args.policy,
        device=args.device,
        local_files_only=True,
        execute_horizon=config["execute_horizon"],
        window_mode=config["window_mode"],
    )
    identity = model_identity(args.policy)
    if args.model_id is not None and args.model_id != identity:
        raise ValueError("policy changed while starting")
    with serve_policy(policy, identity, config, args.port) as server:
        ready = wire.encode(
            dict(url=f"ws://127.0.0.1:{server.socket.getsockname()[1]}", model_id=identity)
        )
        if args.ready:
            tmp = args.ready.with_suffix(".tmp")
            tmp.write_text(ready)
            tmp.replace(args.ready)
        print(ready, flush=True)
        server.serve_forever()
