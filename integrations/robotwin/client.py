"""Synchronous simulation client. Only gaze boundaries cross the socket."""

from __future__ import annotations

import inspect
import json
import uuid

import numpy as np
from websockets.sync.client import connect

from . import protocol as wire

VIEWS = ("head_camera", "left_camera", "right_camera")


class Client:
    def __init__(self, url, config, model_id):
        params = inspect.signature(connect).parameters
        options = {}
        if "ping_interval" in params:
            options["ping_interval"] = None
        if "proxy" in params:
            options["proxy"] = None
        self.socket = connect(url, compression=None, max_size=wire.MAX_MESSAGE, **options)
        try:
            self.metadata = json.loads(self.socket.recv(timeout=30))
            wire.validate_handshake(self.metadata, config, model_id)
        except Exception:
            self.close()
            raise
        self.stream = None

    def close(self):
        self.socket.close()

    def request(self, message):
        self.socket.send(message)
        response = json.loads(self.socket.recv(timeout=300))
        if response.get("ok") is not True:
            raise RuntimeError(response.get("error", "policy request failed"))
        return response["data"]

    def reset(self, instruction):
        stream = uuid.uuid4().hex
        result = self.request(
            wire.encode(
                dict(ocula_stream_id=stream, instruction=wire.text(instruction, "instruction"))
            )
        )
        wire.require_equal(result, {"ocula_stream_id": stream}, "reset")
        self.stream = stream
        self.next_action = 0
        self.commands = self.fixations = None

    def step(self, images, executed_actions):
        """Consume the next control frame or retry the immediately preceding frame."""
        if self.stream is None:
            raise RuntimeError("reset first")
        n = wire.count(executed_actions)
        if n not in (self.next_action, self.next_action - 1):
            raise ValueError(f"expected action {self.next_action}")
        if n % self.metadata["gaze_update_actions"] == 0:
            if isinstance(images, dict):
                views = images["observation"]
                images = np.stack([views[k]["rgb"] for k in VIEWS])
            event = wire.header(self.stream, n, self.metadata)
            result = self.request(wire.pack(event, images, self.metadata))
            gaze, block = wire.outputs(result, event)
            if block is not None:
                self.commands = block
            self.fixations = gaze
        action = self.commands[n % self.metadata["execute_horizon"]].copy()
        self.next_action = n + 1
        return action
