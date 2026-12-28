"""Wire format: one JSON line plus optional contiguous RGB bytes per binary event."""

from __future__ import annotations

import json
from collections.abc import Mapping

import numpy as np

PROTOCOL = "ocula_robotwin_v1"
STREAM_PROTOCOL = "ocula_repeated_events_v1"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
MAX_MESSAGE = 8 << 20
POLICY_FIELDS = ("source_hw", "gaze_update_actions", "execute_horizon", "window_mode")


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def require_equal(actual, expected, name):
    # JSON distinguishes booleans from integers and normalizes tuples to arrays.
    if encode(actual) != encode(expected):
        raise ValueError(f"incompatible {name}")


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid {name}")
    return value


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer action count")
    return value


def wire_contract():
    return dict(
        protocol=PROTOCOL,
        stream_protocol=STREAM_PROTOCOL,
        action_shape=[50, 14],
        action_space="raw_qpos",
        image_format="RGB8",
        include_state=False,
    )


def handshake(metadata: Mapping, model_id: str) -> dict:
    return dict(**wire_contract(), model_id=text(model_id, "model_id"), **metadata)


def validate_handshake(meta, config, model_id):
    if meta.get("action_norm_mode") not in ("q99", "min_max"):
        raise ValueError("invalid action normalization")
    expected = handshake(
        dict(
            cameras=CAMERAS,
            gripper_threshold=0.49,
            action_norm_mode=meta["action_norm_mode"],
            **{key: config[key] for key in POLICY_FIELDS},
        ),
        model_id,
    )
    require_equal(meta, expected, "handshake")
    validate_clock(meta)


def validate_clock(meta):
    stride, horizon = meta["gaze_update_actions"], meta["execute_horizon"]
    if (
        type(stride) is not int
        or stride != 9
        or type(horizon) is not int
        or not 0 < horizon <= 50
        or horizon % stride
        or meta["window_mode"] not in ("continuous", "reset")
    ):
        raise ValueError("invalid policy clock")
    hw = meta["source_hw"]
    if (
        len(hw) != 2
        or any(type(x) is not int or x < 1 for x in hw)
        or 9 * hw[0] * hw[1] >= MAX_MESSAGE
    ):
        raise ValueError("invalid source_hw")


def header(stream, n, metadata):
    stride = metadata["gaze_update_actions"]
    if count(n) % stride:
        raise ValueError("not a gaze boundary")
    return dict(
        ocula_stream_id=text(stream, "stream"),
        ocula_event_id=n // stride,
        ocula_action_count=n,
        ocula_update_gaze=True,
        ocula_predict_action=n % metadata["execute_horizon"] == 0,
    )


def check_images(images, metadata):
    if (
        not isinstance(images, np.ndarray)
        or images.dtype != np.uint8
        or images.shape != (3, *metadata["source_hw"], 3)
    ):
        raise ValueError("expected three RGB uint8 images matching source_hw")


def pack(event, images, metadata):
    check_images(images, metadata)
    return encode(event).encode() + b"\n" + images.tobytes()


def unpack(message, stream, metadata):
    end = message.find(b"\n", 0, 4096)
    if end < 0 or stream is None:
        raise ValueError("missing event header or reset")
    event = json.loads(message[:end])
    n = count(event["ocula_action_count"])
    require_equal(event, header(stream, n, metadata), "event header")
    pixels = np.frombuffer(message, dtype=np.uint8, offset=end + 1)
    shape = (3, *metadata["source_hw"], 3)
    if pixels.size != np.prod(shape):
        raise ValueError("wrong image byte count for source_hw")
    return event, pixels.reshape(shape)


def outputs(data, event):
    require_equal(data["event"], event, "response event")
    gaze = np.asarray(data["fixations"], dtype=np.float32)
    if gaze.shape != (3, 2) or not np.isfinite(gaze).all():
        raise ValueError("invalid gaze")
    block = data["commands"]
    if event["ocula_predict_action"]:
        block = np.asarray(block, dtype=np.float32)
        if (
            block.shape != (50, 14)
            or not np.isfinite(block).all()
            or not np.isin(block[:, [6, 13]], (0, 1)).all()
        ):
            raise ValueError("invalid decoded command block")
    elif block is not None:
        raise ValueError("unexpected command block")
    return gaze, block
