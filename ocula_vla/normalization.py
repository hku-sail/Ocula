"""Native joint positions in left-arm, left-gripper, right-arm, right-gripper order."""

from __future__ import annotations

import numpy as np

TASKS_50 = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)

ACTION_ORDER = [
    name
    for side in ("left", "right")
    for name in [*(f"{side}_joint_{i}" for i in range(6)), f"{side}_gripper"]
]
GRIPPERS = (6, 13)
GRIPPER_THRESHOLD = np.float32(0.49)


class ActionNormalizer:
    """Fixed run statistics. Neither training nor inference clips joint outliers."""

    def __init__(self, mode: str, action: dict):
        if mode not in ("q99", "min_max") or action.get("norm_mode", "min_max") != mode:
            raise ValueError("action statistics and normalization mode disagree")
        fields = ("q01", "q99") if mode == "q99" else ("min", "max")
        self.low, self.high = (np.array(action[k], dtype=np.float32) for k in fields)
        if any(v.shape != (14,) or not np.isfinite(v).all() for v in (self.low, self.high)):
            raise ValueError("expected 14 finite bounds")
        if np.any(self.high < self.low):
            raise ValueError("reversed action bounds")
        self.mode = mode

    @classmethod
    def from_statistics(cls, statistics: dict, mode: str) -> ActionNormalizer:
        entry = statistics["ocula_robotwin"]
        if entry["dim_order"] != ACTION_ORDER or entry["gripper_indices"] != list(GRIPPERS):
            raise ValueError("incompatible action order")
        if entry["gripper_threshold"] != 0.49 or entry["action"]["mask"] != [
            i not in GRIPPERS for i in range(14)
        ]:
            raise ValueError("invalid gripper contract")
        return cls(mode, entry["action"])

    def _transform(self, values: np.ndarray, *, inverse: bool) -> np.ndarray:
        x = np.asarray(values, dtype=np.float32)
        if x.shape[-1:] != (14,) or not np.isfinite(x).all():
            raise ValueError("expected finite actions ending in dimension 14")
        scale = self.high - self.low
        if inverse:
            result = (x + 1) / 2 * scale + self.low
        else:
            valid = scale > 0
            result = np.zeros_like(x)
            result[..., valid] = 2 * (x[..., valid] - self.low[valid]) / scale[valid] - 1
        result[..., GRIPPERS] = x[..., GRIPPERS] > GRIPPER_THRESHOLD
        if not np.isfinite(result).all():
            raise ValueError("non-finite transformed actions")
        return result

    def normalize(self, values: np.ndarray) -> np.ndarray:
        return self._transform(values, inverse=False)

    def denormalize(self, values: np.ndarray) -> np.ndarray:
        return self._transform(values, inverse=True)
