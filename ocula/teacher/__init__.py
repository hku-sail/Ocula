"""Zero-extra-dependency offline multimodal gaze teacher labeling pipeline."""

from ocula.teacher.client import (
    TeacherClient,
    TeacherClientConfig,
    TeacherResult,
    chat_completions_url,
)
from ocula.teacher.export import (
    DEFAULT_PROMPT_PATH,
    DEFAULT_SCHEMA_PATH,
    export_teacher_dataset,
    project_response,
    validate_teacher_response,
)
from ocula.teacher.packet import (
    COARSE_PROFILE_ID,
    PROTOCOL_NAME,
    TeacherPacket,
    build_decision_packet,
    coarse_reference_size,
    decision_indices,
    render_coarse_reference,
    resize_long_side,
)

__all__ = [
    "COARSE_PROFILE_ID",
    "DEFAULT_PROMPT_PATH",
    "DEFAULT_SCHEMA_PATH",
    "PROTOCOL_NAME",
    "TeacherClient",
    "TeacherClientConfig",
    "TeacherPacket",
    "TeacherResult",
    "build_decision_packet",
    "chat_completions_url",
    "coarse_reference_size",
    "decision_indices",
    "export_teacher_dataset",
    "project_response",
    "render_coarse_reference",
    "resize_long_side",
    "validate_teacher_response",
]
