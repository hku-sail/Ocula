"""Declared decoded-frame cutoffs, resolved through the original source clock.

The stop is an explicit protocol convention: decoded presentation indices
[0, stop_exclusive). It does not claim the dataset author confirmed endpoint
inclusivity. Packet ordinals and nominal FPS are never used as frame indices.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from ocula.data import source_clock

CUT_SCHEMA = "decoded_frame_cut_v1"
PREFIX_SCHEMA = "decoded_frame_prefix_v1"
INDEX_BASIS = "decoded_presentation_order_zero_based"
CONVENTION = "declared_protocol_stop_exclusive"
# every bench name Perception Test manifests have used (Core8's is perception_test)
PERCEPTION_BENCHES = {"perception_test", "perception_valid", "pt_sub"}
# cut fields of older manifests, whose stop convention is ambiguous: refused, never guessed
LEGACY_CUT_FIELDS = {
    "cut_frame",
    "cut_frame_id",
    "cut_frame_index",
    "frame_end_exclusive",
    "source_frame_stop_exclusive",
    "cutoff_frame",
    "cut_guard",
    "frame_cut_guard",
    "perception_cut_guard",
}


def validate_frame_cut(cut: dict, *, video_id: str | None = None) -> None:
    """A resolved cut in this module's convention, for `video_id` when given; -1 explicitly means the
    mapping needs no cut."""
    for field, expected in (
        ("schema", CUT_SCHEMA),
        ("index_basis", INDEX_BASIS),
        ("convention", CONVENTION),
    ):
        if cut.get(field) != expected:
            raise ValueError(f"frame_cut {field} must be {expected!r}")
    stop = cut.get("stop_exclusive")
    if not isinstance(stop, int) or isinstance(stop, bool) or (stop != -1 and stop < 1):
        raise ValueError("frame_cut stop_exclusive must be a positive integer or reviewed -1")
    for key in ("video_id", "mapping_sha256"):
        if not isinstance(cut.get(key), str) or not cut[key]:
            raise ValueError(f"frame_cut requires its {key}")
    if video_id is not None and cut["video_id"] != video_id:
        raise ValueError("frame_cut belongs to another video_id")
    status = str(cut.get("status") or "").lower()
    if any(term in status for term in ("blocked", "pending", "unverified")):
        raise ValueError("frame_cut review is unresolved")


def validate_cutoff_metadata(video: dict) -> None:
    """Check a video's frame_cut; a Perception Test video needs one, and older cut fields are
    refused."""
    legacy = sorted(LEGACY_CUT_FIELDS.intersection(video))
    if legacy:
        raise ValueError(f"ambiguous legacy cut fields {legacy}: declare a frame_cut instead")
    if "frame_cut" in video:
        validate_frame_cut(video["frame_cut"], video_id=video.get("video_id"))
    elif video.get("bench") in PERCEPTION_BENCHES:
        raise ValueError(
            "Perception Test input needs explicit frame_cut review, including mapped -1"
        )


def resolve_frame_cut(media: str | Path, frame_cut: dict) -> dict:
    """A JSON receipt of the integer PTS of the first `stop_exclusive` decoded frames.

    Sources ending at or before the declared stop retain all real output frames;
    EOF is recorded explicitly instead of inventing the missing boundary frame.
    The source is a real MP4 path (including an extracted original ZIP member).
    """
    stop = frame_cut["stop_exclusive"]
    common = {
        key: frame_cut[key]
        for key in ("stop_exclusive", "index_basis", "convention", "mapping_sha256", "video_id")
    }
    if stop == -1:
        return dict(
            schema=PREFIX_SCHEMA, required=False, resolution_mode="mapping_not_required", **common
        )
    kept, first_excluded = [], None
    with source_clock.open_video(Path(media)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        base = Fraction(stream.time_base)
        for ordinal, frame in enumerate(container.decode(stream)):
            if ordinal == stop:
                first_excluded = frame.pts
                break
            kept.append(frame.pts)
    return dict(
        schema=PREFIX_SCHEMA,
        required=True,
        time_base=[base.numerator, base.denominator],
        kept_integer_pts=kept,
        decoded_frames_kept=len(kept),
        first_excluded_integer_pts=first_excluded,
        source_ended_before_or_at_stop=first_excluded is None,
        resolution_mode="decoded_from_original_start",
        **common,
    )


def cut_legal_indices(pts: list[float], legal: list[int], receipt: dict) -> list[int]:
    """Intersect legal packet IDs with real kept decoded PTS, never ordinal slots."""
    if not receipt.get("required", True):
        return list(legal)
    numerator, denominator = receipt["time_base"]
    # Match source_clock.inspect_video exactly. float(Fraction(pts)*base) can
    # differ by an ULP from the established int_pts * float(base) calculation.
    base = float(Fraction(numerator, denominator))
    allowed = {value * base for value in receipt["kept_integer_pts"]}
    if len(allowed) != len(receipt["kept_integer_pts"]):
        raise ValueError(
            "decoded cutoff PTS are not uniquely representable on the source float clock"
        )
    return [index for index in legal if pts[index] in allowed]
