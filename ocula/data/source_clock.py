"""The source video's own clock: frame presentation timestamps read from
the packets, the legal frame for a requested time (the last frame at or
before it, never after; never after a deadline), and decoding of exactly
the selected frames.  Every dataset adapter that samples video frames goes
through these so that no consumer ever sees a frame after its query."""

from __future__ import annotations

import io
import itertools
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer
    from av.container import InputContainer
    from PIL.Image import Image


class _ArchiveMember(io.RawIOBase):
    """A seekable view of one uncompressed TAR member, without extracting it."""

    def __init__(self, media: dict) -> None:
        self.file = open(media["media_container"], "rb")  # noqa: SIM115 (closed by close())
        self.offset, self.length = int(media["media_offset"]), int(media["media_bytes"])
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = (0, self.position, self.length)[whence] + offset
        if position < 0:
            raise ValueError("negative member seek")
        self.position = position
        return position

    def readinto(self, buffer: WriteableBuffer) -> int:
        view = memoryview(buffer)
        size = min(len(view), max(0, self.length - self.position))
        self.file.seek(self.offset + self.position)
        count = self.file.readinto(view[:size])
        self.position += count
        return count

    def close(self) -> None:
        self.file.close()
        super().close()


@contextmanager
def open_video(media: Path | str | dict) -> Iterator[InputContainer]:
    """Open a file or an indexed TAR member through the same video API."""
    import av

    if isinstance(media, dict) and "media_container" in media:
        with io.BufferedReader(_ArchiveMember(media)) as handle, av.open(handle) as container:
            yield cast("InputContainer", container)
    else:
        path = media["video_path"] if isinstance(media, dict) else media
        with av.open(str(path)) as container:
            yield container


def inspect_video(media: Path | str | dict) -> dict:
    """Read the source clock and raster metadata without decoding pixels."""
    with open_video(media) as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None
        base = float(stream.time_base)
        pts = sorted(
            float(packet.pts) * base for packet in container.demux(stream) if packet.pts is not None
        )
        result = dict(
            pts=pts,
            width=stream.codec_context.width,
            height=stream.codec_context.height,
            time_base=base,
            stream_start_sec=None if stream.start_time is None else stream.start_time * base,
            stream_duration_sec=None if stream.duration is None else stream.duration * base,
        )
    if not pts or any(b <= a for a, b in itertools.pairwise(pts)):
        raise ValueError("video needs nonempty strictly increasing presentation timestamps")
    return result


def select_frames(pts: list[float], requested: list[float], deadline: float) -> list[dict]:
    """The legal frames of strictly increasing `pts` for `requested` times under
    `deadline`: for each request the last frame whose PTS is at or before it
    (never after), the request itself never after the deadline; the same frame
    requested twice is one frame (reported); the result is strictly increasing
    in PTS and every PTS is <= deadline."""
    chosen: dict[int, dict] = {}
    source_pts = np.asarray(pts)
    for time in requested:
        if time > deadline:
            raise ValueError(f"requested time {time} is after the deadline {deadline}")
        index = int(np.searchsorted(source_pts, time, side="right")) - 1
        if index < 0:
            raise ValueError(f"no source frame at or before {time}")
        entry = chosen.setdefault(index, {"frame_index": index, "pts": pts[index], "requested": []})
        entry["requested"].append(float(time))
    return [chosen[i] for i in sorted(chosen)]


class _SeekPassedTargetError(RuntimeError):
    """A keyframe seek started after the selected presentation timestamp."""


class MissingFrameError(RuntimeError):
    """A selected frame was never output by the decoder (for example an edit-list tail)."""


def _decode_exact(
    container: InputContainer, frames: list[dict], *, threads: int, seek: bool
) -> dict[int, Image]:
    """Retain only the frozen PTS identities, with no nearest-frame tolerance.

    A backward FFmpeg seek can use keyframe DTS rather than PTS. With frame
    reordering, its first decoded frame can therefore be *after* the requested
    PTS. The caller must reopen the original stream on this specific failure;
    accepting that later frame would violate the acquisition contract.
    """
    from PIL import Image

    stream = container.streams.video[0]
    if not stream.codec_context.is_open:
        stream.thread_type = "AUTO"
        if threads:
            stream.thread_count = threads
    assert stream.time_base is not None
    base = float(stream.time_base)
    if seek:
        container.seek(int(frames[0]["pts"] / base), stream=stream, backward=True, any_frame=False)
    out, position = {}, 0
    first_presentation = True
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        timestamp = float(frame.pts) * base
        target = frames[position]
        if seek and first_presentation and timestamp > target["pts"]:
            raise _SeekPassedTargetError(
                f"keyframe seek passed selected PTS {target['pts']}: first PTS {timestamp}"
            )
        first_presentation = False
        if timestamp < target["pts"]:
            continue
        # Both values are source integer PTS multiplied by the same stream
        # time base. Exact equality preserves the selected packet identity;
        # even a sub-microsecond future frame must not be substituted.
        if timestamp != target["pts"]:
            raise RuntimeError(f"selected PTS {target['pts']} not decoded (passed {timestamp})")
        out[target["frame_index"]] = Image.fromarray(frame.to_ndarray(format="rgb24"))
        position += 1
        if position == len(frames):
            break
    if position != len(frames):
        missing = frames[position]
        raise MissingFrameError(
            f"decoded {position} of {len(frames)} selected frames; "
            f"missing frame_index {missing['frame_index']} at PTS {missing['pts']}"
        )
    return out


def decode_selected(mp4: Path | dict, frames: list[dict], *, threads: int = 0) -> dict[int, Image]:
    """Read exactly the selected PTS, normally seeking for each sparse frame.

    If the container's keyframe index lands after a target, reopen without a
    seek and decode the remaining selected frames in one pass. This preserves
    source identities even for streams whose seek index uses reordered DTS.
    No frame after a selected PTS is returned as its substitute.
    """
    selected = sorted(frames, key=lambda item: item["pts"])
    if not selected:
        return {}
    out = {}
    try:
        with open_video(mp4) as container:
            for position, target in enumerate(selected):
                try:
                    out.update(_decode_exact(container, [target], threads=threads, seek=True))
                except _SeekPassedTargetError:
                    # Reopening (not seeking to zero) is deliberate: nonzero or
                    # negative stream starts and edit lists must remain intact.
                    with open_video(mp4) as original:
                        out.update(
                            _decode_exact(
                                original, selected[position:], threads=threads, seek=False
                            )
                        )
                    break
    except RuntimeError as exc:
        kind = MissingFrameError if isinstance(exc, MissingFrameError) else RuntimeError
        raise kind(f"{mp4}: {exc}") from exc
    return out


def decode_sequence(
    media: Path | str | dict, frames: list[dict], *, threads: int = 1
) -> dict[int, Image]:
    """Decode a fixed-cadence episode, retaining its exact selected frames.

    Usually this seeks once and decodes forward. On a keyframe DTS/PTS seek
    overshoot only, reopen from the original start and retain the same frozen
    identities. Missing frames after a successful start still fail loudly.
    """
    selected = sorted(frames, key=lambda item: item["pts"])
    if not selected:
        return {}
    try:
        try:
            with open_video(media) as container:
                return _decode_exact(container, selected, threads=threads, seek=True)
        except _SeekPassedTargetError:
            with open_video(media) as original:
                return _decode_exact(original, selected, threads=threads, seek=False)
    except RuntimeError as exc:
        kind = MissingFrameError if isinstance(exc, MissingFrameError) else RuntimeError
        raise kind(f"{media}: {exc}") from exc


def decode_grouped(media: str, frames: list[dict]) -> dict:
    """decode_selected's frames, decoded once per keyframe its per-frame seeks land on:
    each frame still reaches the decoder through the same packets from the same keyframe, so it is
    identical, but the frames after one keyframe share a single forward pass."""
    selected = sorted(frames, key=lambda item: item["pts"])
    if not selected:
        return {}
    landings = []
    with open_video(media) as container:
        stream = container.streams.video[0]
        base = float(stream.time_base)
        for target in selected:
            container.seek(int(target["pts"] / base), stream=stream, backward=True, any_frame=False)
            packet = next(container.demux(stream), None)
            landings.append(None if packet is None else (packet.pos, packet.dts, packet.pts))
    groups = [
        [t for _, t in run]
        for _, run in itertools.groupby(zip(landings, selected), key=lambda pair: pair[0])
    ]
    out: dict = {}
    try:
        with open_video(media) as container:
            for k, group in enumerate(groups):
                try:
                    out.update(_decode_exact(container, group, threads=0, seek=True))
                except _SeekPassedTargetError:
                    with open_video(media) as original:
                        rest = [t for g in groups[k:] for t in g]
                        out.update(_decode_exact(original, rest, threads=0, seek=False))
                    break
    except RuntimeError as exc:
        kind = MissingFrameError if isinstance(exc, MissingFrameError) else RuntimeError
        raise kind(f"{media}: {exc}") from exc
    return out


def output_pts(media: str, *, frame_limit: int | None = None) -> set[float]:
    """Real output PTS; a cutoff fallback never reads beyond its declared prefix."""
    import av

    with av.open(media) as container:
        stream = container.streams.video[0]
        base = float(stream.time_base)
        return {
            float(frame.pts) * base
            for frame in itertools.islice(container.decode(stream), frame_limit)
            if frame.pts is not None
        }
