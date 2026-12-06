"""Source decoding returns exactly the selected presentation frames, never a later one."""

import tarfile
from contextlib import contextmanager
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ocula.data import source_clock
from ocula.data.eval_protocol import uniform_indices
from ocula.data.source_clock import (
    MissingFrameError,
    decode_grouped,
    decode_selected,
    inspect_video,
    output_pts,
)
from tests.fakes import write_video


def reordered_video(path):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.codec_context.max_b_frames = 2
        stream.codec_context.gop_size = 30
        for index in range(48):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), index * 3, dtype=np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = index + 1, Fraction(1, 24)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.mark.parametrize("decoder", [source_clock.decode_sequence, source_clock.decode_selected])
@pytest.mark.parametrize("archive", [False, True])
def test_native_reordered_keyframe_preserves_selected_pixels(tmp_path, decoder, archive):
    path = tmp_path / "reordered.mp4"
    reordered_video(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None
        base = float(stream.time_base)
        packets = [
            (p.pts, p.dts, p.is_keyframe) for p in container.demux(stream) if p.pts is not None
        ]
    keyframe = [packet for packet in packets if packet[2]][1]
    assert keyframe[1] is not None
    # This PTS exists before the next keyframe, but at/after its DTS.
    target = max(pts for pts, _, _ in packets if keyframe[1] <= pts < keyframe[0]) * base
    pts = source_clock.inspect_video(path)["pts"]
    selected = source_clock.select_frames(pts, [target, pts[15], pts[30]], pts[-1])
    with av.open(str(path)) as container:
        expected = {}
        for frame in container.decode(container.streams.video[0]):
            assert frame.pts is not None
            expected[float(frame.pts) * base] = frame.to_ndarray(format="rgb24")
    media = path
    if archive:
        tar_path = tmp_path / "source.tar"
        with tarfile.open(tar_path, "w") as handle:
            handle.add(path, arcname="source.mp4")
        with tarfile.open(tar_path) as handle:
            member = handle.getmember("source.mp4")
            media = dict(
                media_container=str(tar_path),
                media_offset=member.offset_data,
                media_bytes=member.size,
            )
    decoded = decoder(media, selected)
    assert set(decoded) == {row["frame_index"] for row in selected}
    for row in selected:
        np.testing.assert_array_equal(np.asarray(decoded[row["frame_index"]]), expected[row["pts"]])


def fake_video(monkeypatch, *, original, seeked, time_base=Fraction(1, 1)):
    opens, conversions = [], []

    class Frame:
        def __init__(self, pts):
            self.pts = pts

        def to_ndarray(self, *, format):
            conversions.append(self.pts)
            return np.full((2, 2, 3), self.pts, dtype=np.uint8)

    class Container:
        def __init__(self):
            self.sought = False
            self.streams = SimpleNamespace(
                video=[
                    SimpleNamespace(
                        time_base=time_base, codec_context=SimpleNamespace(is_open=False)
                    )
                ]
            )

        def seek(self, offset, **kwargs):
            self.sought = True

        def decode(self, stream):
            return iter(Frame(value) for value in (seeked if self.sought else original))

    @contextmanager
    def open_video(media):
        container = Container()
        opens.append(container)
        yield container

    monkeypatch.setattr(source_clock, "open_video", open_video)
    return opens, conversions


@pytest.mark.parametrize("decoder", [source_clock.decode_sequence, source_clock.decode_selected])
def test_submicrosecond_seek_overshoot_reopens_without_future_substitution(monkeypatch, decoder):
    opens, conversions = fake_video(
        monkeypatch, original=[0, 1, 2], seeked=[2], time_base=Fraction(1, 10_000_000)
    )
    decoded = decoder("fake", [dict(frame_index=1, pts=1e-7)])
    assert np.asarray(decoded[1]).min() == 1
    assert len(opens) == 2 and not opens[1].sought
    assert conversions == [1]


def test_missing_pts_after_valid_start_still_fails_without_restart(monkeypatch):
    opens, _ = fake_video(monkeypatch, original=[0, 2], seeked=[0, 2])
    with pytest.raises(RuntimeError, match=r"selected PTS 1\.0 not decoded"):
        source_clock.decode_sequence(
            "fake", [dict(frame_index=0, pts=0.0), dict(frame_index=1, pts=1.0)]
        )
    assert len(opens) == 1


def test_missing_pts_after_reopen_still_fails_without_nearest_frame(monkeypatch):
    opens, conversions = fake_video(monkeypatch, original=[0, 2], seeked=[2])
    with pytest.raises(RuntimeError, match=r"selected PTS 1\.0 not decoded"):
        source_clock.decode_sequence("fake", [dict(frame_index=1, pts=1.0)])
    assert len(opens) == 2
    assert conversions == []


@pytest.mark.parametrize("decoder", [decode_selected, source_clock.decode_sequence, decode_grouped])
def test_a_frame_the_decoder_never_outputs_is_a_missing_frame_error(tmp_path, decoder):
    path = tmp_path / "ramp.mp4"
    write_video(path, 12, size=32)
    pts = inspect_video(path)["pts"]
    past_the_end = dict(frame_index=12, pts=2 * pts[-1] - pts[-2])
    with pytest.raises(MissingFrameError, match="missing frame_index 12") as error:
        decoder(str(path), [dict(frame_index=0, pts=pts[0]), past_the_end])
    assert str(error.value).startswith(f"{path}: ")


def test_no_pixel_decode_after_last_selected_frame(monkeypatch):
    _, conversions = fake_video(monkeypatch, original=[0, 1, 2, 3], seeked=[0, 1, 2, 3])
    source_clock.decode_sequence("fake", [dict(frame_index=1, pts=1.0)])
    assert conversions == [1]


def test_output_pts_matches_decoded_frames(tmp_path):
    path = tmp_path / "ramp.mp4"
    write_video(path, 12, size=32)
    output = output_pts(str(path))
    assert len(output) == 12 and output <= set(inspect_video(path)["pts"])


def test_decode_grouped_matches_decode_selected(tmp_path):
    path = tmp_path / "ramp.mp4"
    write_video(path, 120, size=64)  # several keyframe groups
    pts = inspect_video(path)["pts"]
    rows = [dict(frame_index=i, pts=pts[i]) for i in uniform_indices(len(pts), 50)]
    a, b = decode_selected(path, rows), decode_grouped(str(path), rows)
    assert a.keys() == b.keys() and all(
        np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a
    )
