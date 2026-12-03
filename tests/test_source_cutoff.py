"""Declared decoded-frame cutoffs on the source clock (ocula.data.source_cutoff)."""

from contextlib import contextmanager
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ocula.data import source_clock
from ocula.data.source_cutoff import (
    CONVENTION,
    CUT_SCHEMA,
    INDEX_BASIS,
    cut_legal_indices,
    resolve_frame_cut,
    validate_cutoff_metadata,
    validate_frame_cut,
)


def contract(stop=3):
    return dict(
        schema=CUT_SCHEMA,
        index_basis=INDEX_BASIS,
        convention=CONVENTION,
        stop_exclusive=stop,
        mapping_sha256="a" * 64,
        video_id="video_1",
    )


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"original-mp4-content")
    return path


def fake_decoder(monkeypatch, values, base=Fraction(1, 1000)):
    trace = []

    @contextmanager
    def open_video(_):
        stream = SimpleNamespace(time_base=base, codec_context=SimpleNamespace(thread_count=0))

        class Container:
            streams = SimpleNamespace(video=[stream])

            def decode(self, _stream):
                for i, value in enumerate(values):
                    trace.append(i)
                    yield SimpleNamespace(pts=value, time_base=base)

        yield Container()

    monkeypatch.setattr(source_clock, "open_video", open_video)
    return trace


def test_decoded_ordinal_is_not_sorted_packet_ordinal_or_nominal_fps(monkeypatch, source):
    trace = fake_decoder(monkeypatch, [-10, 0, 40, 90, 150])
    receipt = resolve_frame_cut(source, contract(3))
    assert receipt["kept_integer_pts"] == [-10, 0, 40]
    assert receipt["first_excluded_integer_pts"] == 90
    assert receipt["time_base"] == [1, 1000] and trace == [0, 1, 2, 3]
    # Packet pre-roll and a packet that never produces a frame are not decoded
    # presentation ordinals. The ghost .02s packet must also be excluded.
    packet_pts = [-0.1, -0.01, 0.0, 0.02, 0.04, 0.09, 0.15]
    legal = [2, 3, 4, 5, 6]
    assert cut_legal_indices(packet_pts, legal, receipt) == [2, 4]
    assert not receipt["source_ended_before_or_at_stop"]


@pytest.mark.parametrize("stop", [3, 10])
def test_eof_keeps_only_actual_frames_without_fabricating_boundary(monkeypatch, source, stop):
    fake_decoder(monkeypatch, [0, 40, 120])
    receipt = resolve_frame_cut(source, contract(stop))
    assert receipt["decoded_frames_kept"] == 3
    assert receipt["source_ended_before_or_at_stop"]
    assert receipt["first_excluded_integer_pts"] is None
    assert receipt["kept_integer_pts"] == [0, 40, 120]


@pytest.mark.parametrize("stop", [-2, 0, True, 1.5])
def test_cut_requires_unambiguous_integer_stop(stop):
    with pytest.raises(ValueError):
        validate_frame_cut(contract(stop))


@pytest.mark.parametrize("bench", ["perception_test", "perception_valid", "pt_sub"])
def test_every_perception_bench_name_needs_a_reviewed_cut(bench):
    with pytest.raises(ValueError, match="explicit frame_cut review"):
        validate_cutoff_metadata(dict(bench=bench, video_id="video_1"))
    validate_cutoff_metadata(dict(bench=bench, video_id="video_1", frame_cut=contract()))


def test_legacy_cut_fields_are_refused_rather_than_guessed():
    video = dict(bench="tomato", video_id="video_1", source_frame_stop_exclusive=30)
    with pytest.raises(ValueError, match="legacy cut fields"):
        validate_cutoff_metadata(video)


def test_a_cut_must_be_a_resolved_review_of_this_video():
    with pytest.raises(ValueError, match="another video_id"):
        validate_cutoff_metadata(dict(bench="pt_sub", video_id="video_2", frame_cut=contract()))
    with pytest.raises(ValueError, match="unresolved"):
        validate_frame_cut(dict(contract(), status="pending mapping review"))
    for key in ("video_id", "mapping_sha256"):
        with pytest.raises(ValueError, match=f"requires its {key}"):
            validate_frame_cut({k: v for k, v in contract().items() if k != key})


def test_reviewed_no_cut_needs_no_prefix_decode_or_source_access():
    receipt = resolve_frame_cut("/nonexistent/not-opened.mp4", contract(-1))
    assert not receipt["required"] and receipt["resolution_mode"] == "mapping_not_required"
    assert cut_legal_indices([0, 0.1], [0, 1], receipt) == [0, 1]


def test_real_b_frame_vfr_source_keeps_exact_decoded_prefix(tmp_path):
    media = tmp_path / "bframe-vfr.mp4"
    stamps = [0, 30, 90, 110, 220, 410, 500, 710, 850, 900, 1050, 1200]
    with av.open(str(media), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = 32
        stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.thread_count = 1
        stream.options = {
            "preset": "medium",
            "x264-params": "bframes=2:b-adapt=0:scenecut=0:keyint=12:min-keyint=12",
        }
        for i, stamp in enumerate(stamps):
            array = np.full((32, 32, 3), i * 17, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = stamp
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(media)) as c:
        packets = [p.pts for p in c.demux(c.streams.video[0]) if p.pts is not None]
    assert packets != sorted(packets)  # The fixture actually contains presentation reordering.
    with av.open(str(media)) as c:
        expected = [f.pts for f in c.decode(c.streams.video[0])]
    receipt = resolve_frame_cut(media, contract(5))
    assert receipt["kept_integer_pts"] == expected[:5]
    assert receipt["first_excluded_integer_pts"] == expected[5]
    clock = source_clock.inspect_video(media)["pts"]
    kept = cut_legal_indices(clock, list(range(len(clock))), receipt)
    assert len(kept) == 5
    base = float(Fraction(*receipt["time_base"]))
    assert [clock[k] for k in kept] == [v * base for v in expected[:5]]
    assert max(clock[k] for k in kept) < expected[5] * base
