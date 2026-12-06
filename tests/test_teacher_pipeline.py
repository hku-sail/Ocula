"""End-to-end offline CPU tests for the zero-extra-dependency offline teacher labeling pipeline
(ocula/teacher/{packet,client,export}.py + scripts/label_teacher.py)."""

from __future__ import annotations

import base64
import copy
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from ocula.data.acquisition import (
    MANIFEST_SCHEMA,
    AcquisitionConfig,
    contract_hash,
    media_identity,
    plan_episode_acquisition,
)
from ocula.data.eval_protocol import load_core8
from ocula.data.pairs import validate_pair_timing
from ocula.data.semantic_gaze import validate_semantic_labels
from ocula.teacher import packet as packet_mod
from ocula.teacher.client import TeacherClientConfig, chat_completions_url, endpoint_identity
from ocula.teacher.export import (
    DEFAULT_SCHEMA_PATH,
    project_response,
    validate_teacher_response,
)
from ocula.teacher.packet import (
    build_decision_packet,
    coarse_reference_size,
    decision_indices,
    render_coarse_reference,
    resize_long_side,
)
from ocula.training.predictor_loss import load_candidates, ranked_candidates
from scripts import label_teacher
from scripts.data import build_predictor_split as split_cli
from tests.fakes import write_video


def _make_portable_entry(
    media_root: Path, source: str, video_id: str, *, num_frames: int = 120
) -> dict[str, Any]:
    rel = f"{source}/videos/{video_id}.mp4"
    video_path = media_root / rel
    video_path.parent.mkdir(parents=True, exist_ok=True)
    write_video(video_path, num_frames, size=64)
    duration = num_frames / 30.0
    episode = {
        "source": source,
        "video_id": video_id,
        "parent": f"{source}:{video_id}",
        "media": {"video_path": str(video_path)},
        "media_identity": media_identity({"video_path": str(video_path)}),
        "plan": {
            "legal_start_sec": 0.0,
            "legal_end_sec": duration,
            "query_time_sec": (num_frames - 1) / 30.0,
            "frame_stop_exclusive": num_frames,
        },
        "records": [],
    }
    entry = plan_episode_acquisition(episode, AcquisitionConfig(), allow_unlabeled=True)
    # Convert to portable relative-path contract (no mtime_ns).
    entry["source_contract"]["media"] = {"video_path": rel}
    entry["source_contract"]["media_identity"] = {
        "path": rel,
        "bytes": video_path.stat().st_size,
    }
    entry["source_contract_sha256"] = contract_hash(entry["source_contract"])
    entry["entry_sha256"] = contract_hash({k: v for k, v in entry.items() if k != "entry_sha256"})
    return entry


def test_packet_geometry_matches_protocol_budget():
    assert coarse_reference_size(1920, 1080, 16384) == (170, 96)
    w, h = coarse_reference_size(1080, 1920, 16384)
    assert w * h <= 16384 and h > w
    assert coarse_reference_size(64, 64, 16384) == (64, 64)

    big = Image.new("RGB", (1200, 600), color=(10, 20, 30))
    scaled = resize_long_side(big, 768)
    assert scaled.size == (768, 384)
    small = Image.new("RGB", (320, 240), color=(10, 20, 30))
    assert resize_long_side(small, 768).size == (320, 240)
    coarse = render_coarse_reference(big, 16384)
    assert coarse.width * coarse.height <= 16384


def test_causal_packet_never_accesses_future_frames(tmp_path, monkeypatch):
    media_root = tmp_path / "media"
    entry = _make_portable_entry(media_root, "nextqa", "vid0", num_frames=120)
    clock = entry["plan"]["selected"]
    targets = decision_indices(clock, mode="pair")
    assert targets and targets[0] == 4 and all(t % 2 == 0 and t + 1 < len(clock) for t in targets)

    decoded_calls: list[tuple[float, list[float], list[int]]] = []
    real_decode = packet_mod.decode_sequence

    def spy_decode(media, rows, *, threads=1):
        decoded_calls.append(
            (
                max(float(r["pts"]) for r in rows),
                [float(r["pts"]) for r in rows],
                [int(r["frame_index"]) for r in rows],
            )
        )
        return real_decode(media, rows, threads=threads)

    monkeypatch.setattr(packet_mod, "decode_sequence", spy_decode)

    cache: dict[int, Image.Image] = {}
    for target_idx in targets:
        pkt = build_decision_packet(
            entry,
            target_idx,
            mode="pair",
            media_root=media_root,
            decoded_cache=cache,
        )
        assert pkt.acquisition_mode == "single_and_pair"
        assert pkt.metadata["protocol"] == "ocula_ranked_gaze"
        assert len(pkt.images) == 4  # 3 history frames + 1 coarse reference
        assert all(f["time_seconds"] <= pkt.current_time_seconds for f in pkt.metadata["frames"])
        assert pkt.current_time_seconds < pkt.target_time_seconds
        assert max(pkt.history_frame_ids) < pkt.target_frame_id
        # Verify the decoder call for this decision never crossed current_time_seconds.
        assert decoded_calls[-1][0] <= pkt.current_time_seconds
        assert all(fid < pkt.target_frame_id for fid in decoded_calls[-1][2])
        # Verify decoded PNG payloads are valid RGB images within budgets.
        imgs = [Image.open(io.BytesIO(raw)) for raw in pkt.images]
        assert all(max(im.size) <= 768 for im in imgs[:3])
        assert imgs[3].size == (
            pkt.metadata["coarse_reference"]["width"],
            pkt.metadata["coarse_reference"]["height"],
        )

    # Tampered future PTS in history triggers explicit causal assertion.
    tampered = copy.deepcopy(entry)
    tampered["plan"]["selected"][2]["pts"] = tampered["plan"]["selected"][3]["pts"] + 0.5
    with pytest.raises(AssertionError, match="causal violation"):
        build_decision_packet(tampered, 4, media_root=media_root)


def test_pure_python_validator_and_projection():
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    valid_pair = {
        "candidates": [
            {"x": 0.25, "y": 0.4, "importance": 3, "changing": "yes", "confidence": 0.8},
            {"x": 0.75, "y": 0.6, "importance": 2, "changing": "no", "confidence": 0.9},
        ],
        "pair_candidates": [
            {"index": 1, "importance": 3},
            {"index": 0, "importance": 2},
        ],
    }
    validate_teacher_response(valid_pair, schema, "single_and_pair")
    point, ranked, conf = project_response(valid_pair, "single_and_pair", mode="pair")
    assert point == {"x": 0.75, "y": 0.6}
    assert ranked == [[0.75, 0.6, 3, 0], [0.25, 0.4, 2, 1]]
    assert conf == 0.9

    single_only = dict(valid_pair, pair_candidates=None)
    validate_teacher_response(single_only, schema, "single_only")
    pt_s, ranked_s, conf_s = project_response(single_only, "single_only", mode="single")
    assert pt_s == {"x": 0.25, "y": 0.4} and ranked_s[0] == [0.25, 0.4, 3, 1] and conf_s == 0.8

    for bad, mode in [
        (dict(valid_pair, extra=1), "single_and_pair"),
        (dict(valid_pair, pair_candidates=None), "single_and_pair"),
        (valid_pair, "single_only"),
        (
            {
                "candidates": [
                    {
                        "x": float("nan"),
                        "y": 0.5,
                        "importance": 3,
                        "changing": "yes",
                        "confidence": 0.8,
                    }
                ],
                "pair_candidates": [{"index": 0, "importance": 3}],
            },
            "single_and_pair",
        ),
        (
            {
                "candidates": [
                    {"x": 0.2, "y": 0.2, "importance": 1, "changing": "no", "confidence": 0.5},
                    {"x": 0.8, "y": 0.8, "importance": 3, "changing": "yes", "confidence": 0.5},
                ],
                "pair_candidates": [{"index": 0, "importance": 2}],
            },
            "single_and_pair",
        ),
        (
            {
                "candidates": [
                    {"x": 0.2, "y": 0.2, "importance": 3, "changing": "no", "confidence": 0.5}
                ],
                "pair_candidates": [
                    {"index": 0, "importance": 3},
                    {"index": 0, "importance": 2},
                ],
            },
            "single_and_pair",
        ),
    ]:
        with pytest.raises(ValueError):
            validate_teacher_response(bad, schema, mode)

    assert chat_completions_url("http://127.0.0.1:8000/v1") == (
        "http://127.0.0.1:8000/v1/chat/completions"
    )
    assert chat_completions_url("http://127.0.0.1:8000") == (
        "http://127.0.0.1:8000/v1/chat/completions"
    )
    assert chat_completions_url("https://generativelanguage.googleapis.com/v1beta/openai") == (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    with pytest.raises(ValueError):
        TeacherClientConfig(base_url="http://127.0.0.1:8000", model="m", response_format="xml")


def test_the_client_config_never_shows_its_api_key():
    config = TeacherClientConfig(base_url="http://127.0.0.1:8000", model="m", api_key="secret")
    assert config.resolve_api_key() == "secret" and "secret" not in repr(config)


def _start_mock_teacher_server(*, rate_limited_call=None):
    """Start a local HTTP server mimicking OpenAI-compatible `/v1/chat/completions`."""
    state: dict[str, Any] = {
        "calls": [],
        "lock": threading.Lock(),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            user_content = payload["messages"][1]["content"]
            meta = json.loads(user_content[0]["text"])
            images = user_content[1:]

            # Validate strict causality and image encoding on the server side too.
            assert self.path == "/v1/chat/completions"
            assert payload["temperature"] == 0.0
            assert len(images) == len(meta["frames"]) + 1
            for part in images:
                url = part["image_url"]["url"]
                assert url.startswith("data:image/png;base64,")
                decoded = base64.b64decode(url.split(",", 1)[1])
                assert decoded.startswith(b"\x89PNG\r\n\x1a\n")
            assert all(f["time_seconds"] <= meta["current_time_seconds"] for f in meta["frames"])
            assert meta["current_time_seconds"] < meta["target_time_seconds"]

            target_fid = meta["planned_acquisition"]["frames"][0]["frame_id"]
            with state["lock"]:
                call_index = len(state["calls"])
                state["calls"].append(
                    {
                        "auth": self.headers.get("Authorization"),
                        "model": payload["model"],
                        "response_format": payload["response_format"]["type"],
                        "target_frame_id": target_fid,
                    }
                )

            if call_index == rate_limited_call:
                self.send_error(429, "test quota exhausted")
                return

            # Inject deterministic faults on two specific calls to test automatic masking:
            # call 1 -> invalid out-of-range coordinate; call 2 -> model-reported unusable frame.
            if call_index == 1:
                content = json.dumps(
                    {
                        "candidates": [
                            {
                                "x": 1.4,
                                "y": 0.5,
                                "importance": 3,
                                "changing": "yes",
                                "confidence": 0.9,
                            }
                        ],
                        "pair_candidates": [{"index": 0, "importance": 3}],
                    }
                )
            elif call_index == 2:
                content = json.dumps({"status": "unusable", "reason": "completely black frame"})
            else:
                mode = meta["planned_acquisition"]["mode"]
                resp_obj: dict[str, Any] = {
                    "candidates": [
                        {
                            "x": 0.3,
                            "y": 0.4,
                            "importance": 3,
                            "changing": "yes",
                            "confidence": 0.85,
                        },
                        {
                            "x": 0.7,
                            "y": 0.6,
                            "importance": 2,
                            "changing": "no",
                            "confidence": 0.92,
                        },
                    ],
                    "pair_candidates": (
                        [{"index": 1, "importance": 3}, {"index": 0, "importance": 2}]
                        if mode == "single_and_pair"
                        else None
                    ),
                }
                content = json.dumps(resp_obj)

            if payload["response_format"]["type"] == "json_schema":
                wire = payload["response_format"]["json_schema"]["schema"]
                usable, unusable = wire["properties"]["result"]["anyOf"]
                assert wire["required"] == ["result"] and usable["required"] == [
                    "candidates",
                    "pair_candidates",
                ]
                assert unusable["properties"]["status"]["enum"] == ["unusable"]
                content = json.dumps({"result": json.loads(content)})
            body = json.dumps(
                {
                    "id": f"chatcmpl-{call_index}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state


def test_end_to_end_cli_resume_masking_and_downstream_validators(tmp_path, monkeypatch):
    media_root = tmp_path / "media"
    entries = [
        _make_portable_entry(media_root, "nextqa", "n0", num_frames=120),
        _make_portable_entry(media_root, "nextqa", "n1", num_frames=120),
        _make_portable_entry(media_root, "perception_test", "p0", num_frames=120),
        _make_portable_entry(media_root, "perception_test", "p1", num_frames=120),
    ]
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "complete": True,
        "config": entries[0]["plan"]["config"],
        "splits": {"fit": entries},
        "fit": entries,
    }
    manifest["manifest_sha256"] = contract_hash(manifest)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setenv("TEST_TEACHER_KEY", "secret-token")
    server, state = _start_mock_teacher_server()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    out_dir = tmp_path / "teacher_out"
    try:
        # Step 1: Label first 2 videos with --limit 2 (simulates partial progress before resume).
        summary1 = label_teacher.main(
            [
                "--manifest",
                str(manifest_path),
                "--media-root",
                str(media_root),
                "--base-url",
                base_url,
                "--model",
                "Qwen/Qwen3-VL-32B-Instruct",
                "--api-key-env",
                "TEST_TEACHER_KEY",
                "--concurrency",
                "1",
                "--validate-media",
                "--limit",
                "2",
                "--out",
                str(out_dir),
            ]
        )
        per_video = len(decision_indices(entries[0]["plan"]["selected"], mode="pair"))
        assert per_video == 5  # 14 frames at 0.3 s -> pair targets [4, 6, 8, 10, 12]
        assert summary1["videos"] == 2 and summary1["labeled_videos"] == 2
        assert summary1["resumed_videos"] == 0
        calls_after_first = len(state["calls"])
        assert calls_after_first == 2 * per_video
        assert all(c["auth"] == "Bearer secret-token" for c in state["calls"])
        assert all(c["response_format"] == "json_schema" for c in state["calls"])

        # Without --resume, re-running into the same directory fails loudly.
        with pytest.raises(FileExistsError):
            label_teacher.main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--media-root",
                    str(media_root),
                    "--base-url",
                    base_url,
                    "--model",
                    "Qwen/Qwen3-VL-32B-Instruct",
                    "--out",
                    str(out_dir),
                ]
            )

        # Step 2: Resume over all 4 videos — first 2 are reused from atomic ledgers (0 new calls).
        summary2 = label_teacher.main(
            [
                "--manifest",
                str(manifest_path),
                "--media-root",
                str(media_root),
                "--base-url",
                base_url,
                "--model",
                "Qwen/Qwen3-VL-32B-Instruct",
                "--api-key-env",
                "TEST_TEACHER_KEY",
                "--response-format",
                "json_object",
                "--concurrency",
                "2",
                "--resume",
                "--out",
                str(out_dir),
            ]
        )
        assert summary2["videos"] == 4
        assert summary2["resumed_videos"] == 2 and summary2["labeled_videos"] == 2
        assert summary2["masked_frames"] == 2
        assert summary2["labelled_frames"] == 4 * per_video - 2
        calls_after_second = len(state["calls"])
        assert calls_after_second == 4 * per_video
        assert all(c["response_format"] == "json_object" for c in state["calls"][2 * per_video :])

        first_labels = (out_dir / "labels.jsonl").read_bytes()
        first_cands = (out_dir / "candidates.jsonl").read_bytes()
        first_proto = (out_dir / "protocol.json").read_bytes()

        # Step 3: Idempotent --resume makes 0 HTTP calls and writes identical artifacts.
        summary3 = label_teacher.main(
            [
                "--manifest",
                str(manifest_path),
                "--media-root",
                str(media_root),
                "--base-url",
                base_url,
                "--model",
                "Qwen/Qwen3-VL-32B-Instruct",
                "--resume",
                "--out",
                str(out_dir),
            ]
        )
        assert summary3["resumed_videos"] == 4 and summary3["labeled_videos"] == 0
        assert len(state["calls"]) == calls_after_second
        assert (out_dir / "labels.jsonl").read_bytes() == first_labels
        assert (out_dir / "candidates.jsonl").read_bytes() == first_cands
        assert (out_dir / "protocol.json").read_bytes() == first_proto
    finally:
        server.shutdown()
        server.server_close()

    # Check clean teacher_meta and explicit quarantine reasons for the two bad frames.
    label_rows = [
        json.loads(line) for line in (out_dir / "labels.jsonl").read_text().splitlines() if line
    ]
    assert len(label_rows) == 4
    all_masked_reasons = []
    for row in label_rows:
        for meta in row["teacher_meta"].values():
            assert set(meta) == {"current_time_seconds", "target_time_seconds", "confidence"}
        all_masked_reasons.extend(row["masked_frames"].values())
    assert any("schema_validation_failed" in r for r in all_masked_reasons)
    assert any("completely black frame" in r for r in all_masked_reasons)

    # Verify direct compatibility with all downstream Ocula validators + build_predictor_split.py.
    total_labelled = 4 * per_video - 2
    protocol = json.loads((out_dir / "protocol.json").read_text(encoding="utf-8"))
    sem_audit = validate_semantic_labels(out_dir / "labels.jsonl", entries, protocol)
    assert sem_audit["videos"] == 4 and sem_audit["labelled_frames"] == total_labelled
    timing_audit = validate_pair_timing(entries, out_dir / "labels.jsonl", pairs=4)
    assert timing_audit["entries"] == 4 and timing_audit["checked_decisions"] == total_labelled
    loaded_cands = load_candidates(out_dir / "candidates.jsonl", entries)
    assert len(loaded_cands) == 4 and sum(len(v) for v in loaded_cands.values()) == total_labelled

    core8_dir = tmp_path / "core8"
    core8_dir.mkdir()
    for name in load_core8()["datasets"]:
        (core8_dir / f"{name}.jsonl").write_text("", encoding="utf-8")
    split_out = tmp_path / "predictor_split"
    split_cli.main(
        [
            "--manifest",
            str(manifest_path),
            "--labels",
            str(out_dir / "labels.jsonl"),
            "--candidates",
            str(out_dir / "candidates.jsonl"),
            "--label-protocol",
            str(out_dir / "protocol.json"),
            "--core8",
            str(core8_dir),
            "--sources",
            "nextqa",
            "perception_test",
            "--dev-per-source",
            "1",
            "--seed",
            "47",
            "--out",
            str(split_out),
        ]
    )
    split_summary = json.loads((split_out / "summary.json").read_text(encoding="utf-8"))
    assert split_summary["splits"]["fit"]["records"] == 2
    assert split_summary["splits"]["dev"]["records"] == 2
    assert (
        split_summary["splits"]["fit"]["semantic"]["labelled_frames"]
        + split_summary["splits"]["dev"]["semantic"]["labelled_frames"]
        == total_labelled
    )


def test_resume_retries_only_outstanding_decisions_after_http_429(tmp_path):
    media = tmp_path / "media"
    entry = _make_portable_entry(media, "nextqa", "video")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "complete": True,
        "config": entry["plan"]["config"],
        "splits": {"fit": [entry]},
    }
    manifest["manifest_sha256"] = contract_hash(manifest)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    out = tmp_path / "labels"
    server, state = _start_mock_teacher_server(rate_limited_call=3)
    args = [
        "--manifest",
        str(path),
        "--media-root",
        str(media),
        "--out",
        str(out),
        "--model",
        "teacher",
        "--base-url",
        f"http://127.0.0.1:{server.server_port}/v1",
        "--concurrency",
        "5",
        "--max-retries",
        "0",
    ]
    try:
        with pytest.raises(RuntimeError, match=r"HTTP 429.*--resume"):
            label_teacher.main(args)
        ledger = next((out / "ledger").glob("*.jsonl"))
        partial = json.loads(ledger.read_text())
        failed = state["calls"][3]["target_frame_id"]
        assert not partial["complete"] and len(partial["resolved_frames"]) == 4
        assert (
            str(failed) not in partial["masked_frames"]
            and str(failed) not in partial["teacher_meta"]
        )
        assert not (out / "labels.jsonl").exists()
        label_teacher.main([*args, "--resume"])
        assert [c["target_frame_id"] for c in state["calls"][5:]] == [failed]
        complete = json.loads(ledger.read_text())
        assert complete["complete"] and set(complete["resolved_frames"]) == set(
            complete["teacher_meta"]
        )
        assert partial["masked_frames"] == complete["masked_frames"]
        assert str(failed) in complete["frames"]
        label_teacher.main([*args, "--resume"])
        assert len(state["calls"]) == 6
        # A different model cannot silently reuse the previous teacher decisions.
        label_teacher.main([*args, "--resume", "--model", "other"])
        assert len(state["calls"]) == 11
        single = tmp_path / "single"
        label_teacher.main([*args, "--mode", "single", "--out", str(single)])
        protocol = json.loads((single / "protocol.json").read_text())
        single_row = json.loads((single / "labels.jsonl").read_text())
        expected = [str(row["frame_index"]) for row in entry["plan"]["selected"][3:]]
        assert single_row["resolved_frames"] == expected
        assert validate_semantic_labels(single / "labels.jsonl", [entry], protocol)[
            "labelled_frames"
        ] == len(expected)
        assert all(point == {"x": 0.3, "y": 0.4} for point in single_row["frames"].values())
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(("field", "value"), [("index", False), ("index", 1), ("importance", True)])
def test_pair_indices_and_priorities_require_bounded_integers(field, value):
    response = {
        "candidates": [dict(x=0.2, y=0.4, confidence=0.8, importance=3, changing="no")],
        "pair_candidates": [dict(index=0, importance=3)],
    }
    response["pair_candidates"][0][field] = value
    with pytest.raises(ValueError):
        validate_teacher_response(
            response, json.loads(DEFAULT_SCHEMA_PATH.read_text()), "single_and_pair"
        )


def test_nearby_alternatives_keep_distinct_evidence_and_exact_duplicates_share_weight():
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text())
    first = dict(x=0.1, y=0.1, confidence=0.7, importance=3, changing="no")
    near = dict(first, x=0.101, importance=2)
    duplicate = dict(first, importance=1)
    response = {"candidates": [first, near, duplicate], "pair_candidates": None}
    validate_teacher_response(response, schema, "single_only")
    _, raw, _ = project_response(response, "single_only", mode="single")
    values, weights = ranked_candidates(raw)
    assert len(raw) == 3 and [v[0] for v in values] == [0.1, 0.101]
    assert weights.tolist() == pytest.approx([2 / 3, 1 / 3])
    for invalid in (float("inf"), float("-inf"), True, 10**400):
        response["candidates"][0] = dict(first, confidence=invalid)
        with pytest.raises(ValueError):
            validate_teacher_response(response, schema, "single_only")


def test_cache_distinguishes_services_without_retaining_credentials():
    url = chat_completions_url("https://user:pass@example.org/service/v1?key=example")
    assert url.endswith("/service/v1/chat/completions?key=example")
    local = endpoint_identity(url)
    assert local == endpoint_identity("https://example.org/service/v1/chat/completions?key=changed")
    assert local != endpoint_identity("https://other.example/service/v1/chat/completions")
    assert local != endpoint_identity("https://example.org/another/v1/chat/completions")
