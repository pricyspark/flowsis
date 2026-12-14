from datasets import Dataset

from experiments.evaluate_aligned_refiners import (
    FrameResult,
    annotate_recovery,
    split_overlap,
)


def test_recovery_keeps_track_identity_and_records_reviewed_empty_frames() -> None:
    def frame(index: int, event: str, target: str | None) -> FrameResult:
        return {
            "video_id": "recording",
            "clip_start": 0,
            "frame_index": index,
            "target_id": target,
            "event": event,
            "selected_query": None,
            "selected_track_id": None,
            "dice": None,
            "foreground": {},
            "gap_offset": None,
            "recovery_after": None,
            "recovery_offset": None,
            "empty_offset": None,
        }

    events = (
        ("observed", "a"),
        ("detector_miss", "a"),
        ("occluded", "a"),
        ("observed", "a"),
        ("observed", "a"),
        ("selection_miss", "a"),
        ("observed", "b"),
        ("reviewed_empty", None),
        ("reviewed_empty", None),
        ("unscored", None),
        ("reviewed_empty", None),
    )
    rows = [frame(index, event, target) for index, (event, target) in enumerate(events)]
    annotate_recovery(rows)
    assert [rows[index]["gap_offset"] for index in (1, 2, 5)] == [1, 2, 1]
    assert [rows[index]["recovery_offset"] for index in (3, 4, 6)] == [1, 2, None]
    assert rows[3]["recovery_after"] == "occluded"
    assert [rows[index]["empty_offset"] for index in (7, 8, 10)] == [1, 2, None]


def test_split_overlap_checks_recordings_and_shared_sessions() -> None:
    train = Dataset.from_dict(
        {"video_id": ["old"], "capture_session_id": ["shared"], "sample_id": [""]}
    )
    evaluation = Dataset.from_dict(
        {"video_id": ["new"], "capture_session_id": ["shared"], "sample_id": [""]}
    )
    assert split_overlap(train, evaluation) == {
        "video_id": [],
        "capture_session_id": ["shared"],
        "sample_id": [],
    }
