"""Report scoring and timeline. Pure Python: no model, video or ffprobe needed."""
import pytest

from app.services.report_builder import build_report, build_timeline


def _report(prob=0.8, consistency=1.0, scores=None, duration=12.0):
    return build_report(
        report_id="r1", filename="clip.mp4", fps=30.0, frames_analyzed=12,
        approx_duration_sec=duration, frame_fake_prob=prob,
        frame_consistency=consistency, frame_scores=scores,
    )


def test_score_comes_from_the_frame_detector_only():
    r = _report(prob=0.8)
    assert r.manipulation_probability == pytest.approx(0.8)
    assert r.trust_score == 20
    assert r.editorial_risk == "high"
    unscored = [s for s in r.signals if s.name != "frame_artifacts_cnn"]
    assert all(s.score == 0.0 and "not used" in s.note for s in unscored)


def test_report_is_the_same_for_the_same_input():
    scores = [(0.5, 0.2), (6.5, 0.9)]
    assert _report(scores=scores) == _report(scores=scores)


@pytest.mark.parametrize("consistency, expected", [(0.0, 0.20), (1.0, 0.95), (0.5, 0.575)])
def test_confidence_tracks_frame_consistency(consistency, expected):
    assert _report(consistency=consistency).confidence == pytest.approx(expected)


def test_timeline_averages_real_frame_scores_per_segment():
    # 12 s video, 6 segments of 2 s; frames only in the first and last segment
    tl = build_timeline([(0.0, 0.1), (1.0, 0.3), (11.0, 0.9), (12.0, 0.7)], 12.0)
    assert [(p.t_start_sec, p.t_end_sec) for p in tl] == [(0.0, 2.0), (10.0, 12.0)]
    assert tl[0].risk_score == pytest.approx(0.2) and tl[0].risk_label == "low"
    assert tl[1].risk_score == pytest.approx(0.8) and tl[1].risk_label == "high"


def test_timeline_is_empty_without_frame_scores():
    assert build_timeline([], 10.0) == []
    assert _report(scores=None).timeline == []
