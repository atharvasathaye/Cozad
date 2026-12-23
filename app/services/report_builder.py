from typing import List, Optional, Tuple

from app.schemas import AnalysisReport, ModelSignal, TimelinePoint


def _risk_label(score: float) -> str:
    if score < 0.33:
        return "low"
    if score < 0.66:
        return "medium"
    return "high"


def build_report(
    report_id: str,
    filename: str,
    fps: float,
    frames_analyzed: int,
    approx_duration_sec: float,
    frame_fake_prob: float,
    frame_model_note: Optional[str] = None,
    frame_consistency: float = 1.0,
    frame_scores: Optional[List[Tuple[float, float]]] = None,
) -> AnalysisReport:
    """
    Build the report from the frame detector, the only signal that is scored.

    - manipulation_probability is the frame detector's trimmed-mean score.
    - temporal_consistency and audio_visual_sync are listed as not yet built;
      they do not feed any score.
    - confidence comes from how consistent the per-frame scores are.
    - the timeline averages the real per-frame scores in each segment.
      frame_scores is a list of (time in seconds, fake probability).
    """
    cnn_score = float(min(1.0, max(0.0, frame_fake_prob)))

    signals: List[ModelSignal] = [
        ModelSignal(
            name="frame_artifacts_cnn",
            score=cnn_score,
            note=frame_model_note or "Frame detector (pretrained)",
        ),
        ModelSignal(
            name="temporal_consistency",
            score=0.0,
            note="Not built yet; not used in any score",
        ),
        ModelSignal(
            name="audio_visual_sync",
            score=0.0,
            note="Not built yet; not used in any score",
        ),
    ]

    manipulation_probability = cnn_score

    # With one scored signal there is nothing to disagree with.
    model_agreement = 1.0

    # Confidence: stable frame-level scores => more confidence, within [0.2, 0.95]
    fc = float(min(1.0, max(0.0, frame_consistency)))
    confidence = max(0.20, min(0.95, 0.20 + 0.75 * fc))

    trust_score = int(round((1.0 - manipulation_probability) * 100))
    editorial_risk = _risk_label(manipulation_probability)

    if editorial_risk == "high":
        recommendation = "Do not publish without independent verification; escalate to manual review."
    elif editorial_risk == "medium":
        recommendation = "Proceed with caution; verify source and cross-check with independent evidence."
    else:
        recommendation = "Low manipulation signals detected; continue standard editorial checks."

    timeline = build_timeline(frame_scores or [], approx_duration_sec)

    return AnalysisReport(
        video_id=report_id,
        filename=filename,
        manipulation_probability=round(manipulation_probability, 3),
        trust_score=trust_score,
        confidence=round(confidence, 3),
        model_agreement=round(model_agreement, 3),
        editorial_risk=editorial_risk,  # type: ignore
        recommendation=recommendation,
        signals=signals,
        timeline=timeline,
        frames_analyzed=frames_analyzed,
        fps=round(float(fps), 3),
    )


def build_timeline(
    frame_scores: List[Tuple[float, float]],
    approx_duration_sec: float,
    segments: int = 6,
) -> List[TimelinePoint]:
    """Average the scored frames that fall in each of `segments` equal windows.
    Windows with no scored frame are left out rather than invented."""
    if not frame_scores:
        return []
    end = max(approx_duration_sec, max(t for t, _ in frame_scores))
    seg_len = end / segments if end > 0 else 1.0

    timeline: List[TimelinePoint] = []
    for i in range(segments):
        t0, t1 = i * seg_len, (i + 1) * seg_len
        last = i == segments - 1
        in_seg = [p for t, p in frame_scores if t0 <= t < t1 or (last and t == t1)]
        if not in_seg:
            continue
        seg_score = min(1.0, max(0.0, sum(in_seg) / len(in_seg)))
        timeline.append(
            TimelinePoint(
                t_start_sec=round(t0, 2),
                t_end_sec=round(t1, 2),
                risk_score=round(seg_score, 3),
                risk_label=_risk_label(seg_score),
                top_signal="frame_artifacts_cnn",
            )
        )
    return timeline


def estimate_duration_sec(fps: float, num_frames_saved: int, every_n_frames: int) -> float:
    if fps <= 0:
        return 0.0
    approx_total_frames = num_frames_saved * max(1, every_n_frames)
    return approx_total_frames / fps