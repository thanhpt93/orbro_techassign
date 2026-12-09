"""Phase 08/09: Strictly causal temporal smoothing with K-of-N, consecutive, hysteresis, and cooldown.

Design guarantees:
- Strictly causal: output at frame index ``t`` depends ONLY on frames ``0..t`` (never future frames).
- Per-class independent state machines (``fire`` and ``smoke`` tracked independently).
- Explicit state reset between videos (``reset()`` called on every new video).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TemporalSegment:
    """A contiguous detected fire or smoke segment extracted from a causal state sequence."""

    class_name: str
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    active_frames: int
    peak_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "active_frames": self.active_frames,
            "peak_confidence": round(self.peak_confidence, 4),
        }


class CausalTemporalSmoother:
    """Strictly causal per-class temporal filter with hysteresis and alert cooldown.

    Parameters
    ----------
    method_type:
        One of ``"single_frame"``, ``"consecutive"``, or ``"k_of_n"``.
    activation_threshold:
        Confidence threshold required for a frame to count as a positive hit when inactive.
    deactivation_threshold:
        Lower confidence threshold used for hysteresis once active. Must satisfy
        ``deactivation_threshold <= activation_threshold``. If ``method_type == "single_frame"``,
        hysteresis is disabled (deactivation equals activation).
    min_consecutive_frames:
        Required consecutive positive frames for ``method_type == "consecutive"``.
    k, n:
        Required ``k`` positive frames within the causal sliding window of the last ``n`` frames
        for ``method_type == "k_of_n"``.
    deactivation_patience_frames:
        Number of consecutive frames below ``deactivation_threshold`` required to turn an active
        state off (default ``1`` for immediate deactivation when signal drops below hysteresis floor,
        or higher to bridge brief 1–2 frame flicker). Strictly causal.
    cooldown_seconds:
        Minimum elapsed seconds between newly emitted alert triggers (``alert_triggered=True``).
        Does not suppress the continuous ``is_active`` segment indicator.
    """

    def __init__(
        self,
        *,
        method_type: str = "k_of_n",
        activation_threshold: float = 0.35,
        deactivation_threshold: float | None = 0.20,
        min_consecutive_frames: int = 3,
        k: int = 3,
        n: int = 5,
        deactivation_patience_frames: int = 1,
        cooldown_seconds: float = 5.0,
    ) -> None:
        mtype = str(method_type).strip().lower()
        if mtype not in {"single_frame", "consecutive", "k_of_n"}:
            raise ValueError(f"Unsupported temporal method_type: {method_type!r}")
        self.method_type = mtype
        self.activation_threshold = float(activation_threshold)
        if mtype == "single_frame" or deactivation_threshold is None:
            self.deactivation_threshold = self.activation_threshold
        else:
            self.deactivation_threshold = min(float(deactivation_threshold), self.activation_threshold)
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        self.k = max(1, int(k))
        self.n = max(self.k, int(n))
        self.deactivation_patience_frames = (
            1 if mtype == "single_frame" else max(1, int(deactivation_patience_frames))
        )
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))

        # Mutable causal state (reset per video)
        self._active: bool = False
        self._consecutive_hits: int = 0
        self._consecutive_misses: int = 0
        self._window: deque[int] = deque(maxlen=self.n)
        self._last_alert_time_sec: float | None = None

    def reset(self) -> None:
        """Reset all internal state (must be called at the start of every new video)."""
        self._active = False
        self._consecutive_hits = 0
        self._consecutive_misses = 0
        self._window.clear()
        self._last_alert_time_sec = None

    def update(self, confidence: float, timestamp_sec: float) -> tuple[bool, bool]:
        """Advance causal state by one frame and return ``(is_active, alert_triggered)``."""
        conf = float(confidence)
        ts = float(timestamp_sec)
        hit_act = 1 if conf >= self.activation_threshold else 0

        if self.method_type == "single_frame":
            was_active = self._active
            self._active = bool(hit_act)
            alert_triggered = self._maybe_trigger_alert(ts, newly_activated=(self._active and not was_active))
            return self._active, alert_triggered

        # Update causal evidence buffers
        if hit_act:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0
        self._window.append(hit_act)

        was_active = self._active
        if not self._active:
            if self.method_type == "consecutive":
                should_activate = self._consecutive_hits >= self.min_consecutive_frames
            else:  # k_of_n
                should_activate = sum(self._window) >= self.k

            if should_activate:
                self._active = True
                self._consecutive_misses = 0
        else:
            # Hysteresis: remain active as long as confidence stays above deactivation_threshold
            if conf >= self.deactivation_threshold:
                self._consecutive_misses = 0
            else:
                self._consecutive_misses += 1
                if self._consecutive_misses >= self.deactivation_patience_frames:
                    self._active = False
                    self._consecutive_misses = 0

        alert_triggered = self._maybe_trigger_alert(ts, newly_activated=(self._active and not was_active))
        return self._active, alert_triggered

    def _maybe_trigger_alert(self, timestamp_sec: float, *, newly_activated: bool) -> bool:
        if not newly_activated:
            return False
        if self._last_alert_time_sec is None or (timestamp_sec - self._last_alert_time_sec) >= self.cooldown_seconds:
            self._last_alert_time_sec = timestamp_sec
            return True
        return False


def extract_segments_from_mask(
    *,
    active_mask: list[bool],
    confidences: list[float],
    timestamps_sec: list[float],
    class_name: str,
    frame_duration_sec: float = 0.0,
    merge_gap_sec: float = 0.0,
) -> list[TemporalSegment]:
    """Extract contiguous ``(start_sec, end_sec)`` segments from a causal boolean frame mask.

    If ``merge_gap_sec > 0``, adjacent active runs separated by ``<= merge_gap_sec`` are merged
    for cleaner event-level segment reporting (documented explicitly in outputs).
    """
    n = len(active_mask)
    if n == 0:
        return []

    raw_runs: list[tuple[int, int]] = []
    start_idx: int | None = None
    for idx, is_on in enumerate(active_mask):
        if is_on and start_idx is None:
            start_idx = idx
        elif not is_on and start_idx is not None:
            raw_runs.append((start_idx, idx - 1))
            start_idx = None
    if start_idx is not None:
        raw_runs.append((start_idx, n - 1))

    if not raw_runs:
        return []

    # Optional gap merge for segment consolidation
    merged: list[tuple[int, int]] = [raw_runs[0]]
    for s_idx, e_idx in raw_runs[1:]:
        prev_s, prev_e = merged[-1]
        gap = timestamps_sec[s_idx] - (timestamps_sec[prev_e] + frame_duration_sec)
        if merge_gap_sec > 0.0 and gap <= merge_gap_sec:
            merged[-1] = (prev_s, e_idx)
        else:
            merged.append((s_idx, e_idx))

    segments: list[TemporalSegment] = []
    for s_idx, e_idx in merged:
        start_s = float(timestamps_sec[s_idx])
        end_s = float(timestamps_sec[e_idx]) + max(0.0, float(frame_duration_sec))
        seg_confs = [float(confidences[i]) for i in range(s_idx, e_idx + 1) if active_mask[i]]
        active_cnt = sum(1 for i in range(s_idx, e_idx + 1) if active_mask[i])
        segments.append(
            TemporalSegment(
                class_name=class_name,
                start_frame=s_idx,
                end_frame=e_idx,
                start_sec=start_s,
                end_sec=end_s,
                duration_sec=max(0.0, end_s - start_s),
                active_frames=active_cnt,
                peak_confidence=max(seg_confs) if seg_confs else 0.0,
            )
        )
    return segments


def apply_temporal_smoothing(
    *,
    frame_confidences: list[float],
    timestamps_sec: list[float],
    class_name: str,
    method_config: dict[str, Any],
    activation_threshold: float,
    deactivation_threshold: float | None = None,
    cooldown_seconds: float = 5.0,
    deactivation_patience_frames: int = 1,
    frame_duration_sec: float = 0.0,
    merge_gap_sec: float = 0.0,
) -> dict[str, Any]:
    """Run strictly causal temporal smoothing over a single video's per-frame confidence series."""
    if len(frame_confidences) != len(timestamps_sec):
        raise ValueError("frame_confidences and timestamps_sec must have identical lengths")

    smoother = CausalTemporalSmoother(
        method_type=str(method_config.get("type", "single_frame")),
        activation_threshold=activation_threshold,
        deactivation_threshold=deactivation_threshold,
        min_consecutive_frames=int(method_config.get("min_consecutive_frames", 3)),
        k=int(method_config.get("k", 3)),
        n=int(method_config.get("n", 5)),
        deactivation_patience_frames=deactivation_patience_frames,
        cooldown_seconds=cooldown_seconds,
    )
    smoother.reset()

    active_mask: list[bool] = []
    alert_frames: list[int] = []
    for idx, (conf, ts) in enumerate(zip(frame_confidences, timestamps_sec)):
        is_on, triggered = smoother.update(conf, ts)
        active_mask.append(is_on)
        if triggered:
            alert_frames.append(idx)

    segments = extract_segments_from_mask(
        active_mask=active_mask,
        confidences=frame_confidences,
        timestamps_sec=timestamps_sec,
        class_name=class_name,
        frame_duration_sec=frame_duration_sec,
        merge_gap_sec=merge_gap_sec,
    )

    return {
        "class_name": class_name,
        "method_name": str(method_config.get("name", method_config.get("type", "single_frame"))),
        "method_type": smoother.method_type,
        "activation_threshold": smoother.activation_threshold,
        "deactivation_threshold": smoother.deactivation_threshold,
        "active_mask": active_mask,
        "active_frame_count": sum(1 for x in active_mask if x),
        "alert_trigger_count": len(alert_frames),
        "alert_trigger_frames": alert_frames,
        "segments": segments,
    }
