"""Unit tests for Phase 08/09 strictly causal temporal smoothing and video event matching."""

from __future__ import annotations

from fire_smoke.temporal_smoothing import (
    CausalTemporalSmoother,
    apply_temporal_smoothing,
    extract_segments_from_mask,
)
from fire_smoke.video_evaluation import GroundTruthEvent, match_events_one_to_one


def test_strict_causality_no_future_leakage():
    """Mutating any frame after index t must never alter smoothed outputs at indices 0..t."""
    confs_a = [0.0, 0.45, 0.10, 0.50, 0.42, 0.30, 0.15, 0.05, 0.0, 0.0]
    confs_b = confs_a[:6] + [0.99, 0.99, 0.99, 0.99]  # drastically mutate future frames 6..9
    ts = [i * 0.1 for i in range(len(confs_a))]
    mcfg = {"name": "k_of_n_3_of_5", "type": "k_of_n", "k": 3, "n": 5}

    res_a = apply_temporal_smoothing(
        frame_confidences=confs_a,
        timestamps_sec=ts,
        class_name="fire",
        method_config=mcfg,
        activation_threshold=0.40,
        deactivation_threshold=0.20,
        cooldown_seconds=5.0,
    )
    res_b = apply_temporal_smoothing(
        frame_confidences=confs_b,
        timestamps_sec=ts,
        class_name="fire",
        method_config=mcfg,
        activation_threshold=0.40,
        deactivation_threshold=0.20,
        cooldown_seconds=5.0,
    )
    assert res_a["active_mask"][:6] == res_b["active_mask"][:6]


def test_k_of_n_suppresses_isolated_spikes_and_hysteresis_bridges_dip():
    """Isolated single-frame spike is rejected; 3-of-5 activates and hysteresis holds >= 0.20."""
    # Frame 0: isolated spike (rejected, leaves 5-frame window by frame 5)
    # Frames 5,6,7: 3 hits -> activates at frame 7
    # Frame 8: dip to 0.25 (>= 0.20 deactivation) -> stays active via hysteresis
    # Frame 9: drop to 0.10 (< 0.20) -> deactivates
    confs = [0.85, 0.0, 0.0, 0.0, 0.0, 0.50, 0.45, 0.42, 0.25, 0.10]
    ts = [i * 0.1 for i in range(len(confs))]
    mcfg = {"name": "k_of_n_3_of_5", "type": "k_of_n", "k": 3, "n": 5}

    res = apply_temporal_smoothing(
        frame_confidences=confs,
        timestamps_sec=ts,
        class_name="fire",
        method_config=mcfg,
        activation_threshold=0.40,
        deactivation_threshold=0.20,
        cooldown_seconds=5.0,
        frame_duration_sec=0.1,
    )
    expected = [False, False, False, False, False, False, False, True, True, False]
    assert res["active_mask"] == expected
    assert len(res["segments"]) == 1
    seg = res["segments"][0]
    assert seg.start_frame == 7
    assert seg.end_frame == 8
    assert seg.active_frames == 2


def test_consecutive_reset_and_cooldown():
    """Verify consecutive activation, cooldown suppression, and clean reset between videos."""
    smoother = CausalTemporalSmoother(
        method_type="consecutive",
        activation_threshold=0.40,
        deactivation_threshold=0.20,
        min_consecutive_frames=3,
        cooldown_seconds=5.0,
    )
    # Activate at t=2.0s (frames 0,1,2) -> alert triggers
    assert smoother.update(0.5, 0.0) == (False, False)
    assert smoother.update(0.5, 1.0) == (False, False)
    assert smoother.update(0.5, 2.0) == (True, True)
    # Drop off at t=3.0s
    assert smoother.update(0.0, 3.0) == (False, False)
    # Re-activate at t=6.0s (4.0s since last alert < 5.0s cooldown) -> active=True, alert=False
    assert smoother.update(0.5, 4.0) == (False, False)
    assert smoother.update(0.5, 5.0) == (False, False)
    assert smoother.update(0.5, 6.0) == (True, False)

    # Reset for next video: state and cooldown cleared completely
    smoother.reset()
    assert smoother.update(0.5, 0.0) == (False, False)
    assert smoother.update(0.5, 0.5) == (False, False)
    assert smoother.update(0.5, 1.0) == (True, True)


def test_event_matching_spurious_vs_fragment_and_onset_delay():
    """Verify one-to-one event matching, spurious vs fragment FP breakdown, and onset delay."""
    mask = [True, True, False, False, True, True, False, True, True]
    confs = [0.6, 0.6, 0.0, 0.0, 0.8, 0.8, 0.0, 0.7, 0.7]
    ts = [0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5, 4.5, 5.0]
    segs = extract_segments_from_mask(
        active_mask=mask,
        confidences=confs,
        timestamps_sec=ts,
        class_name="fire",
        frame_duration_sec=0.5,
    )
    # Segment 0: [0.0, 1.0] (spurious FP in negative window)
    # Segment 1: [2.5, 3.5] (matches GT [2.0, 6.0], onset delay = 0.5s)
    # Segment 2: [4.5, 5.5] (fragment duplicate overlapping same GT)
    gt = [GroundTruthEvent("v1.mp4", "e1", "fire", 2.0, 6.0)]
    res = match_events_one_to_one(predicted_segments=segs, gt_events=gt, min_overlap_seconds=0.1)
    assert res["tp"] == 1
    assert res["fp"] == 2
    assert res["spurious_fp"] == 1
    assert res["fragment_fp"] == 1
    assert res["fn"] == 0
    assert res["onset_delays_non_zero"] == [0.5]
