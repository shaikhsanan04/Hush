"""Vocal stem classification into speech vs. singing/music using inaSpeechSegmenter."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import soundfile as sf

from .config import (
    SPEECH_BRIDGE_GAP_SECONDS,
    SPEECH_MIN_DURATION_SECONDS,
    SPEECH_PAD_END_SECONDS,
    SPEECH_PAD_START_SECONDS,
)

logger = logging.getLogger(__name__)


def filter_and_smooth_speech_intervals(
    raw_intervals: List[Tuple[float, float]],
    total_duration: Optional[float] = None,
    min_duration: float = SPEECH_MIN_DURATION_SECONDS,
    bridge_gap: float = SPEECH_BRIDGE_GAP_SECONDS,
    pad_start: float = SPEECH_PAD_START_SECONDS,
    pad_end: float = SPEECH_PAD_END_SECONDS,
) -> List[Tuple[float, float]]:
    """
    Applies post-processing gating rules to speech intervals:
    1. Filter out isolated segments shorter than min_duration (removes singing vibrato spikes / transient bleed).
    2. Bridge small gaps between consecutive segments within bridge_gap (preserves natural speech cadence).
    3. Apply attack pre-roll padding (pad_start) to prevent clipping initial plosives and consonants.
    4. Apply hangover padding (pad_end) to prevent cutting trailing syllables or natural acoustic room decay.
    5. Merge any newly overlapping segments.
    """
    if not raw_intervals:
        return []

    # Sort intervals by start time
    intervals = sorted(raw_intervals, key=lambda x: x[0])

    # Step 1: Filter out isolated short segments shorter than min_duration
    filtered: List[Tuple[float, float]] = []
    n = len(intervals)
    for i, (st, et) in enumerate(intervals):
        dur = et - st
        if dur >= min_duration:
            filtered.append((st, et))
        else:
            # Check if it is immediately adjacent to another segment (gap <= bridge_gap)
            is_adjacent = False
            if i > 0 and (st - intervals[i - 1][1] <= bridge_gap):
                is_adjacent = True
            if i < n - 1 and (intervals[i + 1][0] - et <= bridge_gap):
                is_adjacent = True
            if is_adjacent:
                filtered.append((st, et))

    if not filtered:
        return []

    # Step 2: Bridge small gaps between consecutive segments (e.g. natural breath/stops within phrases)
    bridged: List[Tuple[float, float]] = [filtered[0]]
    for current in filtered[1:]:
        prev_st, prev_et = bridged[-1]
        curr_st, curr_et = current
        if curr_st - prev_et <= bridge_gap:
            bridged[-1] = (prev_st, max(prev_et, curr_et))
        else:
            bridged.append(current)

    # Step 3 & 4: Apply attack pre-roll (pad_start) and hangover (pad_end) padding
    padded: List[Tuple[float, float]] = []
    for st, et in bridged:
        new_st = max(0.0, st - pad_start)
        new_et = et + pad_end
        if total_duration is not None:
            new_et = min(total_duration, new_et)
        padded.append((new_st, new_et))

    # Step 5: Merge any overlapping intervals resulting from padding
    merged: List[Tuple[float, float]] = [padded[0]]
    for current in padded[1:]:
        prev_st, prev_et = merged[-1]
        curr_st, curr_et = current
        if curr_st <= prev_et:
            merged[-1] = (prev_st, max(prev_et, curr_et))
        else:
            merged.append(current)

    return merged


def classify_speech_segments(
    vocal_wav_path: Union[str, Path],
    detect_gender: bool = False,
    min_duration: float = SPEECH_MIN_DURATION_SECONDS,
    bridge_gap: float = SPEECH_BRIDGE_GAP_SECONDS,
    pad_start: float = SPEECH_PAD_START_SECONDS,
    pad_end: float = SPEECH_PAD_END_SECONDS,
) -> List[Tuple[float, float]]:
    """
    Classifies audio segments in a vocal track into speech vs non-speech (music/singing/silence).
    
    Uses inaSpeechSegmenter (CNN-based acoustic segmenter), followed by intelligent gating:
    - Minimum duration filtering prevents singing vibrato / harmonics from falsely gating open.
    - Gap bridging preserves conversational cadence.
    - Pre-roll and hangover padding prevents clipping initial consonants and trailing syllables.
    
    Returns a list of (start_seconds, end_seconds) tuples corresponding to detected speech.
    """
    path = Path(vocal_wav_path).resolve()
    if not path.is_file():
        raise FileNotFoundError("Vocal file not found.")

    try:
        from inaSpeechSegmenter import Segmenter
    except ImportError as e:
        raise ImportError(
            f"inaSpeechSegmenter is required for vocal speech/singing classification: {e}"
        )

    # Obtain exact audio duration for boundary clipping
    try:
        info = sf.info(str(path))
        total_duration = info.duration
    except Exception:
        total_duration = None

    # Initialize segmenter: vad_engine 'smn' (speech, music, noise/noEnergy)
    try:
        seg = Segmenter(vad_engine="smn", detect_gender=detect_gender)
        segmentation = seg(str(path))
    except Exception as e:
        logger.warning("inaSpeechSegmenter error. Retrying with default settings.")
        seg = Segmenter()
        segmentation = seg(str(path))

    speech_labels = {"speech", "male", "female"}
    raw_speech_intervals: List[Tuple[float, float]] = []

    for item in segmentation:
        # Expected tuple: (label, start_time, end_time)
        if len(item) == 3:
            label, start_t, end_t = item
            if str(label).lower() in speech_labels:
                raw_speech_intervals.append((float(start_t), float(end_t)))

    # Apply tuned gating rules
    return filter_and_smooth_speech_intervals(
        raw_intervals=raw_speech_intervals,
        total_duration=total_duration,
        min_duration=min_duration,
        bridge_gap=bridge_gap,
        pad_start=pad_start,
        pad_end=pad_end,
    )
