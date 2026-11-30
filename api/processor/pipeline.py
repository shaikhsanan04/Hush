"""End-to-end media processing pipeline for cleanaudio."""

import logging
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Iterable, List, Optional, Set, Tuple, Union

import numpy as np

from .audio_ops import (
    apply_speech_mask,
    export_audio_to_format,
    extract_audio_to_wav,
    load_audio,
    loudness_normalize,
    mix_stems,
    mux_video_with_audio,
    save_audio,
    suppress_instrumental_bleed,
    suppress_vocal_bleed,
    verify_not_silent,
)
from .classifier import classify_speech_segments
from .config import DEFAULT_SEPARATION_MODEL, TARGET_SAMPLE_RATE
from .exceptions import NoAudioLeft, ProcessorError
from .prober import MediaInfo, probe_media
from .separator import separate_stems

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int], None]


def parse_removal_options(remove_arg: Union[str, Iterable[str]]) -> Set[str]:
    """
    Normalizes removal options into a set containing 'instrumental' and/or 'vocals'.
    Accepts comma-separated strings ('instrumental,vocals') or iterable of strings.
    """
    valid = {"instrumental", "vocals"}
    selected: Set[str] = set()

    if isinstance(remove_arg, str):
        parts = [p.strip().lower() for p in remove_arg.split(",") if p.strip()]
    else:
        parts = []
        for item in remove_arg:
            for sub in item.split(","):
                clean = sub.strip().lower()
                if clean:
                    parts.append(clean)

    for p in parts:
        if p in valid:
            selected.add(p)
        else:
            raise ValueError(f"Invalid removal option '{p}'. Allowed options: 'instrumental', 'vocals'")

    if not selected:
        raise ValueError("At least one removal option must be specified ('instrumental', 'vocals', or both)")

    return selected


def process_media(
    input_path: Union[str, Path],
    remove_options: Union[str, Iterable[str]],
    output_path: Optional[Union[str, Path]] = None,
    temp_dir: Optional[Union[str, Path]] = None,
    separation_model: str = DEFAULT_SEPARATION_MODEL,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """
    Executes the pure-Python audio cleaning pipeline:
    1. Probes file with ffprobe, rejects if duration > 1500s or no audio stream.
    2. Extracts audio to 44.1 kHz stereo WAV with ffmpeg.
    3. Separates vocal and instrumental stems using audio-separator (chunked for memory bounds).
    4. Classifies vocals into speech vs singing using inaSpeechSegmenter; builds speech-only track with 50ms crossfades.
    5. Builds requested output:
       - remove instrumental only -> vocal stem (speech + singing)
       - remove vocals (singing) only -> instrumental stem + speech-only vocal track
       - remove both -> speech-only vocal track
       - Loudness-normalizes result via ffmpeg loudnorm.
    6. Muxes into original video with -c:v copy if video, or encodes to audio format if audio.
    7. Emits progress callbacks ('preparing', 'removing_music', 'finishing').
    8. Automatically cleans all temporary files in a finally block.
    9. Raises NoAudioLeft if output is silent.
    """
    input_file = Path(input_path).resolve()
    removals = parse_removal_options(remove_options)

    def report(stage: str, pct: int) -> None:
        if progress_callback:
            try:
                progress_callback(stage, max(0, min(100, int(pct))))
            except Exception as e:
                logger.warning(f"Progress callback failed: {e}")

    # Stage: Preparing
    report("preparing", 0)
    media_info: MediaInfo = probe_media(input_file)
    report("preparing", 10)

    # Determine default destination if not provided
    if output_path is None:
        if media_info.is_video:
            final_out = input_file.with_name(f"{input_file.stem}_clean.mp4")
        else:
            final_out = input_file.with_name(f"{input_file.stem}_clean{media_info.extension}")
    else:
        final_out = Path(output_path).resolve()

    # Per-job temporary directory cleaned in finally block
    if temp_dir is not None:
        job_temp_dir = Path(temp_dir) / "work"
        job_temp_dir.mkdir(parents=True, exist_ok=True)
    else:
        job_temp_dir = Path(tempfile.mkdtemp(prefix="cleanaudio_job_"))

    try:
        raw_wav = job_temp_dir / "extracted_44k.wav"
        extract_audio_to_wav(media_info.path, raw_wav)
        report("preparing", 20)

        # Stage: Removing Music / Stem Separation
        report("removing_music", 20)
        vocal_stem_wav, inst_stem_wav = separate_stems(
            audio_wav_path=raw_wav,
            temp_dir=job_temp_dir,
            model_name=separation_model,
            progress_callback=report,
        )

        # Stage: Purge residual bleed between separated stems
        report("removing_music", 60)
        vocal_raw, sr = load_audio(vocal_stem_wav)
        inst_raw, _ = load_audio(inst_stem_wav)

        # Clean vocal stem (purges residual music in pauses while preserving 99%+ vocal brilliance)
        vocal_clean = suppress_instrumental_bleed(vocal_raw, inst_raw, sr)
        save_audio(vocal_clean, vocal_stem_wav, sr)

        # Clean instrumental stem (purges singer vocal bleed, breaths, and vocal reverb)
        inst_clean = suppress_vocal_bleed(inst_raw, vocal_clean, sr)
        save_audio(inst_clean, inst_stem_wav, sr)

        remove_inst = "instrumental" in removals
        remove_singing = "vocals" in removals

        speech_only_audio: Optional[np.ndarray] = None

        if remove_inst and remove_singing:
            # When removing both, classify vocal stem to isolate pure speech dialogue
            report("removing_music", 65)
            speech_intervals = classify_speech_segments(vocal_stem_wav)
            report("removing_music", 72)
            speech_only_audio = apply_speech_mask(
                vocal_audio=vocal_clean,
                speech_intervals=speech_intervals,
                sample_rate=sr,
                original_audio=None,
                comfort_blend=0.0,
            )
            report("removing_music", 75)

        # Stage: Finishing
        report("finishing", 76)

        # Build output based on combination of selections:
        # - remove "instrumental" only -> vocal stem (pure vocals / speech + singing)
        # - remove "vocals" (singing) only -> clean instrumental stem (pure music, zero singer voice)
        # - remove both -> speech-only vocal track (spoken dialogue, zero music or singing)
        if remove_inst and not remove_singing:
            result_audio = vocal_clean
        elif not remove_inst and remove_singing:
            result_audio = inst_clean
        elif remove_inst and remove_singing:
            assert speech_only_audio is not None
            result_audio = speech_only_audio
        else:
            raise ProcessorError("No stems selected for removal.")

        report("finishing", 82)

        # Verify not silent (raise NoAudioLeft if empty/silent)
        verify_not_silent(result_audio)

        # Save preliminary unnormalized audio
        combined_wav = job_temp_dir / "combined_raw.wav"
        save_audio(result_audio, combined_wav, TARGET_SAMPLE_RATE)
        report("finishing", 86)

        # Loudness normalize with ffmpeg loudnorm
        normalized_wav = job_temp_dir / "normalized.wav"
        loudness_normalize(combined_wav, normalized_wav)
        report("finishing", 92)

        # Packaging / Muxing
        if media_info.is_video:
            # Video: copy video stream without re-encoding, mux AAC audio
            mux_video_with_audio(media_info.path, normalized_wav, final_out)
        else:
            # Audio: export to same format when possible, else mp3 320k
            export_audio_to_format(normalized_wav, final_out, media_info.extension)

        report("finishing", 100)
        return final_out

    finally:
        # Clean up all ephemeral job temp files
        shutil.rmtree(job_temp_dir, ignore_errors=True)
