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
from .config import DEFAULT_SEPARATION_MODEL, SILENCE_THRESHOLD_AMPLITUDE, TARGET_SAMPLE_RATE
from .exceptions import NoAudioLeft, ProcessorError
from .prober import MediaInfo, probe_media
from .separator import separate_cinematic_stems, separate_stems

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
    3. Separates audio into 3 cinematic stems (speech, music, sfx) using BandIt v2
       so ASMR / sound effects are preserved independently of music.
    4. When only one of 'instrumental' or 'vocals' is removed, splits the music stem
       into singing vs. instrumental backing using audio-separator (Kim_Vocal_2).
    5. Builds requested output:
       - remove instrumental only -> speech + sfx + singing vocals (no instrumental music)
       - remove vocals (singing) only -> speech + sfx + instrumental music (no singing)
       - remove both -> speech + sfx (no music or singing)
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

        # Stage: Removing Music / 3-Stem Cinematic Separation (Speech, Music, SFX)
        report("removing_music", 20)
        speech_wav, music_wav, sfx_wav = separate_cinematic_stems(
            audio_wav_path=raw_wav,
            temp_dir=job_temp_dir,
            progress_callback=report,
        )

        # Stage: Clean residual music bleed from speech while preserving ASMR/SFX untouched
        report("removing_music", 56)
        speech_raw, sr = load_audio(speech_wav)
        music_raw, _ = load_audio(music_wav)
        sfx_raw, _ = load_audio(sfx_wav)

        speech_clean = suppress_instrumental_bleed(speech_raw, music_raw, sr)
        speech_and_sfx = mix_stems(speech_clean, sfx_raw)

        remove_inst = "instrumental" in removals
        remove_singing = "vocals" in removals

        if remove_inst and remove_singing:
            # Remove both instrumental music and singing -> keep speech + SFX/ASMR
            report("removing_music", 75)
            result_audio = speech_and_sfx
        else:
            # Split the music stem into singing vs instrumental only when needed
            music_peak = float(np.max(np.abs(music_raw))) if music_raw.size else 0.0
            music_rms = float(np.sqrt(np.mean(music_raw ** 2))) if music_raw.size else 0.0

            if music_peak < SILENCE_THRESHOLD_AMPLITUDE or music_rms < SILENCE_THRESHOLD_AMPLITUDE:
                m_voc_clean = np.zeros_like(music_raw)
                m_inst_clean = np.zeros_like(music_raw)
            else:
                def report_music_split(stage: str, pct: int) -> None:
                    # Remap separate_stems 20..60 into 58..75
                    mapped = int(58 + max(0, min(40, pct - 20)) * 17 / 40)
                    report(stage, mapped)

                m_voc_wav, m_inst_wav = separate_stems(
                    audio_wav_path=music_wav,
                    temp_dir=job_temp_dir / "music_split",
                    model_name=separation_model,
                    progress_callback=report_music_split,
                )
                m_voc_raw, _ = load_audio(m_voc_wav)
                m_inst_raw, _ = load_audio(m_inst_wav)

                m_voc_clean = suppress_instrumental_bleed(m_voc_raw, m_inst_raw, sr)
                if not remove_inst and remove_singing:
                    m_inst_clean = suppress_vocal_bleed(m_inst_raw, m_voc_clean, sr)
                else:
                    m_inst_clean = m_inst_raw

            report("removing_music", 75)

            if remove_inst and not remove_singing:
                # Keep speech + SFX/ASMR + singing vocals (no instrumental music)
                result_audio = mix_stems(speech_and_sfx, m_voc_clean)
            elif not remove_inst and remove_singing:
                # Keep speech + SFX/ASMR + instrumental music (no singing)
                result_audio = mix_stems(speech_and_sfx, m_inst_clean)
            else:
                raise ProcessorError("No stems selected for removal.")

        # Stage: Finishing
        report("finishing", 76)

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
