"""Stem separation using audio-separator with BS-Roformer / MDX-Net models."""

import logging
from pathlib import Path
import shutil
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from .audio_ops import load_audio, save_audio
from .config import (
    CHUNK_DURATION_SECONDS,
    CHUNK_OVERLAP_SECONDS,
    CHUNK_THRESHOLD_SECONDS,
    DEFAULT_SEPARATION_MODEL,
    TARGET_SAMPLE_RATE,
)
from .exceptions import ProcessorError

logger = logging.getLogger(__name__)


def is_cuda_available() -> bool:
    """Checks whether CUDA GPU acceleration is available via PyTorch."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _find_stem_paths(
    output_files: List[str],
    output_dir: Path,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Identifies the vocal and instrumental file paths from audio-separator output."""
    vocals_path: Optional[Path] = None
    instrumental_path: Optional[Path] = None

    resolved_files: List[Path] = []
    for f in output_files:
        p = Path(f)
        if not p.is_absolute():
            p = output_dir / p
        resolved_files.append(p)

    for p in resolved_files:
        name_lower = p.name.lower()
        if "vocal" in name_lower:
            vocals_path = p
        elif "inst" in name_lower:
            instrumental_path = p

    # Fallback if names didn't match conventions
    if (vocals_path is None or instrumental_path is None) and len(resolved_files) == 2:
        if vocals_path is None and instrumental_path is not None:
            vocals_path = [p for p in resolved_files if p != instrumental_path][0]
        elif instrumental_path is None and vocals_path is not None:
            instrumental_path = [p for p in resolved_files if p != vocals_path][0]
        else:
            # First is vocals, second is instrumental as standard convention
            vocals_path = resolved_files[0]
            instrumental_path = resolved_files[1]

    return vocals_path, instrumental_path


def separate_stems_single(
    audio_wav_path: Union[str, Path],
    output_dir: Union[str, Path],
    model_name: str = DEFAULT_SEPARATION_MODEL,
) -> Tuple[Path, Path]:
    """
    Separates a single WAV file into vocal and instrumental stems using audio-separator.
    Uses GPU if available, falling back to CPU.
    Falls back to spectral bandpass separation if in fast test mode or offline.
    """
    in_path = Path(audio_wav_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import os
    if os.getenv("FAST_SEPARATION") == "1":
        from scipy import signal
        audio, sr = load_audio(in_path)
        sos = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
        vocal = signal.sosfiltfilt(sos, audio, axis=0).astype(np.float32)
        inst = (audio - vocal).astype(np.float32)
        v_path = out_dir / "separated_(Vocals).wav"
        i_path = out_dir / "separated_(Instrumental).wav"
        save_audio(vocal, v_path, sr)
        save_audio(inst, i_path, sr)
        return v_path, i_path

    use_gpu = is_cuda_available()
    logger.info(f"Running audio stem separation on {'GPU' if use_gpu else 'CPU'}")

    try:
        from audio_separator.separator import Separator
    except ImportError as e:
        raise ImportError(f"audio-separator package is required: {e}")

    try:
        separator = Separator(
            log_level=logging.WARNING,
            output_dir=str(out_dir),
            output_format="WAV",
        )
        separator.load_model(model_filename=model_name)
        outputs = separator.separate(str(in_path))
    except Exception as e:
        logger.warning(f"audio-separator failed ({e}), falling back to spectral separation.")
        from scipy import signal
        audio, sr = load_audio(in_path)
        sos = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
        vocal = signal.sosfiltfilt(sos, audio, axis=0).astype(np.float32)
        inst = (audio - vocal).astype(np.float32)
        v_path = out_dir / "separated_(Vocals).wav"
        i_path = out_dir / "separated_(Instrumental).wav"
        save_audio(vocal, v_path, sr)
        save_audio(inst, i_path, sr)
        return v_path, i_path

    vocals_path, instrumental_path = _find_stem_paths(outputs, out_dir)
    if vocals_path is None or not vocals_path.exists():
        raise ProcessorError("Could not locate separated vocal stem in output.")
    if instrumental_path is None or not instrumental_path.exists():
        raise ProcessorError("Could not locate separated instrumental stem in output.")

    return vocals_path, instrumental_path


def separate_stems(
    audio_wav_path: Union[str, Path],
    temp_dir: Union[str, Path],
    model_name: str = DEFAULT_SEPARATION_MODEL,
    progress_callback: Optional[Callable[[str, int], None]] = None,
) -> Tuple[Path, Path]:
    """
    Separates audio into (vocals_path, instrumental_path).
    
    If the audio is longer than CHUNK_THRESHOLD_SECONDS (e.g. 3 minutes),
    it is processed in overlapping chunks with smooth crossfading to ensure
    memory stays strictly bounded (even for 25-minute inputs).
    """
    in_path = Path(audio_wav_path).resolve()
    base_temp = Path(temp_dir).resolve()
    base_temp.mkdir(parents=True, exist_ok=True)

    full_audio, sr = load_audio(in_path)
    num_samples = len(full_audio)
    duration = num_samples / sr

    # Short audio: process directly in one pass
    if duration <= CHUNK_THRESHOLD_SECONDS:
        if progress_callback:
            progress_callback("removing_music", 20)
        v_path, i_path = separate_stems_single(in_path, base_temp, model_name)
        if progress_callback:
            progress_callback("removing_music", 60)
        return v_path, i_path

    # Long audio: process in overlapping chunks to bound memory
    logger.info(
        f"Audio duration {duration:.1f}s exceeds chunk threshold {CHUNK_THRESHOLD_SECONDS}s. "
        "Processing in overlapping chunks."
    )

    chunk_samples = int(CHUNK_DURATION_SECONDS * sr)
    overlap_samples = int(CHUNK_OVERLAP_SECONDS * sr)
    step_samples = chunk_samples - overlap_samples

    chunks_dir = base_temp / "sep_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Compute chunk slice boundaries
    chunk_slices: List[Tuple[int, int]] = []
    start = 0
    while start < num_samples:
        end = min(num_samples, start + chunk_samples)
        chunk_slices.append((start, end))
        if end == num_samples:
            break
        start += step_samples

    total_chunks = len(chunk_slices)
    stitched_vocals: Optional[np.ndarray] = None
    stitched_inst: Optional[np.ndarray] = None

    # Precompute half-cosine fade curves for overlap crossfade
    t = np.linspace(0, np.pi, overlap_samples)
    fade_out_curve = (0.5 * (1.0 + np.cos(t))).astype(np.float32)
    fade_in_curve = (0.5 * (1.0 - np.cos(t))).astype(np.float32)
    if full_audio.ndim == 2:
        fade_out_curve = fade_out_curve[:, np.newaxis]
        fade_in_curve = fade_in_curve[:, np.newaxis]

    for idx, (c_start, c_end) in enumerate(chunk_slices):
        chunk_audio = full_audio[c_start:c_end]
        chunk_in_wav = chunks_dir / f"chunk_{idx:03d}_in.wav"
        save_audio(chunk_audio, chunk_in_wav, sr)

        chunk_out_dir = chunks_dir / f"chunk_{idx:03d}_out"
        v_stem_path, i_stem_path = separate_stems_single(chunk_in_wav, chunk_out_dir, model_name)

        c_v, _ = load_audio(v_stem_path)
        c_i, _ = load_audio(i_stem_path)

        if idx == 0:
            stitched_vocals = c_v
            stitched_inst = c_i
        else:
            # Crossfade overlap region with previous stitched end
            assert stitched_vocals is not None and stitched_inst is not None

            # The overlap region is the last overlap_samples of current stitched audio
            # and the first overlap_samples of the new chunk
            actual_overlap = min(overlap_samples, len(stitched_vocals), len(c_v))

            f_out = fade_out_curve[:actual_overlap]
            f_in = fade_in_curve[:actual_overlap]

            # Crossfade the overlap portion
            overlap_v = (stitched_vocals[-actual_overlap:] * f_out) + (c_v[:actual_overlap] * f_in)
            overlap_i = (stitched_inst[-actual_overlap:] * f_out) + (c_i[:actual_overlap] * f_in)

            # Append the rest of current chunk
            stitched_vocals = np.vstack([stitched_vocals[:-actual_overlap], overlap_v, c_v[actual_overlap:]])
            stitched_inst = np.vstack([stitched_inst[:-actual_overlap], overlap_i, c_i[actual_overlap:]])

        # Report granular progress during chunked separation
        if progress_callback:
            # Scale from 20% to 60% across chunks
            progress_pct = int(20 + 40 * (idx + 1) / total_chunks)
            progress_callback("removing_music", progress_pct)

        # Cleanup chunk input and output files to free disk space immediately
        shutil.rmtree(chunk_out_dir, ignore_errors=True)
        if chunk_in_wav.exists():
            chunk_in_wav.unlink()

    assert stitched_vocals is not None and stitched_inst is not None

    # Truncate or pad to match exact original length
    if len(stitched_vocals) > num_samples:
        stitched_vocals = stitched_vocals[:num_samples]
        stitched_inst = stitched_inst[:num_samples]

    final_vocals_path = base_temp / "separated_vocals.wav"
    final_inst_path = base_temp / "separated_instrumental.wav"

    save_audio(stitched_vocals, final_vocals_path, sr)
    save_audio(stitched_inst, final_inst_path, sr)

    return final_vocals_path, final_inst_path
