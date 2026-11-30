"""Stem separation using audio-separator with BS-Roformer / MDX-Net models."""

import logging
from pathlib import Path
import shutil
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from .audio_ops import load_audio, save_audio
from .config import (
    BANDIT_CHUNK_SECONDS,
    BANDIT_OVERLAP_SECONDS,
    BANDIT_SAMPLE_RATE,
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
    import os

    in_path = Path(audio_wav_path).resolve()
    base_temp = Path(temp_dir).resolve()
    base_temp.mkdir(parents=True, exist_ok=True)

    if os.getenv("FAST_SEPARATION") == "1":
        return separate_stems_single(in_path, base_temp, model_name)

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
    channels = full_audio.shape[1] if full_audio.ndim == 2 else 1
    stitched_vocals = np.zeros((num_samples, channels), dtype=np.float32)
    stitched_inst = np.zeros((num_samples, channels), dtype=np.float32)
    weights = np.zeros((num_samples, 1), dtype=np.float32)

    # Precompute half-cosine fade curves for overlap crossfade
    t = np.linspace(0, np.pi, overlap_samples)
    fade_out_curve = (0.5 * (1.0 + np.cos(t))).astype(np.float32)[:, np.newaxis]
    fade_in_curve = (0.5 * (1.0 - np.cos(t))).astype(np.float32)[:, np.newaxis]

    for idx, (c_start, c_end) in enumerate(chunk_slices):
        chunk_audio = full_audio[c_start:c_end]
        chunk_in_wav = chunks_dir / f"chunk_{idx:03d}_in.wav"
        save_audio(chunk_audio, chunk_in_wav, sr)

        chunk_out_dir = chunks_dir / f"chunk_{idx:03d}_out"
        v_stem_path, i_stem_path = separate_stems_single(chunk_in_wav, chunk_out_dir, model_name)

        c_v, _ = load_audio(v_stem_path)
        c_i, _ = load_audio(i_stem_path)
        actual_len = min(c_end - c_start, len(c_v), len(c_i))

        w = np.ones((actual_len, 1), dtype=np.float32)
        if idx > 0 and actual_len >= overlap_samples:
            w[:overlap_samples] = fade_in_curve[:overlap_samples]
        if c_end < num_samples and actual_len >= overlap_samples:
            w[-overlap_samples:] = fade_out_curve[:overlap_samples]

        stitched_vocals[c_start : c_start + actual_len] += c_v[:actual_len] * w
        stitched_inst[c_start : c_start + actual_len] += c_i[:actual_len] * w
        weights[c_start : c_start + actual_len] += w

        # Report granular progress during chunked separation
        if progress_callback:
            # Scale from 20% to 60% across chunks
            progress_pct = int(20 + 40 * (idx + 1) / total_chunks)
            progress_callback("removing_music", progress_pct)

        # Cleanup chunk input and output files to free disk space immediately
        shutil.rmtree(chunk_out_dir, ignore_errors=True)
        if chunk_in_wav.exists():
            chunk_in_wav.unlink()

    weights[weights == 0] = 1.0
    stitched_vocals /= weights
    stitched_inst /= weights

    final_vocals_path = base_temp / "separated_vocals.wav"
    final_inst_path = base_temp / "separated_instrumental.wav"

    save_audio(stitched_vocals, final_vocals_path, sr)
    save_audio(stitched_inst, final_inst_path, sr)

    return final_vocals_path, final_inst_path


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resamples float32 audio [samples, channels] using soxr."""
    if orig_sr == target_sr:
        return audio
    import soxr

    return soxr.resample(audio, orig_sr, target_sr).astype(np.float32)


def separate_cinematic_stems(
    audio_wav_path: Union[str, Path],
    temp_dir: Union[str, Path],
    progress_callback: Optional[Callable[[str, int], None]] = None,
) -> Tuple[Path, Path, Path]:
    """
    Separates audio into 3 cinematic stems: (speech_path, music_path, sfx_path)
    using BandIt v2 so ASMR/sound effects are isolated from background music.
    """
    import os

    in_path = Path(audio_wav_path).resolve()
    base_temp = Path(temp_dir).resolve()
    base_temp.mkdir(parents=True, exist_ok=True)

    speech_path = base_temp / "cinematic_speech.wav"
    music_path = base_temp / "cinematic_music.wav"
    sfx_path = base_temp / "cinematic_sfx.wav"

    audio, sr = load_audio(in_path)
    orig_len = len(audio)

    if os.getenv("FAST_SEPARATION") == "1":
        from scipy import signal

        sos_speech = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
        sos_sfx = signal.butter(4, 3400, btype="highpass", fs=sr, output="sos")
        sos_music = signal.butter(4, 250, btype="lowpass", fs=sr, output="sos")
        speech = signal.sosfilt(sos_speech, audio, axis=0).astype(np.float32)
        sfx = signal.sosfilt(sos_sfx, audio, axis=0).astype(np.float32)
        music = signal.sosfilt(sos_music, audio, axis=0).astype(np.float32)

        save_audio(speech, speech_path, sr)
        save_audio(music, music_path, sr)
        save_audio(sfx, sfx_path, sr)
        if progress_callback:
            progress_callback("removing_music", 55)
        return speech_path, music_path, sfx_path

    import torch
    from .bandit_v2 import load_bandit_v2_model

    model = load_bandit_v2_model()
    device = next(model.parameters()).device

    audio_48k = _resample_audio(audio, sr, BANDIT_SAMPLE_RATE)
    num_samples = len(audio_48k)

    # Optimization: if stereo channels are identical, infer 1 channel (2x faster on CPU)
    is_mono_dup = (
        audio_48k.ndim == 2
        and audio_48k.shape[1] == 2
        and np.allclose(audio_48k[:, 0], audio_48k[:, 1], atol=1e-5)
    )
    infer_audio = audio_48k[:, :1] if is_mono_dup else audio_48k
    infer_ch = infer_audio.shape[1]

    chunk_samples = int(BANDIT_CHUNK_SECONDS * BANDIT_SAMPLE_RATE)
    overlap_samples = int(BANDIT_OVERLAP_SECONDS * BANDIT_SAMPLE_RATE)
    step_samples = max(1, chunk_samples - overlap_samples)

    stems_buf = {
        name: np.zeros((num_samples, infer_ch), dtype=np.float32)
        for name in ("speech", "music", "sfx")
    }
    weights = np.zeros(num_samples, dtype=np.float32)

    t_curve = np.linspace(0.0, np.pi, overlap_samples)
    fade_in = (0.5 * (1.0 - np.cos(t_curve))).astype(np.float32)
    fade_out = (0.5 * (1.0 + np.cos(t_curve))).astype(np.float32)

    slices: List[Tuple[int, int]] = []
    pos = 0
    while pos < num_samples:
        end = min(num_samples, pos + chunk_samples)
        slices.append((pos, end))
        if end == num_samples:
            break
        pos += step_samples

    total_chunks = len(slices)
    min_stft_len = 2048

    for idx, (c_start, c_end) in enumerate(slices):
        chunk = infer_audio[c_start:c_end]
        actual_len = len(chunk)
        if actual_len < min_stft_len:
            chunk = np.pad(chunk, ((0, min_stft_len - actual_len), (0, 0)))

        x_tensor = torch.from_numpy(chunk.T.copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(x_tensor)[0].cpu().numpy()  # (3, infer_ch, L)

        w = np.ones(actual_len, dtype=np.float32)
        if c_start > 0 and actual_len >= overlap_samples:
            w[:overlap_samples] = fade_in
        if c_end < num_samples and actual_len >= overlap_samples:
            w[-overlap_samples:] = fade_out

        for s_idx, name in enumerate(("speech", "music", "sfx")):
            stems_buf[name][c_start:c_end] += out[s_idx, :, :actual_len].T * w[:, np.newaxis]
        weights[c_start:c_end] += w

        if progress_callback:
            pct = int(20 + 35 * (idx + 1) / total_chunks)
            progress_callback("removing_music", pct)

    weights[weights == 0] = 1.0
    out_paths: List[Path] = []
    for name, dest in (("speech", speech_path), ("music", music_path), ("sfx", sfx_path)):
        stem = stems_buf[name] / weights[:, np.newaxis]
        if is_mono_dup:
            stem = np.column_stack([stem[:, 0], stem[:, 0]])
        stem_sr = _resample_audio(stem, BANDIT_SAMPLE_RATE, sr)
        if len(stem_sr) < orig_len:
            stem_sr = np.pad(stem_sr, ((0, orig_len - len(stem_sr)), (0, 0)))
        elif len(stem_sr) > orig_len:
            stem_sr = stem_sr[:orig_len]
        save_audio(stem_sr, dest, sr)
        out_paths.append(dest)

    return out_paths[0], out_paths[1], out_paths[2]
