"""Pipeline Evaluation and Tuning Script for cleanaudio.

Runs the audio cleaning pipeline on sample files placed in api/eval/samples/
for each option combination, writes results to api/eval/out/, and measures
speech clarity, bleed suppression, and gating accuracy across separation models.
"""

import argparse
import json
import logging
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

# Ensure api directory is in python path
API_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(API_DIR))

from processor.audio_ops import load_audio
from processor.config import (
    CANDIDATE_SEPARATION_MODELS,
    DEFAULT_SEPARATION_MODEL,
    SPEECH_BRIDGE_GAP_SECONDS,
    SPEECH_COMFORT_BLEND,
    SPEECH_CROSSFADE_SECONDS,
    SPEECH_MIN_DURATION_SECONDS,
    SPEECH_PAD_END_SECONDS,
    SPEECH_PAD_START_SECONDS,
)
from processor.exceptions import NoAudioLeft, ProcessorError
from processor.pipeline import process_media
from processor.separator import separate_stems_single

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval")

EVAL_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = EVAL_DIR / "samples"
OUT_DIR = EVAL_DIR / "out"


def compute_audio_metrics(
    processed_wav: Path,
    original_wav: Path,
    speech_regions: Optional[List[tuple]] = None,
    music_only_regions: Optional[List[tuple]] = None,
) -> Dict[str, Any]:
    """Computes acoustic quality metrics for an output audio file."""
    if not processed_wav.exists():
        return {"status": "silent_or_failed"}

    data, sr = sf.read(str(processed_wav))
    if data.ndim == 2:
        mono = np.mean(data, axis=1)
    else:
        mono = data

    duration = len(mono) / sr
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono ** 2)))

    metrics: Dict[str, Any] = {
        "duration_seconds": round(duration, 3),
        "peak_amplitude": round(peak, 4),
        "rms_amplitude": round(rms, 4),
        "file_size_bytes": processed_wav.stat().st_size,
    }

    # Speech clarity in designated speech regions
    if speech_regions:
        speech_samples = []
        for st, et in speech_regions:
            s_idx = int(st * sr)
            e_idx = min(len(mono), int(et * sr))
            if e_idx > s_idx:
                speech_samples.append(mono[s_idx:e_idx])
        if speech_samples:
            cat = np.concatenate(speech_samples)
            metrics["speech_region_rms"] = round(float(np.sqrt(np.mean(cat ** 2))), 4)

    # Music suppression in designated music-only regions (e.g. podcast intro)
    if music_only_regions:
        music_samples = []
        for st, et in music_only_regions:
            s_idx = int(st * sr)
            e_idx = min(len(mono), int(et * sr))
            if e_idx > s_idx:
                music_samples.append(mono[s_idx:e_idx])
        if music_samples:
            cat = np.concatenate(music_samples)
            metrics["music_region_rms"] = round(float(np.sqrt(np.mean(cat ** 2))), 4)

    return metrics


def run_pipeline_eval(
    samples_dir: Path = SAMPLES_DIR,
    out_dir: Path = OUT_DIR,
    separation_model: str = DEFAULT_SEPARATION_MODEL,
) -> Dict[str, Any]:
    """
    Runs the pipeline on all samples for each removal option combination:
    - remove ['instrumental']
    - remove ['vocals']
    - remove ['instrumental', 'vocals']
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_files = sorted(list(samples_dir.glob("*.wav")) + list(samples_dir.glob("*.mp3")))

    if not sample_files:
        logger.error(f"No sample files found in {samples_dir}. Run generate_samples.py first.")
        return {}

    option_combinations = [
        ["instrumental"],
        ["vocals"],
        ["instrumental", "vocals"],
    ]

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "separation_model": separation_model,
        "gating_settings": {
            "min_duration_seconds": SPEECH_MIN_DURATION_SECONDS,
            "bridge_gap_seconds": SPEECH_BRIDGE_GAP_SECONDS,
            "pad_start_seconds": SPEECH_PAD_START_SECONDS,
            "pad_end_seconds": SPEECH_PAD_END_SECONDS,
            "crossfade_seconds": SPEECH_CROSSFADE_SECONDS,
            "comfort_blend": SPEECH_COMFORT_BLEND,
        },
        "results": {},
    }

    print("=" * 80)
    print(f"RUNNING CLEANAUDIO EVALUATION (Model: {separation_model})")
    print("=" * 80)

    for sample_path in sample_files:
        stem = sample_path.stem
        report["results"][stem] = {}
        print(f"\nSample: {sample_path.name}")
        print("-" * 60)

        for opts in option_combinations:
            opt_tag = "+".join(opts)
            out_filename = f"{stem}_remove_{opt_tag}.wav"
            out_path = out_dir / out_filename

            temp_work = out_dir / f"temp_{stem}_{opt_tag}"
            temp_work.mkdir(parents=True, exist_ok=True)

            start_t = time.perf_counter()
            error_msg: Optional[str] = None
            status = "completed"

            try:
                process_media(
                    input_path=sample_path,
                    remove_options=opts,
                    output_path=out_path,
                    temp_dir=temp_work,
                    separation_model=separation_model,
                )
            except NoAudioLeft:
                status = "silent_no_audio_left"
                error_msg = "Nothing was left after removing the music (expected for song_only with both removed)."
            except Exception as e:
                status = "error"
                error_msg = str(e)
            finally:
                shutil.rmtree(temp_work, ignore_errors=True)

            elapsed = round(time.perf_counter() - start_t, 2)

            res_info: Dict[str, Any] = {
                "options": opts,
                "status": status,
                "elapsed_seconds": elapsed,
                "output_file": out_filename if status == "completed" else None,
            }

            if error_msg:
                res_info["notice"] = error_msg

            if status == "completed":
                # Compute acoustic metrics
                # For podcast_intro: music is 0-3.5s, speech is 3.5s-end
                music_regions = [(0.0, 3.2)] if stem == "podcast_intro" else None
                speech_regions = [(3.8, 8.0)] if stem == "podcast_intro" else [(0.5, 3.0)]

                metrics = compute_audio_metrics(
                    processed_wav=out_path,
                    original_wav=sample_path,
                    speech_regions=speech_regions,
                    music_only_regions=music_regions,
                )
                res_info.update(metrics)
                print(f"  [{opt_tag:<22}] -> Done ({elapsed}s) | Peak: {metrics['peak_amplitude']:.3f} | RMS: {metrics['rms_amplitude']:.3f}")
            else:
                print(f"  [{opt_tag:<22}] -> {status.upper()} ({elapsed}s) | {error_msg}")

            report["results"][stem][opt_tag] = res_info

    # Save summary report
    report_file = out_dir / "eval_report.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 80)
    print(f"Evaluation complete. Full report written to: {report_file}")
    print("=" * 80)

    return report


def compare_separation_models(
    samples_dir: Path = SAMPLES_DIR,
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compares 2-3 separation models on speech clarity, SDR/bleed, and separation speed.
    """
    if models is None:
        models = CANDIDATE_SEPARATION_MODELS

    test_sample = samples_dir / "speech_music.wav"
    if not test_sample.exists():
        logger.error(f"Sample {test_sample} not found. Run generate_samples.py first.")
        return {}

    comp_dir = EVAL_DIR / "model_comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("COMPARING SEPARATION MODELS FOR SPEECH CLARITY")
    print("=" * 80)

    comparison_results: Dict[str, Any] = {}

    for model_name in models:
        print(f"\nEvaluating Model: {model_name}")
        model_out_dir = comp_dir / Path(model_name).stem
        model_out_dir.mkdir(parents=True, exist_ok=True)

        start_t = time.perf_counter()
        vocal_wav, inst_wav = separate_stems_single(
            audio_wav_path=test_sample,
            output_dir=model_out_dir,
            model_name=model_name,
        )
        elapsed = round(time.perf_counter() - start_t, 2)

        vocal_data, sr = load_audio(vocal_wav)
        inst_data, _ = load_audio(inst_wav)

        vocal_mono = np.mean(vocal_data, axis=1) if vocal_data.ndim == 2 else vocal_data
        inst_mono = np.mean(inst_data, axis=1) if inst_data.ndim == 2 else inst_data

        vocal_rms = float(np.sqrt(np.mean(vocal_mono ** 2)))
        inst_rms = float(np.sqrt(np.mean(inst_mono ** 2)))

        # Energy ratio of vocal to instrumental
        ratio_db = round(20.0 * np.log10(max(1e-6, vocal_rms / max(1e-6, inst_rms))), 2)

        comparison_results[model_name] = {
            "elapsed_seconds": elapsed,
            "vocal_rms": round(vocal_rms, 4),
            "instrumental_rms": round(inst_rms, 4),
            "vocal_to_inst_ratio_db": ratio_db,
            "vocal_file": str(vocal_wav),
        }

        print(f"  Separation Time : {elapsed}s")
        print(f"  Vocal RMS       : {vocal_rms:.4f}")
        print(f"  Inst RMS        : {inst_rms:.4f}")
        print(f"  Vocal/Inst Ratio: {ratio_db} dB")

    # Clean up comparison files
    shutil.rmtree(comp_dir, ignore_errors=True)
    return comparison_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run cleanaudio pipeline evaluation.")
    parser.add_argument("--compare-models", action="store_true", help="Compare separation models.")
    args = parser.parse_args()

    if args.compare_models:
        compare_separation_models()
    else:
        run_pipeline_eval()
