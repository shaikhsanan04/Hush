"""Sample generator for cleanaudio evaluation.

Generates realistic evaluation audio files in api/eval/samples:
1. speech_music.wav: Speech with continuous background music.
2. song_only.wav: Singing vocals + musical backing track (no spoken words).
3. speech_over_song.wav: Full song (singing vocals + music) with spoken speech layered over it.
4. podcast_intro.wav: Intro music (0-3.5s), ducking music under speech (3.5-7.5s), fading out leaving speech (7.5-14s).
"""

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

SR = 44100


def generate_speech(text: str, output_wav: Path) -> np.ndarray:
    """Uses Windows SpeechSynthesizer via PowerShell to generate clean spoken voice."""
    out_str = str(output_wav.resolve()).replace("\\", "/")
    ps_text = text.replace("'", "''")
    ps_script = f"""
    Add-Type -AssemblyName System.Speech
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $s.Rate = 0
    $s.Volume = 100
    $s.SetOutputToWaveFile('{out_str}')
    $s.Speak('{ps_text}')
    $s.Dispose()
    """
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True, capture_output=True)
    audio, sr = sf.read(str(output_wav), dtype="float32")
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
    return audio


def synthesize_music_track(duration: float, sr: int = SR) -> np.ndarray:
    """
    Synthesizes a rich musical backing track with chords (C - Am - F - G),
    bassline, and rhythmic percussion.
    """
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False)
    music = np.zeros(num_samples, dtype=np.float32)

    # Chord progression: C (261.6, 329.6, 392.0), Am (220.0, 261.6, 329.6),
    # F (174.6, 220.0, 261.6), G (196.0, 246.9, 293.7)
    chords = [
        [261.63, 329.63, 392.00],   # C major
        [220.00, 261.63, 329.63],   # A minor
        [174.61, 220.00, 261.63],   # F major
        [196.00, 246.94, 293.66],   # G major
    ]
    chord_len = duration / len(chords)

    for i, chord_freqs in enumerate(chords):
        c_start = int(i * chord_len * sr)
        c_end = int((i + 1) * chord_len * sr)
        c_t = t[c_start:c_end] - (i * chord_len)
        
        # Strum decay envelope
        strum_env = np.exp(-1.5 * (c_t % (chord_len / 2)))
        
        chord_sig = np.zeros_like(c_t)
        for freq in chord_freqs:
            # Fundamental + soft second harmonic
            chord_sig += 0.25 * np.sin(2 * np.pi * freq * c_t)
            chord_sig += 0.12 * np.sin(4 * np.pi * freq * c_t)
            chord_sig += 0.06 * np.sin(6 * np.pi * freq * c_t)
        music[c_start:c_end] += (chord_sig * strum_env).astype(np.float32)

    # Bassline
    bass_freqs = [130.81, 110.00, 87.31, 98.00]
    for i, b_freq in enumerate(bass_freqs):
        c_start = int(i * chord_len * sr)
        c_end = int((i + 1) * chord_len * sr)
        c_t = t[c_start:c_end]
        bass_sig = 0.35 * np.sin(2 * np.pi * b_freq * c_t) + 0.15 * np.sin(4 * np.pi * b_freq * c_t)
        music[c_start:c_end] += bass_sig.astype(np.float32)

    # Rhythmic beat (kick on beats, hi-hat ticks)
    beat_interval = 0.5  # 120 bpm
    num_beats = int(duration / beat_interval)
    for b in range(num_beats):
        b_time = b * beat_interval
        b_idx = int(b_time * sr)
        # Kick drum (40ms pitch drop)
        k_len = int(0.08 * sr)
        if b_idx + k_len <= num_samples and b % 2 == 0:
            k_t = np.linspace(0, 0.08, k_len)
            k_pitch = 120.0 * np.exp(-35 * k_t) + 45.0
            k_sig = 0.4 * np.sin(2 * np.pi * k_pitch * k_t) * (1.0 - k_t / 0.08)
            music[b_idx:b_idx + k_len] += k_sig.astype(np.float32)

        # Hi-hat (short noise burst)
        h_len = int(0.03 * sr)
        if b_idx + h_len <= num_samples:
            noise = np.random.uniform(-0.15, 0.15, h_len) * np.linspace(1, 0, h_len)
            music[b_idx:b_idx + h_len] += noise.astype(np.float32)

    # Normalize music
    peak = np.max(np.abs(music))
    if peak > 0:
        music = (music / peak) * 0.45

    return np.column_stack([music, music])


def synthesize_singing_vocal(duration: float, sr: int = SR) -> np.ndarray:
    """
    Synthesizes melodic singing vocal track (pitch modulation, 5.5 Hz vibrato,
    vocal formants, sustained syllables) that inaSpeechSegmenter identifies as music.
    """
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False)
    singing = np.zeros(num_samples, dtype=np.float32)

    # Melodic notes: E4 (329.6), G4 (392.0), A4 (440.0), G4 (392.0)
    melody_notes = [329.63, 392.00, 440.00, 392.00, 329.63, 293.66, 261.63]
    note_dur = duration / len(melody_notes)

    for i, freq in enumerate(melody_notes):
        n_start = int(i * note_dur * sr)
        n_end = int((i + 1) * note_dur * sr)
        n_t = t[n_start:n_end] - (i * note_dur)
        
        # 5.5 Hz natural vocal vibrato
        vibrato = 1.0 + 0.025 * np.sin(2 * np.pi * 5.5 * n_t)
        phase = 2 * np.pi * freq * np.cumsum(vibrato) / sr
        
        # Formants (fundamental + harmonics matching vocal vowels /a/ & /o/)
        note_sig = (
            0.50 * np.sin(phase) +
            0.30 * np.sin(2 * phase) +
            0.15 * np.sin(3 * phase) +
            0.08 * np.sin(4 * phase)
        )
        
        # Smooth syllable attack and release
        env = np.maximum(0.0, np.sin(np.pi * (n_t / note_dur))) ** 0.5
        singing[n_start:n_end] += (note_sig * env * 0.6).astype(np.float32)

    return np.column_stack([singing, singing])


def create_all_samples(samples_dir: Path) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    tmp_voice_path = samples_dir / "tmp_voice.wav"

    print(f"Creating evaluation samples in {samples_dir}...")

    # 1. speech_music.wav: Spoken speech with background music
    print("1. Generating speech_music.wav...")
    speech_1 = generate_speech(
        "Welcome to cleanaudio. In this test session, we evaluate voice clarity and background music removal.",
        tmp_voice_path,
    )
    dur_1 = len(speech_1) / SR
    music_1 = synthesize_music_track(dur_1, SR)
    mix_1 = speech_1 * 0.8 + music_1 * 0.35
    sf.write(str(samples_dir / "speech_music.wav"), mix_1, SR)

    # 2. song_only.wav: Singing vocals + musical backing track (no spoken speech)
    print("2. Generating song_only.wav...")
    dur_2 = 8.0
    music_2 = synthesize_music_track(dur_2, SR)
    singing_2 = synthesize_singing_vocal(dur_2, SR)
    mix_2 = singing_2 * 0.75 + music_2 * 0.4
    sf.write(str(samples_dir / "song_only.wav"), mix_2, SR)

    # 3. speech_over_song.wav: Full song (singing + music) with a clear spoken voiceover
    print("3. Generating speech_over_song.wav...")
    speech_3 = generate_speech(
        "This is a spoken voiceover layered directly on top of a song with background singing and instruments.",
        tmp_voice_path,
    )
    dur_3 = len(speech_3) / SR
    music_3 = synthesize_music_track(dur_3, SR)
    singing_3 = synthesize_singing_vocal(dur_3, SR)
    mix_3 = speech_3 * 0.85 + singing_3 * 0.45 + music_3 * 0.35
    sf.write(str(samples_dir / "speech_over_song.wav"), mix_3, SR)

    # 4. podcast_intro.wav: Intro music (0-3.5s), ducking under speech, fading out
    print("4. Generating podcast_intro.wav...")
    speech_4_raw = generate_speech(
        "Welcome to the sound design podcast. In today's episode, we test speech isolation and gating transitions.",
        tmp_voice_path,
    )
    intro_lead_sec = 3.5
    speech_dur = len(speech_4_raw) / SR
    total_dur = intro_lead_sec + speech_dur + 1.0
    total_len = int(total_dur * SR)

    speech_4 = np.zeros((total_len, 2), dtype=np.float32)
    intro_lead_samples = int(intro_lead_sec * SR)
    speech_4[intro_lead_samples:intro_lead_samples + len(speech_4_raw)] = speech_4_raw * 0.85

    music_4_raw = synthesize_music_track(total_dur, SR)
    
    # Music ducking curve:
    # 0 -> 3.5s: 1.0 (full volume intro)
    # 3.5s -> 4.5s: ramp down to 0.2
    # 4.5s -> 7.0s: ducked at 0.2
    # 7.0s -> 8.0s: fade out to 0.0
    # 8.0s -> end: 0.0
    duck_curve = np.zeros(total_len, dtype=np.float32)
    i0 = 0
    i1 = min(total_len, int(intro_lead_sec * SR))
    i2 = min(total_len, int((intro_lead_sec + 1.0) * SR))
    i3 = min(total_len, int((intro_lead_sec + 3.5) * SR))
    i4 = min(total_len, int((intro_lead_sec + 4.5) * SR))

    duck_curve[i0:i1] = 1.0
    if i2 > i1:
        duck_curve[i1:i2] = np.linspace(1.0, 0.2, i2 - i1)
    if i3 > i2:
        duck_curve[i2:i3] = 0.2
    if i4 > i3:
        duck_curve[i3:i4] = np.linspace(0.2, 0.0, i4 - i3)

    music_4 = music_4_raw[:total_len] * duck_curve[:, np.newaxis] * 0.45
    mix_4 = speech_4 + music_4
    sf.write(str(samples_dir / "podcast_intro.wav"), mix_4, SR)

    tmp_voice_path.unlink(missing_ok=True)
    print("All 4 sample files successfully generated!")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "samples"
    create_all_samples(out_dir)
