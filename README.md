# cleanaudio

A clean, distraction-free audio processing application.

## Repository Structure

```
cleanaudio/
├── web/        # Astro.js SSR application (@astrojs/node, TypeScript)
├── api/        # Python 3.11 FastAPI backend service & audio processor
│   ├── processor/     # Pure-Python pipeline (ffprobe, audio-separator, inaSpeechSegmenter, ffmpeg)
│   ├── jobs.py        # In-memory job manager, single-worker queue, auto-cleanup
│   ├── auth.py        # X-Access-Code authentication dependency
│   ├── server_config.py # Environment configurations
│   ├── main.py        # FastAPI app & endpoints
│   └── tests/         # Comprehensive pytest suite
├── GEMINI.md   # Architectural principles, design constraints, and rules
└── README.md   # Local development setup and instructions
```

---

## Prerequisites

- **Node.js**: v18.17.1+ or v20+ / v22+
- **Python**: 3.11 (managed via `uv` or system Python 3.11)
- **ffmpeg & ffprobe**: Installed and available in system `PATH`

---

## Running Locally

### 1. Web Service (`/web`)

The web frontend is built with Astro in SSR mode using `@astrojs/node` adapter and TypeScript. All visual styling follows `web/DESIGN.md` and uses CSS tokens from `web/src/styles/tokens.css`.

```bash
cd web

# Install dependencies
npm install

# Start development server
npm run dev
```

The web application will be available at [http://localhost:4321](http://localhost:4321).

---

### 2. API Service (`/api`)

The API backend is a Python 3.11 FastAPI service with pure in-memory job handling, zero database persistence, and background queue processing.

#### Setup & Run

```bash
cd api

# Install dependencies (using uv or pip)
uv pip install -r requirements.txt

# Start FastAPI server with live reload
uvicorn main:app --reload --port 8000
```

The API service will be available at [http://localhost:8000](http://localhost:8000).

#### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `WEB_ORIGIN` | `http://localhost:4321` | Allowed web client origin for CORS |
| `CLEANAUDIO_TEMP_DIR` | System temp dir | Directory for ephemeral per-job processing |

#### API Endpoints

All endpoints are open, ephemeral, and require no authentication or accounts.

- **`GET /health`**: Service health check (`{"status": "ok", "service": "cleanaudio-api"}`).
- **`POST /jobs`**: Multipart upload (`file` + `remove` list e.g. `instrumental,vocals`). Streams upload to temporary storage (never loaded fully into memory), validates size ≤ 2 GB and duration ≤ 25 min immediately, enqueues job, and returns `{"job_id": "<id>"}`.
- **`GET /jobs/{id}/events`**: Server-Sent Events (SSE) stream emitting `{stage, percent}` and a final `done` or `error` event.
- **`GET /jobs/{id}/download`**: Streams the processed file with formatted filename (`<originalname>-clean.<ext>`).
- **`DELETE /jobs/{id}`**: Deletes all temporary files and in-memory state for the job.

#### Lifecycle & Cleanup Behavior

- **Single background worker**: Jobs are queued and processed one at a time.
- **Auto-deletion**:
  - A job's files are automatically purged **10 minutes** after download completes.
  - A job's files are automatically purged **30 minutes** after creation under all conditions.
  - The temporary storage directory is completely wiped on application startup.
- **Errors**: Return short, human-readable messages (e.g. *"This file is longer than 25 minutes."*, *"No audio found in this file."*, *"Nothing was left after removing the music."*).

---

## Processor CLI

The audio cleaning pipeline can also be run directly from the command line:

```bash
cd api
python -m processor.cli input.mp4 --remove instrumental,vocals -o output.mp4
```

---

## Running Tests

From `/api`:

```bash
cd api
python -m pytest -v
```

---

## Testing & Verification

The end-to-end flow and architectural constraints are verified via automated test suites in `api/tests/`:

1. **2-Minute MP4 with Speech + Music (`test_1_two_minute_mp4_both_options_differ`)**:
   - Uploads synthetic multi-stem media containing background music and speech.
   - Tests both removal options (`['instrumental']` and `['vocals']`).
   - Verifies both jobs complete and yield distinct, valid audio/video outputs with differing waveforms.

2. **25-Minute Limit Processing (`test_2_twenty_five_minute_file_completes`)**:
   - Uploads a generated 25-minute (1500s) media file.
   - Processes in bounded memory via overlapped chunking (`chunk_duration=120s`).
   - Verifies pipeline finishes successfully without memory exhaustion.

3. **26-Minute File Rejection (`test_3_twenty_six_minute_rejection`)**:
   - **Client**: Immediately checks media metadata via `HTMLMediaElement` duration check and blocks upload with *"Please choose a file under 25 minutes."*
   - **API Backend**: Validates duration with `ffprobe` upon stream completion and rejects with HTTP 400 (*"This file is longer than 25 minutes."*).

4. **Mid-Upload & Mid-Processing Cancellation (`test_4_cancel_mid_upload_and_processing`)**:
   - Cancellation triggers immediate `DELETE /jobs/{job_id}`.
   - Confirms job working folder and all temporary files are purged from disk immediately.

5. **Ephemeral Zero-Persistence Verification (`test_5_temp_dir_empty_after_job_or_restart`)**:
   - Confirms temp directories are purged upon job completion, on processing errors, on cancellation, and on server restart.
   - No leftover media or working artifacts remain on disk.

6. **Privacy & Sandboxing Verification (`test_6_no_files_outside_temp_dir_and_no_filenames_in_logs`)**:
   - Confirms zero writes occur outside `CLEANAUDIO_TEMP_DIR/{job_id}`.
   - Confirms application logs contain zero file names, paths, or contents (only UUID job IDs are referenced).

---

## Tuning & Pipeline Evaluation

The pipeline was benchmarked and tuned using `/api/eval` on representative evaluation samples (`api/eval/samples`):
- `speech_music.wav`: Clean spoken dialogue over continuous chord and rhythmic backing.
- `song_only.wav`: Melodic singing vocals with full instrumental accompaniment (no spoken speech).
- `speech_over_song.wav`: Singing vocals and instruments with clear spoken speech layered over top.
- `podcast_intro.wav`: Intro theme music (0–3.5s), ducked music under speech (3.5–7.5s), and complete music fade out (7.5–14s).

All combinations are processed and saved to `api/eval/out/` with summary metrics written to `api/eval/out/eval_report.json`.

### Chosen Settings & Rationale

| Parameter | Value | Rationale |
|---|---|---|
| **Separation Model** | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (BS-Roformer Viperx) | Tested against `UVR-MDX-NET-Voc_FT.onnx` and `Kim_Vocal_2.onnx`. BS-Roformer delivered a **5.69 dB** vocal/instrumental separation ratio (vs. 2.81 dB and 2.97 dB for MDX-Net), completely suppressing percussive bleed and eliminating phase distortion on spoken voice. |
| **Minimum Speech Segment** | `0.35 s` (350 ms) | Filters out isolated singing vibrato peaks, short pitch bends, and musical vocal chops that CNN acoustic segmenters momentarily misclassify as speech, preventing singing from leaking into speech-only tracks. |
| **Speech Gap Bridging** | `0.25 s` (250 ms) | Automatically bridges natural inter-word stops, brief breaths, and unvoiced pauses (< 250 ms) within continuous spoken sentences, eliminating choppy gate chatter. |
| **Attack Pre-Roll Padding** | `0.12 s` (120 ms) | Acoustic CNN models trigger on voiced vowel formants, which lag behind voiceless plosives (/p/, /t/, /k/) and fricatives (/s/, /f/, /th/) by 50–100 ms. 120 ms pre-roll ensures opening consonants are never clipped. |
| **Hangover Padding** | `0.15 s` (150 ms) | Preserves trailing syllables, unstressed word endings, and natural room decay before the speech gate closes. |
| **Gating Crossfade** | `0.08 s` (80 ms) | Smooth raised-cosine (half-Hanning) window prevents clicks, pops, and sudden gating steps at segment boundaries. |
| **Comfort Blend** | `0.035` (-29 dB, 3.5%) | Mitigates the "watery", "phasey", or hollow sound caused by neural spectral masking by blending 3.5% of the original audio strictly during active speech. Masked by the dominant speech voice, it restores natural harmonic body and acoustic presence with zero bleed during music-only or silent sections. |


