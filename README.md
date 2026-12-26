# BlurGuard

**BlurGuard — Real-time, 100% local AI face & audio blocker for Chromium browsers.**

BlurGuard combines a local desktop AI engine (PySide6 + FastAPI + Direct ONNX Runtime) with a Manifest V3 Chromium/Brave extension to detect and blur specific people's faces—and optionally mute video tab audio—in real time while keeping all images, embeddings, and browsing activity strictly on your machine.

---

## Demo / Screenshot

![BlurGuard Desktop Control Panel](docs/screenshot-main.png)

---

## Key Features

- **100% Local & Privacy-First:** All face detection, embedding matching, profile storage, and SQLite caching run locally on `127.0.0.1:8765`. No images or browsing history are ever sent to external servers or paid APIs.
- **CUDA GPU Acceleration with CPU Fallback:** Runs SCRFD (`det_10g`) and ArcFace (`w600k_r50`) directly via `onnxruntime-gpu` with a persistent app-local CUDA kernel cache (`data/cuda_cache`) for fast subsequent startups, and automatically falls back to `CPUExecutionProvider` when no NVIDIA GPU is available.
- **Multi-Profile Management:** Create independent profiles with per-person enable/disable switches, per-person blur modes (**Face Only** or **Full Content**), per-person **Mute Audio** toggles, similarity threshold tuning, and blocked-item counters.
- **Zero-Frame Scroll & Video Tracking:** Document-flow overlays use document coordinates (`position: absolute`) with cached popup occlusion clipping, while video streams use tracked face boxes and tab-level hysteresis muting via `chrome.tabs.update`.
- **Automatic Web Photo Finder:** Search a person's name or alias via DuckDuckGo and Bing, filter single-face sharp portraits, deduplicate and cluster the target identity, rank diverse angles with Farthest-Point Sampling, and review candidates one by one.
- **Bilingual & Themeable Desktop UI:** Instant Dark / Light mode switching and English / Turkish (`EN` / `TR`) localization with system tray support.

---

## How It Works

```text
Chromium / Brave Browser (MV3 Extension)
  ├── content.js       Detects visible <img> / <video> elements & renders blur overlays
  └── background.js    Batches requests & manages tab-level audio muting
          │
          ▼  HTTP over localhost (http://127.0.0.1:8765, CORS restricted to chrome-extension://*)
Local Desktop App (Python + PySide6 + FastAPI/Uvicorn)
  ├── core/api_server.py      /status, /toggle, /analyze-batch, /analyze-frame
  ├── core/face_engine.py     Direct ONNX Runtime (SCRFD detection + ArcFace 512-d embeddings)
  ├── core/video_tracker.py   Stream-level face tracking & smoothing
  ├── core/auto_collector.py  Angle-diverse face pool enrichment (max 200 per profile)
  └── core/database.py        SQLite WAL settings, profiles & SHA-256 result cache
```

---

## Installation

### Option A: Prebuilt Release (`.exe` + Unpacked Extension)
1. Download `BlurGuard-v1.0.0-win64.zip` from GitHub Releases and extract it.
2. Launch `BlurGuard.exe` (downloads the open-source InsightFace `buffalo_l` ONNX models into `data/models/` on first run).
3. Open `chrome://extensions` (or `brave://extensions`) in your Chromium browser, enable **Developer mode**, click **Load unpacked**, and select the `extension/` folder.

### Option B: Run from Source (Python 3.10 / 3.11)
```bash
git clone https://github.com/ErdemBK/BlurGuard.git
cd BlurGuard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
Then load the `extension/` directory as an unpacked extension in `chrome://extensions` or `brave://extensions`.

---

## Privacy & Resource Usage

- **Why ~1 GB RAM / VRAM?** BlurGuard keeps the local ONNX Runtime detection and recognition models (`buffalo_l`: SCRFD + ArcFace ResNet50) plus CUDA/cuDNN runtime libraries loaded in memory so incoming browser images and video frames are analyzed in a few milliseconds without disk reload latency.
- **Zero Telemetry / Zero Cloud:** The desktop API binds strictly to `127.0.0.1:8765` and restricts CORS to `chrome-extension://*` origins. All profile photos, `.npy` embeddings, and SQLite caches remain inside the local `data/` directory.

---

## License & Disclaimer

- **License:** Distributed under the [MIT License](LICENSE).
- **Model Weights Disclaimer:** Face detection and recognition rely on open-source InsightFace (`buffalo_l`) ONNX models downloaded locally at runtime; please review InsightFace's model license terms before commercial redistribution.
