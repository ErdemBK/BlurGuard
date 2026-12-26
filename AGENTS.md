# BlurGuard — Proje Mimarisi ve Çalışma Kuralları

Windows üzerinde yerel çalışan Python Yapay Zeka & Kontrol Uygulaması (PySide6 + FastAPI/Uvicorn + InsightFace/ONNX) ile Brave/Chromium tarayıcılarında çalışan Manifest V3 eklentisinden oluşan gerçek zamanlı yüz engelleme sistemi.

## Dizin ve Modül Haritası
- `main.py` — Giriş noktası: logging, port kilidi (`127.0.0.1:8765`), DB, `FaceEngine`, `ApiServerManager` ve `ControlWindow` yaşam döngüsü.
- `config.py` — Sabitler, yollar, port, varsayılan eşik ve limit değerleri.
- `core/` — Çekirdek arka uç modülleri:
  - `logger.py`, `database.py` (SQLite WAL), `face_engine.py` (ONNX `buffalo_l` + `CUDAExecutionProvider`/`CPUExecutionProvider`), `trainer.py` (Anchor + Video + K-Means), `image_fetcher.py`, `auto_collector.py` (açı-korumalı havuz), `video_tracker.py`, `api_server.py`.
- `ui/` — Masaüstü kontrol paneli (`control_window.py`, `theme.py`, `i18n.py`).
- `extension/` — Manifest V3 tarayıcı eklentisi (`manifest.json`, `background.js`, `content.js`, `styles.css`).
- `data/` — Yerel veritabanı (`blurguard.db`), profil verileri (`profiles/`), modeller (`models/`), vektörler (`embeddings/`).
- `tests/` — Modüler doğrulama ve regresyon test paketleri (`test_v22_upgrades.py` .. `test_v27_scroll_and_reels_latency.py`).
- `docs/` — Ayrıntılı teknik şartname belgeleri:
  - [docs/architecture_core.md](docs/architecture_core.md)
  - [docs/api_and_extension.md](docs/api_and_extension.md)
  - [docs/ui_and_phases.md](docs/ui_and_phases.md)

## Çalıştırma ve Doğrulama Komutları
- **Uygulamayı başlatma:**
  `.\.venv\Scripts\python.exe main.py`
- **Eklenti ve çekirdek regresyon testleri (PowerShell):**
  ```powershell
  $env:QT_QPA_PLATFORM='offscreen'; $env:NO_ALBUMENTATIONS_UPDATE='1'
  .\.venv\Scripts\python.exe -u tests\test_v27_scroll_and_reels_latency.py
  .\.venv\Scripts\python.exe -u tests\test_v26_optimizations_and_ux.py
  .\.venv\Scripts\python.exe -u tests\test_v25_polish.py
  .\.venv\Scripts\python.exe -u tests\test_v24_package.py
  .\.venv\Scripts\python.exe -u tests\test_v23_audit_fixes.py
  .\.venv\Scripts\python.exe -u tests\test_v22_upgrades.py
  ```

## Kritik Mimari Kısıtlar
- **Yerel Güvenlik ve Ağ:** FastAPI sunucusu yalnızca `127.0.0.1:8765` üzerinde dinler; CORS yalnızca `chrome-extension://*` kökenlerine açıktır. Harici/ücretli API yasaktır.
- **Önleyici Bulanıklaştırma Yok:** Analiz tamamlanıp eşik aşılmadan hiçbir görsel/video bulanıklaştırılmaz.
- **Önbellek Tutarlılığı:** `threshold` değiştiğinde veya yeni eğitim tamamlandığında `image_cache` otomatik temizlenir; `failed=true` sonuçlar asla önbelleğe yazılmaz.
- **Eklenti İzinleri ve Güvenlik:** `extension/manifest.json` içinde kullanılmayan `storage` izni bulunmaz (`activeTab`, `tabs`, `alarms` kullanılır; içerik betiği `run_at: "document_start"` ile yüklenir).
- **Ses Kontrolü:** `content.js` içinde `video.muted` veya `.volume` özelliğine dokunulmaz; sekme susturma yalnızca `background.js` (`TabAudioController`, `chrome.tabs.update`) üzerinden yapılır.
- **0-Kare Kaydırma ve Örtülme (Occlusion):**
  - Doküman akışındaki öğeler `.blurguard-doc-box` ile `position: absolute` (doküman koordinatları) kullanır; `fixed`/`sticky`/iç-kaydırmalı kapsayıcılarda `position: fixed` yedeği devrededir.
  - Sıcak `scroll` yolunda `document.elementsFromPoint` ve popup `querySelectorAll` çalıştırılmaz; popup dikdörtgenleri önbellekten okunur ve etkileşim/mutasyon/180 ms kontrol ile yenilenir.
  - `.blurguard-face-blur-box` üzerinde `pointer-events: none !important;` korunur; sayfa kaydırması bozulmaz.
