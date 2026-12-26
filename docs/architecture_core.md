# BlurGuard — Çekirdek Mimari, Sabitler ve Veritabanı

## 1. Teknoloji Yığını ve Ortam
- **İşletim Sistemi / Python:** Windows 10/11 (64-bit), Python 3.10 / 3.11 (`.venv`).
- **Yapay Zeka Motoru:** `insightface` (`buffalo_l` yüksek doğruluklu varsayılan model, `data/models/` içine izole) + `onnxruntime-gpu` (`CUDAExecutionProvider` öncelikli, `CPUExecutionProvider` otomatik yedekli).
- **Görüntü / Video / Kümeleme:** `opencv-python`, `numpy`, `Pillow`, `scikit-learn` (`KMeans`).
- **Yerel API / UI / DB:** `fastapi`, `uvicorn[standard]`, `aiohttp`, `pydantic`, `PySide6`, yerleşik `sqlite3` (WAL modu).

## 2. Sabitler ve Yapılandırma (`config.py`)
- `API_HOST = "127.0.0.1"`, `API_PORT = 8765`
- `DEFAULT_SIMILARITY_THRESHOLD = 0.45` (arayüz aralığı: `0.35 - 0.65`)
- `ANCHOR_MIN_DET_SCORE = 0.65` (çapa fotoğraf minimum yüz tespit güveni)
- `VIDEO_MATCH_ANCHOR_THRESHOLD = 0.40` (videodaki yüzün çapa ile minimum benzerliği)
- `MIN_SHARPNESS_VARIANCE = 60.0` (Laplacian varyansı; bulanık kareleri eler)
- `MAX_CLUSTER_COUNT = 45` (K-Means maksimum temsilci vektör sayısı)
- `MAX_IMAGE_DOWNLOAD_BYTES = 8 * 1024 * 1024` (8 MB üstü görseller indirilmez)
- `MAX_INFERENCE_DIMENSION = 960` (uzun kenar 960 px üstündeyse analiz öncesi orantılı küçültme)
- `CACHE_TTL_DAYS = 14`, `MAX_CACHE_ROWS = 50000`

## 3. Veritabanı Şeması (`core/database.py`)
Bağlantıda `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;` ve `timeout=10.0` uygulanır. Tüm sorgular parametreli (`?`) ve `try-except` korumalıdır (`data/blurguard.db`).

- **`settings`:** `key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TIMESTAMP`. Varsayılanlar: `enabled='false'`, `threshold='0.45'`, `model_name='buffalo_l'`, `blocked_count='0'`. `enabled` değeri kişi anahtarlarından türetilir (`sync_global_enabled_from_profiles`).
- **`profiles`:** Çoklu kişi profilleri (`id`, `name`, `enabled`, `mute_audio`, `blur_mode`, `embedding_count`, `avatar_path`, `blocked_count`).
- **`image_cache`:** `image_hash TEXT PRIMARY KEY, is_match INTEGER, max_score REAL, boxes_json TEXT, profile_ids_json TEXT, created_at TIMESTAMP` + `idx_image_cache_created_at`. Eşik değişimi veya eğitim tamamlandığında otomatik temizlenir.

## 4. Çekirdek Modüller
- **`core/face_engine.py`:** `CUDAExecutionProvider` / `CPUExecutionProvider` yüklemesi, `threading.Lock()` altında thread-safe çıkarım, L2-normalize `(N, 512)` vektör matris çarpımı (`np.dot`) ve `reload_embeddings()` hot-reload.
- **`core/trainer.py`:**
  1. Çapa (`anchor/`) imza çıkarma: tam 1 yüz (`det_score >= 0.65`), L2-normalize `anchor_matrix`.
  2. Video (`raw_videos/`) tarama: `step = max(1, int(fps / 2))`, `cap.grab()`/`cap.retrieve()`, `det_score >= 0.60`, Laplacian `>= 60.0`, çapa benzerliği `>= 0.40`.
  3. K-Means temsilci seçimi (`> 45` ise `n_clusters=45`) ve atomik `.npy` yazımı (`os.replace`).
- **`core/auto_collector.py`:** Her profilin `auto_collected/pool_metadata.npz` havuzunda açı-korumalı otomatik veri toplama (kalite skoru + farklı açı koruması).
- **`core/image_fetcher.py`:** `data:image/` Base64 bellek içi çözümleme, `aiohttp` ile `http/https` indirme (`<= 8 MB`), `cv2.imdecode` / Pillow WebP-AVIF yedeği, `960 px` `INTER_AREA` küçültme.
- **`main.py`:** Açılışta `8765` port kontrolü, `uvicorn.Server` daemon thread'i, kapanışta `api_server.stop()`, eğitim iptal sinyali ve SQLite temiz kapanış.
