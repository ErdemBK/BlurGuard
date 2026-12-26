# BlurGuard — Yerel API Sözleşmesi ve Tarayıcı Eklentisi

## 1. Yerel API Sözleşmesi (`core/api_server.py` — `http://127.0.0.1:8765`)
CORS yalnızca `^chrome-extension://.*$` kökenlerine izin verir.

1. **`GET /status`**
   - Dönen alanlar: `online`, `enabled`, `paused`, `model_ready`, `embedding_count`, `provider`, `threshold`, `blocked_count`, `blur_mode`, `profile_blocked_counts`, `session_id`, `state_revision`.
2. **`POST /toggle`**
   - İstek: `{"enabled": bool}` → Yanıt: `{"enabled": bool}`.
   - `enabled=false` tüm engellemeyi duraklatır; `enabled=true` yalnızca en az 1 aktif ve vektörü hazır profil varsa `true` döner.
3. **`POST /analyze-batch`** (maks. `25` öğe)
   - İstek: `{"items": [{"id": str, "source": str}]}`.
   - Akış: `enabled=false` veya `paused=true` iken tüm öğeler `match=false` döner; model hazır değilse `failed=true` döner. SHA-256 `image_hash` ile SQLite `image_cache` toplu sorgulanır; eksik olanlar `image_fetcher` ile indirilip `face_engine` üzerinden analiz edilir (`failed=true` sonuçlar önbelleğe yazılmaz).
   - Yanıt: `{"results": {"<id>": {"match": bool, "score": float, "cached": bool, "boxes": list, "failed": bool, "blur_mode": str}}}`.
4. **`POST /analyze-frame`** (aktif video karesi; önbelleğe yazılmaz, otomatik veri toplamaz)
   - İstek: `{"frame_base64": str, "crop": {"x", "y", "width", "height"} | null, "stream_id": str | null, "reset": bool}`.
   - Yanıt: `{"match": bool, "score": float, "boxes": list, "tracks": list, "should_mute": bool, "blur_mode": str}`.

---

## 2. Tarayıcı Eklentisi (`extension/`)

### A) `manifest.json` (Manifest V3)
- `permissions`: `["activeTab", "tabs", "alarms"]` (`storage` izni kullanılmaz).
- `host_permissions`: `["http://127.0.0.1:8765/*", "https://*/*", "http://*/*"]`.
- `content_scripts`: `matches: ["<all_urls>"]`, `run_at: "document_start"`, `js: ["content.js"]`, `css: ["styles.css"]`.

### B) `background.js` (Service Worker)
- `LocalApiBridge`: `AbortController` zaman aşımlı istekler, çevrimdışı backoff ve yeni sekmeler için `preferCached` (`STATUS_FAST_CACHE_MAX_AGE_MS = 5000`) hızlı durum önbelleği.
- `ANALYZE_BATCH` (`deferFallback` desteğiyle viewport paketi bloklamadan döner) + `ANALYZE_BATCH_FALLBACK` (sunucunun indiremediği URL'leri Service Worker üzerinden Base64'e çevirir).
- `TabCaptureService`: Tainted canvas (CORS) videolarında `chrome.tabs.captureVisibleTab` ile kare yakalayıp `/analyze-frame` ucuna iletir.
- `TabAudioController`: `should_mute === true` olduğunda `chrome.tabs.update(tabId, { muted: true })` uygular; 6 temiz kare histerezisiyle ve kullanıcı tarafından manuel susturulmuş sekmeleri bozmadan sesi geri açar.

### C) `content.js` ve `styles.css`
- **Görsel Tarama (`ImageBatchController` + `DomObserverEngine`):**
  - `IntersectionObserver` (`900px` lookahead + `0px` viewport), `MutationObserver` (`src`, `srcset`, `poster`, `data-src`, `<picture><source>`), `load` olayı ve `600 ms` hafif DOM süpürücü.
  - `64x64 px` altı ikonlar elenir; viewport paketi (`12 ms` / urgent `4 ms`, maks. `10` öğe) arka plan kuyruğunu beklemez.
- **Video Tarama (`VideoStreamScanner`):**
  - Oynatılan görünür `<video>` öğelerinden `200 ms` / aktifken `150 ms` aralıkla gizli `<canvas>` (maks. `640px`, JPEG `0.65`) kare alınır; `50 ms` scene-cut detektörü ve SPA/`yt-navigate-finish` sıfırlaması içerir.
- **Yüz Kutusu Katmanı (`FaceOverlayManager` + `styles.css`):**
  - Doküman akışındaki öğelerde `.blurguard-doc-box` (`position: absolute !important`) ile 0-kare compositor kaydırması; `fixed`/`sticky`/iç-kaydırmalı kapsayıcılarda ve tam ekranda `position: fixed` yedeği.
  - `.blurguard-img-box`, `.blurguard-syncing` ve `.blurguard-instant` üzerinde `transition: none !important`.
  - Açılır menü/modal (`[role="listbox"]`, `[role="menu"]`, `[role="dialog"]` vb.) örtülme kontrolü önbellekli çalışır; sıcak `scroll` yolunda `elementsFromPoint` ve popup `querySelectorAll` çağrılmaz.
