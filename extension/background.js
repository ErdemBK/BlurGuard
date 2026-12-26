/**
 * BlurGuard - Arka Plan Hizmet İşçisi (extension/background.js)
 *
 * Manifest V3 Service Worker katmanı:
 * - content.js ile yerel Python FastAPI sunucusu (http://127.0.0.1:8765) arasında
 *   tek güvenli köprü görevi görür.
 * - Tüm istekleri AbortController (4000 ms zaman aşımı) ile sınırlar.
 * - Python kapalıysa konsolu hataya boğmadan 5 saniyelik geri çekilme (backoff)
 *   uygular ve { offline: true } yanıtı döndürür.
 * - CORS kısıtlı videolarda captureVisibleTab ile sekme karesini yakalayıp
 *   kırpma koordinatlarıyla /analyze-frame ucuna iletir.
 */

"use strict";

const API_BASE_URL = "http://127.0.0.1:8765";
const STATUS_TIMEOUT_MS = 2500;
const BATCH_TIMEOUT_MS = 15000;
const FRAME_TIMEOUT_MS = 4000;
const IMAGE_FETCH_TIMEOUT_MS = 3000;
const IMAGE_FETCH_CONCURRENCY = 8;
const MAX_IMAGE_FETCH_BYTES = 8 * 1024 * 1024;
const OFFLINE_BACKOFF_MS = 1500;
const STATUS_CACHE_TTL_MS = 1200;
const STATUS_FAST_CACHE_MAX_AGE_MS = 5000;
const STATUS_WATCH_INTERVAL_MS = 2000;
const STATUS_ALARM_NAME = "blurguard-status-watch";
const AUDIO_UNMUTE_CLEAN_FRAMES = 6;
const TAB_CAPTURE_JPEG_QUALITY = 70;

/**
 * Yerel Python FastAPI sunucusuyla iletişimi ve çevrimdışı backoff durumunu
 * yöneten köprü sınıfı.
 */
class LocalApiBridge {
    constructor() {
        this._backoffUntil = 0;
        this._lastStatus = null;
        this._lastStatusAt = 0;
        this._inFlightStatusPromise = null;
    }

    /**
     * Sunucuya ulaşılamadığı için 5 saniyelik bekleme (backoff) penceresinde
     * olup olmadığımızı kontrol eder.
     */
    isInBackoff() {
        return Date.now() < this._backoffUntil;
    }

    /**
     * Python sunucusu kapalıyken gereksiz ağ denemelerini ve konsol hatalarını
     * önlemek için 5 saniyelik sessiz bekleme başlatır.
     */
    _enterOfflineBackoff() {
        this._backoffUntil = Date.now() + OFFLINE_BACKOFF_MS;
        this._lastStatus = null;
        this._lastStatusAt = 0;
    }

    /**
     * Başarılı bir sunucu yanıtında backoff kilidini kaldırır.
     */
    _clearBackoff() {
        this._backoffUntil = 0;
    }

    /**
     * AbortController ile belirtilen zaman aşımına sahip JSON HTTP isteği yürütür.
     * Yalnızca gerçek ağ/bağlantı hatasında (TypeError / Failed to fetch)
     * 5 sn offline backoff uygular; zaman aşımında (AbortError) sunucuyu
     * offline kilidine sokmaz.
     */
    async _requestJson(
        path,
        method = "GET",
        body = null,
        bypassBackoff = false,
        timeoutMs = FRAME_TIMEOUT_MS,
        treatTimeoutAsOffline = false
    ) {
        if (!bypassBackoff && this.isInBackoff()) {
            return { ok: false, offline: true, timedOut: false, data: null };
        }

        const controller = new AbortController();
        let didTimeout = false;
        const timeoutId = setTimeout(() => {
            didTimeout = true;
            try {
                controller.abort();
            } catch (_err) {
                // Zaman aşımı iptali sırasında oluşabilecek ikincil hataları yoksay.
            }
        }, timeoutMs);

        try {
            const options = {
                method,
                signal: controller.signal,
                cache: "no-store",
                headers: {},
            };

            if (body !== null) {
                options.headers["Content-Type"] = "application/json";
                options.body = JSON.stringify(body);
            }

            const response = await fetch(`${API_BASE_URL}${path}`, options);
            if (!response.ok) {
                return { ok: false, offline: false, timedOut: false, status: response.status, data: null };
            }

            const data = await response.json();
            this._clearBackoff();
            return { ok: true, offline: false, timedOut: false, status: response.status, data };
        } catch (err) {
            const isAbort = didTimeout || Boolean(err && (err.name === "AbortError" || String(err).includes("AbortError")));
            if (isAbort) {
                return {
                    ok: false,
                    offline: Boolean(treatTimeoutAsOffline),
                    timedOut: true,
                    data: null,
                };
            }
            // Python uygulaması kapalıyken gerçek bağlantı reddi (TypeError / Failed to fetch)
            // durumunda 5 sn sessiz backoff durumuna geçiyoruz.
            this._enterOfflineBackoff();
            return { ok: false, offline: true, timedOut: false, data: null };
        } finally {
            clearTimeout(timeoutId);
        }
    }

    /**
     * GET /status ucundan uygulama durumunu okur (çoklu sekmeler için kısa önbellekli).
     */
    async getStatus(force = false, bypassBackoff = false, preferCached = false) {
        const effectiveBypass = Boolean(bypassBackoff || force);
        if (!effectiveBypass && this.isInBackoff()) {
            return {
                offline: true,
                online: false,
                enabled: false,
                model_ready: false,
                embedding_count: 0,
                blur_mode: "face",
                session_id: "",
                state_revision: 0,
            };
        }

        const now = Date.now();
        if (
            preferCached &&
            !force &&
            this._lastStatus &&
            !this._lastStatus.offline &&
            (now - this._lastStatusAt) < STATUS_FAST_CACHE_MAX_AGE_MS
        ) {
            if ((now - this._lastStatusAt) >= STATUS_CACHE_TTL_MS && !this._inFlightStatusPromise) {
                void this.getStatus(true, true).then((fresh) => {
                    if (typeof statusWatcher !== "undefined" && statusWatcher) {
                        statusWatcher.observeStatus(fresh);
                    }
                }).catch(() => {});
            }
            return this._lastStatus;
        }

        if (!force && this._lastStatus && (now - this._lastStatusAt) < STATUS_CACHE_TTL_MS) {
            return this._lastStatus;
        }

        if (!force && this._inFlightStatusPromise) {
            return this._inFlightStatusPromise;
        }

        const statusPromise = (async () => {
            try {
                const res = await this._requestJson(
                    "/status",
                    "GET",
                    null,
                    effectiveBypass,
                    STATUS_TIMEOUT_MS,
                    true
                );
                if (!res.ok || !res.data) {
                    return {
                        offline: Boolean(res.offline),
                        timedOut: Boolean(res.timedOut),
                        online: false,
                        enabled: false,
                        model_ready: false,
                        embedding_count: 0,
                        blur_mode: "face",
                        session_id: "",
                        state_revision: 0,
                    };
                }

                const normalized = {
                    offline: false,
                    online: Boolean(res.data.online),
                    enabled: Boolean(res.data.enabled),
                    model_ready: Boolean(res.data.model_ready),
                    embedding_count: Number(res.data.embedding_count || 0),
                    provider: String(res.data.provider || "None"),
                    threshold: Number(res.data.threshold || 0.45),
                    blocked_count: Number(res.data.blocked_count || 0),
                    blur_mode: res.data.blur_mode === "full" ? "full" : "face",
                    session_id: String(res.data.session_id || ""),
                    state_revision: Number(res.data.state_revision || 1),
                };

                this._lastStatus = normalized;
                this._lastStatusAt = Date.now();
                return normalized;
            } finally {
                if (this._inFlightStatusPromise === statusPromise) {
                    this._inFlightStatusPromise = null;
                }
            }
        })();

        this._inFlightStatusPromise = statusPromise;
        return statusPromise;
    }

    /**
     * ArrayBuffer verisini MV3 Service Worker uyumlu parça bazlı btoa ile Base64'e çevirir.
     */
    _arrayBufferToBase64(buffer) {
        const bytes = new Uint8Array(buffer);
        const chunkSize = 8192;
        const parts = [];
        for (let i = 0; i < bytes.length; i += chunkSize) {
            const slice = bytes.subarray(i, i + chunkSize);
            parts.push(String.fromCharCode.apply(null, slice));
        }
        return btoa(parts.join(""));
    }

    /**
     * Harici http/https görsel URL'sini host_permissions aracılığıyla indirip
     * Base64 Data URI'ye dönüştürür; başarısız olursa null döner.
     */
    async _fetchImageAsBase64(url) {
        if (typeof url !== "string" || (!url.startsWith("http://") && !url.startsWith("https://"))) {
            return null;
        }

        const controller = new AbortController();
        const timeoutId = setTimeout(() => {
            try {
                controller.abort();
            } catch (_err) {
                // Zaman aşımı iptali ikincil hatasını yoksay.
            }
        }, IMAGE_FETCH_TIMEOUT_MS);

        try {
            const response = await fetch(url, {
                method: "GET",
                signal: controller.signal,
                credentials: "omit",
            });
            if (!response.ok) {
                return null;
            }

            const contentLength = Number(response.headers.get("content-length") || 0);
            if (contentLength > MAX_IMAGE_FETCH_BYTES) {
                return null;
            }

            const buffer = await response.arrayBuffer();
            if (!buffer || buffer.byteLength === 0 || buffer.byteLength > MAX_IMAGE_FETCH_BYTES) {
                return null;
            }

            const rawContentType = (response.headers.get("content-type") || "image/jpeg").split(";")[0].trim();
            const mimeType = rawContentType.startsWith("image/") ? rawContentType : "image/jpeg";
            const base64 = this._arrayBufferToBase64(buffer);
            return `data:${mimeType};base64,${base64}`;
        } catch (_err) {
            return null;
        } finally {
            clearTimeout(timeoutId);
        }
    }

    /**
     * Harici http/https görsel öğelerini URL bazlı tekilleştirerek paralel
     * (eşzamanlı maks. 8) indirip Base64 Data URI'ye çevirir; başarısız olan
     * öğelerde orijinal URL'yi korur.
     */
    async _resolveBatchItems(items) {
        const resolved = items.map((item) => ({ ...item }));
        const indicesByUrl = new Map();
        for (let i = 0; i < resolved.length; i += 1) {
            const src = resolved[i].source;
            if (typeof src === "string" && (src.startsWith("http://") || src.startsWith("https://"))) {
                let list = indicesByUrl.get(src);
                if (!list) {
                    list = [];
                    indicesByUrl.set(src, list);
                }
                list.push(i);
            }
        }

        const uniqueUrls = Array.from(indicesByUrl.keys());
        if (uniqueUrls.length === 0) {
            return resolved;
        }

        let cursor = 0;
        const workerCount = Math.min(IMAGE_FETCH_CONCURRENCY, uniqueUrls.length);
        const workers = Array.from({ length: workerCount }, async () => {
            while (cursor < uniqueUrls.length) {
                const url = uniqueUrls[cursor];
                cursor += 1;
                const dataUri = await this._fetchImageAsBase64(url);
                if (dataUri) {
                    const targetIndices = indicesByUrl.get(url) || [];
                    for (const idx of targetIndices) {
                        resolved[idx].source = dataUri;
                    }
                }
            }
        });

        await Promise.all(workers);
        return resolved;
    }

    /**
     * Sends up to 25 image sources to POST /analyze-batch.
     * Önbellek öncelikli akış: Önce orijinal URL'ler doğrudan Python'a iletilir;
     * options.deferFallback true veya priority === "viewport" ise failed=true URL'ler
     * için Base64 indirmesi burada beklenmez (content.js arka plan kanalından yürütülür).
     * Seçenek verilmediğinde geriye uyumlu olarak satır içi ikincil Base64 isteği atılır.
     */
    async analyzeBatch(items, options = {}) {
        if (!Array.isArray(items) || items.length === 0) {
            return { offline: this.isInBackoff(), timedOut: false, results: {} };
        }

        if (this.isInBackoff()) {
            return { offline: true, timedOut: false, results: {} };
        }

        const deferFallback = Boolean(
            options && (options.deferFallback === true || options.priority === "viewport")
        );

        const res = await this._requestJson(
            "/analyze-batch",
            "POST",
            { items },
            false,
            BATCH_TIMEOUT_MS,
            false
        );
        if (res.timedOut) {
            return {
                offline: false,
                timedOut: true,
                results: {},
            };
        }
        if (!res.ok || !res.data) {
            return {
                offline: Boolean(res.offline),
                timedOut: false,
                results: {},
            };
        }

        const mergedResults = { ...(res.data.results || {}) };
        if (deferFallback) {
            return {
                offline: false,
                timedOut: false,
                results: mergedResults,
            };
        }

        const failedHttpItems = items.filter((item) => {
            if (!item || typeof item.source !== "string") {
                return false;
            }
            const src = item.source;
            if (!src.startsWith("http://") && !src.startsWith("https://")) {
                return false;
            }
            const r = mergedResults[item.id];
            return Boolean(r && r.failed === true);
        });

        if (failedHttpItems.length > 0) {
            const preparedItems = await this._resolveBatchItems(failedHttpItems);
            const convertedItems = preparedItems.filter(
                (item) => typeof item.source === "string" && item.source.startsWith("data:image/")
            );
            if (convertedItems.length > 0) {
                const retryRes = await this._requestJson(
                    "/analyze-batch",
                    "POST",
                    { items: convertedItems },
                    false,
                    BATCH_TIMEOUT_MS,
                    false
                );
                if (retryRes.ok && retryRes.data && retryRes.data.results) {
                    Object.assign(mergedResults, retryRes.data.results);
                }
            }
        }

        return {
            offline: false,
            timedOut: false,
            results: mergedResults,
        };
    }

    /**
     * Sunucunun indiremediği (failed: true) HTTP/HTTPS görsellerini Service Worker
     * üzerinden Base64 Data URI'ye çevirip ayrı bir /analyze-batch isteğiyle gönderir.
     * Çevrilemeyen öğeler sonuç haritasına eklenmez; content.js bunları yeniden dener.
     */
    async analyzeBatchBase64Fallback(items) {
        if (!Array.isArray(items) || items.length === 0) {
            return { offline: this.isInBackoff(), timedOut: false, results: {} };
        }

        if (this.isInBackoff()) {
            return { offline: true, timedOut: false, results: {} };
        }

        const preparedItems = await this._resolveBatchItems(items);
        const convertedItems = preparedItems.filter(
            (item) => item && typeof item.source === "string" && item.source.startsWith("data:image/")
        );
        if (convertedItems.length === 0) {
            return {
                offline: false,
                timedOut: false,
                results: {},
            };
        }

        const retryRes = await this._requestJson(
            "/analyze-batch",
            "POST",
            { items: convertedItems },
            false,
            BATCH_TIMEOUT_MS,
            false
        );
        if (retryRes.timedOut) {
            return {
                offline: false,
                timedOut: true,
                results: {},
            };
        }
        if (!retryRes.ok || !retryRes.data) {
            return {
                offline: Boolean(retryRes.offline),
                timedOut: false,
                results: {},
            };
        }

        return {
            offline: false,
            timedOut: false,
            results: { ...(retryRes.data.results || {}) },
        };
    }

    /**
     * POST /analyze-frame ucuna tek bir video karesini (ve varsa kırpma/stream bilgisini) gönderir.
     */
    async analyzeFrame(frameBase64, crop = null, streamId = null, reset = false) {
        if (!frameBase64 || typeof frameBase64 !== "string") {
            return {
                offline: this.isInBackoff(),
                match: false,
                score: 0.0,
                boxes: [],
                tracks: [],
                should_mute: false,
            };
        }

        const payload = {
            frame_base64: frameBase64,
            crop: crop || null,
            reset: Boolean(reset),
        };
        if (typeof streamId === "string" && streamId) {
            payload.stream_id = streamId;
        }

        const res = await this._requestJson(
            "/analyze-frame",
            "POST",
            payload,
            false,
            FRAME_TIMEOUT_MS,
            false
        );

        if (!res.ok || !res.data) {
            return {
                offline: Boolean(res.offline),
                timedOut: Boolean(res.timedOut),
                match: false,
                score: 0.0,
                boxes: [],
                tracks: [],
                should_mute: false,
            };
        }

        return {
            offline: false,
            timedOut: false,
            match: Boolean(res.data.match),
            score: Number(res.data.score || 0.0),
            boxes: Array.isArray(res.data.boxes) ? res.data.boxes : [],
            tracks: Array.isArray(res.data.tracks) ? res.data.tracks : [],
            should_mute: Boolean(res.data.should_mute),
            blur_mode: (res.data.blur_mode === "face" || res.data.blur_mode === "full") ? res.data.blur_mode : undefined,
        };
    }
}

/**
 * Tainted Canvas (CORS SecurityError) durumlarında chrome.tabs.captureVisibleTab
 * kullanarak aktif sekmenin görünür alanından JPEG kare yakalayan servis.
 */
class TabCaptureService {
    /**
     * @param {LocalApiBridge} apiBridge
     */
    constructor(apiBridge) {
        this._apiBridge = apiBridge;
    }

    /**
     * Görünür sekmeyi JPEG (quality: 70) olarak yakalar ve crop koordinatlarıyla
     * birlikte Python /analyze-frame ucuna iletir.
     */
    async captureAndAnalyze(crop, sender, streamId = null, reset = false) {
        if (this._apiBridge.isInBackoff()) {
            return { offline: true, match: false, score: 0.0, boxes: [], tracks: [], should_mute: false };
        }

        // Yalnızca kullanıcının aktif olarak baktığı sekme yakalanır; arka plan
        // sekmelerinin yanlış görüntü göndermesi önlenir.
        if (sender && sender.tab && sender.tab.active === false) {
            return { offline: false, match: false, score: 0.0, boxes: [], tracks: [], should_mute: false };
        }

        const windowId = sender && sender.tab && typeof sender.tab.windowId === "number"
            ? sender.tab.windowId
            : null;

        const dataUrl = await this._captureVisibleTabAsync(windowId);
        if (!dataUrl) {
            return { offline: false, match: false, score: 0.0, boxes: [], tracks: [], should_mute: false };
        }

        return this._apiBridge.analyzeFrame(dataUrl, crop || null, streamId, reset);
    }

    /**
     * chrome.tabs.captureVisibleTab API'sini Promise ile sarmalar ve
     * izin/sekme geçişi kaynaklı lastError durumlarını tek satır teşhis loguyla yakalar.
     */
    _captureVisibleTabAsync(windowId) {
        return new Promise((resolve) => {
            try {
                chrome.tabs.captureVisibleTab(
                    windowId,
                    { format: "jpeg", quality: TAB_CAPTURE_JPEG_QUALITY },
                    (dataUrl) => {
                        if (chrome.runtime.lastError || !dataUrl) {
                            const reason = chrome.runtime.lastError
                                ? chrome.runtime.lastError.message
                                : "empty_data_url";
                            console.warn(`[BlurGuard] CAPTURE_TAB_FRAME başarısız: ${reason}`);
                            resolve(null);
                            return;
                        }
                        resolve(dataUrl);
                    }
                );
            } catch (err) {
                const reason = err && err.message ? err.message : String(err);
                console.warn(`[BlurGuard] CAPTURE_TAB_FRAME istisnası: ${reason}`);
                resolve(null);
            }
        });
    }
}

/**
 * Sekme düzeyinde (chrome.tabs.update) pürüzsüz ses engelleme denetleyicisi:
 * - Yalnızca /analyze-frame yanıtında should_mute === true geldiğinde sekmeyi susturur.
 * - Sesi geri açarken art arda en az 6 temiz (should_mute === false) kare histerezisi uygular.
 * - Kullanıcının elle susturduğu sekmeleri (reason !== "extension" / başka kaynak) asla açmaz;
 *   yalnızca BlurGuard'ın susturduğu sekmelerin sesini geri açar.
 */
class TabAudioController {
    constructor() {
        this._tabStates = new Map();
        this._tabQueues = new Map();
    }

    _getState(tabId) {
        let state = this._tabStates.get(tabId);
        if (!state) {
            state = { cleanStreak: 0, mutedByUs: false };
            this._tabStates.set(tabId, state);
        }
        return state;
    }

    _enqueueTabOp(tabId, fn) {
        if (typeof tabId !== "number" || tabId < 0) {
            return Promise.resolve();
        }
        const prev = this._tabQueues.get(tabId) || Promise.resolve();
        const next = prev.then(fn, fn).catch(() => {});
        this._tabQueues.set(tabId, next);
        return next;
    }

    _getTabAsync(tabId) {
        return new Promise((resolve) => {
            try {
                if (!chrome.tabs || typeof chrome.tabs.get !== "function") {
                    resolve(null);
                    return;
                }
                chrome.tabs.get(tabId, (tab) => {
                    if (chrome.runtime.lastError || !tab) {
                        resolve(null);
                        return;
                    }
                    resolve(tab);
                });
            } catch (_err) {
                resolve(null);
            }
        });
    }

    _updateTabMutedAsync(tabId, muted) {
        return new Promise((resolve) => {
            try {
                if (!chrome.tabs || typeof chrome.tabs.update !== "function") {
                    resolve(false);
                    return;
                }
                chrome.tabs.update(tabId, { muted: Boolean(muted) }, (updatedTab) => {
                    if (chrome.runtime.lastError || !updatedTab) {
                        resolve(false);
                        return;
                    }
                    resolve(true);
                });
            } catch (_err) {
                resolve(false);
            }
        });
    }

    _queryMutedTabsAsync() {
        return new Promise((resolve) => {
            try {
                if (!chrome.tabs || typeof chrome.tabs.query !== "function") {
                    resolve([]);
                    return;
                }
                chrome.tabs.query({ muted: true }, (tabs) => {
                    if (chrome.runtime.lastError || !Array.isArray(tabs)) {
                        resolve([]);
                        return;
                    }
                    resolve(tabs);
                });
            } catch (_err) {
                resolve([]);
            }
        });
    }

    _isMutedByBlurGuard(tab, state) {
        const info = tab && tab.mutedInfo;
        if (!info || !info.muted) {
            return false;
        }
        if (info.reason === "user") {
            return false;
        }
        if (info.reason === "extension") {
            if (info.extensionId && chrome.runtime && chrome.runtime.id) {
                return info.extensionId === chrome.runtime.id;
            }
            return Boolean(state && state.mutedByUs);
        }
        return Boolean(state && state.mutedByUs);
    }

    async _muteIfNotUserMuted(tabId) {
        const state = this._getState(tabId);
        const tab = await this._getTabAsync(tabId);
        if (!tab) {
            return;
        }
        const info = tab.mutedInfo;
        if (info && info.muted) {
            // Sekme zaten susturulmuşsa: kullanıcı susturduysa sahiplenme;
            // BlurGuard susturduysa mutedByUs bayrağını koru.
            state.mutedByUs = this._isMutedByBlurGuard(tab, state);
            return;
        }
        const ok = await this._updateTabMutedAsync(tabId, true);
        if (ok) {
            state.mutedByUs = true;
        }
    }

    async _unmuteIfBlurGuardMuted(tabId) {
        const state = this._getState(tabId);
        state.cleanStreak = 0;
        const tab = await this._getTabAsync(tabId);
        if (!tab) {
            state.mutedByUs = false;
            return;
        }
        if (!this._isMutedByBlurGuard(tab, state)) {
            state.mutedByUs = false;
            return;
        }
        const ok = await this._updateTabMutedAsync(tabId, false);
        if (ok) {
            state.mutedByUs = false;
        }
    }

    onFrameAnalyzed(tabId, frameResult) {
        if (typeof tabId !== "number" || tabId < 0 || !frameResult || frameResult.offline) {
            return Promise.resolve();
        }
        return this._enqueueTabOp(tabId, async () => {
            const state = this._getState(tabId);
            if (frameResult.should_mute === true) {
                state.cleanStreak = 0;
                await this._muteIfNotUserMuted(tabId);
                return;
            }
            state.cleanStreak += 1;
            if (state.cleanStreak >= AUDIO_UNMUTE_CLEAN_FRAMES) {
                await this._unmuteIfBlurGuardMuted(tabId);
            }
        });
    }

    resetTabMute(tabId) {
        if (typeof tabId !== "number" || tabId < 0) {
            return Promise.resolve();
        }
        return this._enqueueTabOp(tabId, async () => {
            await this._unmuteIfBlurGuardMuted(tabId);
        });
    }

    async unmuteAllBlurGuardTabs() {
        const tabIds = new Set(this._tabStates.keys());
        const mutedTabs = await this._queryMutedTabsAsync();
        for (const tab of mutedTabs) {
            if (typeof tab.id === "number" && this._isMutedByBlurGuard(tab, this._tabStates.get(tab.id))) {
                tabIds.add(tab.id);
            }
        }
        await Promise.all(Array.from(tabIds).map((tid) => this.resetTabMute(tid)));
    }

    removeTab(tabId) {
        this._tabStates.delete(tabId);
        this._tabQueues.delete(tabId);
    }
}

/**
 * Uygulama sonradan açıldığında veya koruma tekrar etkinleştirildiğinde
 * tüm açık http/https sekmelerini yenileme gerektirmeden uyandıran hafif /status takipçisi.
 */
class StatusWatcher {
    /**
     * @param {LocalApiBridge} apiBridge
     * @param {TabAudioController} tabAudioController
     */
    constructor(apiBridge, tabAudioController) {
        this._apiBridge = apiBridge;
        this._tabAudioController = tabAudioController;
        this._lastOnline = false;
        this._lastEnabled = false;
        this._lastSessionId = "";
        this._lastStateRevision = 0;
        this._lastBlurMode = "face";
        this._timer = null;
        this._inFlight = false;
        this._alarmRegistered = false;
    }

    start() {
        if (this._timer === null) {
            this._timer = setInterval(() => {
                void this.pollOnce();
            }, STATUS_WATCH_INTERVAL_MS);
        }
        this.ensureAlarm();
        void this.pollOnce();
    }

    ensureAlarm() {
        try {
            if (typeof chrome === "undefined" || !chrome || !chrome.alarms) {
                return;
            }
            if (!this._alarmRegistered && chrome.alarms.onAlarm) {
                this._alarmRegistered = true;
                chrome.alarms.onAlarm.addListener((alarm) => {
                    if (alarm && alarm.name === STATUS_ALARM_NAME) {
                        void this.pollOnce();
                    }
                });
            }
            if (typeof chrome.alarms.create === "function") {
                chrome.alarms.create(STATUS_ALARM_NAME, { periodInMinutes: 0.5 });
            }
        } catch (_err) {
            // Alarms API erişim hatası sessizce yoksayılır.
        }
    }

    stop() {
        if (this._timer !== null) {
            clearInterval(this._timer);
            this._timer = null;
        }
    }

    async pollOnce() {
        if (this._inFlight) {
            return;
        }
        this._inFlight = true;
        try {
            const status = await this._apiBridge.getStatus(true, true);
            this.observeStatus(status);
        } catch (_err) {
            // Arka plan yoklama hatası sessizce yoksayılır.
        } finally {
            this._inFlight = false;
        }
    }

    observeStatus(status) {
        const nextOnline = Boolean(status && !status.offline && status.online !== false);
        const nextReady = Boolean(
            nextOnline &&
            status.model_ready === true &&
            Number(status.embedding_count || 0) > 0
        );
        const nextEnabled = Boolean(nextOnline && status.enabled && nextReady);
        const nextSessionId = nextOnline && typeof status.session_id === "string"
            ? status.session_id
            : "";
        const nextRevision = nextOnline && typeof status.state_revision === "number"
            ? Number(status.state_revision)
            : 0;
        const nextBlurMode = (status && status.blur_mode === "full") ? "full" : "face";

        const becameOnline = !this._lastOnline && nextOnline;
        const becameEnabled = !this._lastEnabled && nextEnabled;
        const becameInactive = (this._lastOnline && !nextOnline) || (this._lastEnabled && !nextEnabled);
        const sessionChanged = Boolean(
            nextOnline &&
            nextSessionId &&
            this._lastSessionId &&
            nextSessionId !== this._lastSessionId
        );
        const revisionChanged = Boolean(
            nextOnline &&
            nextRevision > 0 &&
            this._lastStateRevision > 0 &&
            nextRevision !== this._lastStateRevision
        );
        const blurModeChanged = Boolean(
            nextOnline &&
            this._lastOnline &&
            nextBlurMode !== this._lastBlurMode
        );

        this._lastOnline = nextOnline;
        this._lastEnabled = nextEnabled;
        if (nextOnline) {
            if (nextSessionId) {
                this._lastSessionId = nextSessionId;
            }
            if (nextRevision > 0) {
                this._lastStateRevision = nextRevision;
            }
            this._lastBlurMode = nextBlurMode;
        }

        if (becameInactive) {
            void this._tabAudioController.unmuteAllBlurGuardTabs();
            this._broadcastState("BLURGUARD_STATE_CHANGED", status);
        } else if (becameOnline || becameEnabled || sessionChanged || revisionChanged || blurModeChanged) {
            if (nextEnabled) {
                this._broadcastState("BLURGUARD_ACTIVATED", status);
            } else {
                this._broadcastState("BLURGUARD_STATE_CHANGED", status);
            }
        }
    }

    _broadcastState(messageType, status) {
        try {
            if (!chrome.tabs || typeof chrome.tabs.query !== "function" || typeof chrome.tabs.sendMessage !== "function") {
                return;
            }
            chrome.tabs.query({}, (tabs) => {
                if (chrome.runtime && chrome.runtime.lastError) {
                    return;
                }
                if (!Array.isArray(tabs)) {
                    return;
                }
                for (const tab of tabs) {
                    if (
                        !tab ||
                        typeof tab.id !== "number" ||
                        tab.id < 0 ||
                        typeof tab.url !== "string" ||
                        (!tab.url.startsWith("http://") && !tab.url.startsWith("https://"))
                    ) {
                        continue;
                    }
                    try {
                        const maybePromise = chrome.tabs.sendMessage(
                            tab.id,
                            { type: messageType, status },
                            () => {
                                if (chrome.runtime) {
                                    void chrome.runtime.lastError;
                                }
                            }
                        );
                        if (maybePromise && typeof maybePromise.catch === "function") {
                            maybePromise.catch(() => {});
                        }
                    } catch (_err) {
                        // Alıcı olmayan veya hata veren sekme sessizce yoksayılır.
                    }
                }
            });
        } catch (_err) {
            // Sekme sorgu hatası sessizce yoksayılır.
        }
    }
}

const apiBridge = new LocalApiBridge();
const tabCaptureService = new TabCaptureService(apiBridge);
const tabAudioController = new TabAudioController();
const statusWatcher = new StatusWatcher(apiBridge, tabAudioController);
statusWatcher.start();

if (typeof chrome !== "undefined" && chrome && chrome.runtime) {
    if (chrome.runtime.onStartup && typeof chrome.runtime.onStartup.addListener === "function") {
        chrome.runtime.onStartup.addListener(() => {
            statusWatcher.ensureAlarm();
            void statusWatcher.pollOnce();
        });
    }
    if (chrome.runtime.onInstalled && typeof chrome.runtime.onInstalled.addListener === "function") {
        chrome.runtime.onInstalled.addListener(() => {
            statusWatcher.ensureAlarm();
            void statusWatcher.pollOnce();
        });
    }
}

if (chrome.tabs && chrome.tabs.onUpdated) {
    chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
        if (changeInfo && typeof changeInfo.url === "string") {
            void tabAudioController.resetTabMute(tabId);
        }
    });
}

if (chrome.tabs && chrome.tabs.onRemoved) {
    chrome.tabs.onRemoved.addListener((tabId) => {
        tabAudioController.removeTab(tabId);
    });
}

/**
 * content.js'den gelen asenkron mesajları yönlendiren merkezi dinleyici.
 */
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (!message || typeof message.type !== "string") {
        sendResponse({ offline: false, error: "invalid_message" });
        return false;
    }

    const senderTabId = sender && sender.tab && typeof sender.tab.id === "number"
        ? sender.tab.id
        : null;

    const handleAsync = async () => {
        switch (message.type) {
            case "GET_STATUS": {
                const force = Boolean(message.force);
                const preferCached = Boolean(message.preferCached);
                const status = await apiBridge.getStatus(force, force, preferCached);
                statusWatcher.observeStatus(status);
                if (!status.enabled || status.offline) {
                    await tabAudioController.unmuteAllBlurGuardTabs();
                }
                return status;
            }

            case "ANALYZE_BATCH":
                return await apiBridge.analyzeBatch(message.items || [], {
                    priority: message.priority || "background",
                    deferFallback: Boolean(message.deferFallback),
                });

            case "ANALYZE_BATCH_FALLBACK":
                return await apiBridge.analyzeBatchBase64Fallback(message.items || []);

            case "ANALYZE_FRAME": {
                const frameResult = await apiBridge.analyzeFrame(
                    message.frameBase64,
                    message.crop || null,
                    message.streamId || null,
                    Boolean(message.reset)
                );
                if (senderTabId !== null) {
                    await tabAudioController.onFrameAnalyzed(senderTabId, frameResult);
                }
                return frameResult;
            }

            case "CAPTURE_TAB_FRAME": {
                const captureResult = await tabCaptureService.captureAndAnalyze(
                    message.crop || null,
                    sender,
                    message.streamId || null,
                    Boolean(message.reset)
                );
                if (senderTabId !== null) {
                    await tabAudioController.onFrameAnalyzed(senderTabId, captureResult);
                }
                return captureResult;
            }

            case "RESET_TAB_MUTE": {
                if (senderTabId !== null) {
                    await tabAudioController.resetTabMute(senderTabId);
                }
                return { ok: true };
            }

            default:
                return { offline: false, error: "unknown_message_type" };
        }
    };

    handleAsync()
        .then((result) => {
            try {
                sendResponse(result);
            } catch (_err) {
                // Sekme yanıt gelmeden kapandıysa sessizce yoksay.
            }
        })
        .catch(() => {
            try {
                sendResponse({ offline: true, enabled: false, match: false, results: {} });
            } catch (_err) {
                // Yanıt kanalı kapandıysa yoksay.
            }
        });

    // Asenkron sendResponse kullanılacağını Chromium Service Worker'a bildirir.
    return true;
});
