/**
 * BlurGuard - DOM Gözlemcisi ve Medya Tarayıcı (extension/content.js)
 *
 * Temel İlkeler:
 * - Sıfır Kaydırma Gecikmesi: Yalnızca eşleşen öğeye .blurguard-blocked CSS sınıfı ekler.
 * - Önleyici Bulanıklaştırma Yoktur: Analiz tamamlanmadan hiçbir görsel blurlanmaz.
 * - 150 ms mikro-paketleme (maks. 20 öğe/istek) ile <img> tarama.
 * - 500 ms aralıklı gizli <canvas> (maks. 640px) + SecurityError CORS yedeğiyle
 *   <video> tarama, 3 karelik titreme önleyici Grace Period ve SPA/Reels/Shorts koruması.
 */

(() => {
    "use strict";

    // Aynı sayfaya betiğin iki kez enjekte edilmesini önleyen koruma
    if (window.__blurguardInitialized) {
        return;
    }
    window.__blurguardInitialized = true;

    const BLOCKED_CLASS = "blurguard-blocked";
    const FACE_BLUR_BOX_CLASS = "blurguard-face-blur-box";
    const FACE_BOX_IMG_CLASS = "blurguard-img-box";
    const FACE_BOX_SYNCING_CLASS = "blurguard-syncing";
    const FACE_BOX_INSTANT_CLASS = "blurguard-instant";
    const FACE_BOX_CLIPPED_TOP_CLASS = "blurguard-clipped-top";
    const FACE_BOX_DOC_CLASS = "blurguard-doc-box";
    const FACE_BOX_PADDING_RATIO = 0;
    const STICKY_HEADER_MAX_HEIGHT_PX = 200;
    const STICKY_ELEMENTS_CACHE_TTL_MS = 1500;
    const STICKY_HEADER_SELECTORS = 'header, nav, [role="banner"], ytd-masthead, #masthead, #searchform, ytd-feed-filter-chip-bar-renderer';
    const POPUP_OVERLAY_SELECTORS = '[role="listbox"], [role="menu"], [role="dialog"], [role="alertdialog"], [aria-modal="true"], tp-yt-iron-dropdown:not([aria-hidden="true"]), .UUbT9, .aajZCb, .sbdd_b, .gstl_50';
    const POPUP_WATCH_WINDOW_MS = 2000;
    const POPUP_SYNC_DEBOUNCE_MS = 60;
    const POPUP_CACHE_TTL_MS = 180;
    const POPUP_OCCLUSION_AREA_RATIO = 0.15;
    const DOC_BOX_OFFSCREEN_MARGIN_PX = 350;
    const MIN_MEDIA_SIZE_PX = 64;
    const MIN_PLACEHOLDER_SIZE_PX = 40;
    const BATCH_DEBOUNCE_MS = 85;
    const LOOKAHEAD_BATCH_DEBOUNCE_MS = 30;
    const BATCH_MAX_SIZE = 20;
    const VIEWPORT_BATCH_DEBOUNCE_MS = 12;
    const VIEWPORT_URGENT_DEBOUNCE_MS = 4;
    const VIEWPORT_BATCH_MAX_SIZE = 10;
    const MAX_IMAGE_RETRY_COUNT = 2;
    const IMAGE_RETRY_DELAY_MS = 1000;
    const DOM_SWEEPER_INTERVAL_MS = 600;
    const VIDEO_SCAN_BASE_INTERVAL_MS = 200;
    const VIDEO_SCAN_ACTIVE_INTERVAL_MS = 150;
    const VIDEO_ACTIVE_COOLDOWN_MS = 3000;
    const VIDEO_INSTANT_TRIGGER_DEDUPE_MS = 80;
    const SCENE_CUT_POLL_INTERVAL_MS = 50;
    const SCENE_CUT_CANVAS_W = 32;
    const SCENE_CUT_CANVAS_H = 18;
    const SCENE_CUT_MAD_THRESHOLD = 26;
    const SCENE_CUT_COOLDOWN_MS = 120;
    const VIDEO_JPEG_QUALITY = 0.65;
    const VIDEO_MAX_CANVAS_SIDE = 640;
    const CLEAN_FRAMES_THRESHOLD = 1;
    const STATUS_POLL_INTERVAL_MS = 2000;
    const FOCUS_SYNC_DEBOUNCE_MS = 100;
    const SW_RETRY_DELAY_MS = 250;
    const SPA_URL_POLL_INTERVAL_MS = 250;
    const SPA_FOLLOWUP_SCAN_DELAYS_MS = [350, 1000];
    const SPA_REPOSITION_DELAYS_MS = [150, 400];
    const VIDEO_OVERLAP_HIDE_RATIO = 0.40;
    const VIDEO_OCCLUSION_WATCH_MS = 200;
    const SCROLL_SETTLE_DEBOUNCE_MS = 160;
    const SCROLL_FOLLOWUP_DELAYS_MS = [150, 320];
    const STICKY_BAR_TOP_MIN_PX = -5;
    const STICKY_BAR_TOP_MAX_PX = 140;
    const STICKY_BAR_MIN_WIDTH_RATIO = 0.50;
    const INTERSECTION_ROOT_MARGIN = "200px";
    const IMAGE_LOOKAHEAD_PX = 900;
    const IMAGE_LOOKAHEAD_ROOT_MARGIN = "900px 0px 900px 0px";

    /**
     * background.js Service Worker ile güvenli mesajlaşma katmanı.
     * MV3 Service Worker uykudayken ilk mesaj lastError verirse 250 ms sonra
     * 1 kez otomatik yeniden dener; uzantı yenilendiğinde konsolu temiz tutar.
     */
    class ExtensionMessenger {
        isRuntimeAlive() {
            try {
                return Boolean(typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.id);
            } catch (_err) {
                return false;
            }
        }

        _sendOnce(payload) {
            return new Promise((resolve) => {
                if (!this.isRuntimeAlive()) {
                    resolve({ ok: false, canRetry: false, data: null });
                    return;
                }

                try {
                    chrome.runtime.sendMessage(payload, (response) => {
                        if (chrome.runtime.lastError || !response) {
                            resolve({
                                ok: false,
                                canRetry: this.isRuntimeAlive(),
                                data: null,
                            });
                            return;
                        }
                        resolve({ ok: true, canRetry: false, data: response });
                    });
                } catch (_err) {
                    resolve({ ok: false, canRetry: false, data: null });
                }
            });
        }

        async send(payload) {
            const first = await this._sendOnce(payload);
            if (first.ok) {
                return first.data;
            }

            if (first.canRetry) {
                await new Promise((r) => window.setTimeout(r, SW_RETRY_DELAY_MS));
                const second = await this._sendOnce(payload);
                if (second.ok) {
                    return second.data;
                }
            }

            return { offline: true, online: false, enabled: false, match: false, results: {}, should_mute: false };
        }
    }

    /**
     * blur_mode === "face" iken eşleşen yüzlerin üzerine %35 kenar payı ile
     * position: fixed bulanıklaştırma kutuları (.blurguard-face-blur-box) yerleştiren
     * ve object-fit: cover / contain, scroll, resize ve fullscreen değişimlerini
     * senkronize tutan katman yöneticisi.
     */
    class FaceOverlayManager {
        constructor() {
            this._entries = new Map();
            this._syncScheduled = false;
            this._syncFreshSticky = false;
            this._listenersAttached = false;
            this._resizeObserver = null;
            this._occlusionWatchTimer = null;
            this._popupWatchUntil = 0;
            this._popupSyncTimer = null;
            this._cachedPopupRects = [];
            this._popupRectsCachedAt = 0;
            this._popupDirty = true;
            this._stickyBarElements = [];
            this._stickyElementsViewW = 0;
            this._stickyElementsCachedAt = 0;
            this._isScrolling = false;
            this._lastScrollY = 0;
            this._lastScrollDir = 0;
            this._scrollEndTimer = null;
            this._scrollFollowUpTimers = [];
        }

        start() {
            if (this._listenersAttached) {
                return;
            }
            this._listenersAttached = true;

            this._lastScrollY = window.scrollY || (document.documentElement ? document.documentElement.scrollTop : 0) || 0;
            const onScroll = () => this._onScroll();
            const invalidateAndSync = () => {
                this.invalidateStickyCache();
                this.invalidatePopupCache();
                for (const entry of this._entries.values()) {
                    entry.useAbsolute = null;
                }
                this._scheduleSync(true);
            };
            const onPopupInteraction = () => {
                this._popupDirty = true;
                this._popupWatchUntil = Date.now() + POPUP_WATCH_WINDOW_MS;
                if (this._entries.size === 0) {
                    return;
                }
                if (this._popupSyncTimer !== null) {
                    window.clearTimeout(this._popupSyncTimer);
                }
                this._popupSyncTimer = window.setTimeout(() => {
                    this._popupSyncTimer = null;
                    if (this._entries.size > 0 && !this._isScrolling) {
                        this._scheduleSync(false);
                    }
                }, POPUP_SYNC_DEBOUNCE_MS);
            };
            window.addEventListener("scroll", onScroll, { passive: true, capture: true });
            window.addEventListener("resize", invalidateAndSync, { passive: true });
            document.addEventListener("fullscreenchange", invalidateAndSync, { passive: true });
            document.addEventListener("focusin", onPopupInteraction, { passive: true, capture: true });
            document.addEventListener("focusout", onPopupInteraction, { passive: true, capture: true });
            document.addEventListener("pointerdown", onPopupInteraction, { passive: true, capture: true });
            document.addEventListener("click", onPopupInteraction, { passive: true, capture: true });
            document.addEventListener("keydown", onPopupInteraction, { passive: true, capture: true });

            const onVideoEvent = (evt) => {
                if (evt && evt.target && evt.target.tagName === "VIDEO" && this._entries.size > 0) {
                    this._scheduleSync();
                }
            };
            for (const evtName of ["play", "playing", "pause", "ended", "emptied"]) {
                document.addEventListener(evtName, onVideoEvent, { passive: true, capture: true });
            }

            if (typeof ResizeObserver === "function" && !this._resizeObserver) {
                try {
                    this._resizeObserver = new ResizeObserver(() => {
                        this._scheduleSync();
                    });
                    if (document.documentElement) {
                        this._resizeObserver.observe(document.documentElement);
                    }
                    if (document.body) {
                        this._resizeObserver.observe(document.body);
                    } else {
                        document.addEventListener("DOMContentLoaded", () => {
                            if (this._resizeObserver && document.body) {
                                try {
                                    this._resizeObserver.observe(document.body);
                                } catch (_err) {
                                    // Yoksay.
                                }
                            }
                        }, { once: true, passive: true });
                    }
                } catch (_err) {
                    this._resizeObserver = null;
                }
            }
        }

        get hasEntries() {
            return this._entries.size > 0;
        }

        scheduleSync() {
            this._scheduleSync();
        }

        invalidateStickyCache() {
            this._stickyBarElements = [];
            this._stickyElementsViewW = 0;
            this._stickyElementsCachedAt = 0;
        }

        invalidatePopupCache() {
            this._popupDirty = true;
        }

        _canUseDocumentAbsolute(el) {
            if (!el || !el.isConnected || document.fullscreenElement) {
                return false;
            }
            try {
                const rootStyle = document.documentElement ? window.getComputedStyle(document.documentElement) : null;
                if (rootStyle && rootStyle.transform && rootStyle.transform !== "none") {
                    return false;
                }
            } catch (_err) {
                return false;
            }
            let curr = el;
            while (curr && curr !== document.documentElement) {
                let st;
                try {
                    st = window.getComputedStyle(curr);
                } catch (_err) {
                    return false;
                }
                if (st) {
                    if (st.position === "fixed" || st.position === "sticky") {
                        return false;
                    }
                    if (curr !== el && curr !== document.body) {
                        const oy = st.overflowY;
                        const ox = st.overflowX;
                        if (
                            ((oy === "auto" || oy === "scroll") && curr.scrollHeight > curr.clientHeight + 2) ||
                            ((ox === "auto" || ox === "scroll") && curr.scrollWidth > curr.clientWidth + 2)
                        ) {
                            return false;
                        }
                    }
                }
                curr = curr.parentElement;
            }
            return true;
        }

        repositionAll(instant = true) {
            this.syncAllPositions(instant);
        }

        pruneDetachedAndStale(shouldKeepElement = null) {
            for (const [el] of Array.from(this._entries.entries())) {
                if (!el || !el.isConnected) {
                    this.clearElement(el);
                    continue;
                }
                if (typeof shouldKeepElement === "function" && !shouldKeepElement(el)) {
                    this.clearElement(el);
                }
            }

            const activeBoxEls = new Set();
            for (const entry of this._entries.values()) {
                for (const item of entry.items.values()) {
                    if (item && item.div) {
                        activeBoxEls.add(item.div);
                    }
                }
            }

            try {
                const allBoxes = document.querySelectorAll(`.${FACE_BLUR_BOX_CLASS}`);
                for (const box of allBoxes) {
                    if (!activeBoxEls.has(box) && box.parentNode) {
                        box.parentNode.removeChild(box);
                    }
                }
            } catch (_err) {
                // DOM erişim hatası yoksayılır.
            }
        }

        setBoxes(el, boxes) {
            if (!Array.isArray(boxes) || boxes.length === 0) {
                this.clearElement(el);
                return;
            }
            const tracked = boxes.map((box, idx) => ({ id: `idx_${idx}`, box }));
            this.setTrackedBoxes(el, tracked);
        }

        setTrackedBoxes(el, tracks) {
            if (!el || !el.isConnected || !Array.isArray(tracks) || tracks.length === 0) {
                this.clearElement(el);
                return;
            }

            const validTracks = [];
            const seenKeys = new Set();
            for (let i = 0; i < tracks.length; i += 1) {
                const tr = tracks[i];
                const box = tr && tr.box;
                if (!Array.isArray(box) || box.length < 4 || box[2] <= box[0] || box[3] <= box[1]) {
                    continue;
                }
                const key = (tr && tr.id !== undefined && tr.id !== null) ? String(tr.id) : `idx_${i}`;
                if (seenKeys.has(key)) {
                    continue;
                }
                seenKeys.add(key);
                validTracks.push({ key, box });
            }

            if (validTracks.length === 0) {
                this.clearElement(el);
                return;
            }

            let entry = this._entries.get(el);
            if (!entry) {
                entry = {
                    items: new Map(),
                    useAbsolute: this._canUseDocumentAbsolute(el),
                };
                this._entries.set(el, entry);
                if (this._resizeObserver) {
                    try {
                        this._resizeObserver.observe(el);
                    } catch (_err) {
                        // ResizeObserver gözlem hatası yoksayılır.
                    }
                }
            } else if (entry.useAbsolute === null || entry.useAbsolute === undefined) {
                entry.useAbsolute = this._canUseDocumentAbsolute(el);
            }

            const host = this._getOverlayHost();
            for (const [oldKey, oldItem] of Array.from(entry.items.entries())) {
                if (!seenKeys.has(oldKey)) {
                    if (oldItem && oldItem.div && oldItem.div.parentNode) {
                        oldItem.div.parentNode.removeChild(oldItem.div);
                    }
                    entry.items.delete(oldKey);
                }
            }

            const newlyCreated = [];
            const isImgEl = el.tagName === "IMG";
            const docClass = entry.useAbsolute ? ` ${FACE_BOX_DOC_CLASS}` : "";
            for (const { key, box } of validTracks) {
                const existing = entry.items.get(key);
                if (existing) {
                    existing.box = box;
                } else {
                    const div = document.createElement("div");
                    div.className = isImgEl
                        ? `${FACE_BLUR_BOX_CLASS} ${FACE_BOX_IMG_CLASS}${docClass} ${FACE_BOX_SYNCING_CLASS} ${FACE_BOX_INSTANT_CLASS}`
                        : `${FACE_BLUR_BOX_CLASS}${docClass} ${FACE_BOX_SYNCING_CLASS} ${FACE_BOX_INSTANT_CLASS}`;
                    div.dataset.blurguardTrackId = key;
                    host.appendChild(div);
                    entry.items.set(key, { box, div, _lastStyle: null });
                    newlyCreated.push(div);
                }
            }

            const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
            const viewH = window.innerHeight || document.documentElement.clientHeight || 0;
            const stickyBars = this._detectTopStickyBars(viewW);
            const activeVideoRects = this._hasImgEntries() ? this._getActiveVisibleVideoRects(viewW, viewH) : [];
            const activePopupRects = this._getActivePopupRects(viewW, viewH, !this._isScrolling);
            const checkPointOcclusion = !this._isScrolling && Date.now() < this._popupWatchUntil && activePopupRects.length === 0;
            const scrollX = window.scrollX || (document.documentElement ? document.documentElement.scrollLeft : 0) || 0;
            const scrollY = window.scrollY || (document.documentElement ? document.documentElement.scrollTop : 0) || 0;
            this._positionEntry(
                el,
                entry,
                host,
                stickyBars,
                activeVideoRects,
                activePopupRects,
                checkPointOcclusion,
                scrollX,
                scrollY
            );

            if (newlyCreated.length > 0) {
                for (const div of newlyCreated) {
                    void div.offsetWidth;
                }
                const clearInitialClasses = () => {
                    for (const div of newlyCreated) {
                        div.classList.remove(FACE_BOX_INSTANT_CLASS);
                        if (!this._isScrolling) {
                            div.classList.remove(FACE_BOX_SYNCING_CLASS);
                        }
                    }
                };
                if (typeof window.requestAnimationFrame === "function") {
                    window.requestAnimationFrame(clearInitialClasses);
                } else {
                    window.setTimeout(clearInitialClasses, 0);
                }
            }
        }

        _hasImgEntries() {
            for (const el of this._entries.keys()) {
                if (el && el.tagName === "IMG") {
                    return true;
                }
            }
            return false;
        }

        clearElement(el) {
            if (!el) {
                return;
            }
            if (this._resizeObserver) {
                try {
                    this._resizeObserver.unobserve(el);
                } catch (_err) {
                    // ResizeObserver unobserve hatası yoksayılır.
                }
            }
            const entry = this._entries.get(el);
            if (!entry) {
                return;
            }
            for (const item of entry.items.values()) {
                if (item && item.div && item.div.parentNode) {
                    item.div.parentNode.removeChild(item.div);
                }
            }
            this._entries.delete(el);
        }

        clearAll() {
            if (this._occlusionWatchTimer !== null) {
                window.clearInterval(this._occlusionWatchTimer);
                this._occlusionWatchTimer = null;
            }
            if (this._popupSyncTimer !== null) {
                window.clearTimeout(this._popupSyncTimer);
                this._popupSyncTimer = null;
            }
            this._popupWatchUntil = 0;
            this._cachedPopupRects = [];
            this._popupRectsCachedAt = 0;
            this._popupDirty = true;
            if (this._scrollEndTimer !== null) {
                window.clearTimeout(this._scrollEndTimer);
                this._scrollEndTimer = null;
            }
            for (const tid of this._scrollFollowUpTimers) {
                window.clearTimeout(tid);
            }
            this._scrollFollowUpTimers = [];
            this._isScrolling = false;
            for (const [el, entry] of this._entries.entries()) {
                if (this._resizeObserver && el) {
                    try {
                        this._resizeObserver.unobserve(el);
                    } catch (_err) {
                        // ResizeObserver unobserve hatası yoksayılır.
                    }
                }
                for (const item of entry.items.values()) {
                    if (item && item.div && item.div.parentNode) {
                        item.div.parentNode.removeChild(item.div);
                    }
                }
            }
            this._entries.clear();

            try {
                const orphanBoxes = document.querySelectorAll(`.${FACE_BLUR_BOX_CLASS}`);
                for (const box of orphanBoxes) {
                    if (box.parentNode) {
                        box.parentNode.removeChild(box);
                    }
                }
            } catch (_err) {
                // DOM erişim hatası yoksayılır.
            }
        }

        syncAllPositions(instant = false, freshSticky = false) {
            const host = this._getOverlayHost();
            const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
            const viewH = window.innerHeight || document.documentElement.clientHeight || 0;
            const bypassCache = Boolean(freshSticky);
            const stickyBars = this._detectTopStickyBars(viewW, bypassCache);
            const activeVideoRects = this._hasImgEntries() ? this._getActiveVisibleVideoRects(viewW, viewH) : [];
            const activePopupRects = this._getActivePopupRects(viewW, viewH, !this._isScrolling);
            const checkPointOcclusion = !this._isScrolling && Date.now() < this._popupWatchUntil && activePopupRects.length === 0;
            const scrollX = window.scrollX || (document.documentElement ? document.documentElement.scrollLeft : 0) || 0;
            const scrollY = window.scrollY || (document.documentElement ? document.documentElement.scrollTop : 0) || 0;
            const toggledBoxes = [];
            let occludedCount = 0;

            for (const [el, entry] of this._entries.entries()) {
                if (!el || !el.isConnected) {
                    this.clearElement(el);
                    continue;
                }
                if (entry.useAbsolute === null || entry.useAbsolute === undefined) {
                    entry.useAbsolute = this._canUseDocumentAbsolute(el);
                }
                if (instant || this._isScrolling) {
                    for (const item of entry.items.values()) {
                        if (item && item.div) {
                            item.div.classList.add(FACE_BOX_SYNCING_CLASS);
                            toggledBoxes.push(item.div);
                        }
                    }
                }
                if (
                    this._positionEntry(
                        el,
                        entry,
                        host,
                        stickyBars,
                        activeVideoRects,
                        activePopupRects,
                        checkPointOcclusion,
                        scrollX,
                        scrollY
                    )
                ) {
                    occludedCount += 1;
                }
            }

            if (occludedCount > 0 || activePopupRects.length > 0) {
                if (this._occlusionWatchTimer === null) {
                    this._occlusionWatchTimer = window.setInterval(() => {
                        if (!this._isScrolling) {
                            this._popupDirty = true;
                            this.syncAllPositions(true);
                        }
                    }, VIDEO_OCCLUSION_WATCH_MS);
                }
            } else if (this._occlusionWatchTimer !== null) {
                window.clearInterval(this._occlusionWatchTimer);
                this._occlusionWatchTimer = null;
            }

            if (!this._isScrolling && toggledBoxes.length > 0) {
                window.requestAnimationFrame(() => {
                    if (this._isScrolling) {
                        return;
                    }
                    for (const div of toggledBoxes) {
                        div.classList.remove(FACE_BOX_SYNCING_CLASS);
                    }
                });
            }
        }

        /**
         * CAPTURE_TAB_FRAME ile gelen crop-göreli kutuları (0..1) video öğesinin
         * kendi iç medya koordinatlarına (0..1) dönüştürür; böylece scroll/resize
         * sırasında kutu videoya kilitli kalır.
         */
        mapCropBoxesToMediaBoxes(video, cropRectCss, cropBoxes) {
            if (!video || !cropRectCss || !Array.isArray(cropBoxes) || cropBoxes.length === 0) {
                return [];
            }

            const rendered = this._computeRenderedMediaRect(video);
            if (!rendered || rendered.width <= 0 || rendered.height <= 0) {
                return cropBoxes;
            }

            const mapped = [];
            for (const box of cropBoxes) {
                if (!Array.isArray(box) || box.length < 4) {
                    continue;
                }
                const absLeft = cropRectCss.left + Number(box[0]) * cropRectCss.width;
                const absTop = cropRectCss.top + Number(box[1]) * cropRectCss.height;
                const absRight = cropRectCss.left + Number(box[2]) * cropRectCss.width;
                const absBottom = cropRectCss.top + Number(box[3]) * cropRectCss.height;

                const nx1 = Math.max(0, Math.min(1, (absLeft - rendered.left) / rendered.width));
                const ny1 = Math.max(0, Math.min(1, (absTop - rendered.top) / rendered.height));
                const nx2 = Math.max(0, Math.min(1, (absRight - rendered.left) / rendered.width));
                const ny2 = Math.max(0, Math.min(1, (absBottom - rendered.top) / rendered.height));
                if (nx2 > nx1 && ny2 > ny1) {
                    mapped.push([nx1, ny1, nx2, ny2]);
                }
            }
            return mapped;
        }

        _onScroll() {
            const scrollY = window.scrollY || (document.documentElement ? document.documentElement.scrollTop : 0) || 0;
            const delta = scrollY - this._lastScrollY;
            const dir = delta > 0 ? 1 : (delta < 0 ? -1 : this._lastScrollDir);
            const directionReversed = Boolean(this._lastScrollDir !== 0 && dir !== 0 && dir !== this._lastScrollDir);
            this._lastScrollY = scrollY;
            if (dir !== 0) {
                this._lastScrollDir = dir;
            }

            if (this._entries.size === 0) {
                return;
            }

            this._isScrolling = true;
            for (const entry of this._entries.values()) {
                for (const item of entry.items.values()) {
                    if (item && item.div) {
                        item.div.classList.add(FACE_BOX_SYNCING_CLASS);
                    }
                }
            }

            // Scroll anında konum güncellemesini rAF beklemeden senkron uygula
            this.syncAllPositions(true, directionReversed);
            this._scheduleScrollFollowUps(directionReversed);

            if (this._scrollEndTimer !== null) {
                window.clearTimeout(this._scrollEndTimer);
            }
            this._scrollEndTimer = window.setTimeout(() => {
                this._scrollEndTimer = null;
                this._isScrolling = false;
                for (const entry of this._entries.values()) {
                    for (const item of entry.items.values()) {
                        if (item && item.div) {
                            item.div.classList.remove(FACE_BOX_SYNCING_CLASS);
                        }
                    }
                }
                this.syncAllPositions(true, true);
            }, SCROLL_SETTLE_DEBOUNCE_MS);
        }

        _scheduleScrollFollowUps(immediateOnReversal = false) {
            for (const tid of this._scrollFollowUpTimers) {
                window.clearTimeout(tid);
            }
            this._scrollFollowUpTimers = SCROLL_FOLLOWUP_DELAYS_MS.map((delayMs) =>
                window.setTimeout(() => {
                    if (this._entries.size > 0) {
                        this.syncAllPositions(true, true);
                    }
                }, delayMs)
            );
            if (immediateOnReversal) {
                this.syncAllPositions(true, true);
            }
        }

        _scheduleSync(freshSticky = false) {
            if (freshSticky) {
                this._syncFreshSticky = true;
            }
            if (this._syncScheduled || this._entries.size === 0) {
                return;
            }
            this._syncScheduled = true;
            window.requestAnimationFrame(() => {
                this._syncScheduled = false;
                const useFresh = Boolean(this._syncFreshSticky);
                this._syncFreshSticky = false;
                this.syncAllPositions(true, useFresh);
            });
        }

        _getOverlayHost() {
            return document.fullscreenElement || document.documentElement || document.body;
        }

        _refreshStickyBarElements(viewW) {
            const candidates = new Set();
            try {
                if (typeof document.elementsFromPoint === "function") {
                    const sampleXs = [
                        Math.round(viewW * 0.25),
                        Math.round(viewW * 0.5),
                        Math.round(viewW * 0.75),
                    ];
                    const sampleYs = [4, 52, 96, 136];
                    let maxTopBarBottom = 0;
                    for (const sy of sampleYs) {
                        for (const sx of sampleXs) {
                            const hitEls = document.elementsFromPoint(sx, sy) || [];
                            for (const hit of hitEls) {
                                candidates.add(hit);
                                const r = hit.getBoundingClientRect();
                                if (
                                    r.height > 0 &&
                                    r.height < STICKY_HEADER_MAX_HEIGHT_PX &&
                                    r.bottom > maxTopBarBottom &&
                                    r.bottom < STICKY_HEADER_MAX_HEIGHT_PX
                                ) {
                                    maxTopBarBottom = r.bottom;
                                }
                            }
                        }
                    }
                    if (maxTopBarBottom > 0 && maxTopBarBottom < STICKY_HEADER_MAX_HEIGHT_PX - 10) {
                        const secondY = Math.min(STICKY_HEADER_MAX_HEIGHT_PX - 5, Math.round(maxTopBarBottom) + 4);
                        for (const sx of sampleXs) {
                            const hitEls = document.elementsFromPoint(sx, secondY) || [];
                            for (const hit of hitEls) {
                                candidates.add(hit);
                            }
                        }
                    }
                }
            } catch (_err) {
                // elementsFromPoint erişim hatası yoksayılır.
            }

            try {
                const selectorEls = document.querySelectorAll(STICKY_HEADER_SELECTORS);
                for (const selEl of selectorEls) {
                    candidates.add(selEl);
                }
            } catch (_err) {
                // Seçici hatası yoksayılır.
            }

            const minBarWidth = viewW * STICKY_BAR_MIN_WIDTH_RATIO;
            const discovered = [];
            for (const cand of candidates) {
                if (
                    !cand ||
                    cand === document.documentElement ||
                    cand === document.body ||
                    (cand.classList && cand.classList.contains(FACE_BLUR_BOX_CLASS))
                ) {
                    continue;
                }

                let style;
                try {
                    style = window.getComputedStyle(cand);
                } catch (_err) {
                    continue;
                }
                if (!style || (style.position !== "fixed" && style.position !== "sticky")) {
                    continue;
                }
                if (
                    style.display === "none" ||
                    style.visibility === "hidden" ||
                    parseFloat(style.opacity || "1") <= 0.05
                ) {
                    continue;
                }

                let rect;
                try {
                    rect = cand.getBoundingClientRect();
                } catch (_err) {
                    continue;
                }
                if (!rect || rect.width < minBarWidth || rect.height >= STICKY_HEADER_MAX_HEIGHT_PX) {
                    continue;
                }
                discovered.push(cand);
            }

            this._stickyBarElements = discovered;
            this._stickyElementsViewW = viewW;
            this._stickyElementsCachedAt = Date.now();
        }

        _detectTopStickyBars(viewW, bypassCache = false) {
            if (document.fullscreenElement || viewW <= 0) {
                return [];
            }

            const now = Date.now();
            const needsRefresh =
                Boolean(bypassCache) ||
                this._stickyElementsViewW !== viewW ||
                this._stickyElementsCachedAt === 0 ||
                (now - this._stickyElementsCachedAt) >= STICKY_ELEMENTS_CACHE_TTL_MS;

            if (needsRefresh) {
                this._refreshStickyBarElements(viewW);
            }

            const minBarWidth = viewW * STICKY_BAR_MIN_WIDTH_RATIO;
            const accepted = [];
            const connectedEls = [];

            for (const cand of this._stickyBarElements) {
                if (!cand || !cand.isConnected) {
                    continue;
                }
                connectedEls.push(cand);

                let rect;
                try {
                    rect = cand.getBoundingClientRect();
                } catch (_err) {
                    continue;
                }
                if (
                    !rect ||
                    rect.height <= 0 ||
                    rect.height >= STICKY_HEADER_MAX_HEIGHT_PX ||
                    rect.bottom <= 0 ||
                    rect.bottom >= STICKY_HEADER_MAX_HEIGHT_PX ||
                    rect.top < STICKY_BAR_TOP_MIN_PX ||
                    rect.top > STICKY_BAR_TOP_MAX_PX ||
                    rect.width < minBarWidth
                ) {
                    continue;
                }
                accepted.push({
                    el: cand,
                    left: rect.left,
                    right: rect.right,
                    bottom: rect.bottom,
                    top: rect.top,
                });
            }

            this._stickyBarElements = connectedEls;
            accepted.sort((a, b) => a.top - b.top);
            return accepted;
        }

        _getStickyHeaderBottomForElement(el, elemRect, stickyBars) {
            let topLimit = 0;
            if (!Array.isArray(stickyBars) || stickyBars.length === 0) {
                return topLimit;
            }
            for (const bar of stickyBars) {
                if (!bar) {
                    continue;
                }
                if (bar.el === el || (bar.el && typeof bar.el.contains === "function" && bar.el.contains(el))) {
                    continue;
                }
                if (bar.right <= elemRect.left || bar.left >= elemRect.right) {
                    continue;
                }
                topLimit = Math.max(topLimit, bar.bottom);
            }
            return topLimit;
        }

        _getActiveVisibleVideoRects(viewW, viewH) {
            const result = [];
            if (viewW <= 0 || viewH <= 0) {
                return result;
            }
            let videos;
            try {
                videos = document.querySelectorAll("video");
            } catch (_err) {
                return result;
            }
            for (const video of videos) {
                if (!video || !video.isConnected) {
                    continue;
                }
                let rect;
                try {
                    rect = video.getBoundingClientRect();
                } catch (_err) {
                    continue;
                }
                if (
                    !rect ||
                    rect.width < 32 ||
                    rect.height < 32 ||
                    rect.right <= 0 ||
                    rect.left >= viewW ||
                    rect.bottom <= 0 ||
                    rect.top >= viewH
                ) {
                    continue;
                }
                let style;
                try {
                    style = window.getComputedStyle(video);
                } catch (_err) {
                    continue;
                }
                if (
                    !style ||
                    style.display === "none" ||
                    style.visibility === "hidden" ||
                    style.visibility === "collapse" ||
                    parseFloat(style.opacity || "1") <= 0.05
                ) {
                    continue;
                }
                const previewHost = typeof video.closest === "function"
                    ? video.closest("ytd-video-preview, #video-preview")
                    : null;
                if (previewHost) {
                    if (previewHost.hidden) {
                        continue;
                    }
                    try {
                        const hostStyle = window.getComputedStyle(previewHost);
                        if (
                            !hostStyle ||
                            hostStyle.display === "none" ||
                            hostStyle.visibility === "hidden" ||
                            hostStyle.visibility === "collapse" ||
                            parseFloat(hostStyle.opacity || "1") <= 0.05
                        ) {
                            continue;
                        }
                    } catch (_err) {
                        continue;
                    }
                }

                const isPlaying = !video.paused && !video.ended && video.readyState >= 2;
                const isActivePreview = Boolean(previewHost) &&
                    !video.paused &&
                    !video.ended &&
                    (video.readyState >= 1 || Boolean(video.currentSrc || video.src));
                if (!isPlaying && !isActivePreview) {
                    continue;
                }
                result.push({ video, rect });
            }
            return result;
        }

        _isImgOccludedByVideo(el, elemRect, activeVideoRects) {
            if (
                !el ||
                el.tagName !== "IMG" ||
                !Array.isArray(activeVideoRects) ||
                activeVideoRects.length === 0
            ) {
                return false;
            }
            const imgArea = elemRect.width * elemRect.height;
            if (imgArea <= 0) {
                return false;
            }
            for (const item of activeVideoRects) {
                const vr = item && item.rect;
                if (!vr) {
                    continue;
                }
                const interW = Math.max(0, Math.min(elemRect.right, vr.right) - Math.max(elemRect.left, vr.left));
                const interH = Math.max(0, Math.min(elemRect.bottom, vr.bottom) - Math.max(elemRect.top, vr.top));
                if ((interW * interH) / imgArea > VIDEO_OVERLAP_HIDE_RATIO) {
                    return true;
                }
            }
            return false;
        }

        _getActivePopupRects(viewW, viewH, allowRefresh = false) {
            if (!allowRefresh) {
                return this._cachedPopupRects;
            }
            const now = Date.now();
            if (!this._popupDirty && (now - this._popupRectsCachedAt) < POPUP_CACHE_TTL_MS) {
                return this._cachedPopupRects;
            }
            this._cachedPopupRects = this._detectActivePopupRects(viewW, viewH);
            this._popupRectsCachedAt = now;
            this._popupDirty = false;
            return this._cachedPopupRects;
        }

        _detectActivePopupRects(viewW, viewH) {
            const result = [];
            if (viewW <= 0 || viewH <= 0) {
                return result;
            }
            let candidates;
            try {
                candidates = document.querySelectorAll(POPUP_OVERLAY_SELECTORS);
            } catch (_err) {
                return result;
            }
            for (const cand of candidates) {
                if (
                    !cand ||
                    !cand.isConnected ||
                    (cand.classList && cand.classList.contains(FACE_BLUR_BOX_CLASS))
                ) {
                    continue;
                }
                let style;
                try {
                    style = window.getComputedStyle(cand);
                } catch (_err) {
                    continue;
                }
                if (
                    !style ||
                    style.display === "none" ||
                    style.visibility === "hidden" ||
                    style.visibility === "collapse" ||
                    parseFloat(style.opacity || "1") <= 0.05
                ) {
                    continue;
                }
                let rect;
                try {
                    rect = cand.getBoundingClientRect();
                } catch (_err) {
                    continue;
                }
                if (
                    !rect ||
                    rect.width < 40 ||
                    rect.height < 24 ||
                    rect.right <= 0 ||
                    rect.left >= viewW ||
                    rect.bottom <= 0 ||
                    rect.top >= viewH
                ) {
                    continue;
                }
                result.push({ el: cand, rect });
            }
            return result;
        }

        _isBoxOccludedByPointHit(el, cx, cy) {
            if (typeof document.elementsFromPoint !== "function") {
                return false;
            }
            let hits;
            try {
                hits = document.elementsFromPoint(cx, cy) || [];
            } catch (_err) {
                return false;
            }
            for (const hit of hits) {
                if (!hit || (hit.classList && hit.classList.contains(FACE_BLUR_BOX_CLASS))) {
                    continue;
                }
                if (hit === el || hit.contains(el) || el.contains(hit)) {
                    return false;
                }
                if (hit.matches && hit.matches(POPUP_OVERLAY_SELECTORS)) {
                    return true;
                }
                let style;
                try {
                    style = window.getComputedStyle(hit);
                } catch (_err) {
                    continue;
                }
                if (!style) {
                    continue;
                }
                const pos = style.position;
                if (pos !== "fixed" && pos !== "absolute" && pos !== "sticky") {
                    continue;
                }
                const rect = hit.getBoundingClientRect();
                if (!rect || rect.width < 80 || rect.height < 40) {
                    continue;
                }
                const bg = style.backgroundColor || "";
                let hasOpaqueBg = false;
                const rgbaMatch = bg.match(/rgba?\(([^)]+)\)/);
                if (rgbaMatch) {
                    const parts = rgbaMatch[1].split(",").map((s) => parseFloat(s.trim()));
                    const alpha = parts.length >= 4 && Number.isFinite(parts[3]) ? parts[3] : 1;
                    hasOpaqueBg = alpha >= 0.45;
                }
                const hasBackdrop = Boolean(style.backdropFilter && style.backdropFilter !== "none");
                if (hasOpaqueBg || hasBackdrop) {
                    return true;
                }
            }
            return false;
        }

        _applyBoxStyleIfChanged(item, div, display, leftPx, topPx, widthPx, heightPx, clippedTop, useAbsolute) {
            const prev = item._lastStyle;
            if (
                prev &&
                prev.display === display &&
                prev.left === leftPx &&
                prev.top === topPx &&
                prev.width === widthPx &&
                prev.height === heightPx &&
                prev.clippedTop === clippedTop &&
                prev.useAbsolute === useAbsolute
            ) {
                return;
            }
            if (!prev || prev.useAbsolute !== useAbsolute) {
                div.classList.toggle(FACE_BOX_DOC_CLASS, Boolean(useAbsolute));
            }
            if (!prev || prev.clippedTop !== clippedTop) {
                div.classList.toggle(FACE_BOX_CLIPPED_TOP_CLASS, Boolean(clippedTop));
            }
            if (display === "none") {
                if (!prev || prev.display !== "none") {
                    div.style.display = "none";
                }
                item._lastStyle = {
                    display: "none",
                    left: prev ? prev.left : 0,
                    top: prev ? prev.top : 0,
                    width: prev ? prev.width : 0,
                    height: prev ? prev.height : 0,
                    clippedTop: Boolean(clippedTop),
                    useAbsolute: Boolean(useAbsolute),
                };
                return;
            }
            if (!prev || prev.display !== "block") {
                div.style.display = "block";
            }
            if (!prev || prev.left !== leftPx) {
                div.style.left = `${leftPx}px`;
            }
            if (!prev || prev.top !== topPx) {
                div.style.top = `${topPx}px`;
            }
            if (!prev || prev.width !== widthPx) {
                div.style.width = `${widthPx}px`;
            }
            if (!prev || prev.height !== heightPx) {
                div.style.height = `${heightPx}px`;
            }
            item._lastStyle = {
                display: "block",
                left: leftPx,
                top: topPx,
                width: widthPx,
                height: heightPx,
                clippedTop: Boolean(clippedTop),
                useAbsolute: Boolean(useAbsolute),
            };
        }

        _positionEntry(
            el,
            entry,
            host,
            stickyBars = [],
            activeVideoRects = [],
            activePopupRects = [],
            checkPointOcclusion = false,
            scrollX = 0,
            scrollY = 0
        ) {
            const elemRect = el.getBoundingClientRect();
            const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
            const viewH = window.innerHeight || document.documentElement.clientHeight || 0;
            const stickyTop = this._getStickyHeaderBottomForElement(el, elemRect, stickyBars);
            const useAbsolute = Boolean(entry.useAbsolute) && !document.fullscreenElement;

            const visMinTop = useAbsolute ? -DOC_BOX_OFFSCREEN_MARGIN_PX : 0;
            const visMaxBottom = useAbsolute ? (viewH + DOC_BOX_OFFSCREEN_MARGIN_PX) : viewH;
            const clipLeft = Math.max(0, elemRect.left);
            const clipTop = Math.max(visMinTop, stickyTop, elemRect.top);
            const clipRight = Math.min(viewW, elemRect.right);
            const clipBottom = Math.min(visMaxBottom, elemRect.bottom);

            if (clipRight <= clipLeft || clipBottom <= clipTop) {
                for (const item of entry.items.values()) {
                    if (item && item.div) {
                        this._applyBoxStyleIfChanged(item, item.div, "none", 0, 0, 0, 0, false, useAbsolute);
                    }
                }
                return false;
            }

            if (this._isImgOccludedByVideo(el, elemRect, activeVideoRects)) {
                for (const item of entry.items.values()) {
                    if (item && item.div) {
                        this._applyBoxStyleIfChanged(item, item.div, "none", 0, 0, 0, 0, false, useAbsolute);
                    }
                }
                return true;
            }

            const rendered = this._computeRenderedMediaRect(el, elemRect);
            if (!rendered || rendered.width <= 0 || rendered.height <= 0) {
                for (const item of entry.items.values()) {
                    if (item && item.div) {
                        this._applyBoxStyleIfChanged(item, item.div, "none", 0, 0, 0, 0, false, useAbsolute);
                    }
                }
                return false;
            }

            let anyOccluded = false;
            for (const item of entry.items.values()) {
                const box = item && item.box;
                const div = item && item.div;
                if (!div || !box) {
                    continue;
                }
                if (div.parentNode !== host) {
                    host.appendChild(div);
                }

                const bw = box[2] - box[0];
                const bh = box[3] - box[1];
                const padX = bw * FACE_BOX_PADDING_RATIO;
                const padY = bh * FACE_BOX_PADDING_RATIO;

                const px1 = rendered.left + (box[0] - padX) * rendered.width;
                const py1 = rendered.top + (box[1] - padY) * rendered.height;
                const px2 = rendered.left + (box[2] + padX) * rendered.width;
                const py2 = rendered.top + (box[3] + padY) * rendered.height;

                // Önce kutuyu medya öğesinin kendi sınırlarına kırp (%35 pay dışarı taşmasın).
                const mediaLeft = Math.max(elemRect.left, Math.min(elemRect.right, px1));
                const mediaTop = Math.max(elemRect.top, Math.min(elemRect.bottom, py1));
                const mediaRight = Math.max(elemRect.left, Math.min(elemRect.right, px2));
                const mediaBottom = Math.max(elemRect.top, Math.min(elemRect.bottom, py2));

                // Ardından ekran/tampon ve üst sabit çubuk (sticky header) sınırlarına kırp.
                let finalLeft = Math.max(clipLeft, mediaLeft);
                let finalTop = Math.max(clipTop, mediaTop);
                let finalRight = Math.min(clipRight, mediaRight);
                let finalBottom = Math.min(clipBottom, mediaBottom);

                // Açılır menü / modal pencerelerle kesişim varsa kutuyu kırp veya gizle.
                let hiddenByPopup = false;
                if (Array.isArray(activePopupRects) && activePopupRects.length > 0 && finalRight > finalLeft && finalBottom > finalTop) {
                    for (const popup of activePopupRects) {
                        if (!popup || !popup.el || !popup.rect) {
                            continue;
                        }
                        if (popup.el === el || popup.el.contains(el) || el.contains(popup.el)) {
                            continue;
                        }
                        const pr = popup.rect;
                        const interW = Math.max(0, Math.min(finalRight, pr.right) - Math.max(finalLeft, pr.left));
                        const interH = Math.max(0, Math.min(finalBottom, pr.bottom) - Math.max(finalTop, pr.top));
                        if (interW <= 0 || interH <= 0) {
                            continue;
                        }
                        anyOccluded = true;
                        const cx = (finalLeft + finalRight) * 0.5;
                        const cy = (finalTop + finalBottom) * 0.5;
                        const coversHorizontally = pr.left <= finalLeft + 1 && pr.right >= finalRight - 1;
                        if (coversHorizontally && pr.top <= finalTop + 1 && pr.bottom < finalBottom - 4) {
                            finalTop = Math.max(finalTop, pr.bottom + 1);
                            continue;
                        }
                        if (coversHorizontally && pr.bottom >= finalBottom - 1 && pr.top > finalTop + 4) {
                            finalBottom = Math.min(finalBottom, pr.top - 1);
                            continue;
                        }
                        const centerCovered = cx >= pr.left && cx <= pr.right && cy >= pr.top && cy <= pr.bottom;
                        if (centerCovered || (interW > 2 && interH > 2)) {
                            hiddenByPopup = true;
                            break;
                        }
                    }
                }

                if (hiddenByPopup) {
                    this._applyBoxStyleIfChanged(item, div, "none", 0, 0, 0, 0, false, useAbsolute);
                    continue;
                }

                const vpLeftPx = Math.ceil(finalLeft);
                const vpTopPx = Math.ceil(finalTop);
                const vpRightPx = Math.floor(finalRight);
                const vpBottomPx = Math.floor(finalBottom);

                const widthPx = vpRightPx - vpLeftPx;
                const heightPx = vpBottomPx - vpTopPx;
                if (widthPx < 4 || heightPx < 4) {
                    this._applyBoxStyleIfChanged(item, div, "none", 0, 0, 0, 0, false, useAbsolute);
                    continue;
                }

                if (checkPointOcclusion && this._isBoxOccludedByPointHit(el, (vpLeftPx + vpRightPx) * 0.5, (vpTopPx + vpBottomPx) * 0.5)) {
                    this._applyBoxStyleIfChanged(item, div, "none", 0, 0, 0, 0, false, useAbsolute);
                    anyOccluded = true;
                    continue;
                }

                const leftPx = useAbsolute ? Math.ceil(finalLeft + scrollX) : vpLeftPx;
                const topPx = useAbsolute ? Math.ceil(finalTop + scrollY) : vpTopPx;
                const isClippedTop = finalTop > mediaTop + 1;
                this._applyBoxStyleIfChanged(item, div, "block", leftPx, topPx, widthPx, heightPx, isClippedTop, useAbsolute);
            }
            return anyOccluded;
        }

        _computeRenderedMediaRect(el, precomputedRect = null) {
            try {
                const elemRect = precomputedRect || el.getBoundingClientRect();
                if (elemRect.width <= 0 || elemRect.height <= 0) {
                    return null;
                }

                const isVideo = el.tagName === "VIDEO";
                const natW = isVideo ? (el.videoWidth || 0) : (el.naturalWidth || 0);
                const natH = isVideo ? (el.videoHeight || 0) : (el.naturalHeight || 0);
                if (natW <= 0 || natH <= 0) {
                    return {
                        left: elemRect.left,
                        top: elemRect.top,
                        width: elemRect.width,
                        height: elemRect.height,
                    };
                }

                const style = window.getComputedStyle(el);
                const objectFit = (style.objectFit || (isVideo ? "contain" : "fill")).toLowerCase();
                if (objectFit === "fill") {
                    return {
                        left: elemRect.left,
                        top: elemRect.top,
                        width: elemRect.width,
                        height: elemRect.height,
                    };
                }

                let renderW = elemRect.width;
                let renderH = elemRect.height;

                if (objectFit === "contain" || objectFit === "scale-down") {
                    const scale = objectFit === "scale-down"
                        ? Math.min(1, elemRect.width / natW, elemRect.height / natH)
                        : Math.min(elemRect.width / natW, elemRect.height / natH);
                    renderW = natW * scale;
                    renderH = natH * scale;
                } else if (objectFit === "cover") {
                    const scale = Math.max(elemRect.width / natW, elemRect.height / natH);
                    renderW = natW * scale;
                    renderH = natH * scale;
                } else if (objectFit === "none") {
                    renderW = natW;
                    renderH = natH;
                }

                const { xRatio, yRatio } = this._parseObjectPosition(style.objectPosition);
                const offsetX = (elemRect.width - renderW) * xRatio;
                const offsetY = (elemRect.height - renderH) * yRatio;

                return {
                    left: elemRect.left + offsetX,
                    top: elemRect.top + offsetY,
                    width: renderW,
                    height: renderH,
                };
            } catch (_err) {
                return null;
            }
        }

        _parseObjectPosition(rawPos) {
            const fallback = { xRatio: 0.5, yRatio: 0.5 };
            if (!rawPos || typeof rawPos !== "string") {
                return fallback;
            }
            const parts = rawPos.trim().split(/\s+/);
            const parseToken = (token, axisDefault) => {
                if (!token) {
                    return axisDefault;
                }
                if (token.endsWith("%")) {
                    const num = parseFloat(token);
                    return Number.isFinite(num) ? num / 100 : axisDefault;
                }
                if (token === "left" || token === "top") {
                    return 0;
                }
                if (token === "center") {
                    return 0.5;
                }
                if (token === "right" || token === "bottom") {
                    return 1;
                }
                return axisDefault;
            };
            return {
                xRatio: parseToken(parts[0], 0.5),
                yRatio: parseToken(parts[1] || parts[0], 0.5),
            };
        }
    }

    /**
     * Sistemin aktif/pasif (enabled/offline) ve blur_mode durumunu eşzamanlı tutan,
     * sistem kapatıldığında tüm DOM maskelerini, yüz kutularını ve kısılan sesleri sıfırlayan koordinatör.
     */
    class BlockerStateCoordinator {
        /**
         * @param {ExtensionMessenger} messenger
         * @param {FaceOverlayManager} overlayManager
         */
        constructor(messenger, overlayManager) {
            this._messenger = messenger;
            this._overlayManager = overlayManager;
            this._enabled = false;
            this._offline = true;
            this._modelReady = false;
            this._embeddingCount = 0;
            this._blurMode = "face";
            this._sessionId = "";
            this._stateRevision = 0;
            this._pollTimer = null;
            this._onActivatedCallback = null;
            this._onDeactivatedCallback = null;
            this._onBlurModeChangedCallback = null;
            this._onRevisionRescanCallback = null;
        }

        get isEnabled() {
            return Boolean(
                this._enabled &&
                !this._offline &&
                this._modelReady === true &&
                this._embeddingCount > 0
            );
        }

        get blurMode() {
            return this._blurMode;
        }

        get sessionId() {
            return this._sessionId;
        }

        get stateRevision() {
            return this._stateRevision;
        }

        setLifecycleHooks(onActivated, onDeactivated, onBlurModeChanged = null, onRevisionRescan = null) {
            this._onActivatedCallback = onActivated;
            this._onDeactivatedCallback = onDeactivated;
            this._onBlurModeChangedCallback = onBlurModeChanged;
            this._onRevisionRescanCallback = onRevisionRescan;
        }

        async syncStatus(force = false, preferCached = false) {
            if (!force && document.visibilityState !== "visible") {
                return this.isEnabled;
            }
            const status = await this._messenger.send({ type: "GET_STATUS", force, preferCached });
            this.applyStatusSignal(status);
            return this.isEnabled;
        }

        /**
         * Her API yanıtından gelen offline/enabled/model_ready/session_id/state_revision
         * bilgisini işleyerek durum değişimlerini anında DOM'a yansıtır.
         */
        applyStatusSignal(response) {
            if (!response || response.offline || response.online === false) {
                this._transitionTo(
                    this._enabled,
                    true,
                    this._modelReady,
                    this._embeddingCount,
                    this._sessionId,
                    this._stateRevision
                );
                return;
            }

            if (typeof response.online === "boolean" && (response.blur_mode === "face" || response.blur_mode === "full")) {
                if (this._blurMode !== response.blur_mode) {
                    this._blurMode = response.blur_mode;
                    if (typeof this._onBlurModeChangedCallback === "function") {
                        this._onBlurModeChangedCallback(this._blurMode);
                    }
                }
            }

            const nextEnabled = typeof response.enabled === "boolean" ? response.enabled : this._enabled;
            const nextModelReady = typeof response.model_ready === "boolean" ? response.model_ready : this._modelReady;
            const nextEmbeddingCount = typeof response.embedding_count === "number"
                ? Number(response.embedding_count)
                : this._embeddingCount;
            const nextSessionId = (typeof response.session_id === "string" && response.session_id)
                ? response.session_id
                : this._sessionId;
            const nextRevision = (typeof response.state_revision === "number" && response.state_revision > 0)
                ? Number(response.state_revision)
                : this._stateRevision;

            this._transitionTo(
                nextEnabled,
                false,
                nextModelReady,
                nextEmbeddingCount,
                nextSessionId,
                nextRevision
            );
        }

        _transitionTo(
            nextEnabled,
            nextOffline,
            nextModelReady,
            nextEmbeddingCount,
            nextSessionId,
            nextRevision
        ) {
            const prevActive = this.isEnabled;
            const prevSessionId = this._sessionId;
            const prevRevision = this._stateRevision;

            this._enabled = Boolean(nextEnabled);
            this._offline = Boolean(nextOffline);
            this._modelReady = Boolean(nextModelReady);
            this._embeddingCount = Number(nextEmbeddingCount || 0);
            if (!this._offline) {
                if (nextSessionId) {
                    this._sessionId = nextSessionId;
                }
                if (nextRevision > 0) {
                    this._stateRevision = nextRevision;
                }
            }
            const nextActive = this.isEnabled;

            if (prevActive && !nextActive) {
                this.clearAllBlocks();
                if (typeof this._onDeactivatedCallback === "function") {
                    this._onDeactivatedCallback();
                }
            } else if (!prevActive && nextActive) {
                if (typeof this._onActivatedCallback === "function") {
                    this._onActivatedCallback();
                }
            } else if (prevActive && nextActive) {
                const sessionChanged = Boolean(prevSessionId && nextSessionId && prevSessionId !== nextSessionId);
                const revisionChanged = Boolean(prevRevision > 0 && nextRevision > 0 && prevRevision !== nextRevision);
                if (sessionChanged || revisionChanged) {
                    if (typeof this._onRevisionRescanCallback === "function") {
                        this._onRevisionRescanCallback();
                    } else if (typeof this._onActivatedCallback === "function") {
                        this._onActivatedCallback();
                    }
                }
            }
        }

        /**
         * Sayfadaki tüm .blurguard-blocked sınıflarını ve yüz kutularını kaldırır;
         * sekme ses susturması varsa background.js üzerinden sıfırlar.
         */
        clearAllBlocks() {
            try {
                this._overlayManager.clearAll();

                const blockedElements = document.querySelectorAll(`.${BLOCKED_CLASS}`);
                for (const el of blockedElements) {
                    el.classList.remove(BLOCKED_CLASS);
                }

                void this._messenger.send({ type: "RESET_TAB_MUTE" });
            } catch (_err) {
                // DOM erişim hatasında sessiz kal.
            }
        }

        startPolling() {
            if (this._pollTimer !== null) {
                return;
            }
            this._pollTimer = window.setInterval(() => {
                if (document.visibilityState === "visible") {
                    void this.syncStatus(false);
                }
            }, STATUS_POLL_INTERVAL_MS);
        }
    }

    /**
     * <img> öğelerini 150 ms mikro-paketler halinde (maks. 20 öğe) /analyze-batch
     * ucuna gönderen ve eşleşenlere .blurguard-blocked uygulayan denetleyici.
     */
    class ImageBatchController {
        /**
         * @param {ExtensionMessenger} messenger
         * @param {BlockerStateCoordinator} stateCoordinator
         * @param {FaceOverlayManager} overlayManager
         */
        constructor(messenger, stateCoordinator, overlayManager) {
            this._messenger = messenger;
            this._state = stateCoordinator;
            this._overlayManager = overlayManager;
            this._queue = new Map();
            this._fallbackQueue = new Map();
            this._viewportVisible = new WeakSet();
            this._viewportFlushTimer = null;
            this._viewportFlushDelayMs = 0;
            this._viewportInFlight = false;
            this._bgFlushTimer = null;
            this._bgFlushDelayMs = 0;
            this._bgInFlight = false;
            this._idCounter = 0;
            this._pendingLoadListeners = new WeakSet();
            this._checkedSrcMap = new WeakMap();
            this._retryStateMap = new WeakMap();
            this._retryTimers = new Set();
        }

        _getCheckedEntry(img) {
            const mem = this._checkedSrcMap.get(img);
            if (mem && typeof mem === "object") {
                return mem;
            }
            if (img && img.dataset && img.dataset.blurguardCheckedSrc) {
                return {
                    source: img.dataset.blurguardCheckedSrc,
                    revision: Number(img.dataset.blurguardCheckedRev || 0),
                };
            }
            return null;
        }

        _getCheckedSrc(img) {
            const entry = this._getCheckedEntry(img);
            return entry ? entry.source : "";
        }

        _setCheckedSrc(img, source, revision = this._state.stateRevision) {
            if (!img) {
                return;
            }
            const rev = Number(revision || 0);
            this._checkedSrcMap.set(img, { source, revision: rev });
            if (img.dataset) {
                img.dataset.blurguardCheckedSrc = source;
                img.dataset.blurguardCheckedRev = String(rev);
            }
        }

        _clearCheckedSrc(img) {
            if (!img) {
                return;
            }
            this._checkedSrcMap.delete(img);
            this._retryStateMap.delete(img);
            if (img.dataset) {
                delete img.dataset.blurguardCheckedSrc;
                delete img.dataset.blurguardCheckedRev;
            }
        }

        isImageVerified(img, resolvedSource = null) {
            if (!img || img.tagName !== "IMG" || !img.complete) {
                return false;
            }
            if (img.naturalWidth < MIN_PLACEHOLDER_SIZE_PX || img.naturalHeight < MIN_PLACEHOLDER_SIZE_PX) {
                return false;
            }
            const source = resolvedSource || this._resolveImageSource(img);
            if (!source) {
                return false;
            }
            const entry = this._getCheckedEntry(img);
            if (!entry || entry.source !== source) {
                return false;
            }
            const currentRev = Number(this._state.stateRevision || 0);
            if (currentRev > 0 && entry.revision !== currentRev) {
                return false;
            }
            return true;
        }

        isQueuedOrRetrying(img) {
            if (!img) {
                return false;
            }
            if (this._queue.has(img) || this._fallbackQueue.has(img)) {
                return true;
            }
            const retryState = this._retryStateMap.get(img);
            return Boolean(retryState && (retryState.pending || retryState.exhausted));
        }

        setViewportVisibility(img, isVisible) {
            if (!img || img.tagName !== "IMG") {
                return;
            }
            if (isVisible) {
                this._viewportVisible.add(img);
                if (this._queue.has(img)) {
                    this._scheduleViewportFlush(false);
                }
            } else {
                this._viewportVisible.delete(img);
            }
        }

        _isCurrentlyInViewport(img) {
            if (this._viewportVisible.has(img)) {
                return true;
            }
            try {
                const rect = img.getBoundingClientRect();
                if (rect.width <= 0 || rect.height <= 0) {
                    return false;
                }
                const viewH = window.innerHeight || document.documentElement.clientHeight || 0;
                const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
                return (
                    rect.bottom >= 0 &&
                    rect.top <= viewH &&
                    rect.right >= 0 &&
                    rect.left <= viewW
                );
            } catch (_err) {
                return false;
            }
        }

        _isInLookaheadZone(img) {
            try {
                const rect = img.getBoundingClientRect();
                if (rect.width <= 0 || rect.height <= 0) {
                    return false;
                }
                const viewH = window.innerHeight || document.documentElement.clientHeight || 0;
                const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
                return (
                    rect.bottom >= -IMAGE_LOOKAHEAD_PX &&
                    rect.top <= viewH + IMAGE_LOOKAHEAD_PX &&
                    rect.right >= 0 &&
                    rect.left <= viewW
                );
            } catch (_err) {
                return false;
            }
        }

        hasSrcChanged(img) {
            if (!img || img.tagName !== "IMG" || !img.isConnected) {
                return true;
            }
            const currentSrc = this._resolveImageSource(img);
            const checkedSrc = this._getCheckedSrc(img);
            return Boolean(!currentSrc || (checkedSrc && checkedSrc !== currentSrc));
        }

        /**
         * Görsel öğesi kaynak değiştirdiğinde (SPA / sanal liste geri dönüşümü)
         * eski bulanıklığı ve yüz kutularını temizler ve yeniden taramaya hazırlar.
         */
        resetImageIfSrcChanged(img) {
            if (!img || img.tagName !== "IMG") {
                return;
            }
            if (!img.isConnected || this.hasSrcChanged(img)) {
                this._queue.delete(img);
                this._fallbackQueue.delete(img);
                img.classList.remove(BLOCKED_CLASS);
                this._overlayManager.clearElement(img);
                this._clearCheckedSrc(img);
                if (img.dataset) {
                    delete img.dataset.blurguardMatch;
                    delete img.dataset.blurguardBoxes;
                    delete img.dataset.blurguardBlurMode;
                }
            }
        }

        /**
         * Bir <img> öğesini boyut ve kaynak kurallarına göre değerlendirip kuyruğa alır.
         */
        enqueueImage(img, isRetry = false, urgent = false) {
            if (!img || img.tagName !== "IMG" || !this._state.isEnabled) {
                return;
            }

            this.resetImageIfSrcChanged(img);

            const rawSrc = (img.currentSrc || img.src || "").trim();
            // Görsel henüz yüklenmemişse veya placeholder (<40px) ise asla tarandı sayma; load olayı bağla.
            if (
                !rawSrc ||
                !img.complete ||
                img.naturalWidth < MIN_PLACEHOLDER_SIZE_PX ||
                img.naturalHeight < MIN_PLACEHOLDER_SIZE_PX
            ) {
                this._attachLoadListenerOnce(img);
                return;
            }

            if (this._isTooSmall(img)) {
                if (img.naturalWidth < MIN_MEDIA_SIZE_PX || img.naturalHeight < MIN_MEDIA_SIZE_PX) {
                    this._attachLoadListenerOnce(img);
                }
                return;
            }

            const source = this._resolveImageSource(img);
            if (!source) {
                this._attachLoadListenerOnce(img);
                return;
            }

            // Aynı src mevcut state_revision ile başarıyla tarandıysa tekrar gönderme.
            if (this.isImageVerified(img, source)) {
                return;
            }

            const retryKey = `${this._state.stateRevision}::${source}`;
            const retryState = this._retryStateMap.get(img);
            if (!isRetry && retryState && retryState.key === retryKey && (retryState.pending || retryState.exhausted)) {
                return;
            }

            const inViewport = this._isCurrentlyInViewport(img);
            // Kuyrukta zaten aynı öğe aynı kaynakla bekliyorsa ekleme; urgent viewport ise hızlandır.
            const existing = this._queue.get(img);
            if (existing && existing.source === source) {
                if (urgent && inViewport) {
                    this._scheduleViewportFlush(true);
                }
                return;
            }

            this._idCounter += 1;
            const itemId = `img_${this._idCounter}`;
            this._queue.set(img, { id: itemId, source });
            if (inViewport) {
                this._scheduleViewportFlush(Boolean(urgent));
            } else {
                this._scheduleBackgroundFlush(false, this._isInLookaheadZone(img));
            }
        }

        handleImageLoaded(img) {
            if (!img || img.tagName !== "IMG" || !this._state.isEnabled) {
                return;
            }
            if (this._isCurrentlyInViewport(img)) {
                this._viewportVisible.add(img);
                this.enqueueImage(img, false, true);
            } else if (this._isInLookaheadZone(img)) {
                this.enqueueImage(img, false, false);
            }
        }

        _scheduleRetry(imgEl, source, batchRevision) {
            if (!imgEl || !imgEl.isConnected || !this._state.isEnabled) {
                return;
            }
            if (this._state.stateRevision !== batchRevision) {
                return;
            }
            const key = `${batchRevision}::${source}`;
            const existing = this._retryStateMap.get(imgEl);
            const count = (existing && existing.key === key) ? existing.count : 0;
            if (count >= MAX_IMAGE_RETRY_COUNT) {
                this._retryStateMap.set(imgEl, { key, count, pending: false, exhausted: true });
                return;
            }

            this._retryStateMap.set(imgEl, {
                key,
                count: count + 1,
                pending: true,
                exhausted: false,
            });

            const timerId = window.setTimeout(() => {
                this._retryTimers.delete(timerId);
                const latest = this._retryStateMap.get(imgEl);
                if (!latest || latest.key !== key) {
                    return;
                }
                latest.pending = false;
                if (imgEl.isConnected && this._state.isEnabled && this._state.stateRevision === batchRevision) {
                    this.enqueueImage(imgEl, true);
                }
            }, IMAGE_RETRY_DELAY_MS);
            this._retryTimers.add(timerId);
        }

        resetAllCheckedFlags() {
            this._checkedSrcMap = new WeakMap();
            this._retryStateMap = new WeakMap();
            for (const tid of this._retryTimers) {
                window.clearTimeout(tid);
            }
            this._retryTimers.clear();
            try {
                const imgs = document.querySelectorAll("img[data-blurguard-checked-src]");
                for (const img of imgs) {
                    img.classList.remove(BLOCKED_CLASS);
                    this._overlayManager.clearElement(img);
                    delete img.dataset.blurguardCheckedSrc;
                    delete img.dataset.blurguardCheckedRev;
                    delete img.dataset.blurguardMatch;
                    delete img.dataset.blurguardBoxes;
                    delete img.dataset.blurguardBlurMode;
                }
            } catch (_err) {
                // DOM erişim hatası yoksayılır.
            }
            this._queue.clear();
            this._fallbackQueue.clear();
            if (this._viewportFlushTimer !== null) {
                window.clearTimeout(this._viewportFlushTimer);
                this._viewportFlushTimer = null;
                this._viewportFlushDelayMs = 0;
            }
            if (this._bgFlushTimer !== null) {
                window.clearTimeout(this._bgFlushTimer);
                this._bgFlushTimer = null;
                this._bgFlushDelayMs = 0;
            }
        }

        reapplyBlurMode() {
            if (!this._state.isEnabled) {
                return;
            }
            try {
                const matchedImgs = document.querySelectorAll('img[data-blurguard-match="1"]');
                for (const img of matchedImgs) {
                    let boxes = [];
                    try {
                        boxes = JSON.parse(img.dataset.blurguardBoxes || "[]");
                    } catch (_err) {
                        boxes = [];
                    }
                    const itemBlurMode = (img.dataset && (img.dataset.blurguardBlurMode === "face" || img.dataset.blurguardBlurMode === "full"))
                        ? img.dataset.blurguardBlurMode
                        : null;
                    this._applyImageMask(img, true, boxes, itemBlurMode);
                }
            } catch (_err) {
                // DOM erişim hatası yoksayılır.
            }
        }

        _applyImageMask(imgEl, isMatch, boxes, itemBlurMode = null) {
            if (!isMatch) {
                imgEl.classList.remove(BLOCKED_CLASS);
                this._overlayManager.clearElement(imgEl);
                return;
            }
            const effectiveMode = (itemBlurMode === "face" || itemBlurMode === "full")
                ? itemBlurMode
                : this._state.blurMode;
            if (effectiveMode === "face" && Array.isArray(boxes) && boxes.length > 0) {
                imgEl.classList.remove(BLOCKED_CLASS);
                this._overlayManager.setBoxes(imgEl, boxes);
            } else {
                this._overlayManager.clearElement(imgEl);
                imgEl.classList.add(BLOCKED_CLASS);
            }
        }

        _attachLoadListenerOnce(img) {
            if (this._pendingLoadListeners.has(img)) {
                return;
            }
            this._pendingLoadListeners.add(img);
            img.addEventListener(
                "load",
                () => {
                    this._pendingLoadListeners.delete(img);
                    this.handleImageLoaded(img);
                },
                { once: true, passive: true }
            );
        }

        _isTooSmall(img) {
            // İkon, emoji ve küçük avatarları (64x64 px altı) gereksiz analizden eler.
            if (img.naturalWidth < MIN_MEDIA_SIZE_PX || img.naturalHeight < MIN_MEDIA_SIZE_PX) {
                return true;
            }
            try {
                const rect = img.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                    if (rect.width < MIN_MEDIA_SIZE_PX || rect.height < MIN_MEDIA_SIZE_PX) {
                        return true;
                    }
                }
            } catch (_err) {
                // Görünüm kutusu alınamazsa doğal boyut yeterlidir.
            }
            return false;
        }

        _resolveImageSource(img) {
            const rawSrc = (img.currentSrc || img.src || "").trim();
            if (!rawSrc) {
                return "";
            }
            if (rawSrc.startsWith("data:image/svg+xml")) {
                return "";
            }
            if (
                rawSrc.startsWith("http://") ||
                rawSrc.startsWith("https://") ||
                rawSrc.startsWith("data:image/")
            ) {
                return rawSrc;
            }

            // Bazı siteler (ör. blob: URL) doğrudan Python'dan indirilemez; aynı kökenli
            // blob görselleri gizli tuval üzerinden JPEG Data URI olarak aktarabiliriz.
            if (rawSrc.startsWith("blob:")) {
                return this._convertBlobImgToDataUri(img);
            }
            return "";
        }

        _convertBlobImgToDataUri(img) {
            try {
                const maxSide = 960;
                const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
                const w = Math.max(1, Math.round(img.naturalWidth * scale));
                const h = Math.max(1, Math.round(img.naturalHeight * scale));
                const canvas = document.createElement("canvas");
                canvas.width = w;
                canvas.height = h;
                const ctx = canvas.getContext("2d");
                if (!ctx) {
                    return "";
                }
                ctx.drawImage(img, 0, 0, w, h);
                return canvas.toDataURL("image/jpeg", 0.8);
            } catch (_err) {
                return "";
            }
        }

        _hasViewportImageInQueue() {
            for (const imgEl of this._queue.keys()) {
                if (this._isCurrentlyInViewport(imgEl)) {
                    return true;
                }
            }
            return false;
        }

        _hasBackgroundImageInQueue() {
            for (const imgEl of this._queue.keys()) {
                if (!this._isCurrentlyInViewport(imgEl)) {
                    return true;
                }
            }
            return false;
        }

        _scheduleViewportFlush(urgent = false) {
            const delayMs = urgent ? VIEWPORT_URGENT_DEBOUNCE_MS : VIEWPORT_BATCH_DEBOUNCE_MS;
            if (this._viewportFlushTimer !== null) {
                if (delayMs >= this._viewportFlushDelayMs) {
                    return;
                }
                window.clearTimeout(this._viewportFlushTimer);
                this._viewportFlushTimer = null;
            }
            this._viewportFlushDelayMs = delayMs;
            this._viewportFlushTimer = window.setTimeout(() => {
                this._viewportFlushTimer = null;
                this._viewportFlushDelayMs = 0;
                void this._flushViewportBatch();
            }, delayMs);
        }

        _scheduleBackgroundFlush(immediate = false, isLookahead = false) {
            const delayMs = immediate ? 15 : (isLookahead ? LOOKAHEAD_BATCH_DEBOUNCE_MS : BATCH_DEBOUNCE_MS);
            if (this._bgFlushTimer !== null) {
                if (delayMs >= this._bgFlushDelayMs) {
                    return;
                }
                window.clearTimeout(this._bgFlushTimer);
                this._bgFlushTimer = null;
            }
            this._bgFlushDelayMs = delayMs;
            this._bgFlushTimer = window.setTimeout(() => {
                this._bgFlushTimer = null;
                this._bgFlushDelayMs = 0;
                void this._flushBackgroundBatch();
            }, delayMs);
        }

        _applyBatchResponse(
            batchEntries,
            response,
            batchRevision,
            batchSessionId,
            queueHttpFailedToFallback = true
        ) {
            this._state.applyStatusSignal(response);

            // İstek yoldayken state_revision veya session_id değiştiyse eski sonucu
            // uygulama; öğeleri yeni revizyonla yeniden kuyruğa al.
            if (
                this._state.stateRevision !== batchRevision ||
                this._state.sessionId !== batchSessionId
            ) {
                if (this._state.isEnabled) {
                    for (const entry of batchEntries) {
                        if (entry.imgEl.isConnected) {
                            this.enqueueImage(entry.imgEl);
                        }
                    }
                }
                return;
            }

            if (
                !response ||
                response.offline ||
                response.timedOut ||
                response.online === false ||
                response.enabled === false ||
                !this._state.isEnabled
            ) {
                if (this._state.isEnabled) {
                    for (const entry of batchEntries) {
                        this._scheduleRetry(entry.imgEl, entry.source, batchRevision);
                    }
                }
                return;
            }

            const results = response.results || {};
            if (Object.keys(results).length === 0) {
                for (const entry of batchEntries) {
                    this._scheduleRetry(entry.imgEl, entry.source, batchRevision);
                }
                return;
            }

            let queuedFallback = false;
            for (const entry of batchEntries) {
                const { imgEl, id, source } = entry;
                if (!imgEl.isConnected) {
                    continue;
                }

                // İstek yoldayken DOM'daki img src'si değiştiyse yeni src ile yeniden kuyruğa al.
                const latestSrc = this._resolveImageSource(imgEl);
                if (latestSrc && latestSrc !== source) {
                    this.enqueueImage(imgEl, false, this._isCurrentlyInViewport(imgEl));
                    continue;
                }

                if (
                    imgEl.naturalWidth < MIN_PLACEHOLDER_SIZE_PX ||
                    imgEl.naturalHeight < MIN_PLACEHOLDER_SIZE_PX
                ) {
                    this._clearCheckedSrc(imgEl);
                    continue;
                }

                const result = results[id];
                if (!result || result.failed === true) {
                    const isHttpSource =
                        typeof source === "string" &&
                        (source.startsWith("http://") || source.startsWith("https://"));
                    if (queueHttpFailedToFallback && isHttpSource) {
                        this._fallbackQueue.set(imgEl, { id, source });
                        queuedFallback = true;
                    } else {
                        this._scheduleRetry(imgEl, source, batchRevision);
                    }
                    continue;
                }

                this._retryStateMap.delete(imgEl);
                this._setCheckedSrc(imgEl, source, batchRevision);
                if (result.match === true) {
                    const boxes = Array.isArray(result.boxes) ? result.boxes : [];
                    const itemBlurMode = (result.blur_mode === "face" || result.blur_mode === "full")
                        ? result.blur_mode
                        : null;
                    imgEl.dataset.blurguardMatch = "1";
                    imgEl.dataset.blurguardBoxes = JSON.stringify(boxes);
                    if (itemBlurMode) {
                        imgEl.dataset.blurguardBlurMode = itemBlurMode;
                    } else {
                        delete imgEl.dataset.blurguardBlurMode;
                    }
                    this._applyImageMask(imgEl, true, boxes, itemBlurMode);
                } else {
                    delete imgEl.dataset.blurguardMatch;
                    delete imgEl.dataset.blurguardBoxes;
                    delete imgEl.dataset.blurguardBlurMode;
                    this._applyImageMask(imgEl, false, [], null);
                }
            }

            if (queuedFallback) {
                this._scheduleBackgroundFlush(true);
            }
        }

        async _flushViewportBatch() {
            if (this._viewportInFlight || this._queue.size === 0) {
                return;
            }

            if (!this._state.isEnabled) {
                this._queue.clear();
                this._fallbackQueue.clear();
                return;
            }

            this._viewportInFlight = true;
            try {
                const visibleBatch = [];
                for (const [imgEl, info] of this._queue.entries()) {
                    if (this._isCurrentlyInViewport(imgEl)) {
                        visibleBatch.push({ imgEl, id: info.id, source: info.source });
                        if (visibleBatch.length >= VIEWPORT_BATCH_MAX_SIZE) {
                            break;
                        }
                    }
                }

                for (const entry of visibleBatch) {
                    this._queue.delete(entry.imgEl);
                }

                if (visibleBatch.length === 0) {
                    return;
                }

                const batchRevision = this._state.stateRevision;
                const batchSessionId = this._state.sessionId;
                const payloadItems = visibleBatch.map((entry) => ({
                    id: entry.id,
                    source: entry.source,
                }));

                const response = await this._messenger.send({
                    type: "ANALYZE_BATCH",
                    items: payloadItems,
                    priority: "viewport",
                    deferFallback: true,
                });

                this._applyBatchResponse(
                    visibleBatch,
                    response,
                    batchRevision,
                    batchSessionId,
                    true
                );
            } finally {
                this._viewportInFlight = false;
                if (this._state.isEnabled && this._hasViewportImageInQueue()) {
                    this._scheduleViewportFlush(true);
                }
            }
        }

        async _flushBackgroundBatch() {
            if (this._bgInFlight || (this._fallbackQueue.size === 0 && this._queue.size === 0)) {
                return;
            }

            if (!this._state.isEnabled) {
                this._queue.clear();
                this._fallbackQueue.clear();
                return;
            }

            this._bgInFlight = true;
            try {
                if (this._fallbackQueue.size > 0) {
                    const fallbackBatch = [];
                    for (const [imgEl, info] of this._fallbackQueue.entries()) {
                        fallbackBatch.push({ imgEl, id: info.id, source: info.source });
                        if (fallbackBatch.length >= BATCH_MAX_SIZE) {
                            break;
                        }
                    }
                    for (const entry of fallbackBatch) {
                        this._fallbackQueue.delete(entry.imgEl);
                    }

                    const batchRevision = this._state.stateRevision;
                    const batchSessionId = this._state.sessionId;
                    const payloadItems = fallbackBatch.map((entry) => ({
                        id: entry.id,
                        source: entry.source,
                    }));

                    const response = await this._messenger.send({
                        type: "ANALYZE_BATCH_FALLBACK",
                        items: payloadItems,
                    });

                    this._applyBatchResponse(
                        fallbackBatch,
                        response,
                        batchRevision,
                        batchSessionId,
                        false
                    );
                    return;
                }

                const lookaheadBatch = [];
                const offscreenBatch = [];
                for (const [imgEl, info] of this._queue.entries()) {
                    if (this._isCurrentlyInViewport(imgEl)) {
                        continue;
                    }
                    if (this._isInLookaheadZone(imgEl)) {
                        if (lookaheadBatch.length < BATCH_MAX_SIZE) {
                            lookaheadBatch.push({ imgEl, id: info.id, source: info.source });
                        }
                    } else if (lookaheadBatch.length === 0 && offscreenBatch.length < BATCH_MAX_SIZE) {
                        offscreenBatch.push({ imgEl, id: info.id, source: info.source });
                    }
                }

                const batchEntries = lookaheadBatch.length > 0 ? lookaheadBatch : offscreenBatch;
                for (const entry of batchEntries) {
                    this._queue.delete(entry.imgEl);
                }

                if (batchEntries.length === 0) {
                    return;
                }

                const batchRevision = this._state.stateRevision;
                const batchSessionId = this._state.sessionId;
                const payloadItems = batchEntries.map((entry) => ({
                    id: entry.id,
                    source: entry.source,
                }));

                const response = await this._messenger.send({
                    type: "ANALYZE_BATCH",
                    items: payloadItems,
                    priority: "background",
                    deferFallback: true,
                });

                this._applyBatchResponse(
                    batchEntries,
                    response,
                    batchRevision,
                    batchSessionId,
                    true
                );
            } finally {
                this._bgInFlight = false;
                if (this._state.isEnabled && (this._fallbackQueue.size > 0 || this._hasBackgroundImageInQueue())) {
                    this._scheduleBackgroundFlush(this._fallbackQueue.size > 0);
                }
            }
        }
    }

    /**
     * Ekranda aktif oynatılan <video> öğelerini 500 ms aralıkla tarayan,
     * Tainted Canvas CORS durumunda CAPTURE_TAB_FRAME yedeğine geçen ve
     * SPA/Shorts/Reels geçişlerinde DOM temizliği yapan tarayıcı sınıfı.
     */
    class VideoStreamScanner {
        /**
         * @param {ExtensionMessenger} messenger
         * @param {BlockerStateCoordinator} stateCoordinator
         * @param {FaceOverlayManager} overlayManager
         */
        constructor(messenger, stateCoordinator, overlayManager) {
            this._messenger = messenger;
            this._state = stateCoordinator;
            this._overlayManager = overlayManager;
            this._trackedVideos = new Map();
            this._boundVideoListeners = new WeakSet();
            this._scanTimer = null;
            this._scheduledIntervalMs = VIDEO_SCAN_BASE_INTERVAL_MS;
            this._sceneCutTimer = null;
            this._sceneCanvas = null;
            this._sceneCtx = null;
            this._canvas = null;
            this._ctx = null;
            this._streamSeq = 0;
            this._instanceTag = Math.random().toString(36).slice(2, 8);
        }

        start() {
            this._scheduleNextTick();
            this._startSceneCutMonitor();
        }

        _startSceneCutMonitor() {
            if (this._sceneCutTimer !== null) {
                return;
            }
            this._sceneCutTimer = window.setInterval(() => {
                this._checkSceneCuts();
            }, SCENE_CUT_POLL_INTERVAL_MS);
        }

        _resetScanTimer() {
            if (this._scanTimer !== null) {
                window.clearTimeout(this._scanTimer);
                this._scanTimer = null;
            }
            this._scheduleNextTick();
        }

        _getDesiredIntervalMs(now = Date.now()) {
            for (const state of this._trackedVideos.values()) {
                if (state.isBlocked || (state.fastUntil && now < state.fastUntil)) {
                    return VIDEO_SCAN_ACTIVE_INTERVAL_MS;
                }
            }
            return VIDEO_SCAN_BASE_INTERVAL_MS;
        }

        _scheduleNextTick(forceReschedule = false) {
            const desiredMs = this._getDesiredIntervalMs();
            if (this._scanTimer !== null) {
                if (!forceReschedule || desiredMs >= this._scheduledIntervalMs) {
                    return;
                }
                window.clearTimeout(this._scanTimer);
                this._scanTimer = null;
            }
            this._scheduledIntervalMs = desiredMs;
            this._scanTimer = window.setTimeout(() => {
                this._scanTimer = null;
                void this._tick().finally(() => {
                    this._scheduleNextTick();
                });
            }, desiredMs);
        }

        registerVideo(video) {
            if (!video || video.tagName !== "VIDEO" || this._trackedVideos.has(video)) {
                return;
            }

            this._streamSeq += 1;
            const state = {
                streamId: `vid_${this._instanceTag}_${this._streamSeq}`,
                pendingReset: false,
                visible: false,
                inFlight: false,
                isBlocked: false,
                fastUntil: 0,
                lastRequestSentAt: 0,
                lastImmediateTriggerAt: 0,
                sceneCutDisabled: false,
                sceneLastTime: -1,
                scenePrevPixels: null,
                lastScannedTime: -1,
                lastBoxes: [],
                lastTracks: [],
                lastBlurMode: null,
                cleanStreak: 0,
                generation: 0,
                lastSrc: video.currentSrc || video.src || "",
            };
            this._trackedVideos.set(video, state);

            // SPA / Shorts / Reels üzerinde aynı <video> etiketi yeni kaynakla
            // geri dönüştürüldüğünde önceki engelleme ve sekme susturması anında temizlenir.
            if (!this._boundVideoListeners.has(video)) {
                this._boundVideoListeners.add(video);
                const handleSourceReset = () => {
                    const currentState = this._trackedVideos.get(video);
                    if (!currentState) {
                        return;
                    }
                    this._resetVideoState(video, currentState);
                    void this._messenger.send({ type: "RESET_TAB_MUTE" });
                };
                const handlePlaybackReady = (evt) => {
                    const currentState = this._trackedVideos.get(video);
                    if (!currentState) {
                        return;
                    }
                    if (this._isVideoInViewport(video)) {
                        currentState.visible = true;
                    }
                    void this.triggerImmediateFirstFrame(video, {
                        allowPaused: Boolean(evt && evt.type === "loadeddata"),
                    });
                };
                video.addEventListener("loadstart", handleSourceReset, { passive: true });
                video.addEventListener("emptied", handleSourceReset, { passive: true });
                video.addEventListener("playing", handlePlaybackReady, { passive: true });
                video.addEventListener("loadeddata", handlePlaybackReady, { passive: true });
            }
        }

        _scheduleImmediateFirstFrameMicrotask(video, options = {}) {
            const run = () => {
                void this.triggerImmediateFirstFrame(video, options);
            };
            if (typeof queueMicrotask === "function") {
                queueMicrotask(run);
            } else {
                Promise.resolve().then(run);
            }
        }

        triggerImmediateFirstFrame(video, { allowPaused = false } = {}) {
            if (!video || document.visibilityState !== "visible" || !this._state.isEnabled) {
                return Promise.resolve();
            }

            this.registerVideo(video);
            const state = this._trackedVideos.get(video);
            if (!state || state.inFlight || !video.isConnected) {
                return Promise.resolve();
            }

            const currentSrc = video.currentSrc || video.src || "";
            if (currentSrc !== state.lastSrc) {
                this._resetVideoState(video, state);
            }

            if (
                video.ended ||
                video.readyState < 2 ||
                (!allowPaused && video.paused) ||
                !this._isVideoLargeEnough(video)
            ) {
                return Promise.resolve();
            }

            const now = Date.now();
            if (
                (now - state.lastImmediateTriggerAt) < VIDEO_INSTANT_TRIGGER_DEDUPE_MS ||
                (now - state.lastRequestSentAt) < VIDEO_INSTANT_TRIGGER_DEDUPE_MS
            ) {
                return Promise.resolve();
            }

            if (
                !state.pendingReset &&
                Number.isFinite(video.currentTime) &&
                state.lastScannedTime >= 0 &&
                video.currentTime === state.lastScannedTime
            ) {
                return Promise.resolve();
            }

            if (this._isVideoInViewport(video)) {
                state.visible = true;
            }
            if (!state.visible) {
                return Promise.resolve();
            }

            state.lastImmediateTriggerAt = now;
            this._resetScanTimer();
            return this._scanSingleVideo(video, state);
        }

        onVideoSourceChanged(video) {
            if (!video || video.tagName !== "VIDEO") {
                return;
            }
            this.registerVideo(video);
            const state = this._trackedVideos.get(video);
            if (!state) {
                return;
            }
            const currentSrc = video.currentSrc || video.src || "";
            if (currentSrc !== state.lastSrc) {
                this._resetVideoState(video, state);
                void this._messenger.send({ type: "RESET_TAB_MUTE" });
            }
            if (this._isVideoInViewport(video)) {
                state.visible = true;
            }
            if (state.visible) {
                this._scheduleImmediateFirstFrameMicrotask(video, { allowPaused: true });
            }
        }

        scanNow(targetVideo = null) {
            if (document.visibilityState !== "visible" || !this._state.isEnabled) {
                return Promise.resolve();
            }
            if (targetVideo) {
                this.registerVideo(targetVideo);
                const state = this._trackedVideos.get(targetVideo);
                if (
                    state &&
                    !state.inFlight &&
                    targetVideo.isConnected &&
                    !targetVideo.paused &&
                    !targetVideo.ended &&
                    targetVideo.readyState >= 2 &&
                    this._isVideoLargeEnough(targetVideo)
                ) {
                    if (
                        !state.pendingReset &&
                        Number.isFinite(targetVideo.currentTime) &&
                        state.lastScannedTime >= 0 &&
                        targetVideo.currentTime === state.lastScannedTime
                    ) {
                        return Promise.resolve();
                    }
                    if (this._isVideoInViewport(targetVideo)) {
                        state.visible = true;
                    }
                    if (state.visible) {
                        return this._scanSingleVideo(targetVideo, state);
                    }
                }
                return Promise.resolve();
            }
            return this._tick();
        }

        _isVideoInViewport(video) {
            try {
                const rect = video.getBoundingClientRect();
                const viewH = window.innerHeight || document.documentElement.clientHeight || 0;
                const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
                return (
                    rect.width >= MIN_MEDIA_SIZE_PX &&
                    rect.height >= MIN_MEDIA_SIZE_PX &&
                    rect.bottom >= 0 &&
                    rect.top <= viewH &&
                    rect.right >= 0 &&
                    rect.left <= viewW
                );
            } catch (_err) {
                return false;
            }
        }

        setVideoVisibility(video, isVisible) {
            this.registerVideo(video);
            const state = this._trackedVideos.get(video);
            if (state) {
                const wasVisible = state.visible;
                state.visible = Boolean(isVisible);
                if (!wasVisible && state.visible) {
                    this._scheduleImmediateFirstFrameMicrotask(video);
                }
            }
        }

        pruneDisconnected() {
            for (const video of Array.from(this._trackedVideos.keys())) {
                if (!video.isConnected) {
                    this._overlayManager.clear(video);
                    this._trackedVideos.delete(video);
                }
            }
        }

        resetAllVideoStates() {
            for (const [video, state] of this._trackedVideos.entries()) {
                this._resetVideoState(video, state);
            }
        }

        _resetVideoState(video, state) {
            state.generation += 1;
            state.pendingReset = true;
            state.cleanStreak = 0;
            state.isBlocked = false;
            state.fastUntil = 0;
            state.lastRequestSentAt = 0;
            state.lastImmediateTriggerAt = 0;
            state.sceneCutDisabled = false;
            state.sceneLastTime = -1;
            state.scenePrevPixels = null;
            state.lastScannedTime = -1;
            state.lastBoxes = [];
            state.lastTracks = [];
            state.lastBlurMode = null;
            state.lastSrc = video.currentSrc || video.src || "";
            video.classList.remove(BLOCKED_CLASS);
            this._overlayManager.clearElement(video);
        }

        reapplyBlurMode() {
            if (!this._state.isEnabled) {
                return;
            }
            for (const [video, state] of this._trackedVideos.entries()) {
                if (!video.isConnected || !state.isBlocked) {
                    continue;
                }
                this._applyVideoMask(video, state, state.lastBoxes, state.lastTracks, state.lastBlurMode);
            }
        }

        _applyVideoMask(video, state, boxes, tracks = [], itemBlurMode = null) {
            state.lastBoxes = Array.isArray(boxes) ? boxes : [];
            state.lastTracks = Array.isArray(tracks) ? tracks : [];
            state.lastBlurMode = (itemBlurMode === "face" || itemBlurMode === "full") ? itemBlurMode : null;
            const effectiveMode = state.lastBlurMode || this._state.blurMode;
            if (effectiveMode === "face") {
                if (state.lastTracks.length > 0) {
                    video.classList.remove(BLOCKED_CLASS);
                    this._overlayManager.setTrackedBoxes(video, state.lastTracks);
                    return;
                }
                if (state.lastBoxes.length > 0) {
                    video.classList.remove(BLOCKED_CLASS);
                    this._overlayManager.setBoxes(video, state.lastBoxes);
                    return;
                }
            }
            this._overlayManager.clearElement(video);
            video.classList.add(BLOCKED_CLASS);
        }

        async _tick() {
            if (document.visibilityState !== "visible" || !this._state.isEnabled) {
                return;
            }

            for (const [video, state] of this._trackedVideos.entries()) {
                if (!video.isConnected) {
                    this._overlayManager.clearElement(video);
                    this._trackedVideos.delete(video);
                    continue;
                }

                // Kaynak sessizce değiştiyse eski engelleme durumunu temizle.
                const currentSrc = video.currentSrc || video.src || "";
                if (currentSrc !== state.lastSrc) {
                    this._resetVideoState(video, state);
                }

                if (!state.visible && this._isVideoInViewport(video)) {
                    state.visible = true;
                }

                if (!state.visible || state.inFlight) {
                    continue;
                }

                // Yalnızca aktif oynatılan ve geçerli karesi hazır olan videolar taranır.
                if (video.paused || video.ended || video.readyState < 2) {
                    continue;
                }

                // Donma/buffering sırasında aynı currentTime tekrarını atla.
                if (
                    !state.pendingReset &&
                    Number.isFinite(video.currentTime) &&
                    state.lastScannedTime >= 0 &&
                    video.currentTime === state.lastScannedTime
                ) {
                    continue;
                }

                if (!this._isVideoLargeEnough(video)) {
                    continue;
                }

                void this._scanSingleVideo(video, state);
            }
        }

        _isVideoLargeEnough(video) {
            try {
                const rect = video.getBoundingClientRect();
                return rect.width >= MIN_MEDIA_SIZE_PX && rect.height >= MIN_MEDIA_SIZE_PX;
            } catch (_err) {
                return false;
            }
        }

        async _scanSingleVideo(video, state) {
            state.inFlight = true;
            state.lastRequestSentAt = Date.now();
            const requestGen = state.generation;
            const sendReset = Boolean(state.pendingReset);
            const capturedTime = Number(video.currentTime);

            try {
                const frameDataUrl = this._captureCanvasFrame(video);
                let response;
                let usedTabCapture = false;
                let cropInfo = null;

                if (frameDataUrl !== null) {
                    response = await this._messenger.send({
                        type: "ANALYZE_FRAME",
                        frameBase64: frameDataUrl,
                        crop: null,
                        streamId: state.streamId,
                        reset: sendReset,
                    });
                } else {
                    // Tainted Canvas (CORS) durumunda görünür sekme karesi + crop koordinatı yedeği
                    cropInfo = this._computeDevicePixelCrop(video);
                    if (!cropInfo) {
                        return;
                    }
                    usedTabCapture = true;
                    response = await this._messenger.send({
                        type: "CAPTURE_TAB_FRAME",
                        crop: cropInfo.deviceCrop,
                        streamId: state.streamId,
                        reset: sendReset,
                    });
                }

                this._state.applyStatusSignal(response);

                // İstek beklerken video değiştiyse veya engelleme kapatıldıysa yanıtı yoksay.
                if (
                    requestGen !== state.generation ||
                    !video.isConnected ||
                    !response ||
                    response.offline ||
                    !this._state.isEnabled
                ) {
                    return;
                }

                if (sendReset) {
                    state.pendingReset = false;
                }
                if (Number.isFinite(capturedTime)) {
                    state.lastScannedTime = capturedTime;
                }

                if (response.match === true) {
                    state.cleanStreak = 0;
                    state.isBlocked = true;
                    state.fastUntil = Date.now() + VIDEO_ACTIVE_COOLDOWN_MS;
                    this._scheduleNextTick(true);
                    const rawBoxes = Array.isArray(response.boxes) ? response.boxes : [];
                    const rawTracks = Array.isArray(response.tracks) ? response.tracks : [];
                    let mediaBoxes = rawBoxes;
                    let mediaTracks = rawTracks;
                    if (usedTabCapture && cropInfo) {
                        mediaBoxes = this._overlayManager.mapCropBoxesToMediaBoxes(
                            video,
                            cropInfo.cssRect,
                            rawBoxes
                        );
                        mediaTracks = rawTracks
                            .map((tr) => {
                                if (!tr || !Array.isArray(tr.box)) {
                                    return null;
                                }
                                const mappedList = this._overlayManager.mapCropBoxesToMediaBoxes(
                                    video,
                                    cropInfo.cssRect,
                                    [tr.box]
                                );
                                if (!mappedList.length) {
                                    return null;
                                }
                                return { id: tr.id, box: mappedList[0], profile_id: tr.profile_id };
                            })
                            .filter(Boolean);
                    }
                    const frameBlurMode = (response.blur_mode === "face" || response.blur_mode === "full")
                        ? response.blur_mode
                        : null;
                    this._applyVideoMask(video, state, mediaBoxes, mediaTracks, frameBlurMode);
                } else if (state.isBlocked || video.classList.contains(BLOCKED_CLASS)) {
                    // Backend 5 kare (1.25 sn) tolerans yönettiği için frontend grace period = 1 kare.
                    state.cleanStreak += 1;
                    if (state.cleanStreak >= CLEAN_FRAMES_THRESHOLD) {
                        state.cleanStreak = 0;
                        if (state.isBlocked) {
                            state.fastUntil = Date.now() + VIDEO_ACTIVE_COOLDOWN_MS;
                        }
                        state.isBlocked = false;
                        state.lastBoxes = [];
                        state.lastTracks = [];
                        state.lastBlurMode = null;
                        video.classList.remove(BLOCKED_CLASS);
                        this._overlayManager.clearElement(video);
                    }
                }
            } finally {
                state.inFlight = false;
            }
        }

        _ensureSceneCanvas() {
            if (!this._sceneCanvas) {
                this._sceneCanvas = document.createElement("canvas");
                this._sceneCanvas.width = SCENE_CUT_CANVAS_W;
                this._sceneCanvas.height = SCENE_CUT_CANVAS_H;
                this._sceneCtx = this._sceneCanvas.getContext("2d", { willReadFrequently: true });
            }
            return Boolean(this._sceneCtx);
        }

        _computeFrameMad(prevData, currData) {
            const len = Math.min(prevData.length, currData.length);
            if (len < 4) {
                return 0;
            }
            let diffSum = 0;
            for (let i = 0; i < len; i += 4) {
                diffSum += Math.abs(currData[i] - prevData[i]);
                diffSum += Math.abs(currData[i + 1] - prevData[i + 1]);
                diffSum += Math.abs(currData[i + 2] - prevData[i + 2]);
            }
            return diffSum / ((len / 4) * 3);
        }

        _checkSceneCuts() {
            if (
                document.visibilityState !== "visible" ||
                !this._state.isEnabled ||
                this._trackedVideos.size === 0
            ) {
                return;
            }

            const now = Date.now();
            for (const [video, state] of this._trackedVideos.entries()) {
                if (!video.isConnected || state.sceneCutDisabled || state.inFlight) {
                    continue;
                }
                if (!state.visible && this._isVideoInViewport(video)) {
                    state.visible = true;
                }
                if (!state.visible) {
                    continue;
                }
                if (video.paused || video.ended || video.readyState < 2) {
                    continue;
                }

                const currTime = Number(video.currentTime);
                if (!Number.isFinite(currTime) || currTime === state.sceneLastTime) {
                    continue;
                }
                if (
                    (video.videoWidth || 0) < MIN_MEDIA_SIZE_PX ||
                    (video.videoHeight || 0) < MIN_MEDIA_SIZE_PX ||
                    !this._isVideoLargeEnough(video)
                ) {
                    continue;
                }
                if (!this._ensureSceneCanvas()) {
                    continue;
                }

                let currPixels;
                try {
                    this._sceneCtx.drawImage(video, 0, 0, SCENE_CUT_CANVAS_W, SCENE_CUT_CANVAS_H);
                    currPixels = this._sceneCtx.getImageData(
                        0,
                        0,
                        SCENE_CUT_CANVAS_W,
                        SCENE_CUT_CANVAS_H
                    ).data;
                } catch (_err) {
                    // Cross-origin (CORS) videolarda SecurityError fırlatılırsa bu video
                    // için scene-cut detektörünü sessizce devre dışı bırakıp normal akışa devam et.
                    state.sceneCutDisabled = true;
                    state.scenePrevPixels = null;
                    this._sceneCanvas = null;
                    this._sceneCtx = null;
                    continue;
                }

                state.sceneLastTime = currTime;
                if (state.scenePrevPixels) {
                    const mad = this._computeFrameMad(state.scenePrevPixels, currPixels);
                    state.scenePrevPixels.set(currPixels);
                    if (
                        mad >= SCENE_CUT_MAD_THRESHOLD &&
                        (now - state.lastRequestSentAt) >= SCENE_CUT_COOLDOWN_MS
                    ) {
                        this._resetScanTimer();
                        void this._scanSingleVideo(video, state);
                    }
                } else {
                    state.scenePrevPixels = new Uint8ClampedArray(currPixels);
                }
            }
        }

        _ensureCanvas(width, height) {
            if (!this._canvas) {
                this._canvas = document.createElement("canvas");
                this._ctx = this._canvas.getContext("2d", { willReadFrequently: true });
            }
            if (this._canvas.width !== width || this._canvas.height !== height) {
                this._canvas.width = width;
                this._canvas.height = height;
            }
            return Boolean(this._ctx);
        }

        /**
         * Captures a video frame scaled to at most 640 px on the longest side
         * olacak şekilde JPEG (0.65) kare alır. CORS kısıtında null döner.
         */
        _captureCanvasFrame(video) {
            const vw = video.videoWidth || 0;
            const vh = video.videoHeight || 0;
            if (vw < MIN_MEDIA_SIZE_PX || vh < MIN_MEDIA_SIZE_PX) {
                return null;
            }

            const scale = Math.min(1, VIDEO_MAX_CANVAS_SIDE / Math.max(vw, vh));
            const targetW = Math.max(1, Math.round(vw * scale));
            const targetH = Math.max(1, Math.round(vh * scale));

            if (!this._ensureCanvas(targetW, targetH)) {
                return null;
            }

            try {
                this._ctx.drawImage(video, 0, 0, targetW, targetH);
                return this._canvas.toDataURL("image/jpeg", VIDEO_JPEG_QUALITY);
            } catch (_err) {
                // Canvas CORS ile kirlendiyse (SecurityError) yeni temiz canvas'a geçmek
                // üzere mevcut nesneyi sıfırla ve CAPTURE_TAB_FRAME yedeğini tetikle.
                this._canvas = null;
                this._ctx = null;
                return null;
            }
        }

        /**
         * captureVisibleTab için video öğesinin ekran piksel koordinatlarını
         * (getBoundingClientRect * devicePixelRatio) görünür alan sınırlarıyla hesaplar.
         */
        _computeDevicePixelCrop(video) {
            try {
                const rect = video.getBoundingClientRect();
                const dpr = window.devicePixelRatio || 1;
                const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
                const viewH = window.innerHeight || document.documentElement.clientHeight || 0;

                const visLeft = Math.max(0, rect.left);
                const visTop = Math.max(0, rect.top);
                const visRight = Math.min(viewW, rect.right);
                const visBottom = Math.min(viewH, rect.bottom);

                const visWidth = visRight - visLeft;
                const visHeight = visBottom - visTop;
                if (visWidth < MIN_MEDIA_SIZE_PX || visHeight < MIN_MEDIA_SIZE_PX) {
                    return null;
                }

                return {
                    deviceCrop: {
                        x: Math.round(visLeft * dpr),
                        y: Math.round(visTop * dpr),
                        width: Math.round(visWidth * dpr),
                        height: Math.round(visHeight * dpr),
                    },
                    cssRect: {
                        left: visLeft,
                        top: visTop,
                        width: visWidth,
                        height: visHeight,
                    },
                };
            } catch (_err) {
                return null;
            }
        }
    }

    /**
     * IntersectionObserver (200px tampon) ve MutationObserver ile sayfadaki tüm
     * mevcut ve dinamik eklenen <img> ve <video> öğelerini izleyen motor.
     */
    class DomObserverEngine {
        /**
         * @param {BlockerStateCoordinator} stateCoordinator
         * @param {ImageBatchController} imageController
         * @param {VideoStreamScanner} videoScanner
         * @param {FaceOverlayManager|null} overlayManager
         */
        constructor(stateCoordinator, imageController, videoScanner, overlayManager = null) {
            this._state = stateCoordinator;
            this._imageController = imageController;
            this._videoScanner = videoScanner;
            this._overlayManager = overlayManager;
            this._observedElements = new WeakSet();
            this._viewportObservedImages = new WeakSet();
            this._lookaheadObservedImages = new WeakSet();
            this._intersectionObserver = null;
            this._imageLookaheadObserver = null;
            this._viewportObserver = null;
            this._mutationObserver = null;
        }

        _isPreviewOrVideoNode(node) {
            if (!(node instanceof Element)) {
                return false;
            }
            const tag = node.tagName;
            if (tag === "VIDEO" || tag === "YTD-VIDEO-PREVIEW" || node.id === "video-preview") {
                return true;
            }
            try {
                return Boolean(node.querySelector && node.querySelector("video"));
            } catch (_err) {
                return false;
            }
        }

        start() {
            this._intersectionObserver = new IntersectionObserver(
                (entries) => {
                    for (const entry of entries) {
                        const target = entry.target;
                        if (target.tagName === "VIDEO") {
                            this._videoScanner.setVideoVisibility(target, entry.isIntersecting);
                        }
                    }
                },
                {
                    root: null,
                    rootMargin: INTERSECTION_ROOT_MARGIN,
                    threshold: 0.01,
                }
            );

            // 700px lookahead ön-tarama gözlemcisi: ekranın 1-1.5 katı alt/üstündeki görselleri sıraya alır.
            this._imageLookaheadObserver = new IntersectionObserver(
                (entries) => {
                    for (const entry of entries) {
                        const target = entry.target;
                        if (target.tagName === "IMG" && entry.isIntersecting) {
                            this._imageController.enqueueImage(target);
                        }
                    }
                },
                {
                    root: null,
                    rootMargin: IMAGE_LOOKAHEAD_ROOT_MARGIN,
                    threshold: 0.01,
                }
            );

            // Ekranda doğrudan görünür (viewport içi) görsellere tarama kuyruğunda en yüksek önceliği verir.
            this._viewportObserver = new IntersectionObserver(
                (entries) => {
                    for (const entry of entries) {
                        if (entry.target.tagName === "IMG") {
                            this._imageController.setViewportVisibility(entry.target, entry.isIntersecting);
                            if (entry.isIntersecting) {
                                this._imageController.enqueueImage(entry.target);
                            }
                        }
                    }
                },
                {
                    root: null,
                    rootMargin: "0px",
                    threshold: 0.01,
                }
            );

            this._mutationObserver = new MutationObserver((mutations) => {
                for (const mutation of mutations) {
                    if (mutation.type === "attributes") {
                        const target = mutation.target;
                        const attrName = mutation.attributeName || "";
                        if (attrName === "hidden" || attrName === "aria-hidden" || attrName === "aria-expanded" || attrName === "open") {
                            if (this._overlayManager && this._overlayManager.hasEntries) {
                                this._overlayManager.invalidatePopupCache();
                                this._overlayManager.scheduleSync();
                            }
                            continue;
                        }
                        if (target instanceof HTMLSourceElement) {
                            const picture = target.parentElement;
                            const imgInPic = picture && picture.tagName === "PICTURE" ? picture.querySelector("img") : null;
                            if (imgInPic) {
                                this._imageController.resetImageIfSrcChanged(imgInPic);
                                this._observeElement(imgInPic);
                                if (this._imageController._isCurrentlyInViewport(imgInPic)) {
                                    this._imageController.enqueueImage(imgInPic, false, true);
                                } else if (this._isNearViewport(imgInPic)) {
                                    this._imageController.enqueueImage(imgInPic, false, false);
                                }
                            }
                            continue;
                        }
                        if (target instanceof HTMLImageElement) {
                            this._imageController.resetImageIfSrcChanged(target);
                            this._observeElement(target);
                            if (this._imageController._isCurrentlyInViewport(target)) {
                                this._imageController.enqueueImage(target, false, true);
                            } else if (
                                this._isNearViewport(target) ||
                                (typeof target.closest === "function" && target.closest("ytd-shelf-renderer"))
                            ) {
                                this._imageController.enqueueImage(target, false, false);
                            }
                        } else if (target instanceof HTMLVideoElement) {
                            this._videoScanner.onVideoSourceChanged(target);
                        }
                        continue;
                    }

                    if (mutation.type === "childList") {
                        let shouldSyncOverlay = false;
                        for (const node of mutation.addedNodes) {
                            if (node instanceof Element) {
                                this.scanSubtree(node);
                                if (!shouldSyncOverlay && this._isPreviewOrVideoNode(node)) {
                                    shouldSyncOverlay = true;
                                }
                                if (
                                    !shouldSyncOverlay &&
                                    this._overlayManager &&
                                    this._overlayManager.hasEntries &&
                                    !node.classList.contains(FACE_BLUR_BOX_CLASS) &&
                                    ((node.matches && node.matches(POPUP_OVERLAY_SELECTORS)) ||
                                        (node.querySelector && node.querySelector(POPUP_OVERLAY_SELECTORS)))
                                ) {
                                    shouldSyncOverlay = true;
                                }
                            }
                        }
                        if (!shouldSyncOverlay) {
                            for (const node of mutation.removedNodes) {
                                if (
                                    this._isPreviewOrVideoNode(node) ||
                                    (this._overlayManager &&
                                        this._overlayManager.hasEntries &&
                                        node instanceof Element &&
                                        !node.classList.contains(FACE_BLUR_BOX_CLASS))
                                ) {
                                    shouldSyncOverlay = true;
                                    break;
                                }
                            }
                        }
                        if (shouldSyncOverlay && this._overlayManager) {
                            this._overlayManager.invalidatePopupCache();
                            this._overlayManager.scheduleSync();
                        }
                    }
                }
            });

            if (document.documentElement) {
                this._mutationObserver.observe(document.documentElement, {
                    childList: true,
                    subtree: true,
                    attributes: true,
                    attributeFilter: ["src", "srcset", "poster", "data-src", "hidden", "aria-hidden", "aria-expanded", "open"],
                });
            }

            document.addEventListener(
                "load",
                (evt) => {
                    const target = evt && evt.target;
                    if (target instanceof HTMLImageElement) {
                        this._observeElement(target);
                        this._imageController.handleImageLoaded(target);
                    }
                },
                { capture: true, passive: true }
            );

            this.scanSubtree(document.body || document.documentElement);
        }

        scanSubtree(rootNode) {
            if (!rootNode || !(rootNode instanceof Element)) {
                return;
            }

            const enqueueIfReady = (img) => {
                if (
                    !this._state.isEnabled ||
                    !img.complete ||
                    img.naturalWidth < MIN_PLACEHOLDER_SIZE_PX ||
                    img.naturalHeight < MIN_PLACEHOLDER_SIZE_PX
                ) {
                    return;
                }
                if (this._imageController._isCurrentlyInViewport(img)) {
                    this._imageController.enqueueImage(img, false, true);
                } else if (this._isNearViewport(img)) {
                    this._imageController.enqueueImage(img, false, false);
                }
            };

            if (rootNode.tagName === "IMG" || rootNode.tagName === "VIDEO") {
                this._observeElement(rootNode);
                if (rootNode.tagName === "IMG") {
                    enqueueIfReady(rootNode);
                }
            }

            try {
                const mediaNodes = rootNode.querySelectorAll("img, video");
                for (const mediaEl of mediaNodes) {
                    this._observeElement(mediaEl);
                    if (mediaEl.tagName === "IMG") {
                        enqueueIfReady(mediaEl);
                    }
                }
            } catch (_err) {
                // DOM sorgu hatasını yoksay.
            }
        }

        rescanAllCompletedImages() {
            try {
                const imgs = document.querySelectorAll("img");
                const visibleImgs = [];
                const otherCompleteImgs = [];
                for (const img of imgs) {
                    this._observeElement(img);
                    const inYouTubeShelf = typeof img.closest === "function" && Boolean(img.closest("ytd-shelf-renderer"));
                    if (this._isNearViewport(img) || inYouTubeShelf) {
                        visibleImgs.push(img);
                    } else if (img.complete && img.naturalWidth > 0) {
                        otherCompleteImgs.push(img);
                    }
                }
                for (const img of visibleImgs) {
                    this._imageController.enqueueImage(img);
                }
                for (const img of otherCompleteImgs) {
                    this._imageController.enqueueImage(img);
                }
            } catch (_err) {
                // DOM erişim hatasını yoksay.
            }
        }

        observeAndEnqueue(img) {
            if (!img || img.tagName !== "IMG") {
                return;
            }
            this._observeElement(img);
            this._imageController.enqueueImage(img);
        }

        _observeElement(el) {
            if (!el) {
                return;
            }
            if (el.tagName === "VIDEO") {
                this._videoScanner.registerVideo(el);
                if (!this._observedElements.has(el) && this._intersectionObserver) {
                    this._observedElements.add(el);
                    this._intersectionObserver.observe(el);
                }
                return;
            }
            if (el.tagName === "IMG") {
                if (!this._viewportObservedImages.has(el) && this._viewportObserver) {
                    this._viewportObservedImages.add(el);
                    this._viewportObserver.observe(el);
                }
                if (!this._lookaheadObservedImages.has(el) && this._imageLookaheadObserver) {
                    this._lookaheadObservedImages.add(el);
                    this._imageLookaheadObserver.observe(el);
                }
            }
        }

        _isNearViewport(el) {
            try {
                const rect = el.getBoundingClientRect();
                const viewH = window.innerHeight || document.documentElement.clientHeight || 0;
                const viewW = window.innerWidth || document.documentElement.clientWidth || 0;
                return (
                    rect.bottom >= -IMAGE_LOOKAHEAD_PX &&
                    rect.top <= viewH + IMAGE_LOOKAHEAD_PX &&
                    rect.right >= -200 &&
                    rect.left <= viewW + 200
                );
            } catch (_err) {
                return false;
            }
        }
    }

    /**
     * YouTube (yt-navigate-finish), Shorts, Instagram ve X SPA geçişlerini
     * pushState/replaceState/popstate/Navigation API ve hafif URL izleyiciyle
     * yakalayıp eski yüz kutularını ve sekme susturmasını anında temizler, yeni
     * DOM ile <video> öğelerini yeniden tarar.
     */
    class SpaNavigationObserver {
        constructor(messenger, overlayManager, imageController, videoScanner, domEngine, stateCoordinator) {
            this._messenger = messenger;
            this._overlayManager = overlayManager;
            this._imageController = imageController;
            this._videoScanner = videoScanner;
            this._domEngine = domEngine;
            this._state = stateCoordinator;
            this._lastHref = window.location.href;
            this._urlTimer = null;
            this._followUpTimers = [];
            this._repositionTimers = [];
        }

        start() {
            const handleRouteCheck = () => {
                this._checkAndHandleNavigation(false);
            };
            const handleYouTubeFinish = () => {
                this._checkAndHandleNavigation(true);
            };

            window.addEventListener("popstate", handleRouteCheck, { passive: true });
            window.addEventListener("hashchange", handleRouteCheck, { passive: true });
            window.addEventListener("yt-navigate-start", handleRouteCheck, { passive: true });
            window.addEventListener("yt-navigate-finish", handleYouTubeFinish, { passive: true });
            window.addEventListener("yt-page-data-updated", handleYouTubeFinish, { passive: true });
            document.addEventListener("yt-navigate-finish", handleYouTubeFinish, { passive: true });

            try {
                if (window.navigation && typeof window.navigation.addEventListener === "function") {
                    window.navigation.addEventListener("currententrychange", handleRouteCheck, { passive: true });
                    window.navigation.addEventListener("navigatesuccess", handleRouteCheck, { passive: true });
                }
            } catch (_err) {
                // Navigation API desteklenmeyen ortamlarda sessiz kal.
            }

            this._wrapHistoryMethod("pushState", handleRouteCheck);
            this._wrapHistoryMethod("replaceState", handleRouteCheck);

            if (this._urlTimer === null) {
                this._urlTimer = window.setInterval(handleRouteCheck, SPA_URL_POLL_INTERVAL_MS);
            }
        }

        _wrapHistoryMethod(methodName, callback) {
            try {
                const orig = window.history && window.history[methodName];
                if (typeof orig !== "function" || orig.__blurguardWrapped) {
                    return;
                }
                const wrapped = function (...args) {
                    const result = orig.apply(this, args);
                    window.setTimeout(callback, 0);
                    return result;
                };
                wrapped.__blurguardWrapped = true;
                window.history[methodName] = wrapped;
            } catch (_err) {
                // Salt okunur history nesnesinde yoksay.
            }
        }

        _isHashOnlyChange(prevHref, nextHref) {
            try {
                const prevUrl = new URL(prevHref);
                const nextUrl = new URL(nextHref);
                return (
                    prevUrl.origin === nextUrl.origin &&
                    prevUrl.pathname === nextUrl.pathname &&
                    prevUrl.search === nextUrl.search
                );
            } catch (_err) {
                return false;
            }
        }

        _checkAndHandleNavigation(forceRescan) {
            const nextHref = window.location.href;
            const urlChanged = nextHref !== this._lastHref;
            if (!urlChanged && !forceRescan) {
                return;
            }
            const prevHref = this._lastHref;
            if (urlChanged) {
                this._lastHref = nextHref;
                this._overlayManager.invalidateStickyCache();
            }

            const hashOnly = urlChanged && this._isHashOnlyChange(prevHref, nextHref);
            if (!hashOnly) {
                this._videoScanner.resetAllVideoStates();
                void this._messenger.send({ type: "RESET_TAB_MUTE" });
            }

            try {
                const imgs = document.querySelectorAll("img[data-blurguard-checked-src]");
                for (const img of imgs) {
                    this._imageController.resetImageIfSrcChanged(img);
                }
            } catch (_err) {
                // DOM erişim hatası yoksayılır.
            }

            this._overlayManager.pruneDetachedAndStale((el) => {
                if (!el || !el.isConnected) {
                    return false;
                }
                if (el.tagName === "IMG") {
                    return !this._imageController.hasSrcChanged(el);
                }
                return true;
            });
            this._overlayManager.repositionAll(true);

            for (const tid of this._repositionTimers) {
                window.clearTimeout(tid);
            }
            this._repositionTimers = SPA_REPOSITION_DELAYS_MS.map((delayMs) =>
                window.setTimeout(() => this._overlayManager.repositionAll(true), delayMs)
            );

            if (this._state.isEnabled) {
                this._scanCurrentDomAndVideo();
                for (const tid of this._followUpTimers) {
                    window.clearTimeout(tid);
                }
                this._followUpTimers = SPA_FOLLOWUP_SCAN_DELAYS_MS.map((delayMs) =>
                    window.setTimeout(() => this._scanCurrentDomAndVideo(), delayMs)
                );
            }
        }

        _scanCurrentDomAndVideo() {
            if (!this._state.isEnabled) {
                return;
            }
            this._domEngine.scanSubtree(document.body || document.documentElement);
            this._domEngine.rescanAllCompletedImages();
            void this._videoScanner.scanNow();
            this._overlayManager.repositionAll(true);
        }
    }

    // ------------------------------------------------------------------
    // Başlatma ve Yaşam Döngüsü Bağlantısı
    // ------------------------------------------------------------------

    const messenger = new ExtensionMessenger();
    const overlayManager = new FaceOverlayManager();
    const stateCoordinator = new BlockerStateCoordinator(messenger, overlayManager);
    const imageController = new ImageBatchController(messenger, stateCoordinator, overlayManager);
    const videoScanner = new VideoStreamScanner(messenger, stateCoordinator, overlayManager);
    const domEngine = new DomObserverEngine(stateCoordinator, imageController, videoScanner, overlayManager);
    const spaObserver = new SpaNavigationObserver(
        messenger,
        overlayManager,
        imageController,
        videoScanner,
        domEngine,
        stateCoordinator
    );

    const fullRescanAllMedia = () => {
        overlayManager.clearAll();
        imageController.resetAllCheckedFlags();
        videoScanner.resetAllVideoStates();
        if (!stateCoordinator.isEnabled) {
            return;
        }
        domEngine.scanSubtree(document.body || document.documentElement);
        domEngine.rescanAllCompletedImages();
        void videoScanner.scanNow();
    };

    stateCoordinator.setLifecycleHooks(
        () => {
            // Engelleme açıldığında açık sayfadaki mevcut görselleri ve videoları anında sıraya al.
            fullRescanAllMedia();
        },
        () => {
            // Engelleme kapandığında veya Python kapandığında tüm medya durumlarını sıfırla.
            overlayManager.clearAll();
            imageController.resetAllCheckedFlags();
            videoScanner.resetAllVideoStates();
            void messenger.send({ type: "RESET_TAB_MUTE" });
        },
        () => {
            // Bulanıklaştırma modu değiştiğinde mevcut eşleşmeleri anında güncelle.
            imageController.reapplyBlurMode();
            videoScanner.reapplyBlurMode();
        },
        () => {
            // Aktifken state_revision / session_id değiştiğinde tüm görselleri sıfırdan tara.
            fullRescanAllMedia();
        }
    );

    const scanUncheckedMedia = () => {
        if (!stateCoordinator.isEnabled) {
            return;
        }
        domEngine.scanSubtree(document.body || document.documentElement);
        domEngine.rescanAllCompletedImages();
        void videoScanner.scanNow();
        overlayManager.repositionAll(true);
    };

    const runLightweightDomSweeper = () => {
        if (document.visibilityState !== "visible" || !stateCoordinator.isEnabled) {
            return;
        }
        if (overlayManager.hasEntries) {
            overlayManager.pruneDetachedAndStale();
        }
        videoScanner.pruneDisconnected();
        let imgs;
        try {
            imgs = document.querySelectorAll("img");
        } catch (_err) {
            return;
        }
        for (const img of imgs) {
            if (
                !img.complete ||
                img.naturalWidth < MIN_MEDIA_SIZE_PX ||
                img.naturalHeight < MIN_MEDIA_SIZE_PX
            ) {
                continue;
            }
            const rawSrc = (img.currentSrc || img.src || "").trim();
            if (!rawSrc || rawSrc.startsWith("data:image/svg+xml")) {
                continue;
            }
            if (imageController.isImageVerified(img) || imageController.isQueuedOrRetrying(img)) {
                continue;
            }
            try {
                const rect = img.getBoundingClientRect();
                if (rect.width >= MIN_MEDIA_SIZE_PX && rect.height >= MIN_MEDIA_SIZE_PX) {
                    domEngine.observeAndEnqueue(img);
                }
            } catch (_err) {
                // Görünüm kutusu hatası yoksayılır.
            }
        }
    };

    let sweeperTimer = null;
    const startDomSweeper = () => {
        if (sweeperTimer !== null) {
            return;
        }
        sweeperTimer = window.setInterval(runLightweightDomSweeper, DOM_SWEEPER_INTERVAL_MS);
    };

    const handleVisibilityOrFocus = async () => {
        const wasActive = stateCoordinator.isEnabled;
        const isActive = await stateCoordinator.syncStatus(true);
        if (isActive && wasActive) {
            scanUncheckedMedia();
        }
    };

    const bootstrap = async () => {
        overlayManager.start();
        domEngine.start();
        videoScanner.start();
        spaObserver.start();
        stateCoordinator.startPolling();
        startDomSweeper();

        if (messenger.isRuntimeAlive() && chrome.runtime.onMessage) {
            try {
                chrome.runtime.onMessage.addListener((message) => {
                    if (
                        message &&
                        (message.type === "BLURGUARD_ACTIVATED" || message.type === "BLURGUARD_STATE_CHANGED")
                    ) {
                        if (message.status && typeof message.status === "object") {
                            const wasActive = stateCoordinator.isEnabled;
                            const prevRev = stateCoordinator.stateRevision;
                            const prevSess = stateCoordinator.sessionId;
                            stateCoordinator.applyStatusSignal(message.status);
                            if (
                                stateCoordinator.isEnabled &&
                                wasActive &&
                                stateCoordinator.stateRevision === prevRev &&
                                stateCoordinator.sessionId === prevSess
                            ) {
                                scanUncheckedMedia();
                            }
                        } else {
                            void handleVisibilityOrFocus();
                        }
                    }
                });
            } catch (_err) {
                // Runtime mesaj dinleyici hatası yoksayılır.
            }
        }

        let focusSyncTimer = null;
        const scheduleVisibilityOrFocusSync = () => {
            if (focusSyncTimer !== null) {
                window.clearTimeout(focusSyncTimer);
            }
            focusSyncTimer = window.setTimeout(() => {
                focusSyncTimer = null;
                void handleVisibilityOrFocus();
            }, FOCUS_SYNC_DEBOUNCE_MS);
        };

        document.addEventListener("visibilitychange", () => {
            if (document.visibilityState === "visible") {
                scheduleVisibilityOrFocusSync();
            }
        });
        window.addEventListener("focus", () => {
            scheduleVisibilityOrFocusSync();
        }, { passive: true });

        if (document.readyState === "loading") {
            document.addEventListener("DOMContentLoaded", () => {
                if (stateCoordinator.isEnabled) {
                    scanUncheckedMedia();
                }
            }, { once: true, passive: true });
        }

        await stateCoordinator.syncStatus(false, true);
    };

    void bootstrap();
})();
