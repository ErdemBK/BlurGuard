"""
BlurGuard v2.7 - Google Görseller Kaydırma ve Reels/TikTok/Shorts İlk Kare Gecikmesi Testleri.

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; $env:NO_ALBUMENTATIONS_UPDATE='1'; .\\.venv\\Scripts\\python.exe -u tests\\test_v27_scroll_and_reels_latency.py
"""

import asyncio
import base64
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu --single-process")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_v27_test_"))
config.PROFILES_DIR = TMP_ROOT / "profiles"
config.PROFILES_DIR.mkdir(parents=True, exist_ok=True)

import core.database as database_mod  # noqa: E402

database_mod.PROFILES_DIR = config.PROFILES_DIR
database_mod.ANCHOR_DIR = TMP_ROOT / "legacy_anchor"
database_mod.RAW_VIDEOS_DIR = TMP_ROOT / "legacy_videos"
database_mod.AUTO_COLLECTED_DIR = TMP_ROOT / "legacy_auto"
database_mod.TARGET_EMBEDDINGS_PATH = TMP_ROOT / "legacy_target.npy"

import core.auto_collector as auto_mod  # noqa: E402

auto_mod.PROFILES_DIR = config.PROFILES_DIR

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWebEngineCore import QWebEnginePage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.api_server import AnalyzeBatchRequest, BatchItem, create_api_app  # noqa: E402
from core.auto_collector import SafeAutoCollector  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine, ROTATION_FALLBACK_MIN_SIDE_PX  # noqa: E402
from core.image_fetcher import ImageFetcher  # noqa: E402
from core.trainer import FaceTrainer  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" -> {detail}" if detail else ""))


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def make_b64_img(w: int, h: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def test_live_batch_no_3x_rotation_and_trainer_preserved() -> None:
    print("\n=== 1) /analyze-batch 0-Yüzlü Görsellerde 1x Çıkarım & trainer.py ±35° Koruma ===")
    rng = np.random.default_rng(27)
    db = DatabaseManager(db_path=TMP_ROOT / "v27_rot.db")
    prof = db.create_profile(name="V27Test", enabled=True)
    pid = prof["id"]
    vec = unit(rng.standard_normal(512))
    mat = np.vstack([vec, vec, vec]).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(pid)), mat)
    db.update_profile(pid, embedding_count=3)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    extract_calls: list[tuple[int, int]] = []

    def fake_extract(img: np.ndarray):
        extract_calls.append((img.shape[0], img.shape[1]))
        return []

    engine.extract_faces = fake_extract  # type: ignore[method-assign]

    fetcher = ImageFetcher()
    app_api = create_api_app(db, engine, fetcher, SafeAutoCollector(auto_dir=TMP_ROOT / "ac_v27"))
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}

    # 10 adet 0-yüzlü görsel (küçük ve orta boyutlar)
    dims = [(100, 100), (120, 150), (160, 160), (200, 200), (240, 240)] * 2
    items = [BatchItem(id=f"i{idx}", source=make_b64_img(w, h, idx + 1)) for idx, (w, h) in enumerate(dims)]
    res = asyncio.run(routes["/analyze-batch"](AnalyzeBatchRequest(items=items)))

    check(
        "/analyze-batch içinde 10 adet 0-yüzlü görselde extract_faces tam 10 kez çağrılır (30x değil)",
        len(extract_calls) == 10
        and len(res.results) == 10
        and all((not r.match) and (not r.failed) for r in res.results.values()),
        f"extract_calls={len(extract_calls)}",
    )

    # analyze_image_detailed(..., enable_rotation_fallback=True) küçük (<180px) görselde döndürmez, büyük (>=180px) görselde döndürür
    extract_calls.clear()
    small_img = np.zeros((150, 150, 3), dtype=np.uint8)
    engine.analyze_image_detailed(small_img, threshold=0.45, enable_rotation_fallback=True)
    small_calls = len(extract_calls)

    extract_calls.clear()
    large_img = np.zeros((ROTATION_FALLBACK_MIN_SIDE_PX, ROTATION_FALLBACK_MIN_SIDE_PX, 3), dtype=np.uint8)
    engine.analyze_image_detailed(large_img, threshold=0.45, enable_rotation_fallback=True)
    large_calls = len(extract_calls)
    check(
        "ROTATION_FALLBACK_MIN_SIDE_PX=180: <180px görselde 1x, >=180px ve enable_rotation_fallback=True iken 3x",
        ROTATION_FALLBACK_MIN_SIDE_PX == 180 and small_calls == 1 and large_calls == 3,
        f"small_calls={small_calls}, large_calls={large_calls}",
    )

    # trainer.py içindeki ±35° döndürme desteği korunmuş olmalı
    trainer = FaceTrainer(face_engine=engine, database=db)
    anchor_dir = TMP_ROOT / "trainer_rot_src"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    tilted_path = anchor_dir / "tilted.jpg"
    rng_img = np.random.default_rng(99).integers(0, 256, size=(220, 220, 3), dtype=np.uint8)
    ok_jpg, jpg_buf = cv2.imencode(".jpg", rng_img)
    assert ok_jpg
    tilted_path.write_bytes(jpg_buf.tobytes())

    def rot_only_extract(img: np.ndarray):
        if img.shape[:2] == (220, 220):
            return []
        return [{"bbox": [40, 40, 160, 160], "det_score": 0.91, "embedding": vec, "kps": None}]

    with patch.object(engine, "extract_faces", side_effect=rot_only_extract):
        insp = trainer.inspect_candidate_photos([tilted_path], mode="new_profile")

    check(
        "trainer.py inspect_candidate_photos ±35° döndürme yedeğini korur",
        len(insp["valid_paths"]) == 1 and len(insp["skipped_items"]) == 0,
        str(insp),
    )
    asyncio.run(fetcher.close())
    db.close()


def test_extension_v27_viewport_and_reels(app: QApplication) -> None:
    print("\n=== 2) extension/content.js & background.js V8 Viewport + Reels 0 ms Testleri ===")
    ct_src = (ROOT / "extension" / "content.js").read_text(encoding="utf-8")
    bg_src = (ROOT / "extension" / "background.js").read_text(encoding="utf-8")

    page = QWebEnginePage()
    outcome: dict[str, object] = {}

    js_harness = f"""
    window.__v27Res = null;
    (async () => {{
        try {{
            new Function({json.dumps(ct_src)});
            new Function({json.dumps(bg_src)});

            // 1) background.js: deferFallback=true ile failed=true için ikinci /analyze-batch beklenmez;
            //    ANALYZE_BATCH_FALLBACK ayrı kanaldan Base64 çözer.
            const chromeMock = {{
                runtime: {{ id: "bg-v27", lastError: null, onMessage: {{ addListener: () => {{}} }} }},
                tabs: {{
                    get: (_id, cb) => cb(null),
                    update: (_id, _p, cb) => cb && cb(null),
                    query: (_q, cb) => cb([]),
                    onUpdated: {{ addListener: () => {{}} }},
                    onRemoved: {{ addListener: () => {{}} }},
                }},
            }};
            const bgFetchCalls = [];
            const origFetch = window.fetch;
            window.fetch = async (url, opts) => {{
                const u = String(url);
                bgFetchCalls.push(u);
                if (u.endsWith("/analyze-batch")) {{
                    const items = JSON.parse(opts.body).items;
                    if (items.some(i => i.source.startsWith("http"))) {{
                        return new Response(JSON.stringify({{
                            results: {{
                                ok1: {{ match: false, score: 0.1, cached: false, boxes: [], failed: false }},
                                fail1: {{ match: false, score: 0.0, cached: false, boxes: [], failed: true }},
                            }}
                        }}), {{ status: 200 }});
                    }}
                    return new Response(JSON.stringify({{
                        results: {{
                            fail1: {{ match: true, score: 0.88, cached: false, boxes: [[0.1,0.1,0.4,0.4]], failed: false }},
                        }}
                    }}), {{ status: 200 }});
                }}
                if (u === "https://cdn.example/fail_vp.jpg") {{
                    return new Response(new Uint8Array([9, 8, 7, 6]).buffer, {{
                        status: 200,
                        headers: {{ "content-type": "image/jpeg" }},
                    }});
                }}
                return new Response("", {{ status: 404 }});
            }};

            const bgFactory = new Function("chrome", {json.dumps(bg_src)} + "\\nreturn {{ apiBridge, statusWatcher }};");
            const {{ apiBridge, statusWatcher }} = bgFactory(chromeMock);
            const deferredOut = await apiBridge.analyzeBatch(
                [
                    {{ id: "ok1", source: "https://cdn.example/ok.jpg" }},
                    {{ id: "fail1", source: "https://cdn.example/fail_vp.jpg" }},
                ],
                {{ priority: "viewport", deferFallback: true }}
            );
            const callsAfterDeferred = bgFetchCalls.filter(u => u.endsWith("/analyze-batch")).length;
            const fallbackOut = await apiBridge.analyzeBatchBase64Fallback([
                {{ id: "fail1", source: "https://cdn.example/fail_vp.jpg" }},
            ]);
            statusWatcher.stop();
            window.fetch = origFetch;

            // 2) content.js kurulumu
            const instrumented = {json.dumps(ct_src)}.replace(
                "void bootstrap();",
                "messenger._sendOnce = async () => ({{ ok: true, canRetry: false, data: {{ online: true, enabled: true, model_ready: true, embedding_count: 3, state_revision: 1, session_id: 's1' }} }}); window.__v27 = {{ overlayManager, stateCoordinator, imageController, videoScanner, domEngine }}; void bootstrap();"
            );
            Object.defineProperty(window, "innerWidth", {{ value: 1200, configurable: true }});
            Object.defineProperty(window, "innerHeight", {{ value: 800, configurable: true }});
            Object.defineProperty(document, "visibilityState", {{ configurable: true, get: () => "visible" }});

            new Function(instrumented)();
            const {{ stateCoordinator, imageController, videoScanner, domEngine }} = window.__v27;
            if (videoScanner._scanTimer !== null) {{
                window.clearTimeout(videoScanner._scanTimer);
                videoScanner._scanTimer = null;
            }}
            stateCoordinator.applyStatusSignal({{
                online: true, enabled: true, model_ready: true, embedding_count: 3, state_revision: 1, session_id: "s1"
            }});

            // 2a) Viewport paralel kanalı: yavaş background paketi uçuş halindeyken viewport paketi onu beklemez; max 2 eşzamanlı istek
            let releaseBg = null;
            let activeInFlight = 0;
            let maxConcurrent = 0;
            const sentTypes = [];
            imageController._messenger = {{
                send: async (payload) => {{
                    activeInFlight += 1;
                    if (activeInFlight > maxConcurrent) maxConcurrent = activeInFlight;
                    sentTypes.push({{ type: payload.type, priority: payload.priority || null, count: (payload.items || []).length }});
                    try {{
                        if (payload.type === "ANALYZE_BATCH" && payload.priority === "background") {{
                            await new Promise((r) => {{ releaseBg = r; }});
                        }}
                        const res = {{}};
                        for (const it of (payload.items || [])) {{
                            if (payload.type === "ANALYZE_BATCH" && it.source.includes("fail_vp")) {{
                                res[it.id] = {{ match: false, score: 0.0, cached: false, boxes: [], failed: true }};
                            }} else if (it.source.includes("fail_vp")) {{
                                res[it.id] = {{ match: true, score: 0.91, cached: false, boxes: [[0.1,0.1,0.5,0.5]], failed: false }};
                            }} else {{
                                res[it.id] = {{ match: false, score: 0.0, cached: false, boxes: [], failed: false }};
                            }}
                        }}
                        return {{ offline: false, online: true, enabled: true, results: res }};
                    }} finally {{
                        activeInFlight -= 1;
                    }}
                }}
            }};

            const offImg = document.createElement("img");
            Object.defineProperty(offImg, "complete", {{ value: true }});
            Object.defineProperty(offImg, "naturalWidth", {{ value: 300 }});
            Object.defineProperty(offImg, "naturalHeight", {{ value: 300 }});
            Object.defineProperty(offImg, "src", {{ value: "https://example.com/off1.jpg" }});
            offImg.getBoundingClientRect = () => ({{ left: 10, top: 1100, right: 200, bottom: 1300, width: 190, height: 200 }});
            document.body.appendChild(offImg);
            imageController.enqueueImage(offImg);

            // Background paketinin başlaması için 100 ms bekle (henüz releaseBg çağrılmadı -> inFlight=1)
            await new Promise((r) => setTimeout(r, 105));
            const bgStartedWhileBlocked = sentTypes.some(s => s.priority === "background") && activeInFlight === 1;

            const vpOkImg = document.createElement("img");
            Object.defineProperty(vpOkImg, "complete", {{ value: true }});
            Object.defineProperty(vpOkImg, "naturalWidth", {{ value: 300 }});
            Object.defineProperty(vpOkImg, "naturalHeight", {{ value: 300 }});
            Object.defineProperty(vpOkImg, "src", {{ value: "https://example.com/ok_vp.jpg" }});
            vpOkImg.getBoundingClientRect = () => ({{ left: 10, top: 10, right: 200, bottom: 200, width: 190, height: 190 }});
            document.body.appendChild(vpOkImg);

            const vpFailImg = document.createElement("img");
            Object.defineProperty(vpFailImg, "complete", {{ value: true }});
            Object.defineProperty(vpFailImg, "naturalWidth", {{ value: 300 }});
            Object.defineProperty(vpFailImg, "naturalHeight", {{ value: 300 }});
            Object.defineProperty(vpFailImg, "src", {{ value: "https://example.com/fail_vp.jpg" }});
            vpFailImg.getBoundingClientRect = () => ({{ left: 220, top: 10, right: 410, bottom: 200, width: 190, height: 190 }});
            document.body.appendChild(vpFailImg);

            imageController.enqueueImage(vpOkImg);
            imageController.enqueueImage(vpFailImg);

            // Viewport 20 ms debounce'dan sonra background'u beklemeden tamamlanmalı
            await new Promise((r) => setTimeout(r, 45));
            const vpFinishedBeforeBg = imageController.isImageVerified(vpOkImg) && activeInFlight === 1;

            if (releaseBg) releaseBg();
            await new Promise((r) => setTimeout(r, 50));
            const fallbackResolvedFailImg = vpFailImg.dataset.blurguardMatch === "1" && sentTypes.some(s => s.type === "ANALYZE_BATCH_FALLBACK");

            // 2b) Google Görseller geç yüklenen load / src yakalama (<= 20 ms içinde viewport kuyruğundan gönderilmeli)
            const lateImg = document.createElement("img");
            let lateComplete = false;
            let lateW = 0;
            let lateH = 0;
            let lateSrc = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
            Object.defineProperty(lateImg, "complete", {{ get: () => lateComplete }});
            Object.defineProperty(lateImg, "naturalWidth", {{ get: () => lateW }});
            Object.defineProperty(lateImg, "naturalHeight", {{ get: () => lateH }});
            Object.defineProperty(lateImg, "src", {{ get: () => lateSrc }});
            lateImg.getBoundingClientRect = () => ({{ left: 20, top: 20, right: 220, bottom: 220, width: 200, height: 200 }});
            document.body.appendChild(lateImg);

            lateComplete = true;
            lateW = 320;
            lateH = 240;
            lateSrc = "https://example.com/google_real.jpg";
            lateImg.dispatchEvent(new Event("load"));
            await new Promise((r) => setTimeout(r, 25));
            const lateImgVerifiedFast = imageController.isImageVerified(lateImg);

            // 3) Reels / TikTok / Shorts 0 ms ilk kare + 80 ms çift tetikleme tekilleştirme
            HTMLCanvasElement.prototype.toDataURL = function () {{ return "data:image/jpeg;base64,AAAA"; }};
            const origGetContext = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function (...args) {{
                const ctx = origGetContext.apply(this, args);
                if (ctx) ctx.drawImage = () => {{}};
                return ctx;
            }};

            let frameCalls = 0;
            videoScanner._messenger = {{
                send: async (payload) => {{
                    if (payload && payload.type === "ANALYZE_FRAME") {{
                        frameCalls += 1;
                        return {{ offline: false, match: false, score: 0.1, boxes: [], tracks: [], should_mute: false }};
                    }}
                    return {{ offline: false, online: true, enabled: true }};
                }}
            }};

            const reelVid = document.createElement("video");
            let vidSrc = "https://cdn.example/reel_1.mp4";
            let vidTime = 0.0;
            Object.defineProperty(reelVid, "videoWidth", {{ value: 720 }});
            Object.defineProperty(reelVid, "videoHeight", {{ value: 1280 }});
            Object.defineProperty(reelVid, "readyState", {{ value: 4 }});
            Object.defineProperty(reelVid, "paused", {{ value: false }});
            Object.defineProperty(reelVid, "ended", {{ value: false }});
            Object.defineProperty(reelVid, "currentSrc", {{ get: () => vidSrc }});
            Object.defineProperty(reelVid, "currentTime", {{ get: () => vidTime }});
            reelVid.getBoundingClientRect = () => ({{ left: 0, top: 0, right: 360, bottom: 640, width: 360, height: 640 }});
            document.body.appendChild(reelVid);

            videoScanner.registerVideo(reelVid);
            videoScanner.setVideoVisibility(reelVid, true);
            await Promise.resolve();
            await new Promise((r) => setTimeout(r, 10));
            const afterVisibilityCalls = frameCalls;

            // Aynı videoda 80 ms penceresi sonrası loadeddata + playing aynı milisaniyede gelirse
            // 80 ms dedupe ile yalnızca 1 kez (+1 -> toplam 2) tetiklenmeli
            await new Promise((r) => setTimeout(r, 90));
            vidTime = 0.04;
            reelVid.dispatchEvent(new Event("loadeddata"));
            reelVid.dispatchEvent(new Event("playing"));
            await new Promise((r) => setTimeout(r, 10));
            const afterDedupeCalls = frameCalls;

            // Yeni Reel (src değişimi) geldiğinde 80 ms beklemeden hemen yeni ilk kareyi göndermeli
            vidSrc = "https://cdn.example/reel_2.mp4";
            vidTime = 0.0;
            videoScanner.onVideoSourceChanged(reelVid);
            await Promise.resolve();
            await new Promise((r) => setTimeout(r, 10));
            const afterSrcChangeCalls = frameCalls;

            reelVid.remove();
            offImg.remove();
            vpOkImg.remove();
            vpFailImg.remove();
            lateImg.remove();

            window.__v27Res = JSON.stringify({{
                ok: true,
                callsAfterDeferred,
                deferredFailedFlag: Boolean(deferredOut && deferredOut.results && deferredOut.results.fail1 && deferredOut.results.fail1.failed),
                fallbackMatch: Boolean(fallbackOut && fallbackOut.results && fallbackOut.results.fail1 && fallbackOut.results.fail1.match),
                bgStartedWhileBlocked,
                vpFinishedBeforeBg,
                maxConcurrent,
                fallbackResolvedFailImg,
                lateImgVerifiedFast,
                afterVisibilityCalls,
                afterDedupeCalls,
                afterSrcChangeCalls,
            }});
        }} catch (err) {{
            window.__v27Res = JSON.stringify({{ ok: false, error: String(err) }});
        }}
    }})();
    """

    poll_timer = QTimer()

    def handle_poll(raw_val: object) -> None:
        if isinstance(raw_val, str) and raw_val.startswith("{"):
            try:
                outcome["res"] = json.loads(raw_val)
            except Exception as exc:
                outcome["res"] = {"ok": False, "error": str(exc)}
            poll_timer.stop()
            app.quit()

    poll_timer.setInterval(40)
    poll_timer.timeout.connect(lambda: page.runJavaScript("window.__v27Res || ''", handle_poll))
    page.loadFinished.connect(lambda _ok: (page.runJavaScript(js_harness), poll_timer.start()))
    page.setHtml("<html><body></body></html>")
    QTimer.singleShot(15000, app.quit)
    app.exec()
    poll_timer.stop()

    res = outcome.get("res")
    if not isinstance(res, dict) or not res.get("ok"):
        check("Chromium V8 v2.7 testi", False, str(outcome))
        return

    check(
        "background.js: deferFallback=true ile viewport isteği 1 HTTP çağrısında döner, ANALYZE_BATCH_FALLBACK Base64 çözer",
        res["callsAfterDeferred"] == 1 and res["deferredFailedFlag"] is True and res["fallbackMatch"] is True,
        str(res),
    )
    check(
        "content.js: Viewport kanalı yavaş background/lookahead paketini beklemez (<= 2 eşzamanlı istek)",
        res["bgStartedWhileBlocked"] is True
        and res["vpFinishedBeforeBg"] is True
        and res["maxConcurrent"] <= 2,
        str(res),
    )
    check(
        "content.js: failed=true viewport görseli ANALYZE_BATCH_FALLBACK ile bloklamadan çözülür",
        res["fallbackResolvedFailImg"] is True,
        str(res),
    )
    check(
        "content.js: Google Görseller geç yüklenen src + load olayı <= 25 ms içinde viewport'tan taranır",
        res["lateImgVerifiedFast"] is True,
        str(res),
    )
    check(
        "content.js: Reels/Shorts 0 ms ilk kare (görünürlük + src değişimi) ve 80 ms çift-tetikleme tekilleştirme",
        res["afterVisibilityCalls"] == 1
        and res["afterDedupeCalls"] == 2
        and res["afterSrcChangeCalls"] == 3,
        str(res),
    )


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_live_batch_no_3x_rotation_and_trainer_preserved()
        test_extension_v27_viewport_and_reels(app)
    finally:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\nSONUÇ: {passed}/{len(RESULTS)} kontrol geçti.")
    if failed:
        print("Başarısız:", *failed, sep="\n - ")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
