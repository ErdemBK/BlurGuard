"""
BlurGuard v2.2 - 5'li Geliştirme Doğrulama Testleri (tests/test_v22_upgrades.py).

Çalıştırma:
    .venv\\Scripts\\python.exe tests\\test_v22_upgrades.py

Kapsam:
1. FaceEngine:
   - Yalnızca detection + recognition yüklenir (genderage, 2d106det, 1k3d68 yok).
   - CUDAExecutionProvider için cudnn_conv_algo_search='HEURISTIC' aktiftir.
   - CUDA yoksa/başarısızsa güvenli biçimde CPUExecutionProvider'a düşer.
   - 320x320 dummy kare ile warmup tamamlanır.
   - det_score < 0.50 veya < 20x20 px yüzler eşleştirmeye sokulmaz.
   - >= 3 vektörlü profillerde tekil aykırı vektör top3_mean < threshold - 0.08 ise reddedilir.
2. Veritabanı ve API:
   - Eski şemalı (mute_audio sütunu olmayan) DB'ye otomatik migration uygulanır.
   - /analyze-frame should_mute yalnızca eşleşen profillerden en az birinin
     hem enabled hem mute_audio ayarı açıkken True döner.
3. UI (ProfileCardWidget):
   - Ana anahtar kapalıyken 'Sesi Engelle' anahtarı devre dışıdır (disabled).
   - Ana anahtar açıldığında aktifleşir; tıklandığında veritabanına anında kaydedilir.
4. Eklenti (manifest.json, background.js, content.js, styles.css):
   - manifest.json geçerli JSON ve 'tabs' iznine sahip.
   - content.js içinde video.muted ve .volume dokunuşu yok.
   - Chromium V8 + Blink CSSOM ile JS/CSS sözdizimi ve davranış testleri.
"""

import asyncio
import base64
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu --single-process")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_v22_test_"))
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

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWebEngineCore import QWebEnginePage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.api_server import AnalyzeFrameRequest, create_api_app  # noqa: E402
from core.auto_collector import SafeAutoCollector  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine  # noqa: E402
from core.image_fetcher import ImageFetcher  # noqa: E402
from ui.control_window import ControlWindow  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" -> {detail}" if detail else ""))


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def vector_with_cos(base: np.ndarray, cos: float, rng: np.random.Generator) -> np.ndarray:
    rand = rng.standard_normal(base.shape[0]).astype(np.float32)
    ortho = rand - np.dot(rand, base) * base
    ortho = unit(ortho)
    return unit(cos * base + np.sqrt(max(0.0, 1.0 - cos * cos)) * ortho)


# ======================================================================
# 1) FaceEngine GPU / Modül / Warmup / Doğruluk Filtresi Testleri
# ======================================================================


def test_face_engine_optimizations_and_filters() -> None:
    print("\n=== 1) FaceEngine GPU, Warmup ve Doğruluk Filtresi ===")
    db = DatabaseManager(db_path=TMP_ROOT / "engine_test.db")
    engine = FaceEngine(database=db)
    loaded = engine.load_model("buffalo_l")
    check("FaceEngine.load_model() başarılı", loaded)

    modules = set(engine.loaded_modules)
    check(
        "Yalnızca detection ve recognition yüklü",
        modules == {"detection", "recognition"},
        f"modüller={sorted(modules)}",
    )
    check("Warmup 320x320 tamamlandı", engine.warmup_completed)

    if engine.provider == "CUDAExecutionProvider":
        det_opts = engine._app.models["detection"].session.get_provider_options()  # noqa: SLF001
        cuda_opts = det_opts.get("CUDAExecutionProvider", {})
        check(
            "CUDA cudnn_conv_algo_search == HEURISTIC",
            cuda_opts.get("cudnn_conv_algo_search") == "HEURISTIC",
            str(cuda_opts.get("cudnn_conv_algo_search")),
        )
    else:
        check(
            "CUDA yoksa CPUExecutionProvider aktif",
            engine.provider == "CPUExecutionProvider",
            engine.provider,
        )

    # CPU fallback testi: CUDA başlatma hatası durumunda CPU'ya güvenli düşüş
    fb_engine = FaceEngine(database=db)
    orig_try = fb_engine._try_init_face_analysis  # noqa: SLF001

    def fake_try(providers, ctx_id):
        if ctx_id == 0:
            return False
        return orig_try(providers, ctx_id)

    fb_engine._try_init_face_analysis = fake_try  # noqa: SLF001
    fb_ok = fb_engine.load_model("buffalo_l")
    check(
        "CUDA başarısızlığında CPUExecutionProvider fallback",
        fb_ok and fb_engine.provider == "CPUExecutionProvider",
        fb_engine.provider,
    )

    # Yüz kalite / boyut ön elemesi (0.35 altı reddedilir; 0.35-0.49 aralığı sıkı eşleşme eşiğiyle değerlendirilir)
    check("det_score 0.34 reddedilir", not FaceEngine.is_face_valid_for_matching(0.34, [0, 0, 50, 50]))
    check("det_score 0.42 ön elemeden geçer (sıkı eşik için)", FaceEngine.is_face_valid_for_matching(0.42, [0, 0, 50, 50]))
    check("19x25 px yüz reddedilir", not FaceEngine.is_face_valid_for_matching(0.85, [10, 10, 29, 35]))
    check("25x19 px yüz reddedilir", not FaceEngine.is_face_valid_for_matching(0.85, [10, 10, 35, 29]))
    check("det_score 0.50 ve 20x20 px kabul edilir", FaceEngine.is_face_valid_for_matching(0.50, [0, 0, 20, 20]))

    # Top-3 ortalama filtresi testleri
    rng = np.random.default_rng(123)
    probe = unit(rng.standard_normal(512))

    # Profil A (5 vektör): 1 aykırı vektör 0.50 (>= 0.45), diğer 4 vektör 0.10
    # top3_mean = (0.50 + 0.10 + 0.10) / 3 = 0.233 < 0.45 - 0.08 (0.37) -> RED
    prof_a = db.create_profile(name="AykiriKisi", enabled=True)
    mat_a = np.vstack(
        [
            vector_with_cos(probe, 0.50, rng),
            vector_with_cos(probe, 0.10, rng),
            vector_with_cos(probe, 0.10, rng),
            vector_with_cos(probe, 0.05, rng),
            vector_with_cos(probe, 0.05, rng),
        ]
    ).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(prof_a["id"])), mat_a)
    db.update_profile(prof_a["id"], embedding_count=5)

    engine.reload_embeddings()
    m_a, s_a, pid_a = engine.match_embedding_detailed(probe, threshold=0.45)
    check(
        "Tekil aykırı vektör (max=0.50, top3=0.233 < 0.37) reddedilir",
        (not m_a) and pid_a is None and abs(s_a - 0.50) < 0.01,
        f"match={m_a}, score={s_a:.3f}, pid={pid_a}",
    )

    # Profil B (4 vektör): 0.48, 0.38, 0.36, 0.10 -> top3_mean = 0.4067 >= 0.37 -> KABUL
    prof_b = db.create_profile(name="GercekKisi", enabled=True)
    mat_b = np.vstack(
        [
            vector_with_cos(probe, 0.48, rng),
            vector_with_cos(probe, 0.38, rng),
            vector_with_cos(probe, 0.36, rng),
            vector_with_cos(probe, 0.10, rng),
        ]
    ).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(prof_b["id"])), mat_b)
    db.update_profile(prof_b["id"], embedding_count=4)

    engine.reload_embeddings()
    m_b, s_b, pid_b = engine.match_embedding_detailed(probe, threshold=0.45)
    check(
        "Tutarlı profil (max=0.48, top3=0.407 >= 0.37) kabul edilir",
        m_b and pid_b == prof_b["id"],
        f"match={m_b}, score={s_b:.3f}, pid={pid_b}",
    )

    # Profil C (2 vektör): 3'ten az vektörlü profilde tek max >= threshold yeterli
    db.set_profile_enabled(prof_b["id"], False)
    prof_c = db.create_profile(name="AzVektorlu", enabled=True)
    mat_c = np.vstack(
        [
            vector_with_cos(probe, 0.49, rng),
            vector_with_cos(probe, 0.05, rng),
        ]
    ).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(prof_c["id"])), mat_c)
    db.update_profile(prof_c["id"], embedding_count=2)

    engine.reload_embeddings()
    m_c, s_c, pid_c = engine.match_embedding_detailed(probe, threshold=0.45)
    check(
        "< 3 vektörlü profilde max >= threshold yeterli",
        m_c and pid_c == prof_c["id"],
        f"match={m_c}, score={s_c:.3f}, pid={pid_c}",
    )

    # analyze_image içinde sahte düşük det_score (< 0.35) / küçük bbox filtrelemesi
    engine._target_embeddings = mat_b  # noqa: SLF001
    engine._embedding_profile_ids = [prof_b["id"]] * len(mat_b)  # noqa: SLF001
    engine._profile_slices = [(prof_b["id"], 0, len(mat_b))]  # noqa: SLF001
    orig_extract = engine.extract_faces
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [10, 10, 100, 100], "det_score": 0.30, "embedding": probe},
        {"bbox": [10, 10, 25, 25], "det_score": 0.90, "embedding": probe},
    ]
    res_filtered = engine.analyze_image(np.zeros((200, 200, 3), dtype=np.uint8), threshold=0.45)
    check(
        "analyze_image: det_score < 0.35 ve < 20x20 yüzler elenir",
        (not res_filtered["match"]) and res_filtered["face_count"] == 2,
        str(res_filtered),
    )
    engine.extract_faces = orig_extract  # type: ignore[method-assign]
    db.close()


# ======================================================================
# 2) DB Migration + ControlWindow 'Sesi Engelle' + /analyze-frame should_mute
# ======================================================================


class FakeApiServer:
    def __init__(self) -> None:
        self.auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "default_auto")
        self.is_running = True

    def stop(self, timeout: float = 5.0) -> None:
        self.is_running = False


def test_mute_audio_migration_ui_and_api(app: QApplication) -> None:
    print("\n=== 2) mute_audio DB Migration, UI ve /analyze-frame should_mute ===")

    # Eski şemalı (mute_audio sütunu olmayan) DB oluştur
    migrated_db_path = TMP_ROOT / "legacy_schema.db"
    conn = sqlite3.connect(str(migrated_db_path))
    conn.execute(
        """
        CREATE TABLE profiles (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            enabled INTEGER DEFAULT 1,
            embedding_count INTEGER DEFAULT 0,
            avatar_path TEXT,
            blocked_count INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.execute(
        "INSERT INTO profiles (id, name, enabled, embedding_count) VALUES ('ali', 'Ali', 1, 3);"
    )
    conn.commit()
    conn.close()

    db = DatabaseManager(db_path=migrated_db_path)
    ali = db.get_profile("ali")
    check(
        "Otomatik migration sonrası mute_audio=False varsayılanı okunur",
        ali is not None and ali["mute_audio"] is False,
        str(ali),
    )

    rng = np.random.default_rng(99)
    config.ensure_profile_directories("ali")
    mat_ali = np.vstack([unit(rng.standard_normal(512)) for _ in range(3)]).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path("ali")), mat_ali)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    api = FakeApiServer()
    window = ControlWindow(database=db, face_engine=engine, api_server=api)
    window._refresh_timer.stop()  # noqa: SLF001
    window.show()
    QTest.qWaitForWindowExposed(window)

    card = window._cards["ali"]  # noqa: SLF001
    check("Ana anahtar açıkken mute_switch aktif", card.mute_switch.isEnabled() and not card.mute_switch.isChecked())

    # Sesi Engelle anahtarını aç -> DB'ye anında kaydedilmeli
    QTest.mouseClick(card.mute_switch, Qt.LeftButton, Qt.NoModifier, card.mute_switch.rect().center())
    QTest.qWait(220)
    check(
        "mute_switch açıldığında DB mute_audio=True kaydedilir",
        db.get_profile("ali")["mute_audio"] is True,
        str(db.get_profile("ali")),
    )

    # /analyze-frame testi (gerçek JPEG base64 + sahte analyze_image yanıtı)
    app_api = create_api_app(db, engine, ImageFetcher(), api.auto_collector)
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}
    ok_enc, buf = cv2.imencode(".jpg", np.zeros((100, 100, 3), dtype=np.uint8))
    assert ok_enc
    b64_frame = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    # 1) Eşleşme var ve ali mute_audio=True -> should_mute=True
    engine.analyze_image = lambda _img, threshold=0.45: {  # type: ignore[method-assign]
        "match": True,
        "score": 0.82,
        "face_count": 1,
        "profile_id": "ali",
        "profile_ids": ["ali"],
        "boxes": [[0.1, 0.1, 0.4, 0.4]],
    }
    res_mute_true = asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=b64_frame)))
    check(
        "/analyze-frame: enabled=True & mute_audio=True -> should_mute=True",
        res_mute_true.match is True and res_mute_true.should_mute is True,
        str(res_mute_true.model_dump()),
    )

    # 2) mute_switch kapatılınca -> should_mute=False
    QTest.mouseClick(card.mute_switch, Qt.LeftButton, Qt.NoModifier, card.mute_switch.rect().center())
    QTest.qWait(220)
    res_mute_false = asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=b64_frame)))
    check(
        "/analyze-frame: mute_audio=False -> should_mute=False",
        db.get_profile("ali")["mute_audio"] is False and res_mute_false.should_mute is False,
        str(res_mute_false.model_dump()),
    )

    # 3) Ana anahtar kapatılınca mute_switch devre dışı (disabled) olmalı
    QTest.mouseClick(card.switch, Qt.LeftButton, Qt.NoModifier, card.switch.rect().center())
    QTest.qWait(220)
    check(
        "Ana anahtar kapalıyken mute_switch devre dışı (disabled)",
        (not card.switch.isChecked()) and (not card.mute_switch.isEnabled()),
    )

    # 4) Ana anahtar tekrar açılınca mute_switch aktifleşmeli
    QTest.mouseClick(card.switch, Qt.LeftButton, Qt.NoModifier, card.switch.rect().center())
    QTest.qWait(220)
    check(
        "Ana anahtar açıldığında mute_switch yeniden aktif",
        card.switch.isChecked() and card.mute_switch.isEnabled(),
    )

    window.shutdown_resources()
    window.close()


# ======================================================================
# 3) Eklenti (manifest.json, JS, CSS) Sözdizimi ve Davranış Testleri
# ======================================================================


def test_extension_files(app: QApplication) -> None:
    print("\n=== 3) Eklenti (manifest.json, JS, CSS) Sözdizimi ve Davranış ===")
    ext_dir = ROOT / "extension"
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    check(
        "manifest.json geçerli ve 'tabs' izni var",
        manifest.get("manifest_version") == 3 and "tabs" in manifest.get("permissions", []),
        str(manifest.get("permissions")),
    )

    bg_src = (ext_dir / "background.js").read_text(encoding="utf-8")
    ct_src = (ext_dir / "content.js").read_text(encoding="utf-8")
    css_src = (ext_dir / "styles.css").read_text(encoding="utf-8")

    check(
        "content.js içinde video.muted veya .volume yok",
        (".muted" not in ct_src) and (".volume" not in ct_src),
    )

    # Chromium V8 + Blink CSSOM ile gerçek sözdizimi ve davranış doğrulaması
    page = QWebEnginePage()
    outcome: dict[str, object] = {}

    js_harness = f"""
    window.__v22Res = null;
    (async () => {{
        try {{
            new Function({json.dumps(bg_src)});
            new Function({json.dumps(ct_src)});

            const sheet = new CSSStyleSheet();
            sheet.replaceSync({json.dumps(css_src)});
            const rulesText = Array.from(sheet.cssRules).map(r => r.cssText).join("\\n");
            const hasTransition = rulesText.includes("55ms") && rulesText.includes("linear");

            // TabAudioController davranış testi (6 kare histerezis + user mute koruması)
            const tabsState = {{
                10: {{ id: 10, active: true, mutedInfo: {{ muted: false, reason: "none" }} }},
                20: {{ id: 20, active: true, mutedInfo: {{ muted: true, reason: "user" }} }},
            }};
            const chromeMock = {{
                runtime: {{
                    id: "blurguard-ext-id",
                    lastError: null,
                    onMessage: {{ addListener: () => {{}} }},
                }},
                storage: {{ local: {{ set: (_v, cb) => cb && cb() }} }},
                tabs: {{
                    get: (id, cb) => cb(tabsState[id] ? JSON.parse(JSON.stringify(tabsState[id])) : null),
                    update: (id, props, cb) => {{
                        if (tabsState[id]) {{
                            tabsState[id].mutedInfo = {{
                                muted: Boolean(props.muted),
                                reason: props.muted ? "extension" : "none",
                                extensionId: props.muted ? "blurguard-ext-id" : undefined,
                            }};
                        }}
                        cb && cb(tabsState[id]);
                    }},
                    query: (_q, cb) => cb(Object.values(tabsState).filter(t => t.mutedInfo.muted)),
                    onUpdated: {{ addListener: () => {{}} }},
                    onRemoved: {{ addListener: () => {{}} }},
                }},
            }};

            const bgFactory = new Function("chrome", bg_src_val + "\\nreturn {{ tabAudioController }};");
            const {{ tabAudioController }} = bgFactory(chromeMock);

            // Sekme 10: should_mute=true -> sustur
            await tabAudioController.onFrameAnalyzed(10, {{ offline: false, should_mute: true }});
            const mutedAfterHit = tabsState[10].mutedInfo.muted === true;

            // Sekme 10: 5 temiz kare -> hâlâ susturulmuş kalmalı (histerezis = 6)
            for (let i = 0; i < 5; i += 1) {{
                await tabAudioController.onFrameAnalyzed(10, {{ offline: false, should_mute: false }});
            }}
            const stillMutedAt5 = tabsState[10].mutedInfo.muted === true;

            // Sekme 10: 6. temiz kare -> sesi geri aç
            await tabAudioController.onFrameAnalyzed(10, {{ offline: false, should_mute: false }});
            const unmutedAt6 = tabsState[10].mutedInfo.muted === false;

            // Sekme 20: kullanıcı elle susturmuş -> 6 temiz kare ve resetTabMute sonrası bile açılmamalı
            await tabAudioController.onFrameAnalyzed(20, {{ offline: false, should_mute: true }});
            for (let i = 0; i < 6; i += 1) {{
                await tabAudioController.onFrameAnalyzed(20, {{ offline: false, should_mute: false }});
            }}
            await tabAudioController.resetTabMute(20);
            const userMutePreserved = tabsState[20].mutedInfo.muted === true;

            window.__v22Res = JSON.stringify({{
                ok: true,
                cssRules: sheet.cssRules.length,
                hasTransition,
                mutedAfterHit,
                stillMutedAt5,
                unmutedAt6,
                userMutePreserved,
            }});
        }} catch (err) {{
            window.__v22Res = JSON.stringify({{ ok: false, error: String(err) }});
        }}
    }})();
    """.replace("bg_src_val", json.dumps(bg_src))

    poll_timer = QTimer()

    def handle_poll(raw_val: object) -> None:
        if isinstance(raw_val, str) and raw_val.startswith("{"):
            try:
                outcome["res"] = json.loads(raw_val)
            except Exception as exc:
                outcome["res"] = {"ok": False, "error": str(exc)}
            poll_timer.stop()
            app.quit()

    def poll_result() -> None:
        page.runJavaScript("window.__v22Res || ''", handle_poll)

    poll_timer.setInterval(50)
    poll_timer.timeout.connect(poll_result)

    def on_loaded(_ok: bool) -> None:
        page.runJavaScript(js_harness)
        poll_timer.start()

    page.loadFinished.connect(on_loaded)
    page.setHtml("<html><body></body></html>")
    QTimer.singleShot(8000, app.quit)
    app.exec()
    poll_timer.stop()

    res = outcome.get("res")
    if isinstance(res, dict) and res.get("ok"):
        check("JS (background.js + content.js) V8 sözdizimi hatasız", True)
        check(
            "CSS (styles.css) Blink parse ve 55ms linear transition",
            bool(res.get("hasTransition")) and int(res.get("cssRules", 0)) >= 3,
            str(res),
        )
        check(
            "TabAudioController: 6 kare histerezis + kullanıcı susturma koruması",
            bool(
                res.get("mutedAfterHit")
                and res.get("stillMutedAt5")
                and res.get("unmutedAt6")
                and res.get("userMutePreserved")
            ),
            str(res),
        )
    else:
        check("Chromium V8 + Blink eklenti doğrulaması", False, str(outcome))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_face_engine_optimizations_and_filters()
        test_mute_audio_migration_ui_and_api(app)
        test_extension_files(app)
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
