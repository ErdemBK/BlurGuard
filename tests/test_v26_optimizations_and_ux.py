"""
BlurGuard v2.6 - Video/Batch/Scroll Optimizasyonları ve UX İyileştirmeleri Doğrulama Testleri.

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; $env:NO_ALBUMENTATIONS_UPDATE='1'; .\\.venv\\Scripts\\python.exe -u tests\\test_v26_optimizations_and_ux.py
"""

import asyncio
import base64
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu --single-process")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_v26_test_"))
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
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWebEngineCore import QWebEnginePage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from core.api_server import (  # noqa: E402
    AnalyzeBatchRequest,
    AnalyzeFrameRequest,
    BatchItem,
    create_api_app,
)
from core.auto_collector import SafeAutoCollector  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine, expand_and_clamp_boxes  # noqa: E402
from core.image_fetcher import ImageFetcher  # noqa: E402
from core.trainer import FaceTrainer  # noqa: E402
from core.video_tracker import VideoTrackerRegistry  # noqa: E402
import ui.control_window as cw_mod  # noqa: E402
from ui.control_window import (  # noqa: E402
    AddMediaDialog,
    AddProfileDialog,
    ControlWindow,
    SkippedPhotosDialog,
    SuspiciousFaceDialog,
    TwoPhotoMismatchDialog,
)
from ui.i18n import TRANSLATIONS, i18n  # noqa: E402
from ui.theme import DARK_PALETTE, LIGHT_PALETTE  # noqa: E402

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


def make_test_jpg(path: Path, color: tuple[int, int, int] = (60, 120, 180)) -> None:
    rng = np.random.default_rng(sum(color))
    img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(img[:, :, 0] // 2 + color[0] // 2, 0, 255)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def make_b64_frame(w: int = 320, h: int = 180) -> str:
    img = np.full((h, w, 3), (40, 80, 120), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ======================================================================
# 1) Global Pause (database, /status, /analyze-batch, /analyze-frame, UI)
# ======================================================================


def test_global_pause_and_header_pill(app: QApplication) -> None:
    print("\n=== 1) Global Pause (DB, API, ControlWindow StatusPillButton) ===")
    rng = np.random.default_rng(11)
    db = DatabaseManager(db_path=TMP_ROOT / "pause_test.db")
    prof = db.create_profile(name="Ada", enabled=True)
    pid = prof["id"]
    vec = unit(rng.standard_normal(512))
    mat = np.vstack([vector_with_cos(vec, 0.99, rng) for _ in range(3)]).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(pid)), mat)
    db.update_profile(pid, embedding_count=3)
    db.sync_global_enabled_from_profiles()

    check("Varsayılan global_paused == False", not db.is_global_paused())
    rev0 = db.get_state_revision()
    db.set_global_paused(True)
    rev1 = db.get_state_revision()
    check(
        "set_global_paused(True) revision artırır ve profil anahtarını korur",
        db.is_global_paused() and rev1 > rev0 and db.get_profile(pid)["enabled"] is True,
    )

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [40, 40, 120, 120], "det_score": 0.92, "embedding": vec, "kps": None}
    ]
    fetcher = ImageFetcher()
    app_api = create_api_app(db, engine, fetcher, SafeAutoCollector(auto_dir=TMP_ROOT / "ac_pause"))
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}

    st_paused = asyncio.run(routes["/status"]())
    batch_paused = asyncio.run(
        routes["/analyze-batch"](AnalyzeBatchRequest(items=[BatchItem(id="1", source=make_b64_frame())]))
    )
    frame_paused = asyncio.run(
        routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=make_b64_frame(), stream_id="s1"))
    )
    check(
        "/status global_paused iken enabled=False ve paused=True döner",
        (not st_paused.enabled) and st_paused.paused is True,
        str(st_paused.model_dump()),
    )
    check(
        "global_paused iken /analyze-batch ve /analyze-frame temiz (match=False) döner",
        (not batch_paused.results["1"].match) and (not frame_paused.match),
    )

    db.set_global_paused(False)
    st_active = asyncio.run(routes["/status"]())
    check(
        "global_paused=False sonrası /status enabled=True, paused=False döner",
        st_active.enabled is True and st_active.paused is False,
    )

    class FakeApi:
        auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "ac_pause_ui")
        is_running = True

        def stop(self, timeout: float = 5.0) -> None:
            pass

    window = ControlWindow(database=db, face_engine=engine, api_server=FakeApi(), enable_tray=True)
    window.show()
    QTest.qWaitForWindowExposed(window)
    window._refresh_timer.stop()  # noqa: SLF001
    i18n.set_language("tr")
    window.retranslate_ui()
    check(
        "Başlangıç durum rozeti ve Duraklat butonu TR: Aktif · 1 kişi / Duraklat + vektörel ikon",
        window._lbl_protection_value.text() == "Aktif · 1 kişi"  # noqa: SLF001
        and window.pause_resume_button.text() == "Duraklat"
        and (not window.pause_resume_button.icon().isNull())
        and window.pause_resume_button.isEnabled(),
    )

    # Duraklat butonu tıklaması -> Duraklat
    window.pause_resume_button.click()
    check(
        "Tek tıkla Global Pause TR: Rozet='Duraklatıldı', Buton='Devam Et', Tepsi='Korumayı Devam Et'",
        db.is_global_paused()
        and window._lbl_protection_value.text() == "Duraklatıldı"  # noqa: SLF001
        and window.pause_resume_button.text() == "Devam Et"
        and (not window.pause_resume_button.icon().isNull())
        and window.pause_resume_button.property("paused") == "true"
        and window._tray_action_pause.text() == "Korumayı Devam Et",  # noqa: SLF001
    )

    window.set_language("en")
    window.set_theme("light")
    check(
        "Global Pause EN + Light tema: Rozet='Paused', Buton='Resume', Tepsi EN menü",
        window._lbl_protection_value.text() == "Paused"  # noqa: SLF001
        and window.pause_resume_button.text() == "Resume"
        and (not window.pause_resume_button.icon().isNull())
        and window._tray_action_show.text() == "Show BlurGuard"  # noqa: SLF001
        and window._tray_action_pause.text() == "Resume Protection"  # noqa: SLF001
        and window._tray_action_quit.text() == "Quit Completely"  # noqa: SLF001
        and LIGHT_PALETTE.bg in window.styleSheet(),
    )

    # Tekrar tıkla -> Devam et
    window.pause_resume_button.click()
    check(
        "Tekrar tıklamada koruma devam eder (Active · 1 person / Pause)",
        (not db.is_global_paused())
        and window._lbl_protection_value.text() == "Active · 1 person"  # noqa: SLF001
        and window.pause_resume_button.text() == "Pause"
        and (not window.pause_resume_button.icon().isNull())
        and window._tray_action_pause.text() == "Pause Protection",  # noqa: SLF001
    )

    # Video rehber metni TR/EN kontrolü ve make_pause_icon/make_play_icon optik dikey hizalama kontrolü
    from ui.i18n import TRANSLATIONS

    check(
        "TR/EN video rehber metinleri AddProfileDialog ve AddMediaDialog içinde netleştirildi",
        "İsteğe bağlı olarak yalnızca bu kişinin göründüğü birkaç kısa video da ekleyebilirsiniz."
        in TRANSLATIONS["tr"]["add_dialog.guide"]
        and "İsteğe bağlı olarak yalnızca bu kişinin göründüğü birkaç kısa video da ekleyebilirsiniz."
        in TRANSLATIONS["tr"]["media_dialog.guide"]
        and "Optionally, you can also add a few short videos featuring only this person."
        in TRANSLATIONS["en"]["add_dialog.guide"]
        and "Optionally, you can also add a few short videos featuring only this person."
        in TRANSLATIONS["en"]["media_dialog.guide"],
    )

    from ui.theme import make_pause_icon, make_play_icon

    def _icon_y_centroid(icon_obj, icon_size: int = 12) -> float:
        img = icon_obj.pixmap(icon_size, icon_size).toImage()
        ys = [
            y
            for y in range(img.height())
            for x in range(img.width())
            if img.pixelColor(x, y).alpha() > 0
        ]
        return sum(ys) / len(ys) if ys else 0.0

    pause_cy = _icon_y_centroid(make_pause_icon("#ffffff", 12), 12)
    play_cy = _icon_y_centroid(make_play_icon("#ffffff", 12), 12)
    check(
        "Pause ve Play ikonları ~1.5 px aşağı optik merkezli (centroid Y > 6.0 ve taşma yok)",
        pause_cy > 6.0 and play_cy > 6.0,
        f"pause_cy={pause_cy:.2f}, play_cy={play_cy:.2f}",
    )

    # Tepsiye gizleme -> pencere gizlenir, ilk bildirim 1 kez tetiklenir, timer durur
    notices: list[tuple[str, str]] = []
    window._tray_icon.showMessage = lambda title, body, *_a: notices.append((title, body))  # type: ignore[method-assign]  # noqa: SLF001
    window._refresh_timer.start()  # noqa: SLF001
    window.close()
    QApplication.processEvents()
    check(
        "X kapatma butonu tepsiye gizler, timer'ı durdurur ve ilk bildirimi gösterir",
        (not window.isVisible())
        and (not window._refresh_timer.isActive())  # noqa: SLF001
        and (not window._shutting_down)  # noqa: SLF001
        and len(notices) == 1,
        f"visible={window.isVisible()}, timer={window._refresh_timer.isActive()}, notices={len(notices)}",  # noqa: SLF001
    )

    # Tepsiden geri yükleme -> pencere görünür olur ve timer anında yeniden başlar
    window.restore_from_tray()
    QApplication.processEvents()
    check(
        "Tepsiden geri yükleme pencereyi gösterir ve UI timer'ını anında yeniden başlatır",
        window.isVisible() and window._refresh_timer.isActive(),  # noqa: SLF001
    )

    # Tüm profiller kapatıldığında (Pasif) Duraklat butonu devre dışı olmalı
    window._cards[pid].switch.click()  # noqa: SLF001
    QTest.qWait(150)
    check(
        "Hiçbir profil aktif değilken (Inactive) Duraklat butonu devre dışı kalır",
        window._lbl_protection_value.text() == "Inactive"  # noqa: SLF001
        and (not window.pause_resume_button.isEnabled())
        and (not window._tray_action_pause.isEnabled()),  # noqa: SLF001
    )

    window.shutdown_resources()
    window.close()
    db.close()


# ======================================================================
# 2) Video Yatay %35 Payı, CUDA Arena Ayarı, buffalo_l & Paralel İndirme
# ======================================================================


def test_video_padding_cuda_and_parallel_fetch() -> None:
    print("\n=== 2) Video %35 Yatay Pay, CUDA Arena Ayarı, buffalo_l & Paralel İndirme ===")
    check("DEFAULT_MODEL_NAME == 'buffalo_l' korundu", config.DEFAULT_MODEL_NAME == "buffalo_l")

    fe_src = (ROOT / "core" / "face_engine.py").read_text(encoding="utf-8")
    check(
        "CUDAExecutionProvider arena_extend_strategy='kSameAsRequested' mevcut",
        '"arena_extend_strategy": "kSameAsRequested"' in fe_src,
    )

    # is_video=False (%30) vs is_video=True (%35 yatay, %30 üst, %15 alt)
    static_box = expand_and_clamp_boxes([[200, 200, 300, 300]], [], 1000, 1000, is_video=False)
    video_box = expand_and_clamp_boxes([[200, 200, 300, 300]], [], 1000, 1000, is_video=True)
    check(
        "is_video=False (%30/%30/%15) vs is_video=True (sol/sağ %35, üst %30, alt %15)",
        static_box == [[0.17, 0.17, 0.33, 0.315]] and video_box == [[0.165, 0.17, 0.335, 0.315]],
        f"static={static_box}, video={video_box}",
    )

    # Komşu yüz koruması is_video=True iken de çalışmalı
    video_clamped = expand_and_clamp_boxes([[200, 200, 300, 300]], [[310, 200, 410, 300]], 1000, 1000, is_video=True)
    check(
        "is_video=True iken sağ komşu yüze (x=0.310) taşma olmaz",
        len(video_clamped) == 1 and video_clamped[0][2] <= 0.3101 and video_clamped[0][0] == 0.165,
        str(video_clamped),
    )

    # /analyze-frame üzerinden VideoTrackerRegistry is_video=True doğrulaması
    rng = np.random.default_rng(22)
    db = DatabaseManager(db_path=TMP_ROOT / "vid_pad.db")
    prof = db.create_profile(name="VidPad", enabled=True)
    vec = unit(rng.standard_normal(512))
    np.save(
        str(config.get_profile_embeddings_path(prof["id"])),
        np.vstack([vector_with_cos(vec, 0.99, rng) for _ in range(3)]).astype(np.float32),
    )
    db.update_profile(prof["id"], embedding_count=3)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [200, 200, 300, 300], "det_score": 0.92, "embedding": vec, "kps": None}
    ]
    tracker = VideoTrackerRegistry()
    frame_sq = np.full((1000, 1000, 3), 50, dtype=np.uint8)
    # Kutu uzun kenar 960 sınırı nedeniyle 960x960 içinde değil, doğrudan tracker.update ile test edelim:
    tr_res = tracker.update("stream_pad", frame_sq, engine.extract_faces(frame_sq), engine, threshold=0.45)
    check(
        "VideoTrackerRegistry.update is_video=True (%35 yatay pay) uygular",
        tr_res["match"] is True and tr_res["boxes"] == [[0.165, 0.17, 0.335, 0.315]],
        str(tr_res["boxes"]),
    )

    # Paralel HTTP indirme + ThreadPoolExecutor(max_workers=6) decode testi
    img_sample = np.full((120, 160, 3), (80, 110, 140), dtype=np.uint8)
    ok_jpg, jpg_buf = cv2.imencode(".jpg", img_sample)
    assert ok_jpg
    jpg_bytes = jpg_buf.tobytes()

    class SlowImageHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            time.sleep(0.18)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg_bytes)))
            self.end_headers()
            self.wfile.write(jpg_bytes)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowImageHandler)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    port = server.server_address[1]

    fetcher = ImageFetcher(decode_workers=6)
    items = {f"k{i}": f"http://127.0.0.1:{port}/img_{i}.jpg" for i in range(6)}
    t0 = time.perf_counter()
    fetched = asyncio.run(fetcher.fetch_batch_media(items))
    elapsed = time.perf_counter() - t0
    asyncio.run(fetcher.close())
    server.shutdown()
    server.server_close()

    check(
        "6 gecikmeli HTTP görseli paralel indirildi ve ThreadPoolExecutor ile çözüldü (< 0.65s)",
        len(fetched) == 6 and all(v is not None and len(v.frames) == 1 for v in fetched.values()) and elapsed < 0.65,
        f"elapsed={elapsed:.3f}s",
    )
    db.close()


# ======================================================================
# 3) SkippedPhotosDialog, Çoğunluk Kümesi (>=0.22), 2-Foto Onayı & Kayıtlı Silme
# ======================================================================


def test_photo_precheck_clustering_and_saved_delete(app: QApplication) -> None:
    print("\n=== 3) Atlanan Fotoğraflar, Çoğunluk Kümesi, 2-Foto Onayı & Kayıtlı Silme ===")
    rng = np.random.default_rng(303)
    db = DatabaseManager(db_path=TMP_ROOT / "ux_test.db")

    v_main = unit(rng.standard_normal(512))
    v_main_2 = vector_with_cos(v_main, 0.72, rng)
    v_main_3 = vector_with_cos(v_main, 0.68, rng)
    v_other = vector_with_cos(v_main, 0.08, rng)

    src_dir = TMP_ROOT / "precheck_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    p_noface = src_dir / "noface.jpg"
    p_multi = src_dir / "multi.jpg"
    p_blurry = src_dir / "blurry.jpg"
    p_g1 = src_dir / "good1.jpg"
    p_g2 = src_dir / "good2.jpg"
    p_g3 = src_dir / "good3.jpg"
    p_other = src_dir / "stranger.jpg"
    for p in (p_noface, p_multi, p_blurry, p_g1, p_g2, p_g3, p_other):
        make_test_jpg(p, (50 + len(p.name) * 7, 100, 150))

    img_meta: dict[int, tuple[str, np.ndarray]] = {}

    def fake_read(path: Path):
        if path.name == "noface.jpg":
            return np.zeros((240, 320, 3), dtype=np.uint8)
        if path.name == "blurry.jpg":
            return np.full((240, 320, 3), 128, dtype=np.uint8)
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        emb_map = {
            "good1.jpg": v_main,
            "good2.jpg": v_main_2,
            "good3.jpg": v_main_3,
            "stranger.jpg": v_other,
        }
        img_meta[id(img)] = (path.name, emb_map.get(path.name, v_main))
        return img

    def fake_extract(img: np.ndarray):
        if float(np.mean(img)) < 5.0:
            return []
        fname, emb = img_meta.get(id(img), ("good1.jpg", v_main))
        if fname == "multi.jpg":
            return [
                {"bbox": [20, 20, 90, 90], "det_score": 0.91, "embedding": emb, "kps": None},
                {"bbox": [120, 20, 190, 90], "det_score": 0.90, "embedding": emb, "kps": None},
            ]
        return [{"bbox": [40, 40, 180, 180], "det_score": 0.92, "embedding": emb, "kps": None}]

    engine = FaceEngine(database=db)
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    trainer = FaceTrainer(face_engine=engine, database=db)
    with patch.object(FaceTrainer, "_read_image_safe", staticmethod(fake_read)), patch.object(
        engine, "extract_faces", side_effect=fake_extract
    ):
        insp_3plus = trainer.inspect_candidate_photos(
            [p_noface, p_multi, p_blurry, p_g1, p_g2, p_g3, p_other],
            mode="new_profile",
        )
        insp_2photo = trainer.inspect_candidate_photos([p_g1, p_other], mode="new_profile")

    skipped_reasons = {Path(x["path"]).name: x["reason"] for x in insp_3plus["skipped_items"]}
    susp_names = [Path(x["path"]).name for x in insp_3plus["suspicious_items"]]
    check(
        "inspect_candidate_photos 3 atlananı doğru sebeplerle ayırır",
        skipped_reasons == {"noface.jpg": "no_face", "multi.jpg": "multi_face", "blurry.jpg": "blurry"},
        str(skipped_reasons),
    )
    check(
        "3+ fotoğrafta >= 0.22 çoğunluk kümesi dışındaki 'stranger.jpg' yakalanır",
        susp_names == ["stranger.jpg"] and len(insp_3plus["valid_paths"]) == 4,
        str(susp_names),
    )
    check(
        "2 fotoğrafta benzerlik < 0.22 ise two_photo_mismatch tetiklenir",
        insp_2photo["two_photo_mismatch"] is not None
        and [Path(p).name for p in insp_2photo["two_photo_mismatch"]["paths"]] == ["good1.jpg", "stranger.jpg"],
        str(insp_2photo["two_photo_mismatch"]),
    )

    # SkippedPhotosDialog & TwoPhotoMismatchDialog TR/EN + Dark/Light kontrolü
    i18n.set_language("tr")
    sk_dlg = SkippedPhotosDialog(insp_3plus["skipped_items"], theme_name="dark")
    check(
        "SkippedPhotosDialog TR + Dark: tek devam butonu ve 3 sebep etiketi",
        sk_dlg.windowTitle() == "Atlanan Fotoğraflar"
        and sk_dlg.continue_button.text() == "Tamam, Geçerli Fotoğraflarla Devam Et"
        and DARK_PALETTE.bg in sk_dlg.styleSheet(),
    )
    sk_dlg.close()

    i18n.set_language("en")
    two_dlg = TwoPhotoMismatchDialog(p_g1, p_other, theme_name="light")
    check(
        "TwoPhotoMismatchDialog EN + Light: yan yana 2 önizleme ve iki buton",
        two_dlg.windowTitle() == "Different People?"
        and len(two_dlg.preview_labels) == 2
        and all(not lbl.pixmap().isNull() for lbl in two_dlg.preview_labels)
        and two_dlg.accept_button.text() == "Yes, Add Both"
        and LIGHT_PALETTE.bg in two_dlg.styleSheet(),
    )
    two_dlg.close()
    i18n.set_language("tr")

    # AddProfileDialog uçtan uca akış (SkippedPhotosDialog + SuspiciousFaceDialog'da Atla -> 3 foto ile profil oluştur)
    add_dlg = AddProfileDialog(face_engine=engine, database=db, theme_name="dark")
    add_dlg._input_name.setText("Deniz")  # noqa: SLF001
    add_dlg._selected_photos = [str(p) for p in (p_noface, p_g1, p_g2, p_g3, p_other)]  # noqa: SLF001

    skipped_seen: list[int] = []
    susp_seen: list[str] = []

    class MockSkipped:
        def __init__(self, skipped_items, theme_name="dark", parent=None):
            skipped_seen.append(len(skipped_items))

        def exec(self):
            return QDialog.Accepted

    class MockSuspicious:
        def __init__(self, profile_name, image_path, index=1, total=1, theme_name="dark", custom_message=None, parent=None):
            susp_seen.append(Path(image_path).name)

        def exec(self):
            return QDialog.Rejected

    with patch.object(cw_mod, "SkippedPhotosDialog", MockSkipped), patch.object(
        cw_mod, "SuspiciousFaceDialog", MockSuspicious
    ), patch.object(FaceTrainer, "_read_image_safe", staticmethod(fake_read)), patch.object(
        engine, "extract_faces", side_effect=fake_extract
    ):
        add_dlg._on_save_clicked()  # noqa: SLF001
        if add_dlg._check_worker is not None:  # noqa: SLF001
            add_dlg._check_worker.wait(10000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(30)
        if add_dlg._worker is not None:  # noqa: SLF001
            add_dlg._worker.wait(15000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(50)

    created_pid = add_dlg.created_result.profile_id if add_dlg.created_result else None
    anchor_files = sorted(p.name for p in config.get_profile_anchor_dir(created_pid).iterdir()) if created_pid else []
    check(
        "AddProfileDialog atlananları gösterdi, şüpheliyi atladı ve 3 geçerli fotoğraf ile profili eğitti",
        add_dlg.created_result is not None
        and add_dlg.created_result.success
        and skipped_seen == [1]
        and susp_seen == ["stranger.jpg"]
        and anchor_files == ["good1.jpg", "good2.jpg", "good3.jpg"],
        f"skipped={skipped_seen}, susp={susp_seen}, anchor={anchor_files}",
    )
    add_dlg.close()

    # AddMediaDialog Kayıtlı Fotoğraflar sekmesi + tek tıkla silme + son foto koruma
    media_dlg = AddMediaDialog(
        profile_id=created_pid,
        profile_name="Deniz",
        face_engine=engine,
        database=db,
        theme_name="dark",
    )
    check(
        "AddMediaDialog Kayıtlı Fotoğraflar sekmesi 3 küçük resim (84x84 kart) listeler",
        media_dlg._btn_tab_saved.text() == "Kayıtlı Fotoğraflar (3)"  # noqa: SLF001
        and len(media_dlg._saved_tiles) == 3,  # noqa: SLF001
    )

    rev_before_del = db.get_state_revision()
    db.set_cached_result("stale_after_del", True, 0.85)
    with patch.object(FaceTrainer, "_read_image_safe", staticmethod(fake_read)), patch.object(
        engine, "extract_faces", side_effect=fake_extract
    ):
        # 3 -> 2
        media_dlg._on_delete_saved_photo_clicked(media_dlg._saved_tiles[0].photo_path)  # noqa: SLF001
        if media_dlg._delete_worker is not None:  # noqa: SLF001
            media_dlg._delete_worker.wait(10000)  # noqa: SLF001
        QApplication.processEvents()
        # 2 -> 1
        media_dlg._on_delete_saved_photo_clicked(media_dlg._saved_tiles[0].photo_path)  # noqa: SLF001
        if media_dlg._delete_worker is not None:  # noqa: SLF001
            media_dlg._delete_worker.wait(10000)  # noqa: SLF001
        QApplication.processEvents()

    remaining = list(config.get_profile_anchor_dir(created_pid).iterdir())
    check(
        "Kayıtlı foto silme diskten sildi, yeniden eğitti, revision artırdı ve önbelleği temizledi",
        len(remaining) == 1
        and media_dlg.photos_modified is True
        and media_dlg._btn_tab_saved.text() == "Kayıtlı Fotoğraflar (1)"  # noqa: SLF001
        and db.get_state_revision() > rev_before_del
        and db.get_cache_count() == 0,
        f"remaining={[p.name for p in remaining]}",
    )

    # Son fotoğraf silinmeye çalışıldığında uyarı çıkmalı ve dosya korunmalı
    warn_calls: list[str] = []
    with patch.object(
        cw_mod.QMessageBox,
        "warning",
        staticmethod(lambda _p, title, _body: warn_calls.append(title)),
    ):
        media_dlg._on_delete_saved_photo_clicked(media_dlg._saved_tiles[0].photo_path)  # noqa: SLF001

    check(
        "Son fotoğraf silinmeye çalışıldığında uyarı gösterilir ve dosya korunur",
        warn_calls == ["Son Fotoğraf Silinemez"]
        and len(list(config.get_profile_anchor_dir(created_pid).iterdir())) == 1,
        str(warn_calls),
    )

    check("i18n TR ve EN anahtarları birebir eşit", set(TRANSLATIONS["tr"].keys()) == set(TRANSLATIONS["en"].keys()))
    media_dlg.close()
    db.close()


# ======================================================================
# 4) extension/content.js & extension/styles.css Chromium V8 Testleri
# ======================================================================


def test_extension_v26_optimizations(app: QApplication) -> None:
    print("\n=== 4) extension/content.js & styles.css Chromium V8 Doğrulaması ===")
    ct_src = (ROOT / "extension" / "content.js").read_text(encoding="utf-8")
    css_src = (ROOT / "extension" / "styles.css").read_text(encoding="utf-8")

    check(
        "styles.css transition 55ms ve blurguard-img-box/blurguard-syncing transition: none",
        "left 55ms linear" in css_src
        and ".blurguard-face-blur-box.blurguard-img-box" in css_src
        and "transition: none !important" in css_src,
    )

    page = QWebEnginePage()
    outcome: dict[str, object] = {}

    js_harness = f"""
    window.__v26Res = null;
    (async () => {{
        try {{
            new Function({json.dumps(ct_src)});
            const instrumented = {json.dumps(ct_src)}.replace(
                "void bootstrap();",
                "messenger._sendOnce = async () => ({{ ok: true, canRetry: false, data: {{ online: true, enabled: true, model_ready: true, embedding_count: 3, state_revision: 1, session_id: 's1' }} }}); window.__v26 = {{ overlayManager, stateCoordinator, imageController, videoScanner }}; void bootstrap();"
            );
            Object.defineProperty(window, "innerWidth", {{ value: 1200, configurable: true }});
            Object.defineProperty(window, "innerHeight", {{ value: 800, configurable: true }});

            let fakeVis = "visible";
            Object.defineProperty(document, "visibilityState", {{
                configurable: true,
                get: () => fakeVis,
            }});

            new Function(instrumented)();
            const {{ overlayManager, stateCoordinator, imageController, videoScanner }} = window.__v26;
            if (videoScanner._scanTimer !== null) {{
                window.clearTimeout(videoScanner._scanTimer);
                videoScanner._scanTimer = null;
            }}
            stateCoordinator._messenger = {{
                send: async () => ({{ offline: false, online: true, enabled: true, model_ready: true, embedding_count: 3, state_revision: 1, session_id: "s1" }})
            }};

            // 1) Yatay (1920x1080 -> 640x360) ve Dikey (1080x1920 -> 360x640) yakalama boyutu + Q=0.65
            let lastToDataUrlArgs = null;
            const origGetContext = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function (...args) {{
                const ctx = origGetContext.apply(this, args);
                if (ctx) {{
                    ctx.drawImage = () => {{}};
                }}
                return ctx;
            }};
            HTMLCanvasElement.prototype.toDataURL = function (mime, q) {{
                lastToDataUrlArgs = {{ w: this.width, h: this.height, mime, q }};
                return "data:image/jpeg;base64,AAAA";
            }};

            const vidH = {{ tagName: "VIDEO", videoWidth: 1920, videoHeight: 1080 }};
            const vidV = {{ tagName: "VIDEO", videoWidth: 1080, videoHeight: 1920 }};
            videoScanner._captureCanvasFrame(vidH);
            const capH = {{ ...lastToDataUrlArgs }};
            videoScanner._captureCanvasFrame(vidV);
            const capV = {{ ...lastToDataUrlArgs }};

            // 2) Arka plan sekme kilidi + currentTime tekrarı engeli + 200ms/150ms dinamik hız
            stateCoordinator.applyStatusSignal({{
                online: true, enabled: true, model_ready: true, embedding_count: 3, state_revision: 1, session_id: "s1"
            }});
            let sentFrames = 0;
            let nextMatch = false;
            videoScanner._messenger = {{
                send: async (payload) => {{
                    if (payload && payload.type === "ANALYZE_FRAME") {{
                        sentFrames += 1;
                        return {{ offline: false, match: nextMatch, score: nextMatch ? 0.8 : 0.1, boxes: nextMatch ? [[0.2, 0.2, 0.5, 0.5]] : [], tracks: [], should_mute: false }};
                    }}
                    return {{ offline: false, online: true, enabled: true }};
                }}
            }};

            const mockVid = document.createElement("video");
            Object.defineProperty(mockVid, "videoWidth", {{ value: 1280 }});
            Object.defineProperty(mockVid, "videoHeight", {{ value: 720 }});
            Object.defineProperty(mockVid, "readyState", {{ value: 4 }});
            Object.defineProperty(mockVid, "paused", {{ value: false }});
            Object.defineProperty(mockVid, "ended", {{ value: false }});
            let curTime = 1.0;
            Object.defineProperty(mockVid, "currentTime", {{ get: () => curTime }});
            mockVid.getBoundingClientRect = () => ({{ left: 0, top: 0, right: 640, bottom: 360, width: 640, height: 360 }});
            document.body.appendChild(mockVid);
            videoScanner.registerVideo(mockVid);
            videoScanner.setVideoVisibility(mockVid, true);

            // Hidden iken tarama yapmamalı
            fakeVis = "hidden";
            await videoScanner._tick();
            const sentWhileHidden = sentFrames;

            // Visible + ilk kare (t=1.0) gönderilmeli
            fakeVis = "visible";
            await videoScanner._tick();
            await new Promise((r) => setTimeout(r, 40));
            const sentAfterFirst = sentFrames;
            const dbgAfterFirst = {{
                lastScannedTime: videoScanner._trackedVideos.get(mockVid).lastScannedTime,
                pendingReset: videoScanner._trackedVideos.get(mockVid).pendingReset,
                inFlight: videoScanner._trackedVideos.get(mockVid).inFlight,
            }};

            // Aynı currentTime (t=1.0) tekrar gönderilmemeli
            await videoScanner._tick();
            await new Promise((r) => setTimeout(r, 40));
            const sentSameTime = sentFrames;

            // Varsayılan aralık 200ms olmalı
            const baseInterval = videoScanner._getDesiredIntervalMs();

            // Yeni kare (t=1.2) match=true -> aralık 150ms olmalı
            curTime = 1.2;
            nextMatch = true;
            await videoScanner._tick();
            await new Promise((r) => setTimeout(r, 20));
            const activeInterval = videoScanner._getDesiredIntervalMs();

            // Kadrajdan çıkış (t=1.4, match=false) -> 3000ms boyunca 150ms kalmalı, sonra 200ms'ye dönmeli
            curTime = 1.4;
            nextMatch = false;
            await videoScanner._tick();
            await new Promise((r) => setTimeout(r, 20));
            const cooldownInterval = videoScanner._getDesiredIntervalMs(Date.now() + 1000);
            const afterCooldownInterval = videoScanner._getDesiredIntervalMs(Date.now() + 3200);

            mockVid.remove();

            // 3) Viewport öncelikli küçük batch (maks 6 öğe, 40ms debounce)
            const sentBatches = [];
            stateCoordinator.applyStatusSignal({{
                online: true, enabled: true, model_ready: true, embedding_count: 3, state_revision: 1, session_id: "s1"
            }});
            imageController._messenger = {{
                send: async (payload) => {{
                    if (payload && payload.type === "ANALYZE_BATCH") {{
                        sentBatches.push(payload.items.length);
                        const res = {{}};
                        for (const it of payload.items) {{
                            res[it.id] = {{ match: false, score: 0.0, cached: false, boxes: [], failed: false }};
                        }}
                        return {{ offline: false, online: true, enabled: true, results: res }};
                    }}
                    return {{ offline: false, online: true, enabled: true }};
                }}
            }};
            for (let i = 0; i < 10; i += 1) {{
                const img = document.createElement("img");
                Object.defineProperty(img, "complete", {{ value: true }});
                Object.defineProperty(img, "naturalWidth", {{ value: 300 }});
                Object.defineProperty(img, "naturalHeight", {{ value: 300 }});
                Object.defineProperty(img, "src", {{ value: `https://example.com/p_${{i}}.jpg` }});
                const inView = i < 4;
                img.getBoundingClientRect = () => inView
                    ? ({{ left: 10, top: 10, right: 200, bottom: 200, width: 190, height: 190 }})
                    : ({{ left: 10, top: 2000, right: 200, bottom: 2200, width: 190, height: 190 }});
                document.body.appendChild(img);
                imageController.setViewportVisibility(img, inView);
                imageController.enqueueImage(img);
            }}
            await new Promise((r) => setTimeout(r, 60));
            const firstBatchSize = sentBatches[0] || 0;

            // 4) Scroll sırasında elementsFromPoint çağrılmadan sticky eleman cache'i okuma
            let efpCalls = 0;
            const headerEl = document.createElement("header");
            headerEl.style.position = "fixed";
            headerEl.style.top = "0px";
            headerEl.style.left = "0px";
            headerEl.style.width = "100%";
            headerEl.style.height = "60px";
            headerEl.getBoundingClientRect = () => ({{ left: 0, top: 0, right: 1200, bottom: 60, width: 1200, height: 60 }});
            document.body.appendChild(headerEl);
            document.elementsFromPoint = () => {{ efpCalls += 1; return [headerEl]; }};

            const boxImg = document.createElement("img");
            boxImg.getBoundingClientRect = () => ({{ left: 50, top: 40, right: 250, bottom: 240, width: 200, height: 200 }});
            document.body.appendChild(boxImg);
            overlayManager.invalidateStickyCache();
            overlayManager.setBoxes(boxImg, [[0, 0, 1, 1]]);
            const efpAfterInit = efpCalls;
            overlayManager._onScroll();
            const efpAfterScroll = efpCalls;
            const boxDiv = overlayManager._entries.get(boxImg).items.get("idx_0").div;

            window.__v26Res = JSON.stringify({{
                ok: true,
                capH,
                capV,
                sentWhileHidden,
                sentAfterFirst,
                sentSameTime,
                dbgAfterFirst,
                baseInterval,
                activeInterval,
                cooldownInterval,
                afterCooldownInterval,
                firstBatchSize,
                efpAfterInit,
                efpAfterScroll,
                hasSyncing: boxDiv.classList.contains("blurguard-syncing"),
                hasImgBox: boxDiv.classList.contains("blurguard-img-box"),
                clippedTop: parseInt(boxDiv.style.top, 10),
            }});
        }} catch (err) {{
            window.__v26Res = JSON.stringify({{ ok: false, error: String(err) }});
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

    poll_timer.setInterval(50)
    poll_timer.timeout.connect(lambda: page.runJavaScript("window.__v26Res || ''", handle_poll))
    page.loadFinished.connect(lambda _ok: (page.runJavaScript(js_harness), poll_timer.start()))
    page.setHtml("<html><body></body></html>")
    QTimer.singleShot(8000, app.quit)
    app.exec()
    poll_timer.stop()

    res = outcome.get("res")
    if not isinstance(res, dict) or not res.get("ok"):
        check("Chromium V8 extension v2.6 testi", False, str(outcome))
        return

    check(
        "Video yakalama 16:9->640x360 ve 9:16->360x640, JPEG Q=0.65",
        res["capH"] == {"w": 640, "h": 360, "mime": "image/jpeg", "q": 0.65}
        and res["capV"] == {"w": 360, "h": 640, "mime": "image/jpeg", "q": 0.65},
        f"H={res['capH']} V={res['capV']}",
    )
    check(
        "Arka plan sekmede tarama atlanır ve aynı currentTime tekrar gönderilmez",
        res["sentWhileHidden"] == 0 and res["sentAfterFirst"] == 1 and res["sentSameTime"] == 1,
        f"hidden={res['sentWhileHidden']} first={res['sentAfterFirst']} same={res['sentSameTime']}",
    )
    check(
        "Dinamik video hızı: 200ms -> eşleşmede 150ms -> 3s cooldown 150ms -> tekrar 200ms",
        res["baseInterval"] == 200
        and res["activeInterval"] == 150
        and res["cooldownInterval"] == 150
        and res["afterCooldownInterval"] == 200,
        str(res),
    )
    check(
        "Viewport öncelikli küçük paketleme (40ms içinde yalnızca 4 görünür görsel gönderildi)",
        res["firstBatchSize"] == 4,
        f"firstBatchSize={res['firstBatchSize']}",
    )
    check(
        "Scroll sırasında elementsFromPoint tekrar çağrılmaz, blurguard-syncing + blurguard-img-box aktif, top=60",
        res["efpAfterInit"] > 0
        and res["efpAfterScroll"] == res["efpAfterInit"]
        and res["hasSyncing"] is True
        and res["hasImgBox"] is True
        and res["clippedTop"] == 60,
        str(res),
    )


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_global_pause_and_header_pill(app)
        test_video_padding_cuda_and_parallel_fetch()
        test_photo_precheck_clustering_and_saved_delete(app)
        test_extension_v26_optimizations(app)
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
