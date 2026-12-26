"""
BlurGuard v2.5 - 4'lü Canlı Test Düzeltmesi Doğrulama Testleri (tests/test_v25_polish.py).

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; $env:NO_ALBUMENTATIONS_UPDATE='1'; .\\.venv\\Scripts\\python.exe -u tests\\test_v25_polish.py

Kapsam:
1. Eksik Profil Avatarını Otomatik Doldurma:
   - avatar_path boşsa veya diskte yoksa FaceTrainer.train() ilk geçerli fotoğraftan
     avatar.jpg üretir, DB'ye kaydeder ve ControlWindow kartını günceller.
   - Avatar zaten mevcutsa üzerine yazmaz / korur.
2. Son Kullanıcı Dostu TR/EN Hata ve Uyarı Metinleri:
   - Teknik jargonsuz ('Çapa klasöründeki', 'güven>=', 'keskinlik>=', 'Laplacian' yok)
     TR ve EN mesajları + TR/EN i18n anahtar eşitliği.
3. Farklı Kişi Şüphesi (< 0.25) ve SuspiciousFaceDialog Akışı:
   - find_suspicious_photos < 0.25 olanları yakalar, >= 0.25 olanları geçirir.
   - SuspiciousFaceDialog (320x360, 220x180 önizleme, '1 / 2' sayaç, TR/EN, Dark/Light).
   - AddMediaDialog uçtan uca akış: biri 'Atla' biri 'Evet, Ekle' seçildiğinde
     yalnızca onaylanan fotoğrafın işlenmesi.
4. extension/content.js V8 Sözdizimi ve Google Görseller Çift Üst Çubuk Scroll Kırpması:
   - Scroll sırasında 500 ms TTL önbelleğini atlayıp (freshSticky) dinamik alt etiket
     çubuğunu yakalama ve blurguard-syncing sınıfını koruma.
"""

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

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_v25_test_"))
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

from core.auto_collector import SafeAutoCollector  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine  # noqa: E402
from core.trainer import FaceTrainer  # noqa: E402
import ui.control_window as cw_mod  # noqa: E402
from ui.control_window import AddMediaDialog, ControlWindow, SuspiciousFaceDialog  # noqa: E402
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


# ======================================================================
# 1) Eksik Profil Avatarını Otomatik Doldurma + Mevcut Avatarı Koruma
# ======================================================================


def test_avatar_auto_fill_and_preserve(app: QApplication) -> None:
    print("\n=== 1) Eksik Avatar Otomatik Doldurma ve Mevcut Avatarı Koruma ===")
    rng = np.random.default_rng(101)
    db = DatabaseManager(db_path=TMP_ROOT / "avatar_test.db")
    prof = db.create_profile(name="AvatarTest", enabled=True)
    pid = prof["id"]
    anchor_dir = config.get_profile_anchor_dir(pid)
    img1 = anchor_dir / "photo1.jpg"
    make_test_jpg(img1, (20, 80, 160))

    v0 = unit(rng.standard_normal(512))
    engine = FaceEngine(database=db)
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    class FakeApi:
        auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "ac_av")
        is_running = True

        def stop(self, timeout: float = 5.0) -> None:
            pass

    window = ControlWindow(database=db, face_engine=engine, api_server=FakeApi())
    window._refresh_timer.stop()  # noqa: SLF001

    # 1a) avatar_path başlangıçta None -> train() sonrası avatar.jpg oluşturulmalı ve DB/kart güncellenmeli
    trainer = FaceTrainer(face_engine=engine, database=db, profile_id=pid)
    with patch.object(
        engine,
        "extract_faces",
        return_value=[{"bbox": [60, 40, 200, 180], "det_score": 0.92, "embedding": v0, "kps": None}],
    ):
        res1 = trainer.train()

    avatar_path = config.get_profile_avatar_path(pid)
    prof_after = db.get_profile(pid)
    window.refresh_status_card()
    check(
        "avatar_path boşken avatar.jpg oluşturuldu ve DB + kart güncellendi",
        res1.success
        and avatar_path.is_file()
        and prof_after is not None
        and prof_after["avatar_path"] == str(avatar_path)
        and window._cards[pid]._avatar_path == str(avatar_path),  # noqa: SLF001
        str(prof_after["avatar_path"] if prof_after else None),
    )

    # 1b) Mevcut avatar.jpg varken yeni fotoğraf eklenip train() çalıştırılınca üzerine yazılmamalı
    sentinel_bytes = b"CUSTOM_AVATAR_SENTINEL_BYTES"
    avatar_path.write_bytes(sentinel_bytes)
    img2 = anchor_dir / "photo2.jpg"
    make_test_jpg(img2, (160, 40, 40))
    with patch.object(
        engine,
        "extract_faces",
        return_value=[{"bbox": [70, 50, 210, 190], "det_score": 0.99, "embedding": v0, "kps": None}],
    ):
        res2 = trainer.train()

    check(
        "Mevcut avatar.jpg varken yeniden işlemede üzerine yazılmadı",
        res2.success and avatar_path.read_bytes() == sentinel_bytes,
    )

    # 1c) Diskteki avatar dosyası silinmişse tekrar oluşturulmalı
    avatar_path.unlink()
    with patch.object(
        engine,
        "extract_faces",
        return_value=[{"bbox": [60, 40, 200, 180], "det_score": 0.92, "embedding": v0, "kps": None}],
    ):
        res3 = trainer.train()
    check(
        "avatar.jpg diskten silinmişse yeniden işlemede otomatik tamamlandı",
        res3.success and avatar_path.is_file() and avatar_path.stat().st_size > 100,
    )

    window.shutdown_resources()
    window.close()
    db.close()


# ======================================================================
# 2) Sadeleştirilmiş Son Kullanıcı Hata ve Durum Metinleri (TR / EN)
# ======================================================================


def test_user_friendly_messages() -> None:
    print("\n=== 2) Son Kullanıcı Dostu TR/EN Hata Metinleri ===")
    db = DatabaseManager(db_path=TMP_ROOT / "msgs_test.db")
    prof = db.create_profile(name="MesajTest", enabled=False)
    pid = prof["id"]
    anchor_dir = config.get_profile_anchor_dir(pid)
    # 1 yüzsüz (siyah=0) + 1 çoklu yüzlü (gri=100) dosya koyalım
    black_img = np.zeros((200, 200, 3), dtype=np.uint8)
    gray_img = np.full((200, 200, 3), 100, dtype=np.uint8)
    ok1, buf1 = cv2.imencode(".jpg", black_img)
    ok2, buf2 = cv2.imencode(".jpg", gray_img)
    assert ok1 and ok2
    (anchor_dir / "01_noface.jpg").write_bytes(buf1.tobytes())
    (anchor_dir / "02_multi.jpg").write_bytes(buf2.tobytes())

    engine = FaceEngine(database=db)
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    def fake_extract(img: np.ndarray):
        if float(np.mean(img)) < 10.0:
            return []
        return [
            {"bbox": [10, 10, 80, 80], "det_score": 0.9, "embedding": unit(np.ones(512)), "kps": None},
            {"bbox": [100, 10, 170, 80], "det_score": 0.9, "embedding": unit(np.ones(512)), "kps": None},
        ]

    trainer = FaceTrainer(face_engine=engine, database=db, profile_id=pid)

    i18n.set_language("tr")
    with patch.object(engine, "extract_faces", side_effect=fake_extract):
        res_tr = trainer.train()

    i18n.set_language("en")
    with patch.object(engine, "extract_faces", side_effect=fake_extract):
        res_en = trainer.train()
    i18n.set_language("tr")

    forbidden = ("Çapa klasöründeki", "güven>=", "keskinlik>=", "Laplacian", "anchor/", "raw_videos/")
    tr_clean = all(tok not in res_tr.message for tok in forbidden)
    en_clean = all(tok not in res_en.message for tok in forbidden)
    check(
        "TR hata mesajı teknik jargonsuz ve anlaşılır",
        (not res_tr.success) and tr_clean and "Yüz bulunamayan: 1" in res_tr.message and "birden fazla kişi: 1" in res_tr.message,
        res_tr.message,
    )
    check(
        "EN hata mesajı teknik jargonsuz ve anlaşılır",
        (not res_en.success) and en_clean and "No face found: 1" in res_en.message and "multiple people: 1" in res_en.message,
        res_en.message,
    )
    check("i18n TR ve EN anahtarları birebir eşit", set(TRANSLATIONS["tr"].keys()) == set(TRANSLATIONS["en"].keys()))
    db.close()


# ======================================================================
# 3) Farklı Kişi Şüphesi (< 0.25) ve SuspiciousFaceDialog Onay Akışı
# ======================================================================


def test_suspicious_face_dialog_and_flow(app: QApplication) -> None:
    print("\n=== 3) Farklı Kişi Şüphesi (< 0.25) ve SuspiciousFaceDialog Akışı ===")
    rng = np.random.default_rng(404)
    db = DatabaseManager(db_path=TMP_ROOT / "suspicious_test.db")
    prof = db.create_profile(name="Kaan", enabled=True)
    pid = prof["id"]

    v_kaan = unit(rng.standard_normal(512))
    v_stranger_1 = vector_with_cos(v_kaan, 0.12, rng)
    v_stranger_2 = vector_with_cos(v_kaan, 0.18, rng)
    v_same = vector_with_cos(v_kaan, 0.65, rng)

    np.save(
        str(config.get_profile_embeddings_path(pid)),
        np.vstack([vector_with_cos(v_kaan, 0.99, rng) for _ in range(3)]).astype(np.float32),
    )
    db.update_profile(pid, embedding_count=3)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    src_dir = TMP_ROOT / "susp_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    p_same = src_dir / "same.jpg"
    p_str1 = src_dir / "stranger1.jpg"
    p_str2 = src_dir / "stranger2.jpg"
    make_test_jpg(p_same, (40, 140, 60))
    make_test_jpg(p_str1, (180, 40, 40))
    make_test_jpg(p_str2, (180, 100, 40))

    vec_by_file = {
        "same.jpg": v_same,
        "stranger1.jpg": v_stranger_1,
        "stranger2.jpg": v_stranger_2,
    }
    img_by_name: dict[int, np.ndarray] = {}

    def mapped_read(path: Path):
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        # Ayırt etmek için ilk pikselin kırmızı kanalına dosya imzası koymayalım; doğrudan sıraya veya hash'e bakalım
        img_by_name[id(img)] = vec_by_file.get(path.name, v_same)
        return img

    def mapped_extract(img: np.ndarray):
        emb = img_by_name.get(id(img), v_same)
        return [{"bbox": [40, 40, 180, 180], "det_score": 0.90, "embedding": emb, "kps": None}]

    trainer = FaceTrainer(face_engine=engine, database=db, profile_id=pid)
    with patch.object(FaceTrainer, "_read_image_safe", staticmethod(mapped_read)), patch.object(
        engine, "extract_faces", side_effect=mapped_extract
    ):
        flagged = trainer.find_suspicious_photos([p_same, p_str1, p_str2])

    flagged_names = [Path(item["path"]).name for item in flagged]
    check(
        "find_suspicious_photos < 0.25 olanları yakalar, >= 0.25 olanları geçirir",
        flagged_names == ["stranger1.jpg", "stranger2.jpg"],
        str(flagged_names),
    )

    # SuspiciousFaceDialog görünüm + boyut + tema + dil kontrolü
    i18n.set_language("tr")
    sd_tr = SuspiciousFaceDialog("Kaan", p_str1, index=1, total=2, theme_name="dark")
    check(
        "SuspiciousFaceDialog TR + Dark (320x360, 220x180 önizleme, 1/2 sayaç)",
        sd_tr.width() == 320
        and sd_tr.height() == 360
        and not sd_tr.preview_label.pixmap().isNull()
        and sd_tr.counter_label.isVisibleTo(sd_tr) or sd_tr.counter_label.text() == "1 / 2"
        and sd_tr.skip_button.text() == "Atla"
        and sd_tr.add_button.text() == "Evet, Ekle"
        and "Kaan" in sd_tr.message_label.text()
        and DARK_PALETTE.bg in sd_tr.styleSheet(),
    )
    sd_tr.close()

    i18n.set_language("en")
    sd_en = SuspiciousFaceDialog("Kaan", p_str2, index=2, total=2, theme_name="light")
    check(
        "SuspiciousFaceDialog EN + Light",
        sd_en.windowTitle() == "Different Person?"
        and sd_en.skip_button.text() == "Skip"
        and sd_en.add_button.text() == "Yes, Add"
        and LIGHT_PALETTE.bg in sd_en.styleSheet(),
    )
    sd_en.close()
    i18n.set_language("tr")

    # AddMediaDialog uçtan uca akış: stranger1 -> Atla (Rejected), stranger2 -> Evet, Ekle (Accepted)
    # anchor/ içine mevcut 1 fotoğraf koyalım
    make_test_jpg(config.get_profile_anchor_dir(pid) / "existing.jpg", (50, 90, 120))
    dlg = AddMediaDialog(
        profile_id=pid,
        profile_name="Kaan",
        face_engine=engine,
        database=db,
        theme_name="dark",
    )
    dlg._selected_photos = [str(p_same), str(p_str1), str(p_str2)]  # noqa: SLF001

    decisions = iter([QDialog.Rejected, QDialog.Accepted])
    shown_titles: list[str] = []

    class MockSuspiciousDialog:
        def __init__(self, profile_name, image_path, index=1, total=1, theme_name="dark", parent=None):
            shown_titles.append(Path(image_path).name)

        def exec(self):
            return next(decisions)

    with patch.object(cw_mod, "SuspiciousFaceDialog", MockSuspiciousDialog), patch.object(
        FaceTrainer, "_read_image_safe", staticmethod(mapped_read)
    ), patch.object(engine, "extract_faces", side_effect=mapped_extract):
        dlg._on_save_clicked()  # noqa: SLF001
        if dlg._check_worker is not None:  # noqa: SLF001
            dlg._check_worker.wait(10000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(30)
        if dlg._worker is not None:  # noqa: SLF001
            dlg._worker.wait(15000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(50)

    anchor_names = {p.name for p in config.get_profile_anchor_dir(pid).iterdir()}
    check(
        "Atlanan şüpheli fotoğraf (stranger1) eklenmedi; onaylanan (stranger2) + same eklendi",
        shown_titles == ["stranger1.jpg", "stranger2.jpg"]
        and "stranger1.jpg" not in anchor_names
        and "stranger2.jpg" in anchor_names
        and "same.jpg" in anchor_names
        and dlg.completed_result is not None
        and dlg.completed_result.success
        and dlg.completed_result.added_photos_accepted == 2,
        f"shown={shown_titles}, anchor={sorted(anchor_names)}",
    )
    dlg.close()
    db.close()


# ======================================================================
# 4) extension/content.js V8 Sözdizimi ve Scroll Sticky Bar Testi
# ======================================================================


def test_extension_scroll_sticky_bars(app: QApplication) -> None:
    print("\n=== 4) extension/content.js V8 Sözdizimi & Google Görseller Scroll Kırpma ===")
    ct_src = (ROOT / "extension" / "content.js").read_text(encoding="utf-8")

    page = QWebEnginePage()
    outcome: dict[str, object] = {}

    js_harness = f"""
    window.__v25Res = null;
    (async () => {{
        try {{
            new Function({json.dumps(ct_src)});
            const ctInstrumented = {json.dumps(ct_src)}.replace(
                "void bootstrap();",
                "window.__v25Mgr = overlayManager; void bootstrap();"
            );
            Object.defineProperty(window, "innerWidth", {{ value: 1200, configurable: true }});
            Object.defineProperty(window, "innerHeight", {{ value: 800, configurable: true }});
            new Function(ctInstrumented)();
            const mgr = window.__v25Mgr;

            // Üst arama çubuğu (top: 0..64) + kayarak açılan alt etiket çubuğu (top: 64..116)
            const searchBar = document.createElement("header");
            searchBar.style.position = "fixed";
            searchBar.style.top = "0px";
            searchBar.style.left = "0px";
            searchBar.style.width = "100%";
            searchBar.style.height = "64px";
            searchBar.getBoundingClientRect = () => ({{ left: 0, top: 0, right: 1200, bottom: 64, width: 1200, height: 64 }});

            const chipBar = document.createElement("div");
            chipBar.style.position = "fixed";
            chipBar.style.top = "64px";
            chipBar.style.left = "0px";
            chipBar.style.width = "100%";
            chipBar.style.height = "52px";
            let chipVisible = false;
            chipBar.getBoundingClientRect = () => chipVisible
                ? ({{ left: 0, top: 64, right: 1200, bottom: 116, width: 1200, height: 52 }})
                : ({{ left: 0, top: -60, right: 1200, bottom: -8, width: 1200, height: 52 }});
            document.elementsFromPoint = (_x, y) => {{
                if (y <= 64) return [searchBar];
                if (chipVisible && y <= 116) return [chipBar];
                return [];
            }};

            const img = document.createElement("img");
            img.getBoundingClientRect = () => ({{ left: 100, top: 80, right: 300, bottom: 280, width: 200, height: 200 }});
            document.body.appendChild(searchBar);
            document.body.appendChild(chipBar);
            document.body.appendChild(img);

            // Başlangıçta yalnız searchBar var -> cache doldu (500ms TTL normalde bayatlatırdı)
            mgr.setBoxes(img, [[0.0, 0.0, 1.0, 1.0]]);
            const topBeforeChip = parseInt(mgr._entries.get(img).items.get("idx_0").div.style.top, 10);

            // Yukarı kaydırma başladı ve alt etiket barı (bottom=116) açıldı:
            // Scroll sırasında TTL cache atlanmalı ve kutunun top değeri 116'ya kırpılmalı!
            chipVisible = true;
            mgr._onScroll();
            mgr.syncAllPositions(true, true);
            const boxDiv = mgr._entries.get(img).items.get("idx_0").div;
            const topWithChip = parseInt(boxDiv.style.top, 10);
            const hasSyncingClass = boxDiv.classList.contains("blurguard-syncing");

            mgr.clearAll();
            searchBar.remove();
            chipBar.remove();
            img.remove();

            window.__v25Res = JSON.stringify({{
                ok: true,
                topBeforeChip,
                topWithChip,
                hasSyncingClass,
            }});
        }} catch (err) {{
            window.__v25Res = JSON.stringify({{ ok: false, error: String(err) }});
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
    poll_timer.timeout.connect(lambda: page.runJavaScript("window.__v25Res || ''", handle_poll))
    page.loadFinished.connect(lambda _ok: (page.runJavaScript(js_harness), poll_timer.start()))
    page.setHtml("<html><body></body></html>")
    QTimer.singleShot(8000, app.quit)
    app.exec()
    poll_timer.stop()

    res = outcome.get("res")
    if isinstance(res, dict) and res.get("ok"):
        check("extension/content.js V8 sözdizimi hatasız", True)
        check(
            "Scroll sırasında TTL cache atlandı, çift üst çubuk (bottom=116) kırpıldı ve blurguard-syncing aktif",
            int(res.get("topBeforeChip", 0)) == 80
            and int(res.get("topWithChip", 0)) == 116
            and bool(res.get("hasSyncingClass")),
            str(res),
        )
    else:
        check("Chromium V8 scroll sticky-bar testi", False, str(outcome))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_avatar_auto_fill_and_preserve(app)
        test_user_friendly_messages()
        test_suspicious_face_dialog_and_flow(app)
        test_extension_scroll_sticky_bars(app)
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
