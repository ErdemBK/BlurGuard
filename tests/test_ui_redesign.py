"""
BlurGuard - Arayüz Yeniden Tasarım, Tema, Dil ve Sinyal Doğrulama Testleri (tests/test_ui_redesign.py).

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; .venv\\Scripts\\python.exe tests\\test_ui_redesign.py

Kapsam:
1. Veritabanı kalıcılığı: theme ('dark'|'light') ve language ('tr'|'en') varsayılanları,
   geçersiz değer reddi ve yeniden bağlantı sonrası kalıcılık.
2. Tema token'ları ve Windows 11 DWM başlık çubuğu çağrısı: karanlık modda
   mavi/lacivert ve saf #FFFFFF metin bulunmaması, light/dark QSS üretimi.
3. Çok dilli çeviri (ui/i18n.py): 'tr' ve 'en' anahtar kümelerinin %100 eşleşmesi.
4. ControlWindow & AddProfileDialog:
   - Karanlık <-> Aydınlık tema geçişi (DB kaydı, QSS, ToggleSwitch renkleri, 44x44 avatar)
   - Türkçe <-> İngilizce anlık dil geçişi (yeniden başlatmadan başlık, durum hapı,
     kart meta satırı, butonlar, tooltip'ler, segment kontrol, eşik rozeti, alt çubuk)
   - Tüm buton/sinyal bağlantıları: Engelle, Sesi Engelle, + Foto/Video, Yeniden İşle,
     Sil, Bulanıklaştırma Modu, Benzerlik Eşiği, Önbelleği Temizle, QScrollArea kaydırma.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import config  # noqa: E402

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_ui_redesign_"))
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

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from core.auto_collector import SafeAutoCollector  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine  # noqa: E402
import ui.control_window as cw_mod  # noqa: E402
from ui.control_window import AddProfileDialog, ControlWindow  # noqa: E402
from ui.i18n import TRANSLATIONS, format_percent, i18n, tr  # noqa: E402
from ui.theme import (  # noqa: E402
    DARK_PALETTE,
    LIGHT_PALETTE,
    apply_windows_titlebar_theme,
    build_stylesheet,
)
from ui.toggle_switch import ToggleSwitch  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" -> {detail}" if detail else ""))


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


class FakeApiServer:
    def __init__(self) -> None:
        self.auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "default_auto")
        self.is_running = True

    def stop(self, timeout: float = 5.0) -> None:
        self.is_running = False


def test_database_theme_and_language_persistence() -> None:
    print("\n=== 1) DB Tema ve Dil Kalıcılığı ===")
    db_path = TMP_ROOT / "settings_test.db"
    db = DatabaseManager(db_path=db_path)

    check("Varsayılan tema 'dark'", db.get_theme() == "dark", db.get_theme())
    check("Varsayılan dil 'tr'", db.get_language() == "tr", db.get_language())

    check("Geçersiz tema reddedilir", not db.set_theme("neon"))
    check("Geçersiz dil reddedilir", not db.set_language("de"))

    check("Tema 'light' kaydedilir", db.set_theme("light") and db.get_theme() == "light")
    check("Dil 'en' kaydedilir", db.set_language("en") and db.get_language() == "en")
    db.close()

    # Yeniden bağlantı sonrası kalıcılık
    db2 = DatabaseManager(db_path=db_path)
    check("Yeniden açılışta tema 'light' korunur", db2.get_theme() == "light", db2.get_theme())
    check("Yeniden açılışta dil 'en' korunur", db2.get_language() == "en", db2.get_language())
    db2.close()


def test_theme_tokens_and_i18n_parity() -> None:
    print("\n=== 2) Tema Token'ları ve i18n Anahtar Eşitliği ===")
    check("Karanlık zemin #111113", DARK_PALETTE.bg.upper() == "#111113")
    check("Karanlık ana metin #EDEDEF (saf beyaz değil)", DARK_PALETTE.text_primary.upper() == "#EDEDEF")
    check("Karanlık vurgu #10B981", DARK_PALETTE.accent.upper() == "#10B981")
    check("Aydınlık zemin #F5F5F7", LIGHT_PALETTE.bg.upper() == "#F5F5F7")
    check("Aydınlık kart #FFFFFF", LIGHT_PALETTE.surface.upper() == "#FFFFFF")
    check("Aydınlık vurgu #059669", LIGHT_PALETTE.accent.upper() == "#059669")

    dark_qss = build_stylesheet("dark")
    light_qss = build_stylesheet("light")
    check("Dark QSS nötr zemin ve Segoe UI Variable içerir", "#111113" in dark_qss and "Segoe UI Variable" in dark_qss)
    check("Light QSS temiz kağıt zemin içerir", "#F5F5F7" in light_qss and "#FFFFFF" in light_qss)

    tr_keys = set(TRANSLATIONS["tr"].keys())
    en_keys = set(TRANSLATIONS["en"].keys())
    check(
        "TR ve EN çeviri anahtarları birebir eşit",
        tr_keys == en_keys and len(tr_keys) > 40,
        f"tr={len(tr_keys)}, en={len(en_keys)}, diff={tr_keys ^ en_keys}",
    )
    check("TR yüzde biçimi %45", format_percent(45, "tr") == "%45")
    check("EN yüzde biçimi 45%", format_percent(45, "en") == "45%")


def test_control_window_theme_lang_and_signals(app: QApplication) -> None:
    print("\n=== 3) ControlWindow Tema/Dil Geçişi ve Tüm Sinyal Bağlantıları ===")
    rng = np.random.default_rng(11)
    db = DatabaseManager(db_path=TMP_ROOT / "ui_test.db")

    # Kaydırılabilirliği de doğrulamak için 4 profil oluştur
    for name in ("Ada", "Bora", "Cem", "Defne"):
        prof = db.create_profile(name=name, enabled=True)
        pid = prof["id"]
        mat = np.vstack([unit(rng.standard_normal(512)) for _ in range(3)]).astype(np.float32)
        np.save(str(config.get_profile_embeddings_path(pid)), mat)
        db.update_profile(pid, embedding_count=3)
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

    # DWM çağrısı offscreen ortamda sessizce/hata fırlatmadan tamamlanmalı
    apply_windows_titlebar_theme(window, "dark")
    apply_windows_titlebar_theme(window, "light")
    check("Windows DWM başlık çubuğu çağrısı hatasız tamamlandı", True)

    # Başlangıç durumu: TR + Dark
    check("Başlangıç teması dark", window.current_theme == "dark")
    check("Başlangıç dili tr", window.current_language == "tr")
    check("Başlık durum hapı TR: Aktif · 4 kişi", window._lbl_protection_value.text() == "Aktif · 4 kişi",
          window._lbl_protection_value.text())
    check("Avatar boyutu 44x44", window._cards["ada"]._avatar_label.width() == 44 and window._cards["ada"]._avatar_label.height() == 44)
    check("Kart meta satırı TR", "engellendi" in window._cards["ada"].meta_label.text() and "Havuz" in window._cards["ada"].meta_label.text(),
          window._cards["ada"].meta_label.text())

    # --- Dil Geçişi: TR -> EN ---
    QTest.mouseClick(window._btn_lang_en, Qt.LeftButton)
    QTest.qWait(40)
    check("Dil EN'e geçti (DB + i18n)", window.current_language == "en" and db.get_language() == "en" and i18n.language == "en")
    check("Başlık durum hapı anında EN: Active · 4 people", window._lbl_protection_value.text() == "Active · 4 people",
          window._lbl_protection_value.text())
    check("Bölüm başlığı EN: Profiles", window._lbl_profiles_section.text() == "Profiles")
    check("Ekle butonu EN: + Add Person", window._btn_add_profile.text() == "+ Add Person")
    check("Kart butonları EN",
          window._cards["ada"].media_button.text() == "+ Photo/Video"
          and window._cards["ada"].retrain_button.text() == "Reprocess"
          and window._cards["ada"].delete_button.text() == "Delete")
    check("Kart meta satırı EN", "blocked" in window._cards["ada"].meta_label.text() and "Pool" in window._cards["ada"].meta_label.text(),
          window._cards["ada"].meta_label.text())
    check("Global bulanıklaştırma modu satırı kaldırıldı, kart içi Face/Full seçici var",
          not hasattr(window, "_lbl_mode_title")
          and window._cards["ada"].blur_face_button.text() == "Face"
          and window._cards["ada"].blur_full_button.text() == "Full")
    check("Eşik rozeti EN: 45%", window._lbl_threshold_value.text() == "45%", window._lbl_threshold_value.text())
    check("Önbellek butonu EN: Clear Cache", window._btn_clear_cache.text() == "Clear Cache")
    check("Durum mesajı anında EN: Ready.", window._lbl_status_msg.text() == "Ready.")

    # --- Tema Geçişi: Dark -> Light ---
    QTest.mouseClick(window._btn_theme, Qt.LeftButton)
    QTest.qWait(40)
    check("Tema light'a geçti (DB + UI)", window.current_theme == "light" and db.get_theme() == "light")
    check("Light QSS pencereye uygulandı", LIGHT_PALETTE.bg in window.styleSheet())
    check("ToggleSwitch light track_on rengi #059669",
          window._cards["ada"].switch.current_track_color().name().lower() == LIGHT_PALETTE.accent.lower(),
          window._cards["ada"].switch.current_track_color().name())

    # --- Dil Geri Geçişi: EN -> TR ve Tema: Light -> Dark ---
    QTest.mouseClick(window._btn_lang_tr, Qt.LeftButton)
    QTest.mouseClick(window._btn_theme, Qt.LeftButton)
    QTest.qWait(40)
    check("Dil TR'ye ve tema Dark'a döndü", window.current_language == "tr" and window.current_theme == "dark")
    check("Eşik rozeti tekrar %45", window._lbl_threshold_value.text() == "%45")

    # --- Tüm Buton ve Sinyal Bağlantıları ---
    card = window._cards["ada"]

    # 1) Engelle anahtarı + Sesi Engelle anahtarı
    QTest.mouseClick(card.mute_switch, Qt.LeftButton)
    QTest.qWait(200)
    check("Sesi Engelle sinyali DB'ye yazdı", db.get_profile("ada")["mute_audio"] is True)

    QTest.mouseClick(card.switch, Qt.LeftButton)
    QTest.qWait(200)
    check("Engelle kapatıldı -> Sesi Engelle devre dışı",
          (not db.get_profile("ada")["enabled"]) and (not card.mute_switch.isEnabled()))

    # 2) + Foto/Video ve Yeniden İşle sinyalleri
    media_hits: list[tuple[str, str]] = []
    retrain_hits: list[str] = []
    card.media_requested.connect(lambda pid, name: media_hits.append((pid, name)))
    card.retrain_requested.connect(lambda pid: retrain_hits.append(pid))
    card.media_button.click() if False else None  # Gerçek slot'u tetiklemeden sinyal bağlantısını ölçmek için:
    # Not: Gerçek slot'lar zaten bağlı; QFileDialog/Thread açmadan sinyal yayımını doğrudan doğrulayalım
    card.media_requested.disconnect()
    card.retrain_requested.disconnect()
    card.media_requested.connect(lambda pid, name: media_hits.append((pid, name)))
    card.retrain_requested.connect(lambda pid: retrain_hits.append(pid))
    QTest.mouseClick(card.media_button, Qt.LeftButton)
    QTest.mouseClick(card.retrain_button, Qt.LeftButton)
    check("+ Foto/Video ve Yeniden İşle sinyalleri bağlı",
          media_hits == [("ada", "Ada")] and retrain_hits == ["ada"],
          f"media={media_hits}, retrain={retrain_hits}")

    # 3) Kişiye özel Bulanıklaştırma Modu (Yüz <-> Tümü) ve ana anahtar kapalıyken devre dışı kalması
    QTest.mouseClick(card.switch, Qt.LeftButton)  # Ada tekrar aktif edilir
    QTest.qWait(200)
    QTest.mouseClick(card.blur_full_button, Qt.LeftButton)
    QTest.qWait(40)
    check("Kart içi bulanıklaştırma modu 'full' DB'ye kaydedildi", db.get_profile("ada")["blur_mode"] == "full")
    QTest.mouseClick(card.blur_face_button, Qt.LeftButton)
    QTest.qWait(40)
    check("Kart içi bulanıklaştırma modu 'face' DB'ye kaydedildi", db.get_profile("ada")["blur_mode"] == "face")
    QTest.mouseClick(card.switch, Qt.LeftButton)  # Ana anahtar kapatılır
    QTest.qWait(200)
    check("Ana anahtar kapalıyken kart içi Yüz/Tümü seçicisi devre dışı",
          not card.blur_face_button.isEnabled() and not card.blur_full_button.isEnabled())

    # 4) Benzerlik eşiği slider değişimi
    window._slider_threshold.setValue(55)
    window._commit_threshold_change()
    check("Eşik slider %55 -> DB 0.55", abs(db.get_threshold() - 0.55) < 1e-6 and window._lbl_threshold_value.text() == "%55")

    # 5) Önbelleği Temizle butonu
    db.set_cached_result("abc123", True, 0.91)
    QTest.mouseClick(window._btn_clear_cache, Qt.LeftButton)
    QTest.qWait(30)
    check("Önbelleği Temizle butonu önbelleği sıfırlar", db.get_cache_count() == 0)

    # 6) Sil butonu (QMessageBox.Yes taklidi ile)
    orig_question = cw_mod.QMessageBox.question
    cw_mod.QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)  # type: ignore
    try:
        QTest.mouseClick(window._cards["defne"].delete_button, Qt.LeftButton)
        QTest.qWait(40)
        check("Sil butonu profili DB ve UI'dan siler",
              db.get_profile("defne") is None and "defne" not in window._cards)
    finally:
        cw_mod.QMessageBox.question = orig_question

    # 7) QScrollArea dikey kaydırma aralığı
    vbar = window._scroll_area.verticalScrollBar()
    check("QScrollArea dikey kaydırma çubuğu yapılandırılmış", vbar is not None and window._scroll_area.widgetResizable())

    # 8) AddProfileDialog tema ve dil kontrolü
    window.set_language("en")
    window.set_theme("light")
    dlg = AddProfileDialog(face_engine=engine, database=db, theme_name=window.current_theme, parent=window)
    check("AddProfileDialog EN + Light tema ile açılır",
          dlg.windowTitle() == tr("add_dialog.title")
          and dlg._btn_save.text() == "Process & Save"
          and LIGHT_PALETTE.bg in dlg.styleSheet())
    dlg.close()

    window.shutdown_resources()
    window.close()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_database_theme_and_language_persistence()
        test_theme_tokens_and_i18n_parity()
        test_control_window_theme_lang_and_signals(app)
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
