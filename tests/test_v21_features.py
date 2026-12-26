"""
BlurGuard v2.1 - Doğrulama Testleri (tests/test_v21_features.py).

Çalıştırma:
    .venv\\Scripts\\python.exe tests\\test_v21_features.py

Kapsam:
1. ToggleSwitch: tıklama/klavye geçişleri, renk (yeşil/gri), sessiz geri alma.
2. Çoklu kişi: ControlWindow üzerinden 1 kişi kapatılınca diğerleri engellenmeye
   devam eder; hepsi kapanınca enabled=false; biri açılınca enabled=true.
   Ayrıca /status ve /toggle API sözleşmesinin değişmediği doğrulanır.
3. SafeAutoCollector: < 500 ekleme kuralları ve 500 sınırında açı-korumalı değiştirme.
4. Yüzdesel eşik gösterimi (%35 - %65).

Tüm testler geçici klasörlerde çalışır; gerçek data/ klasörüne dokunulmaz.
"""

import asyncio
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# Qt'yi ekran gerektirmeden (CI / sandbox) çalıştır
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import config  # noqa: E402

# ----------------------------------------------------------------------
# Geçici çalışma alanı: config ve database modül global yollarını yönlendir
# ----------------------------------------------------------------------
TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_test_"))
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

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from core.api_server import ToggleRequest, create_api_app  # noqa: E402
from core.auto_collector import SafeAutoCollector  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine  # noqa: E402
from core.face_quality import compute_face_quality_score, compute_face_sharpness  # noqa: E402
from core.image_fetcher import ImageFetcher  # noqa: E402
import ui.control_window as cw_mod  # noqa: E402
from ui.control_window import ControlWindow  # noqa: E402
from ui.toggle_switch import TRACK_OFF_COLOR, TRACK_ON_COLOR, ToggleSwitch  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" -> {detail}" if detail else ""))


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def vector_with_cos(base: np.ndarray, cos: float, rng: np.random.Generator) -> np.ndarray:
    """base ile tam olarak 'cos' kosinüs benzerliğine sahip birim vektör üretir."""
    rand = rng.standard_normal(base.shape[0]).astype(np.float32)
    ortho = rand - np.dot(rand, base) * base
    ortho = unit(ortho)
    return unit(cos * base + np.sqrt(max(0.0, 1.0 - cos * cos)) * ortho)


def is_greenish(color) -> bool:
    return color.green() > 120 and color.green() > color.red() + 40 and color.green() > color.blue() + 40


def is_grayish(color) -> bool:
    return max(abs(color.red() - color.green()), abs(color.green() - color.blue())) < 20 and color.green() < 120


# ======================================================================
# 1) ToggleSwitch Testleri
# ======================================================================


def test_toggle_switch(app: QApplication) -> None:
    print("\n=== 1) ToggleSwitch geçişleri ===")
    switch = ToggleSwitch(checked=False)
    switch.resize(switch.sizeHint())
    switch.show()
    QTest.qWaitForWindowExposed(switch)

    emitted: list[bool] = []
    switch.toggled.connect(lambda on: emitted.append(bool(on)))

    check("Başlangıç: kapalı", not switch.isChecked())
    check("Başlangıç rengi gri", switch.current_track_color().name() == TRACK_OFF_COLOR.name(),
          switch.current_track_color().name())

    def track_pixel_left():
        img = switch.grab().toImage()
        # Topuz sağdayken solda ray rengi görünür
        return img.pixelColor(int(img.width() * 0.22), img.height() // 2)

    def track_pixel_right():
        img = switch.grab().toImage()
        return img.pixelColor(int(img.width() * 0.80), img.height() // 2)

    check("Kapalıyken çizilen ray pikseli gri", is_grayish(track_pixel_right()), track_pixel_right().name())

    QTest.mouseClick(switch, Qt.LeftButton, Qt.NoModifier, switch.rect().center())
    QTest.qWait(260)
    check("Tıklama -> açık (sağa kaydı)", switch.isChecked())
    check("toggled(True) sinyali", emitted == [True], str(emitted))
    check("Topuz konumu 1.0", abs(switch.knobPosition - 1.0) < 1e-6, f"{switch.knobPosition:.3f}")
    check("Açık rengi yeşil", switch.current_track_color().name() == TRACK_ON_COLOR.name(),
          switch.current_track_color().name())
    check("Açıkken çizilen ray pikseli yeşil", is_greenish(track_pixel_left()), track_pixel_left().name())

    QTest.mouseClick(switch, Qt.LeftButton, Qt.NoModifier, switch.rect().center())
    QTest.qWait(260)
    check("İkinci tıklama -> kapalı (sola kaydı)", not switch.isChecked())
    check("Topuz konumu 0.0", abs(switch.knobPosition) < 1e-6, f"{switch.knobPosition:.3f}")
    check("toggled(False) sinyali", emitted == [True, False], str(emitted))

    switch.setFocus()
    QTest.keyClick(switch, Qt.Key_Space)
    QTest.qWait(260)
    check("Klavye (Space) ile açma", switch.isChecked() and emitted[-1] is True, str(emitted))

    switch.set_checked_silent(False)
    check("set_checked_silent sinyal yaymaz", emitted == [True, False, True], str(emitted))
    check("set_checked_silent konumu anında günceller", not switch.isChecked() and switch.knobPosition == 0.0)

    switch.setEnabled(False)
    QTest.mouseClick(switch, Qt.LeftButton, Qt.NoModifier, switch.rect().center())
    QTest.qWait(50)
    check("Devre dışıyken tıklama etkisiz", not switch.isChecked())
    switch.close()


# ======================================================================
# 2) Çoklu Kişi + ControlWindow + API Sözleşmesi
# ======================================================================


class FakeApiServer:
    """ControlWindow'un ihtiyaç duyduğu minimal ApiServerManager arayüzü."""

    def __init__(self) -> None:
        self.auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "default_auto")
        self.is_running = True

    def stop(self, timeout: float = 5.0) -> None:
        self.is_running = False


def test_multi_profile(app: QApplication) -> None:
    print("\n=== 2) Çoklu kişi anahtarları ve genel durum ===")
    rng = np.random.default_rng(7)
    db = DatabaseManager(db_path=TMP_ROOT / "test.db")
    check("Boş DB açılışında enabled=false", not db.is_enabled())

    profile_vectors: dict[str, np.ndarray] = {}
    for name in ("Ayşe", "Burak", "Cem"):
        prof = db.create_profile(name=name, enabled=True)
        pid = prof["id"]
        mat = np.vstack([unit(rng.standard_normal(512)) for _ in range(5)]).astype(np.float32)
        np.save(str(config.get_profile_embeddings_path(pid)), mat)
        db.update_profile(pid, embedding_count=5)
        profile_vectors[pid] = mat[0]
    # Vektörsüz (henüz işlenmemiş) dördüncü profil
    empty_prof = db.create_profile(name="Deniz", enabled=False)
    ids = list(profile_vectors.keys())
    check("Profil kimlikleri (Türkçe karakter slug)", ids == ["ayse", "burak", "cem"], str(ids))

    # Eğitim sonrası trainer'ın yaptığı senkronizasyon
    check("3 kişi açık -> sync enabled=true", db.sync_global_enabled_from_profiles() and db.is_enabled())

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    check("Motor 3 profili yükledi", engine.active_profile_count == 3 and engine.embedding_count == 15)

    # Engine'in model hazır olmasını taklit et (yalnızca eşleştirme testleri için)
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    # Bilgi pencerelerini test sırasında engelleme
    info_calls: list[str] = []
    cw_mod.QMessageBox.information = staticmethod(lambda *a, **k: info_calls.append(str(a[1:2])))  # type: ignore

    api = FakeApiServer()
    window = ControlWindow(database=db, face_engine=engine, api_server=api)
    window._refresh_timer.stop()  # noqa: SLF001
    window.show()
    QTest.qWaitForWindowExposed(window)

    check("Büyük 'Engelle' butonu kaldırıldı", not hasattr(window, "_btn_toggle"))
    check("Kartlarda ToggleSwitch var", all(isinstance(c.switch, ToggleSwitch) for c in window._cards.values()))
    check("Kartlarda '+ Foto/Video' butonu var",
          all(c.media_button.text() == "+ Foto/Video" for c in window._cards.values()))
    check("Koruma etiketi Aktif", window._lbl_protection_value.text().startswith("Aktif"),
          window._lbl_protection_value.text())

    def click_switch(pid: str) -> None:
        card = window._cards[pid]
        QTest.mouseClick(card.switch, Qt.LeftButton, Qt.NoModifier, card.switch.rect().center())
        QTest.qWait(220)

    def matches(pid: str) -> tuple[bool, str]:
        ok, score, owner = engine.match_embedding_detailed(profile_vectors[pid], threshold=db.get_threshold())
        return ok, f"{owner}:{score:.2f}"

    card_a_before = window._cards["ayse"]
    click_switch("ayse")
    check("Ayşe kapatıldı (DB)", not db.get_profile("ayse")["enabled"])
    check("Diğerleri açık -> enabled=true devam", db.is_enabled())
    check("Motor artık 2 kişi", engine.active_profile_count == 2, str(engine.active_profile_count))
    check("Ayşe artık eşleşmiyor", not matches("ayse")[0], matches("ayse")[1])
    check("Burak eşleşmeye devam ediyor", matches("burak")[0] and matches("burak")[1].startswith("burak"),
          matches("burak")[1])
    check("Cem eşleşmeye devam ediyor", matches("cem")[0], matches("cem")[1])
    window.refresh_status_card()
    check("Anahtar sonrası kart yeniden oluşturulmadı (animasyon korunur)", window._cards["ayse"] is card_a_before)
    check("Koruma etiketi '2 kişi'", "2 kişi" in window._lbl_protection_value.text(),
          window._lbl_protection_value.text())
    check("Kart etiketi 'switchStateOff' (Pasif)", window._cards["ayse"]._lbl_switch_state.objectName() == "switchStateOff")  # noqa: SLF001

    click_switch("burak")
    check("Burak kapatıldı, Cem ile enabled=true", db.is_enabled() and engine.active_profile_count == 1)
    check("Cem hâlâ eşleşiyor", matches("cem")[0], matches("cem")[1])

    click_switch("cem")
    check("Hepsi kapalı -> enabled=false", not db.is_enabled())
    check("Motorda vektör kalmadı", engine.embedding_count == 0)
    window.refresh_status_card()
    check("Koruma etiketi Pasif", window._lbl_protection_value.text().startswith("Pasif"),
          window._lbl_protection_value.text())

    click_switch("burak")
    check("Tek kişi açılınca enabled=true", db.is_enabled() and engine.active_profile_count == 1)
    check("Kart etiketi 'switchStateOn' (Aktif)",
          window._cards["burak"]._lbl_switch_state.objectName() == "switchStateOn")  # noqa: SLF001

    # Vektörsüz profilin anahtarı açılamaz ve geri alınır
    empty_id = empty_prof["id"]
    click_switch(empty_id)
    check("Vektörsüz profil anahtarı geri alındı", not window._cards[empty_id].switch.isChecked()
          and not db.get_profile(empty_id)["enabled"])
    check("Vektörsüz profil için bilgi mesajı", len(info_calls) == 1, str(info_calls))

    # --- API sözleşmesi (/status, /toggle) ---
    app_api = create_api_app(db, engine, ImageFetcher(), api.auto_collector)
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}
    status = asyncio.run(routes["/status"]())
    expected_keys = {"online", "enabled", "model_ready", "embedding_count", "provider", "threshold", "blocked_count"}
    check("/status temel alanları mevcut", expected_keys.issubset(set(status.model_dump().keys())), str(status.model_dump()))
    check("/status enabled anahtarlarla tutarlı", status.enabled is True)

    resp_off = asyncio.run(routes["/toggle"](ToggleRequest(enabled=False)))
    check("/toggle false -> {enabled:false}", resp_off.model_dump() == {"enabled": False})
    check("/toggle false kişi anahtarlarını korur", db.get_profile("burak")["enabled"])
    window.refresh_status_card()
    check("UI 'Duraklatıldı' gösterir", window._lbl_protection_value.text().startswith("Duraklatıldı"),
          window._lbl_protection_value.text())
    resp_on = asyncio.run(routes["/toggle"](ToggleRequest(enabled=True)))
    check("/toggle true -> {enabled:true}", resp_on.model_dump() == {"enabled": True})

    click_switch("burak")  # son açık kişi kapanır
    resp_on2 = asyncio.run(routes["/toggle"](ToggleRequest(enabled=True)))
    check("/toggle true, açık kişi yokken reddedilir", resp_on2.model_dump() == {"enabled": False})

    # --- Yüzdesel eşik ---
    check("Eşik etiketi yüzdesel (%45)", window._lbl_threshold_value.text() == "%45",
          window._lbl_threshold_value.text())
    window._slider_threshold.setValue(60)
    window._commit_threshold_change()
    check("Kaydırıcı %60 -> DB 0.60", abs(db.get_threshold() - 0.60) < 1e-9 and
          window._lbl_threshold_value.text() == "%60", f"{db.get_threshold()} {window._lbl_threshold_value.text()}")
    check("Kaydırıcı aralığı 35..65",
          window._slider_threshold.minimum() == 35 and window._slider_threshold.maximum() == 65)

    window.shutdown_resources()
    window.close()


# ======================================================================
# 3) Açı-Korumalı Havuz (500 Sınırı)
# ======================================================================


def test_angle_preserving_pool() -> None:
    print("\n=== 3) SafeAutoCollector 200 sınırı ve çeşitlilik/kalite odaklı değiştirme ===")
    rng = np.random.default_rng(42)
    pool_dir = TMP_ROOT / "pool_test"
    collector = SafeAutoCollector(auto_dir=pool_dir, max_images=200)

    # Gürültülü görüntü: Laplacian varyansı çok yüksek (net yüz taklidi)
    image = rng.integers(0, 256, size=(420, 420, 3), dtype=np.uint8)
    small_bbox = [100, 100, 160, 160]  # 60x60 -> düşük alan
    big_bbox = [60, 60, 210, 210]  # 150x150 -> yüksek alan
    sharp = compute_face_sharpness(image, small_bbox)
    base_quality = compute_face_quality_score(0.75, sharp, small_bbox) * 1.15

    # --- Ekleme kapıları ---
    v0 = unit(rng.standard_normal(512))
    d = collector.try_collect_detailed(image, small_bbox, 0.75, 0.55, v0)
    check("sim 0.55 < 0.60 reddedilir", d.action == "rejected" and d.reason == "low_similarity", d.reason)
    d = collector.try_collect_detailed(image, small_bbox, 0.65, 0.70, v0)
    check("det 0.65 < 0.70 reddedilir", d.reason == "low_det_score", d.reason)
    blurry = np.full((420, 420, 3), 128, dtype=np.uint8)
    d = collector.try_collect_detailed(blurry, small_bbox, 0.75, 0.70, v0)
    check("Laplacian < 60 reddedilir", d.reason == "blurry", d.reason)
    d = collector.try_collect_detailed(image, small_bbox, 0.75, 0.95, v0)
    check("Hedefe >= 0.94 benzer (kopya) reddedilir", d.reason == "duplicate_of_target", d.reason)

    # --- Havuzu 200'e doldur ---
    vectors: list[np.ndarray] = []
    t0 = time.perf_counter()
    added = 0
    first_dup_checked = False
    while added < 200:
        v = unit(rng.standard_normal(512))
        d = collector.try_collect_detailed(image, small_bbox, 0.75, 0.70, v)
        if d.action == "added":
            vectors.append(v)
            added += 1
        if added == 10 and not first_dup_checked:
            first_dup_checked = True
            dup = vector_with_cos(vectors[3], 0.95, rng)
            dd = collector.try_collect_detailed(image, small_bbox, 0.75, 0.70, dup)
            check("Havuzdaki yüze > 0.84 benzer kopya reddedilir", dd.reason == "duplicate_in_pool",
                  f"{dd.reason} sim={dd.angle_similarity:.3f}")
    fill_s = time.perf_counter() - t0

    pool = collector.get_pool(None)
    snap = pool.snapshot()
    check("Havuz 200 görsele ulaştı", snap.disk_count == 200, f"{snap.disk_count} dosya, {fill_s:.1f} sn")
    check("Meta veride 200 kayıt (ad + 512-d + kalite)",
          len(snap.filenames) == 200 and snap.embeddings.shape == (200, 512) and snap.qualities.shape == (200,))
    check("Meta veri vektörleri normalize", np.allclose(np.linalg.norm(snap.embeddings, axis=1), 1.0, atol=1e-4))
    check("Kalite skoru formülle aynı", abs(float(snap.qualities[0]) - base_quality) < 1e-3,
          f"{snap.qualities[0]:.3f} vs {base_quality:.3f}")

    names_before = list(snap.filenames)
    embs_before = snap.embeddings.copy()
    k = 123
    target_name = names_before[k]
    idx_k = names_before.index(target_name)

    # a) Aynı açı (0.92) ama kalite yalnızca %5 yüksek -> reddedilir (duplicate_in_pool)
    same_angle = vector_with_cos(embs_before[idx_k], 0.92, rng)
    d = collector.try_collect_detailed(image, small_bbox, 0.75 * 1.05, 0.70, same_angle)
    check("Dolu havuz: aynı açı + %5 kalite reddedilir", d.reason == "duplicate_in_pool",
          f"{d.reason} oran={d.quality / max(d.old_quality, 1e-9):.3f}")

    snap_mid = pool.snapshot()
    check("Reddedilen denemeler havuzu değiştirmedi",
          snap_mid.filenames == names_before and np.allclose(snap_mid.embeddings, embs_before))

    # b) Aynı açı (0.92) + kalite >= %15 yüksek -> eski .jpg silinip yerine yazılır
    better = vector_with_cos(embs_before[idx_k], 0.92, rng)
    old_path = pool_dir / target_name
    d = collector.try_collect_detailed(image, big_bbox, 0.95, 0.70, better)
    snap_after = pool.snapshot()
    ratio = d.quality / max(d.old_quality, 1e-9)
    check("Dolu havuz: aynı açı + yüksek kalite değiştirildi", d.action == "replaced",
          f"{d.reason} sim={d.angle_similarity:.3f} oran={ratio:.2f}")
    check("Eski .jpg silindi", not old_path.exists())
    check("Yeni .jpg yazıldı", d.path is not None and d.path.exists())
    check("Havuz hâlâ 200", snap_after.disk_count == 200 and len(snap_after.filenames) == 200)
    check("Aynı indeks yeni dosya + yeni vektör",
          snap_after.filenames[idx_k] == d.path.name and np.allclose(snap_after.embeddings[idx_k], better, atol=1e-5))
    others_same = all(
        snap_after.filenames[i] == names_before[i] for i in range(200) if i != idx_k
    ) and np.allclose(np.delete(snap_after.embeddings, idx_k, 0), np.delete(embs_before, idx_k, 0))
    check("Diğer 199 açı dokunulmadan korundu", others_same)

    # c) Dolu havuzda tamamen yeni çeşitli açı -> en tekrarlı kaydın yerine yazılır
    new_angle = unit(rng.standard_normal(512))
    d_rep = collector.try_collect_detailed(image, big_bbox, 0.95, 0.70, new_angle)
    check("Dolu havuz: yeni çeşitli açı en tekrarlı kaydı değiştirir",
          d_rep.action == "replaced" and d_rep.reason == "replaced_most_redundant",
          f"{d_rep.action}:{d_rep.reason}")
    snap_after = pool.snapshot()

    # d) Kalıcılık: yeni toplayıcı aynı meta veriyi okur
    collector2 = SafeAutoCollector(auto_dir=pool_dir, max_images=200)
    snap2 = collector2.get_pool(None).snapshot()
    check("Meta veri diskten yeniden okunur", snap2.filenames == snap_after.filenames)

    # e) Kullanıcı elle bir dosya silerse meta veri uzlaşır ve ekleme moduna döner
    (pool_dir / snap2.filenames[0]).unlink()
    snap3 = collector2.get_pool(None).snapshot()
    check("Elle silinen dosya meta veriden düştü (199)", snap3.disk_count == 199 and len(snap3.filenames) == 199)
    d = collector2.try_collect_detailed(image, small_bbox, 0.75, 0.70, unit(rng.standard_normal(512)))
    check("199'da yeni açı tekrar eklenir", d.action == "added")

    # g) Eğitim tarafı (trainer) meta veri birleştirmesi
    merge_dir = TMP_ROOT / "merge_test"
    merge_dir.mkdir()
    for i in range(3):
        (merge_dir / f"old_{i}.jpg").write_bytes(b"x")
    from core.auto_collector import AutoCollectPool

    mp = AutoCollectPool(merge_dir)
    total = mp.merge_entries([(f"old_{i}.jpg", rng.standard_normal(512), 10.0 + i) for i in range(3)]
                             + [("missing.jpg", rng.standard_normal(512), 1.0)])
    check("Trainer merge: yalnızca diskteki dosyalar eklendi", total == 3, str(total))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_toggle_switch(app)
        test_multi_profile(app)
        test_angle_preserving_pool()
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
