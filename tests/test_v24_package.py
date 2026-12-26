"""
BlurGuard v2.4 - 4'lü Geliştirme Paketi Kapsamlı Doğrulama Testleri (tests/test_v24_package.py).

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; .\\.venv\\Scripts\\python.exe tests\\test_v24_package.py

Kapsam:
1. Akıllı ve Çeşitlilik Odaklı 200'lük Otomatik Havuz:
   - AUTO_COLLECT_MAX_IMAGES == 200 ve arayüzde 'Havuz X/200' / 'Pool X/200' gösterimi
   - 200'den fazla kaydı (ör. 235) en yüksek kosinüs benzerlikli kopyaları budayarak 200'e indirme
   - 0.84 üzeri kopya/aynı açı reddi, farklı 5-nokta kps kafa açısı önceliği (det >= 0.55)
   - Havuz 200'e ulaştığında yeni farklı açının en tekrarlı kaydın yerine geçmesi
   - FaceTrainer eğitiminin manuel + 200'lük havuz vektörlerini eksiksiz dahil etmesi
   - /analyze-batch ile yeni çeşitlilik eklendiğinde canlı bellekteki vektörlerin güncellenmesi
2. Zorlu/Yatık Fotoğraflar & ±35° Döndürme Yedeği & Otomatik Yeniden İşleme:
   - 0.35 <= det_score < 0.50 aralığının yalnızca max_sim >= max(threshold + 0.15, 0.60) ile kabulü
   - max_sim >= max(threshold + 0.15, 0.65) ile top3_mean reddinin baypas edilmesi
   - Statik görsel (/analyze-batch) ve manuel foto (FaceTrainer) taramasında ±35° döndürme yedeği;
     canlı video (/analyze-frame) akışında döndürme yedeğinin uygulanmaması
   - AddMediaWorker/AddMediaDialog ile otomatik yeniden işleme (reload -> revision -> clear_cache)
     ve 'X fotoğraftan Y tanesinde yüz algılandı, Z tanesinde algılanamadı' geri bildirimi
3. 'Medya Ekle — [Kişi Adı]' Diyaloğu ve Kart İçi 'Yüz / Tümü' Seçicisi:
   - Karanlık/aydınlık tema ve TR/EN dil desteği
   - Global 'Bulanıklaştırma Modu' satırının kaldırılması ve her kartta 'Yüz' / 'Tümü' seçicisi
   - Ana engelleme anahtarı kapalıyken seçicinin devre dışı kalması
4. Kişiye Özel blur_mode DB Migration, API ve Eklenti Doğrulaması:
   - Eski DB migration sırasında global blur_mode'un mevcut profillere atanması
   - set_profile_blur_mode -> bump_state_revision + clear_cache
   - /analyze-batch (canlı + önbellek) ve /analyze-frame çoklu eşleşmede 'full' önceliği
   - extension/content.js ve extension/background.js V8 sözdizimi ve item.blur_mode önceliği + global fallback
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
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu --single-process")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_v24_test_"))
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

from core.api_server import (  # noqa: E402
    AnalyzeBatchRequest,
    AnalyzeFrameRequest,
    BatchItem,
    create_api_app,
)
from core.auto_collector import AutoCollectPool, SafeAutoCollector, estimate_head_pose  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine  # noqa: E402
from core.image_fetcher import FetchedMedia, ImageFetcher  # noqa: E402
from core.trainer import FaceTrainer  # noqa: E402
from ui.control_window import AddMediaDialog, ControlWindow  # noqa: E402
from ui.i18n import TRANSLATIONS, tr  # noqa: E402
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


def make_b64_frame() -> str:
    img = np.full((180, 320, 3), (40, 60, 90), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ======================================================================
# 1) 200'lük Çeşitlilik Odaklı Havuz, Budama, Eğitim ve Canlı Güncelleme
# ======================================================================


def test_200_diverse_pool_and_trainer() -> None:
    print("\n=== 1) 200'lük Havuz, Çeşitlilik, Budama ve Eğitim Entegrasyonu ===")
    check("AUTO_COLLECT_MAX_IMAGES == 200", config.AUTO_COLLECT_MAX_IMAGES == 200)
    check("AUTO_COLLECT_MAX_DUPLICATE_SIM == 0.84", abs(config.AUTO_COLLECT_MAX_DUPLICATE_SIM - 0.84) < 1e-6)

    rng = np.random.default_rng(2026)
    sharp_img = rng.integers(0, 256, size=(320, 320, 3), dtype=np.uint8)
    bbox = [80, 80, 180, 180]

    # 1a) Mevcut profilde 200'den fazla (235) kayıt varsa en yüksek kosinüs benzerlikli kopyaları buda
    prune_dir = TMP_ROOT / "prune_pool"
    prune_dir.mkdir(parents=True, exist_ok=True)
    pool_p = AutoCollectPool(prune_dir, max_images=200)
    base_vecs = [unit(rng.standard_normal(512)) for _ in range(200)]
    extra_dups = [vector_with_cos(base_vecs[i % 20], 0.96, rng) for i in range(35)]
    all_vecs = base_vecs + extra_dups
    names = [f"face_{i:03d}.jpg" for i in range(len(all_vecs))]
    for fn in names:
        (prune_dir / fn).write_bytes(b"jpg")
    quals = np.full((len(all_vecs),), 50.0, dtype=np.float32)
    poses = np.zeros((len(all_vecs), 3), dtype=np.float32)
    pool_p.save(names, np.vstack(all_vecs).astype(np.float32), quals, poses)

    snap_pruned = pool_p.snapshot()
    check(
        "235 kayıtlı havuz en yüksek benzerlikli kopyalar budanarak 200'e indi",
        snap_pruned.disk_count == 200 and len(snap_pruned.filenames) == 200,
        f"disk={snap_pruned.disk_count}, meta={len(snap_pruned.filenames)}",
    )

    # 1b) Çeşitlilik önceliği: <= 0.84 kabul, > 0.84 red; farklı kps açısı det=0.58 kabul; 200 doluyken en tekrarlı değişir
    div_dir = TMP_ROOT / "div_pool"
    collector = SafeAutoCollector(auto_dir=div_dir, max_images=200)
    v0 = unit(rng.standard_normal(512))
    d0 = collector.try_collect_detailed(sharp_img, bbox, 0.80, 0.72, v0)
    check("İlk farklı yüz havuza eklendi", d0.action == "added", d0.reason)

    # 0.86 benzer (0.84 üstü) kopya reddedilmeli
    dup_86 = vector_with_cos(v0, 0.86, rng)
    d_dup = collector.try_collect_detailed(sharp_img, bbox, 0.81, 0.75, dup_86)
    check(
        "Mevcut havuza > 0.84 benzer (0.86) açı reddedildi",
        d_dup.action == "rejected" and d_dup.reason == "duplicate_in_pool",
        f"{d_dup.reason} sim={d_dup.angle_similarity:.3f}",
    )

    # Farklı 5-nokta kps kafa açısı (sağa dönük yaw + eğik roll) det=0.58 ile kabul edilmeli
    turned_kps = np.array(
        [[110, 110], [150, 122], [148, 138], [116, 156], [146, 162]],
        dtype=np.float32,
    )
    _, is_div = estimate_head_pose(turned_kps, bbox)
    v_turned = vector_with_cos(v0, 0.70, rng)
    d_turned = collector.try_collect_detailed(sharp_img, bbox, 0.58, 0.68, v_turned, kps=turned_kps)
    check(
        "Farklı 5-nokta kps kafa açısı (det=0.58) öncelikli kabul edildi",
        is_div and d_turned.action == "added",
        f"diverse={is_div}, action={d_turned.action}, reason={d_turned.reason}",
    )

    # Havuzu 200'e doldur (en az 1 çok benzer çift oluşturalım: 0.82 benzerlikli çift)
    pool_d = collector.get_pool(None)
    fill_names = [f"f_{i:03d}.jpg" for i in range(200)]
    fill_vecs = [unit(rng.standard_normal(512)) for _ in range(199)]
    # 199. vektör 0. index ile 0.83 benzerlikli (havuzdaki en tekrarlı çift)
    redundant_vec = vector_with_cos(fill_vecs[0], 0.83, rng)
    fill_vecs.append(redundant_vec)
    for fn in fill_names:
        (div_dir / fn).write_bytes(b"jpg")
    # Önceki test dosyalarını temizle ve tam 200 koy
    for existing in list(div_dir.iterdir()):
        if existing.name not in fill_names and existing.name != config.AUTO_COLLECT_METADATA_FILENAME:
            existing.unlink()
    pool_d.save(
        fill_names,
        np.vstack(fill_vecs).astype(np.float32),
        np.full((200,), 40.0, dtype=np.float32),
        np.zeros((200, 3), dtype=np.float32),
    )

    # 200 doluyken yeni gelen farklı açılı yüz (havuzla max_sim <= 0.84) en tekrarlı çiftin (0 veya 199) yerine geçmeli
    brand_new_angle = unit(rng.standard_normal(512))
    d_rep = collector.try_collect_detailed(sharp_img, bbox, 0.76, 0.69, brand_new_angle, kps=turned_kps)
    snap_after = pool_d.snapshot()
    check(
        "Havuz 200 doluyken yeni farklı açı en tekrarlı kaydın yerine geçti",
        d_rep.action == "replaced"
        and d_rep.replaced_path is not None
        and d_rep.replaced_path.name in ("f_000.jpg", "f_199.jpg")
        and snap_after.disk_count == 200,
        f"action={d_rep.action}, replaced={d_rep.replaced_path.name if d_rep.replaced_path else None}",
    )

    # 1c) FaceTrainer: manuel + 200'lük havuz vektörlerini eksiksiz target_embeddings.npy içine dahil eder
    db = DatabaseManager(db_path=TMP_ROOT / "trainer_pool.db")
    prof = db.create_profile(name="HavuzTest", enabled=True)
    pid = prof["id"]
    anchor_dir = config.get_profile_anchor_dir(pid)
    auto_dir = config.get_profile_auto_collected_dir(pid)
    (anchor_dir / "manual1.jpg").write_bytes(b"manual")
    pool_vecs_train = [vector_with_cos(v0, 0.72, rng) for _ in range(12)]
    for idx in range(12):
        (auto_dir / f"pool_{idx:02d}.jpg").write_bytes(b"pool")

    engine = FaceEngine(database=db)
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    def fake_read_img(_path: Path):
        return sharp_img

    def fake_extract(img: np.ndarray):
        # İlk çağrı manual1 için v0 döner; havuz dosyalarında sırayla pool_vecs_train döner
        idx = fake_extract.counter
        fake_extract.counter += 1
        if idx <= 1:
            return [{"bbox": [60, 60, 220, 220], "det_score": 0.90, "embedding": v0, "kps": None}]
        p_idx = (idx - 2) % len(pool_vecs_train)
        return [{"bbox": [60, 60, 220, 220], "det_score": 0.85, "embedding": pool_vecs_train[p_idx], "kps": turned_kps}]

    fake_extract.counter = 0

    trainer = FaceTrainer(face_engine=engine, database=db, profile_id=pid)
    with patch.object(FaceTrainer, "_read_image_safe", staticmethod(fake_read_img)), patch.object(
        engine, "extract_faces", side_effect=fake_extract
    ):
        res = trainer.train()

    saved_mat = np.load(str(config.get_profile_embeddings_path(pid)))
    # Tüm 12 havuz vektörünün saved_mat içinde (>= 0.99 benzerlikle) eksiksiz bulunduğunu doğrula
    all_pool_included = all(float(np.max(saved_mat @ pv)) >= 0.99 for pv in pool_vecs_train)
    check(
        "FaceTrainer manuel + havuz vektörlerinin tamamını aktif profil vektörlerine dahil etti",
        res.success and res.auto_collected_accepted == 12 and all_pool_included,
        f"saved={saved_mat.shape[0]}, auto_acc={res.auto_collected_accepted}, included={all_pool_included}",
    )

    # 1d) /analyze-batch yeni çeşitlilik eklediğinde canlı bellekteki vektörler anında güncellenir
    live_new_vec = vector_with_cos(v0, 0.65, rng)
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [60, 60, 220, 220], "det_score": 0.88, "embedding": live_new_vec, "kps": turned_kps}
    ]
    # Canlı eşleşme için matriste v0 var; live_new_vec (cos=0.65) v0 ile eşleşir ve havuza eklenip belleğe senkronize olur
    fetcher = ImageFetcher()

    async def fake_fetch(items_map):
        return {k: FetchedMedia(frames=[sharp_img], is_animated=False) for k in items_map}

    fetcher.fetch_batch_media = fake_fetch  # type: ignore[method-assign]
    ac_live = SafeAutoCollector()
    app_api = create_api_app(db, engine, fetcher, ac_live)
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}
    emb_before = engine.embedding_count
    asyncio.run(routes["/analyze-batch"](AnalyzeBatchRequest(items=[BatchItem(id="live1", source="https://ex.com/live.jpg")])))
    emb_after = engine.embedding_count
    has_live_in_mem = float(np.max(engine._target_embeddings @ live_new_vec)) >= 0.999  # noqa: SLF001
    check(
        "/analyze-batch yeni çeşitlilik eklediğinde canlı bellekteki vektörler güncellendi",
        emb_after == emb_before + 1 and has_live_in_mem,
        f"before={emb_before}, after={emb_after}, in_mem={has_live_in_mem}",
    )
    db.close()


# ======================================================================
# 2) Zorlu/Yatık Yüzler, top3_mean Baypas ve ±35° Döndürme Yedeği
# ======================================================================


def test_tilted_detection_top3_bypass_and_rotation_fallback() -> None:
    print("\n=== 2) Zorlu det_score [0.35, 0.50), top3_mean Baypas & ±35° Döndürme ===")
    rng = np.random.default_rng(777)
    db = DatabaseManager(db_path=TMP_ROOT / "tilted_test.db")
    prof = db.create_profile(name="ZorluKisi", enabled=True)
    pid = prof["id"]
    probe = unit(rng.standard_normal(512))

    # 4 vektör: biri 0.66 (>= 0.65), diğerleri 0.10 -> top3_mean = (0.66+0.10+0.10)/3 = 0.287 < 0.37
    mat = np.vstack(
        [
            vector_with_cos(probe, 0.66, rng),
            vector_with_cos(probe, 0.10, rng),
            vector_with_cos(probe, 0.10, rng),
            vector_with_cos(probe, 0.05, rng),
        ]
    ).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(pid)), mat)
    db.update_profile(pid, embedding_count=4)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    # 2a) 0.35 <= det_score < 0.50: max_sim=0.66 >= max(0.45+0.15, 0.60) -> KABUL
    m_high, s_high, pid_high = engine.match_embedding_detailed(probe, threshold=0.45, det_score=0.40)
    check(
        "det_score=0.40 & max_sim=0.66 -> kabul ve top3_mean baypas",
        m_high and pid_high == pid and s_high >= 0.65,
        f"match={m_high}, score={s_high:.3f}, pid={pid_high}",
    )

    # 2b) 0.35 <= det_score < 0.50: max_sim=0.55 < 0.60 -> RED (başkasıyla karışmayı önler)
    probe_mid = vector_with_cos(mat[0], 0.55, rng)
    m_low_sim, _, _ = engine.match_embedding_detailed(probe_mid, threshold=0.45, det_score=0.40)
    check(
        "det_score=0.40 & max_sim=0.55 (< 0.60) -> reddedildi",
        not m_low_sim,
    )

    # 2c) det_score >= 0.50 & max_sim=0.66 (top3_mean=0.287 < 0.37) -> baypas ile KABUL
    m_bypass, _, pid_b = engine.match_embedding_detailed(probe, threshold=0.45, det_score=0.80)
    check(
        "det_score=0.80 & max_sim=0.66 -> top3_mean reddi baypas edildi",
        m_bypass and pid_b == pid,
    )

    # 2d) det_score < 0.35 -> her koşulda RED
    m_too_low, _, _ = engine.match_embedding_detailed(probe, threshold=0.45, det_score=0.34)
    check("det_score=0.34 (< 0.35) -> reddedildi", not m_too_low)

    # 2e) ±35° döndürme yedeği: statik /analyze-batch içinde çalışır, /analyze-frame içinde ÇALIŞMAZ
    call_dims: list[tuple[int, int]] = []
    orig_img = np.zeros((200, 300, 3), dtype=np.uint8)

    def rot_extract(img: np.ndarray):
        call_dims.append((img.shape[0], img.shape[1]))
        # Orijinal boyut (200, 300) ise 0 yüz döndür; döndürülmüş boyutsa yüz döndür
        if img.shape[:2] == (200, 300):
            return []
        return [{"bbox": [80, 60, 180, 160], "det_score": 0.88, "embedding": probe, "kps": None}]

    engine.extract_faces = rot_extract  # type: ignore[method-assign]
    static_res = engine.analyze_image_detailed(orig_img, threshold=0.45, enable_rotation_fallback=True)
    check(
        "Statik görselde 0 yüz -> ±35° döndürme yedeği yüzü yakaladı",
        static_res["match"] is True and len(call_dims) >= 2,
        f"calls={len(call_dims)}, match={static_res['match']}",
    )

    # /analyze-frame doğrudan extract_faces(frame) çağırır -> döndürme yedeği uygulanmaz
    fetcher = ImageFetcher()
    app_api = create_api_app(db, engine, fetcher, SafeAutoCollector(auto_dir=TMP_ROOT / "ac_rot"))
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}
    call_dims.clear()
    engine.extract_faces = lambda img: (call_dims.append((img.shape[0], img.shape[1])) or [])  # type: ignore[method-assign]
    frame_res = asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=make_b64_frame(), stream_id="s_norot")))
    check(
        "/analyze-frame canlı videoda ±35° döndürme yedeği uygulamaz (tek çıkarım)",
        (not frame_res.match) and len(call_dims) == 1,
        f"calls={len(call_dims)}",
    )
    db.close()


# ======================================================================
# 3) DB Migration, Çoklu Eşleşmede 'full' Önceliği, Medya Ekle Diyaloğu & UI
# ======================================================================


def test_blur_mode_migration_api_and_ui(app: QApplication) -> None:
    print("\n=== 3) blur_mode Migration, Çoklu 'full' Önceliği, AddMediaDialog & Kart Seçicisi ===")

    # 3a) Eski DB'de settings.blur_mode='full' varken profiles.blur_mode sütunu yoksa otomatik migration
    mig_db_path = TMP_ROOT / "mig_blur.db"
    conn = sqlite3.connect(str(mig_db_path))
    conn.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);")
    conn.execute("INSERT INTO settings (key, value) VALUES ('blur_mode', 'full');")
    conn.execute(
        """
        CREATE TABLE profiles (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            enabled INTEGER DEFAULT 1,
            mute_audio INTEGER DEFAULT 0,
            embedding_count INTEGER DEFAULT 0,
            avatar_path TEXT,
            blocked_count INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.execute("INSERT INTO profiles (id, name, enabled, embedding_count) VALUES ('eskikisi', 'Eski Kişi', 1, 3);")
    conn.commit()
    conn.close()

    db_mig = DatabaseManager(db_path=mig_db_path)
    p_mig = db_mig.get_profile("eskikisi")
    check(
        "Migration: mevcut profile global blur_mode ('full') varsayılan atandı",
        p_mig is not None and p_mig["blur_mode"] == "full",
        str(p_mig),
    )
    db_mig.set_cached_result("cache_k1", True, 0.9)
    rev_before = db_mig.get_state_revision()
    ok_set = db_mig.set_profile_blur_mode("eskikisi", "face")
    check(
        "set_profile_blur_mode -> DB güncellendi, state_revision arttı, cache temizlendi",
        ok_set
        and db_mig.get_profile("eskikisi")["blur_mode"] == "face"
        and db_mig.get_state_revision() > rev_before
        and db_mig.get_cache_count() == 0,
    )
    db_mig.close()

    # 3b) API çoklu eşleşme önceliği ('face' + 'full' -> 'full'; yalnızca 'face' -> 'face')
    rng = np.random.default_rng(314)
    db = DatabaseManager(db_path=TMP_ROOT / "multi_blur_api.db")
    p_face = db.create_profile(name="YuzKisi", enabled=True, blur_mode="face")
    p_full = db.create_profile(name="TamKisi", enabled=True, blur_mode="full")
    v_face = unit(rng.standard_normal(512))
    v_full = unit(rng.standard_normal(512))
    v_full = unit(v_full - np.dot(v_full, v_face) * v_face)

    np.save(str(config.get_profile_embeddings_path(p_face["id"])), np.vstack([vector_with_cos(v_face, 0.99, rng) for _ in range(3)]).astype(np.float32))
    np.save(str(config.get_profile_embeddings_path(p_full["id"])), np.vstack([vector_with_cos(v_full, 0.99, rng) for _ in range(3)]).astype(np.float32))
    db.update_profile(p_face["id"], embedding_count=3)
    db.update_profile(p_full["id"], embedding_count=3)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    img_fake = np.zeros((200, 300, 3), dtype=np.uint8)
    fetcher = ImageFetcher()

    async def fake_fetch_b(items_map):
        return {k: FetchedMedia(frames=[img_fake], is_animated=False) for k in items_map}

    fetcher.fetch_batch_media = fake_fetch_b  # type: ignore[method-assign]
    app_api = create_api_app(db, engine, fetcher, SafeAutoCollector(auto_dir=TMP_ROOT / "ac_blur"))
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}

    # İki profil birden eşleşince -> 'full'
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [20, 20, 90, 90], "det_score": 0.90, "embedding": v_face, "kps": None},
        {"bbox": [150, 20, 220, 90], "det_score": 0.90, "embedding": v_full, "kps": None},
    ]
    res_both = asyncio.run(routes["/analyze-batch"](AnalyzeBatchRequest(items=[BatchItem(id="b1", source="https://ex.com/both.jpg")])))
    res_both_cached = asyncio.run(routes["/analyze-batch"](AnalyzeBatchRequest(items=[BatchItem(id="b2", source="https://ex.com/both.jpg")])))
    res_frame_both = asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=make_b64_frame(), stream_id="s_both")))
    check(
        "Çoklu eşleşmede (face + full) /analyze-batch (canlı+önbellek) ve /analyze-frame -> 'full'",
        res_both.results["b1"].blur_mode == "full"
        and res_both_cached.results["b2"].blur_mode == "full"
        and res_both_cached.results["b2"].cached is True
        and res_frame_both.blur_mode == "full",
        f"live={res_both.results['b1'].blur_mode}, cached={res_both_cached.results['b2'].blur_mode}, frame={res_frame_both.blur_mode}",
    )

    # Yalnızca face profili eşleşince -> 'face'
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [20, 20, 90, 90], "det_score": 0.90, "embedding": v_face, "kps": None},
    ]
    res_only_face = asyncio.run(routes["/analyze-batch"](AnalyzeBatchRequest(items=[BatchItem(id="f1", source="https://ex.com/face.jpg")])))
    res_frame_face = asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=make_b64_frame(), stream_id="s_face")))
    check(
        "Yalnızca 'face' profili eşleşince /analyze-batch ve /analyze-frame -> 'face'",
        res_only_face.results["f1"].blur_mode == "face" and res_frame_face.blur_mode == "face",
    )

    # 3c) ControlWindow, AddMediaDialog, Dark/Light + TR/EN ve kart içi Yüz/Tümü seçicisi
    class FakeApi:
        auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "ac_ui24")
        is_running = True

        def stop(self, timeout: float = 5.0) -> None:
            pass

    window = ControlWindow(database=db, face_engine=engine, api_server=FakeApi())
    window._refresh_timer.stop()  # noqa: SLF001
    window.show()
    QTest.qWaitForWindowExposed(window)

    card_f = window._cards[p_face["id"]]  # noqa: SLF001
    check("Kart meta satırında /200 gösterimi (TR)", "/200" in card_f.meta_label.text(), card_f.meta_label.text())
    check("Kart seçicisi TR: Yüz / Tümü", card_f.blur_face_button.text() == "Yüz" and card_f.blur_full_button.text() == "Tümü")
    check("Global bulanıklaştırma modu satırı kaldırıldı", not hasattr(window, "_lbl_mode_title"))

    # Light tema + EN dil geçişi
    window.set_theme("light")
    window.set_language("en")
    QTest.qWait(30)
    check("Kart seçicisi EN: Face / Full", card_f.blur_face_button.text() == "Face" and card_f.blur_full_button.text() == "Full")
    check("Kart meta satırında /200 gösterimi (EN)", "Pool" in card_f.meta_label.text() and "/200" in card_f.meta_label.text())

    # AddMediaDialog TR/EN ve Dark/Light kontrolü + otomatik yeniden işleme ve X/Y/Z geri bildirimi
    window.set_theme("dark")
    window.set_language("tr")
    dlg = AddMediaDialog(
        profile_id=p_face["id"],
        profile_name="YuzKisi",
        face_engine=engine,
        database=db,
        theme_name="dark",
        parent=window,
    )
    check(
        "AddMediaDialog TR + Dark tasarım",
        dlg.windowTitle() == "Medya Ekle — YuzKisi"
        and "sağ/sol/yukarı/aşağı" in dlg._lbl_guide.text()  # noqa: SLF001
        and dlg._btn_save.text() == "Ekle ve İşle"  # noqa: SLF001
        and DARK_PALETTE.bg in dlg.styleSheet(),
    )
    dlg.close()

    window.set_theme("light")
    window.set_language("en")
    dlg_en_light = AddMediaDialog(
        profile_id=p_face["id"],
        profile_name="YuzKisi",
        face_engine=engine,
        database=db,
        theme_name="light",
        parent=window,
    )
    check(
        "AddMediaDialog EN + Light tasarım",
        dlg_en_light.windowTitle() == "Add Media — YuzKisi"
        and dlg_en_light._btn_save.text() == "Add & Process"  # noqa: SLF001
        and LIGHT_PALETTE.bg in dlg_en_light.styleSheet(),
    )
    dlg_en_light.close()
    window.set_theme("dark")
    window.set_language("tr")

    # Gerçek AddMediaWorker otomatik yeniden işleme + X fotoğraftan Y tanesinde yüz algılandı, Z tanesinde algılanamadı
    src_photos_dir = TMP_ROOT / "src_photos"
    src_photos_dir.mkdir(parents=True, exist_ok=True)
    p1_path = src_photos_dir / "good1.jpg"
    p2_path = src_photos_dir / "good2.jpg"
    p3_path = src_photos_dir / "noface.jpg"
    for p in (p1_path, p2_path, p3_path):
        p.write_bytes(b"img")

    sharp_img = rng.integers(0, 256, size=(240, 240, 3), dtype=np.uint8)
    # anchor/ içine 1 mevcut fotoğraf da koyalım
    (config.get_profile_anchor_dir(p_face["id"]) / "existing.jpg").write_bytes(b"existing")

    def worker_read(path: Path):
        if path.name == "noface.jpg":
            return np.zeros((240, 240, 3), dtype=np.uint8)
        return sharp_img

    def worker_extract(img: np.ndarray):
        if int(np.sum(img)) == 0:
            return []
        return [{"bbox": [40, 40, 180, 180], "det_score": 0.90, "embedding": v_face, "kps": None}]

    dlg_run = AddMediaDialog(
        profile_id=p_face["id"],
        profile_name="YuzKisi",
        face_engine=engine,
        database=db,
        theme_name="dark",
        parent=window,
    )
    dlg_run._selected_photos = [str(p1_path), str(p2_path), str(p3_path)]  # noqa: SLF001
    rev_pre = db.get_state_revision()
    db.set_cached_result("stale_item", True, 0.8)

    import ui.control_window as cw_mod

    class _FakeSkippedDialog:
        Accepted = 1

        def __init__(self, *_args, **_kwargs):
            pass

        def exec(self):
            return 1

    with patch.object(FaceTrainer, "_read_image_safe", staticmethod(worker_read)), patch.object(
        engine, "extract_faces", side_effect=worker_extract
    ), patch.object(cw_mod, "SkippedPhotosDialog", _FakeSkippedDialog):
        dlg_run._on_save_clicked()  # noqa: SLF001
        if dlg_run._check_worker is not None:  # noqa: SLF001
            dlg_run._check_worker.wait(10000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(30)
        if dlg_run._worker is not None:  # noqa: SLF001
            dlg_run._worker.wait(15000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(50)

    check(
        "AddMediaDialog otomatik yeniden işledi, önbelleği temizledi ve X/Y/Z geri bildirimi üretti",
        dlg_run.completed_result is not None
        and dlg_run.completed_result.success
        and dlg_run.feedback_message == "3 fotoğraftan 2 tanesinde yüz algılandı, 1 tanesinde algılanamadı."
        and db.get_state_revision() > rev_pre
        and db.get_cache_count() == 0,
        dlg_run.feedback_message,
    )
    dlg_run.close()

    # i18n TR/EN anahtar eşitliği
    check("i18n TR ve EN anahtarları birebir eşit", set(TRANSLATIONS["tr"].keys()) == set(TRANSLATIONS["en"].keys()))

    window.shutdown_resources()
    window.close()
    db.close()


# ======================================================================
# 4) Eklenti (extension/content.js & background.js) Sözdizimi ve item.blur_mode Önceliği
# ======================================================================


def test_extension_per_item_blur_mode(app: QApplication) -> None:
    print("\n=== 4) Eklenti V8 Sözdizimi & item.blur_mode Önceliği ===")
    ext_dir = ROOT / "extension"
    bg_src = (ext_dir / "background.js").read_text(encoding="utf-8")
    ct_src = (ext_dir / "content.js").read_text(encoding="utf-8")

    page = QWebEnginePage()
    outcome: dict[str, object] = {}

    js_harness = f"""
    window.__v24Res = null;
    (async () => {{
        try {{
            new Function({json.dumps(bg_src)});
            new Function({json.dumps(ct_src)});

            const ctInstrumented = {json.dumps(ct_src)}.replace(
                "void bootstrap();",
                "window.__v24Ctx = {{ stateCoordinator, imageController, videoScanner, overlayManager }}; void bootstrap();"
            );
            new Function(ctInstrumented)();
            const ctx = window.__v24Ctx;
            ctx.stateCoordinator.applyStatusSignal({{
                online: true,
                enabled: true,
                model_ready: true,
                embedding_count: 3,
                blur_mode: "face",
                session_id: "sess1",
                state_revision: 1,
            }});

            const imgFull = document.createElement("img");
            const imgFace = document.createElement("img");
            const imgFallback = document.createElement("img");
            for (const el of [imgFull, imgFace, imgFallback]) {{
                el.getBoundingClientRect = () => ({{ left: 10, top: 10, right: 210, bottom: 210, width: 200, height: 200 }});
                document.body.appendChild(el);
            }}

            // 1) item.blur_mode = 'full' -> global 'face' olsa bile blurguard-blocked sınıfı uygulanır
            ctx.imageController._applyImageMask(imgFull, true, [[0.2, 0.2, 0.6, 0.6]], "full");
            const fullHasClass = imgFull.classList.contains("blurguard-blocked");
            const fullNoBox = !ctx.overlayManager._entries.has(imgFull);

            // 2) item.blur_mode = 'face' -> yüz kutusu uygulanır, blurguard-blocked uygulanmaz
            ctx.imageController._applyImageMask(imgFace, true, [[0.2, 0.2, 0.6, 0.6]], "face");
            const faceNoClass = !imgFace.classList.contains("blurguard-blocked");
            const faceHasBox = ctx.overlayManager._entries.has(imgFace);

            // 3) item.blur_mode yok -> global blurMode ('face') fallback kullanılır
            ctx.imageController._applyImageMask(imgFallback, true, [[0.2, 0.2, 0.6, 0.6]], null);
            const fallbackHasBox = ctx.overlayManager._entries.has(imgFallback);

            // 4) Video kare yanıtında frame blur_mode='full' global blurMode='face' değerini ezmez
            ctx.stateCoordinator.applyStatusSignal({{
                offline: false,
                match: true,
                blur_mode: "full",
            }});
            const globalPreserved = ctx.stateCoordinator.blurMode === "face";

            ctx.overlayManager.clearAll();
            for (const el of [imgFull, imgFace, imgFallback]) {{
                el.remove();
            }}

            window.__v24Res = JSON.stringify({{
                ok: true,
                fullHasClass,
                fullNoBox,
                faceNoClass,
                faceHasBox,
                fallbackHasBox,
                globalPreserved,
            }});
        }} catch (err) {{
            window.__v24Res = JSON.stringify({{ ok: false, error: String(err) }});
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
    poll_timer.timeout.connect(lambda: page.runJavaScript("window.__v24Res || ''", handle_poll))
    page.loadFinished.connect(lambda _ok: (page.runJavaScript(js_harness), poll_timer.start()))
    page.setHtml("<html><body></body></html>")
    QTimer.singleShot(8000, app.quit)
    app.exec()
    poll_timer.stop()

    res = outcome.get("res")
    if isinstance(res, dict) and res.get("ok"):
        check("extension/content.js & background.js V8 sözdizimi hatasız", True)
        check(
            "item.blur_mode ('full'/'face') global moda göre öncelikli + global fallback korunuyor",
            bool(
                res.get("fullHasClass")
                and res.get("fullNoBox")
                and res.get("faceNoClass")
                and res.get("faceHasBox")
                and res.get("fallbackHasBox")
                and res.get("globalPreserved")
            ),
            str(res),
        )
    else:
        check("Chromium V8 eklenti doğrulaması", False, str(outcome))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_200_diverse_pool_and_trainer()
        test_tilted_detection_top3_bypass_and_rotation_fallback()
        test_blur_mode_migration_api_and_ui(app)
        test_extension_per_item_blur_mode(app)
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
