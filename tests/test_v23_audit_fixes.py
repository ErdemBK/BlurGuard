"""
BlurGuard v2.3 - Denetim Paketi Doğrulama Testleri (tests/test_v23_audit_fixes.py).

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; .\\.venv\\Scripts\\python.exe tests\\test_v23_audit_fixes.py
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

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_v23_test_"))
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

from core.api_server import AnalyzeBatchRequest, AnalyzeFrameRequest, BatchItem, create_api_app  # noqa: E402
from core.auto_collector import SafeAutoCollector  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine, expand_and_clamp_boxes  # noqa: E402
from core.image_fetcher import FetchedMedia, ImageFetcher  # noqa: E402
from core.trainer import TrainingResult  # noqa: E402
from core.video_tracker import VideoTrackerRegistry  # noqa: E402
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


def make_b64_frame(color: tuple[int, int, int] = (20, 40, 80)) -> str:
    img = np.full((180, 320, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def boxes_overlap(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) + 1e-4 and min(a[3], b[3]) > max(a[1], b[1]) + 1e-4


# ======================================================================
# 1) Komşu Yüz Korumalı Asimetrik Kenar Payı Testleri
# ======================================================================


def test_expand_and_clamp_boxes_and_endpoints() -> None:
    print("\n=== 1) expand_and_clamp_boxes (%30/%15) ve Endpoint Entegrasyonu ===")
    # Komşusuz tek yüz: [200, 200, 300, 300] (100x100) @ 1000x1000
    # Beklenen: x1=170 (0.17), y1=170 (0.17), x2=330 (0.33), y2=315 (0.315)
    single = expand_and_clamp_boxes([[200, 200, 300, 300]], [], 1000, 1000)
    check(
        "Komşusuz asimetrik padding (üst/sol/sağ %30, alt %15)",
        single == [[0.17, 0.17, 0.33, 0.315]],
        str(single),
    )

    # Sağ/sol/üst/alt komşu testleri (taşma = 0)
    neighbors = [
        ("Sağ komşu", [200, 200, 300, 300], [[310, 200, 410, 300]]),
        ("Sol komşu", [200, 200, 300, 300], [[90, 200, 190, 300]]),
        ("Alt komşu", [200, 200, 300, 300], [[200, 305, 300, 405]]),
        ("Üst komşu", [200, 200, 300, 300], [[200, 90, 300, 190]]),
        ("Çapraz komşu", [200, 200, 300, 300], [[315, 305, 415, 405]]),
    ]
    for label, matched, unmatched in neighbors:
        res = expand_and_clamp_boxes([matched], unmatched, 1000, 1000)
        ub_norm = [c / 1000.0 for c in unmatched[0]]
        mb_norm = [c / 1000.0 for c in matched]
        no_leak = len(res) == 1 and not boxes_overlap(res[0], ub_norm)
        raw_preserved = (
            res[0][0] <= mb_norm[0] + 1e-4
            and res[0][1] <= mb_norm[1] + 1e-4
            and res[0][2] >= mb_norm[2] - 1e-4
            and res[0][3] >= mb_norm[3] - 1e-4
        )
        check(f"{label}: komşuya taşma yok ve ham kutu daralmadı", no_leak and raw_preserved, str(res))

    # Kısmi ham örtüşmede dahi ham kutu daralmamalı
    partial = expand_and_clamp_boxes([[200, 200, 300, 300]], [[290, 200, 390, 300]], 1000, 1000)
    check(
        "Kısmi örtüşmede ham yüz kutusu daralmaz (x2 >= 0.30)",
        len(partial) == 1 and partial[0][2] >= 0.30 and partial[0][2] <= 0.3001,
        str(partial),
    )

    # /analyze-batch ve /analyze-frame entegrasyonu (komşu yüz korumalı)
    rng = np.random.default_rng(77)
    db = DatabaseManager(db_path=TMP_ROOT / "boxes_test.db")
    prof = db.create_profile(name="Hedef", enabled=True)
    target_vec = unit(rng.standard_normal(512))
    other_vec = unit(rng.standard_normal(512))
    other_vec = unit(other_vec - np.dot(other_vec, target_vec) * target_vec)
    mat = np.vstack([vector_with_cos(target_vec, 0.99, rng) for _ in range(3)]).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(prof["id"])), mat)
    db.update_profile(prof["id"], embedding_count=3)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [40, 40, 100, 100], "det_score": 0.92, "embedding": target_vec, "kps": None},
        {"bbox": [105, 40, 165, 100], "det_score": 0.90, "embedding": other_vec, "kps": None},
    ]

    fetcher = ImageFetcher()
    fake_img = np.zeros((200, 300, 3), dtype=np.uint8)

    async def fake_fetch_batch_media(items_map):
        return {k: FetchedMedia(frames=[fake_img], is_animated=False) for k in items_map}

    fetcher.fetch_batch_media = fake_fetch_batch_media  # type: ignore[method-assign]
    app_api = create_api_app(db, engine, fetcher, SafeAutoCollector(auto_dir=TMP_ROOT / "ac_boxes"))
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}

    batch_res = asyncio.run(
        routes["/analyze-batch"](AnalyzeBatchRequest(items=[BatchItem(id="i1", source="https://ex.com/a.jpg")]))
    )
    b_box = batch_res.results["i1"].boxes[0]
    check(
        "/analyze-batch komşu yüze taşmadı (x2 <= 105/300 = 0.35)",
        b_box[2] <= 0.3501 and b_box[0] < 40 / 300.0,
        str(b_box),
    )

    frame_res = asyncio.run(
        routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=make_b64_frame(), stream_id="s_box"))
    )
    f_box = frame_res.boxes[0]
    check(
        "/analyze-frame komşu yüze taşmadı (x2 <= 0.35)",
        f_box[2] <= 0.3501 and f_box[0] < 40 / 300.0,
        str(f_box),
    )
    db.close()


# ======================================================================
# 2) VideoFaceTracker & VideoTrackerRegistry Testleri
# ======================================================================


def test_video_face_tracker_and_registry() -> None:
    print("\n=== 2) VideoFaceTracker (Yan Profil, 5 Kare Tolerans, Scene Cut, Hijack, İzolasyon) ===")
    rng = np.random.default_rng(101)
    db = DatabaseManager(db_path=TMP_ROOT / "tracker_test.db")
    prof = db.create_profile(name="KisiA", enabled=True)
    target_vec = unit(rng.standard_normal(512))
    mat = np.vstack([vector_with_cos(target_vec, 0.99, rng) for _ in range(3)]).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(prof["id"])), mat)
    db.update_profile(prof["id"], embedding_count=3)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    fake_now = [100.0]
    registry = VideoTrackerRegistry(ttl_seconds=30.0, max_missed_frames=5, clock=lambda: fake_now[0])
    frame_a = np.full((360, 640, 3), (30, 50, 90), dtype=np.uint8)

    # a) Başlangıçta 2 aynı kişi yüzü -> id 1 ve id 2; sonraki karede tespit sırası ters dönse bile ID sabit!
    f1_box = [60, 60, 140, 140]
    f2_box = [420, 60, 500, 140]
    r1 = registry.update(
        "s1",
        frame_a,
        [
            {"bbox": f1_box, "det_score": 0.92, "embedding": target_vec, "kps": None},
            {"bbox": f2_box, "det_score": 0.90, "embedding": target_vec, "kps": None},
        ],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    r2 = registry.update(
        "s1",
        frame_a,
        [
            {"bbox": [425, 62, 505, 142], "det_score": 0.95, "embedding": target_vec, "kps": None},
            {"bbox": [64, 62, 144, 142], "det_score": 0.88, "embedding": target_vec, "kps": None},
        ],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    ids_r1 = [t["id"] for t in r1["tracks"]]
    ids_r2 = [t["id"] for t in r2["tracks"]]
    id1_stays_left = r2["tracks"][0]["id"] == 1 and r2["tracks"][0]["box"][0] < 0.3
    id2_stays_right = r2["tracks"][1]["id"] == 2 and r2["tracks"][1]["box"][0] > 0.5
    check(
        "Ters sırada gelen 2 yüzde track_id sabit kaldı",
        ids_r1 == [1, 2] and ids_r2 == [1, 2] and id1_stays_left and id2_stays_right,
        f"r2={r2['tracks']}",
    )

    # b) Yan profilde skor eşik altına (0.26 < 0.45) düşse bile kilit korunur
    side_profile_vec = vector_with_cos(target_vec, 0.26, rng)
    r_side = registry.update(
        "s1",
        frame_a,
        [{"bbox": [66, 62, 146, 142], "det_score": 0.68, "embedding": side_profile_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    has_id1_side = any(t["id"] == 1 for t in r_side["tracks"])
    check(
        "Yan profilde (cos=0.26 < 0.45) track_id=1 kilitli kaldı",
        r_side["match"] and has_id1_side,
        str(r_side["tracks"]),
    )

    # c) 5 kare kayıp toleransı -> 5. karede korunur, 6. karede düşer
    kept_5 = True
    for _ in range(5):
        rm = registry.update("s1", frame_a, [], engine, threshold=0.45, state_revision=1)
        if not rm["match"]:
            kept_5 = False
    rm6 = registry.update("s1", frame_a, [], engine, threshold=0.45, state_revision=1)
    check("5 kare kayıpta korundu, 6. karede düştü", kept_5 and not rm6["match"], str(rm6))

    # d) Scene cut (64x36 MAD >= 35) -> anında sıfırlama
    registry.update(
        "s1",
        frame_a,
        [{"bbox": f1_box, "det_score": 0.92, "embedding": target_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    frame_cut = np.full((360, 640, 3), (220, 210, 200), dtype=np.uint8)
    r_cut = registry.update("s1", frame_cut, [], engine, threshold=0.45, state_revision=1)
    check(
        "Scene cut algılandı ve track'ler anında sıfırlandı",
        r_cut["scene_cut"] is True and r_cut["match"] is False,
        str(r_cut),
    )

    # e) ID Hijacking reddi: 1) yüksek det_score ile öne dönen yabancı, 2) art arda < 0.15
    registry.update(
        "s_hijack1",
        frame_a,
        [{"bbox": [100, 100, 200, 200], "det_score": 0.92, "embedding": target_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    stranger_vec = vector_with_cos(target_vec, 0.20, rng)
    frontal_kps = np.array([[130, 135], [170, 135], [150, 155], [135, 175], [165, 175]], dtype=np.float32)
    r_h1 = registry.update(
        "s_hijack1",
        frame_a,
        [{"bbox": [102, 100, 202, 200], "det_score": 0.91, "embedding": stranger_vec, "kps": frontal_kps}],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    check("ID hijacking (öne dönen yabancı) reddedildi", not r_h1["match"], str(r_h1))

    registry.update(
        "s_hijack2",
        frame_a,
        [{"bbox": [100, 100, 200, 200], "det_score": 0.92, "embedding": target_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    very_low_vec = vector_with_cos(target_vec, 0.05, rng)
    r_h2_1 = registry.update(
        "s_hijack2",
        frame_a,
        [{"bbox": [100, 100, 200, 200], "det_score": 0.65, "embedding": very_low_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    r_h2_2 = registry.update(
        "s_hijack2",
        frame_a,
        [{"bbox": [100, 100, 200, 200], "det_score": 0.65, "embedding": very_low_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=1,
    )
    check(
        "ID hijacking (art arda 2 kare < 0.15) kilidi kırdı",
        r_h2_1["match"] and not r_h2_2["match"],
        f"k1={r_h2_1['match']}, k2={r_h2_2['match']}",
    )

    # f) stream_id izolasyonu, TTL temizliği, reset=True, state_revision değişimi
    fake_now[0] += 35.0
    check("30 sn TTL sonrası eski stream'ler temizlendi", registry.active_stream_count() == 0)

    r_iso_a = registry.update(
        "tabA",
        frame_a,
        [{"bbox": [100, 100, 200, 200], "det_score": 0.92, "embedding": target_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=2,
    )
    r_iso_b = registry.update("tabB", frame_a, [], engine, threshold=0.45, state_revision=2)
    check(
        "stream_id izolasyonu: tabA eşleşirken tabB temiz",
        r_iso_a["match"] and not r_iso_b["match"],
    )
    r_reset = registry.update("tabA", frame_a, [], engine, threshold=0.45, state_revision=2, reset=True)
    check("reset=True stream track'ini sıfırlar", not r_reset["match"])

    registry.update(
        "tabA",
        frame_a,
        [{"bbox": [100, 100, 200, 200], "det_score": 0.92, "embedding": target_vec, "kps": None}],
        engine,
        threshold=0.45,
        state_revision=2,
    )
    r_rev = registry.update("tabA", frame_a, [], engine, threshold=0.45, state_revision=3)
    check("state_revision değişimi tüm track'leri sıfırlar", not r_rev["match"])

    # g) /analyze-frame paralel 2 stream'de blocked_count yalnızca stream başına 1 artar
    engine.extract_faces = lambda _img: [  # type: ignore[method-assign]
        {"bbox": [80, 50, 160, 130], "det_score": 0.92, "embedding": target_vec, "kps": None}
    ]
    app_api = create_api_app(db, engine, ImageFetcher(), SafeAutoCollector(auto_dir=TMP_ROOT / "ac_tr"))
    routes = {r.path: r.endpoint for r in app_api.routes if hasattr(r, "endpoint")}
    b64 = make_b64_frame()
    before_cnt = db.get_blocked_count()
    asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=b64, stream_id="vid_1")))
    asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=b64, stream_id="vid_1")))
    asyncio.run(routes["/analyze-frame"](AnalyzeFrameRequest(frame_base64=b64, stream_id="vid_2")))
    after_cnt = db.get_blocked_count()
    check(
        "blocked_count stream bazlı tekil arttı (+2)",
        after_cnt - before_cnt == 2,
        f"before={before_cnt}, after={after_cnt}",
    )

    db.close()


# ======================================================================
# 3) delete_profile Hata Toleransı & UI Yeniden İşleme Testleri
# ======================================================================


def test_delete_profile_resilience_and_ui(app: QApplication) -> None:
    print("\n=== 3) delete_profile Hata Toleransı & ControlWindow Temizliği ===")
    rng = np.random.default_rng(55)
    db = DatabaseManager(db_path=TMP_ROOT / "del_test.db")
    p1 = db.create_profile(name="Silinecek Kisi", enabled=True)
    pid = p1["id"]
    mat = np.vstack([unit(rng.standard_normal(512)) for _ in range(3)]).astype(np.float32)
    np.save(str(config.get_profile_embeddings_path(pid)), mat)
    db.update_profile(pid, embedding_count=3)
    db.sync_global_enabled_from_profiles()
    db.set_cached_result("h1", True, 0.9)
    rev_before = db.get_state_revision()

    with patch("core.database.shutil.rmtree", side_effect=PermissionError("kilitli dosya")):
        ok = db.delete_profile(pid, remove_files=True, clear_cache_on_delete=True)

    check(
        "shutil.rmtree hata verse bile DB silindi, cache temizlendi, revision arttı, enabled=False",
        ok
        and db.get_profile(pid) is None
        and db.get_cache_count() == 0
        and db.get_state_revision() > rev_before
        and not db.is_enabled(),
    )

    # UI: _start_retrain_profile profil adını göstermeli ve _on_retrain_finished çift revision basmamalı
    p2 = db.create_profile(name="Test Person B", enabled=True)
    np.save(str(config.get_profile_embeddings_path(p2["id"])), mat)
    db.update_profile(p2["id"], embedding_count=3)
    db.sync_global_enabled_from_profiles()

    engine = FaceEngine(database=db)
    engine.reload_embeddings()
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    class FakeApi:
        auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "ac_ui")
        is_running = True

        def stop(self, timeout: float = 5.0) -> None:
            pass

    window = ControlWindow(database=db, face_engine=engine, api_server=FakeApi())
    window._refresh_timer.stop()  # noqa: SLF001

    with patch("ui.control_window.TrainingWorker.start", lambda self: None):
        window._start_retrain_profile(p2["id"])  # noqa: SLF001
    status_text = window._lbl_status_msg.text()  # noqa: SLF001
    check(
        "Yeniden işleme durum satırında slug yerine profil adı gösterilir",
        "Test Person B" in status_text,
        status_text,
    )
    if window._training_worker is not None:  # noqa: SLF001
        rev_pre = db.get_state_revision()
        window._on_retrain_finished(TrainingResult(success=True, cancelled=False, message="Tamam"))  # noqa: SLF001
        check(
            "_on_retrain_finished çift state_revision artışı yapmaz",
            db.get_state_revision() == rev_pre,
        )

    window.shutdown_resources()
    window.close()
    db.close()


# ======================================================================
# 4) Eklenti (manifest, background.js, content.js, styles.css) Doğrulaması
# ======================================================================


def test_extension_v23(app: QApplication) -> None:
    print("\n=== 4) Eklenti V8/CSSOM & Yeni Davranış Testleri ===")
    ext_dir = ROOT / "extension"
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    perms = manifest.get("permissions", [])
    check(
        "manifest.json geçerli ve kullanılmayan 'storage' izni kaldırıldı",
        manifest.get("manifest_version") == 3 and "storage" not in perms and "tabs" in perms,
        str(perms),
    )

    bg_src = (ext_dir / "background.js").read_text(encoding="utf-8")
    ct_src = (ext_dir / "content.js").read_text(encoding="utf-8")
    css_src = (ext_dir / "styles.css").read_text(encoding="utf-8")

    check(
        "background.js: OFFLINE_BACKOFF_MS == 1500 ve ölü metotlar yok",
        "OFFLINE_BACKOFF_MS = 1500" in bg_src
        and "_persistStatusSafe" not in bg_src
        and "_broadcastActivated" not in bg_src,
    )
    check(
        "content.js: PADDING=0, CLEAN_FRAMES=1, willReadFrequently: true",
        "FACE_BOX_PADDING_RATIO = 0;" in ct_src
        and "CLEAN_FRAMES_THRESHOLD = 1;" in ct_src
        and "willReadFrequently: true" in ct_src,
    )

    page = QWebEnginePage()
    outcome: dict[str, object] = {}

    js_harness = f"""
    window.__v23Res = null;
    (async () => {{
        try {{
            new Function({json.dumps(bg_src)});
            new Function({json.dumps(ct_src)});

            const sheet = new CSSStyleSheet();
            sheet.replaceSync({json.dumps(css_src)});

            // 1) background.js: önbellek öncelikli analyzeBatch + getStatus(true) backoff bypass
            const chromeMock = {{
                runtime: {{ id: "bg-ext", lastError: null, onMessage: {{ addListener: () => {{}} }} }},
                tabs: {{
                    get: (_id, cb) => cb(null),
                    update: (_id, _p, cb) => cb && cb(null),
                    query: (_q, cb) => cb([]),
                    onUpdated: {{ addListener: () => {{}} }},
                    onRemoved: {{ addListener: () => {{}} }},
                }},
            }};
            const calls = [];
            const origFetch = window.fetch;
            window.fetch = async (url, opts) => {{
                const u = String(url);
                calls.push({{ u, body: opts && opts.body ? JSON.parse(opts.body) : null }});
                if (u.endsWith("/status")) {{
                    return new Response(JSON.stringify({{
                        online: true, enabled: true, model_ready: true, embedding_count: 3
                    }}), {{ status: 200 }});
                }}
                if (u.endsWith("/analyze-batch")) {{
                    const items = JSON.parse(opts.body).items;
                    if (items.some(i => i.source.startsWith("http"))) {{
                        return new Response(JSON.stringify({{
                            results: {{
                                a: {{ match: true, score: 0.9, cached: true, boxes: [[0.1,0.1,0.3,0.3]], failed: false }},
                                b: {{ match: false, score: 0.0, cached: false, boxes: [], failed: true }},
                            }}
                        }}), {{ status: 200 }});
                    }}
                    return new Response(JSON.stringify({{
                        results: {{
                            b: {{ match: true, score: 0.85, cached: false, boxes: [[0.2,0.2,0.4,0.4]], failed: false }},
                        }}
                    }}), {{ status: 200 }});
                }}
                if (u === "https://cdn.example/fail.jpg") {{
                    return new Response(new Uint8Array([1, 2, 3, 4]).buffer, {{
                        status: 200,
                        headers: {{ "content-type": "image/jpeg" }},
                    }});
                }}
                return new Response("", {{ status: 404 }});
            }};

            const bgFactory = new Function("chrome", {json.dumps(bg_src)} + "\\nreturn {{ apiBridge }};");
            const {{ apiBridge }} = bgFactory(chromeMock);

            // Backoff içindeyken force=true bypass etmeli
            apiBridge._enterOfflineBackoff();
            const forcedStatus = await apiBridge.getStatus(true, false);
            const bypassOk = forcedStatus && forcedStatus.online === true && forcedStatus.offline === false;

            const batchOut = await apiBridge.analyzeBatch([
                {{ id: "a", source: "https://cdn.example/cached.jpg" }},
                {{ id: "b", source: "https://cdn.example/fail.jpg" }},
            ]);
            const batchCalls = calls.filter(c => c.u.endsWith("/analyze-batch"));
            const firstSentRawUrls = batchCalls.length === 2
                && batchCalls[0].body.items.every(i => i.source.startsWith("https://"));
            const secondSentOnlyFailedAsDataUri = batchCalls.length === 2
                && batchCalls[1].body.items.length === 1
                && batchCalls[1].body.items[0].id === "b"
                && batchCalls[1].body.items[0].source.startsWith("data:image/jpeg;base64,");
            const mergedOk = batchOut.results.a.match === true && batchOut.results.b.match === true;

            window.fetch = origFetch;

            // 2) content.js: FaceOverlayManager sabit track_id DOM eşleştirmesi
            const ctInstrumented = {json.dumps(ct_src)}.replace(
                "void bootstrap();",
                "window.__testOverlayMgr = overlayManager; void bootstrap();"
            );
            new Function(ctInstrumented)();
            const mgr = window.__testOverlayMgr;
            const vid = document.createElement("video");
            vid.getBoundingClientRect = () => ({{ left: 0, top: 0, right: 640, bottom: 360, width: 640, height: 360 }});
            document.body.appendChild(vid);

            mgr.setTrackedBoxes(vid, [
                {{ id: 1, box: [0.1, 0.1, 0.2, 0.2] }},
                {{ id: 2, box: [0.6, 0.1, 0.7, 0.2] }},
            ]);
            const entry1 = mgr._entries.get(vid);
            const div1 = entry1.items.get("1").div;
            const div2 = entry1.items.get("2").div;

            // Sıra ters gelse bile aynı track_id aynı HTMLDivElement'i korur!
            mgr.setTrackedBoxes(vid, [
                {{ id: 2, box: [0.62, 0.1, 0.72, 0.2] }},
                {{ id: 1, box: [0.12, 0.1, 0.22, 0.2] }},
            ]);
            const sameDivs = entry1.items.get("1").div === div1 && entry1.items.get("2").div === div2;
            mgr.clearAll();
            vid.remove();

            window.__v23Res = JSON.stringify({{
                ok: true,
                cssRules: sheet.cssRules.length,
                bypassOk,
                firstSentRawUrls,
                secondSentOnlyFailedAsDataUri,
                mergedOk,
                sameDivs,
            }});
        }} catch (err) {{
            window.__v23Res = JSON.stringify({{ ok: false, error: String(err) }});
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
    poll_timer.timeout.connect(lambda: page.runJavaScript("window.__v23Res || ''", handle_poll))
    page.loadFinished.connect(lambda _ok: (page.runJavaScript(js_harness), poll_timer.start()))
    page.setHtml("<html><body></body></html>")
    QTimer.singleShot(8000, app.quit)
    app.exec()
    poll_timer.stop()

    res = outcome.get("res")
    if isinstance(res, dict) and res.get("ok"):
        check("V8 sözdizimi & CSSOM hatasız", int(res.get("cssRules", 0)) >= 3, str(res))
        check("getStatus(true) offline backoff bypass çalışıyor", bool(res.get("bypassOk")))
        check(
            "analyzeBatch: önce ham URL, yalnızca failed=true için ikincil Base64 isteği",
            bool(
                res.get("firstSentRawUrls")
                and res.get("secondSentOnlyFailedAsDataUri")
                and res.get("mergedOk")
            ),
            str(res),
        )
        check("FaceOverlayManager.setTrackedBoxes sabit div eşleştirmesi", bool(res.get("sameDivs")))
    else:
        check("Chromium V8 eklenti davranışı", False, str(outcome))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_expand_and_clamp_boxes_and_endpoints()
        test_video_face_tracker_and_registry()
        test_delete_profile_resilience_and_ui(app)
        test_extension_v23(app)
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
