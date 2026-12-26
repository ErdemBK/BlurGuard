"""
BlurGuard - Otomatik Fotoğraf Bulucu (Web Görsel Arama, Çeşitlilik Sıralaması
ve Onay Penceresi) Kapsamlı Doğrulama Testleri (tests/test_auto_photo_finder.py).

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; $env:NO_ALBUMENTATIONS_UPDATE='1'; .\\.venv\\Scripts\\python.exe -u tests\\test_auto_photo_finder.py
"""

import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_autofind_test_"))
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
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from core.database import DatabaseManager  # noqa: E402
from core.face_engine import FaceEngine  # noqa: E402
from core.trainer import FaceTrainer  # noqa: E402
import core.web_image_finder as wif_mod  # noqa: E402
from core.web_image_finder import (  # noqa: E402
    SearchImageHit,
    WebFaceCandidate,
    WebImageFinder,
    WebSearchSessionResult,
    collect_candidate_urls,
    deduplicate_candidates,
    filter_by_majority_cluster,
    rank_by_farthest_point_diversity,
)
import ui.control_window as cw_mod  # noqa: E402
from core.auto_collector import SafeAutoCollector  # noqa: E402
from ui.control_window import (  # noqa: E402
    AddMediaDialog,
    AddProfileDialog,
    AutoFetchReviewDialog,
    ControlWindow,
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
    rng = np.random.default_rng(sum(color) + len(path.name))
    img = rng.integers(0, 256, size=(240, 240, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(img[:, :, 0] // 2 + color[0] // 2, 0, 255)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def make_candidate(
    name: str,
    emb: np.ndarray,
    det_score: float = 0.85,
    sharpness: float = 180.0,
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quality_score: float | None = None,
) -> WebFaceCandidate:
    q = float(quality_score if quality_score is not None else det_score * np.log1p(sharpness) * 10.0)
    return WebFaceCandidate(
        image_path=TMP_ROOT / f"{name}.jpg",
        source_url=f"https://example.com/{name}.jpg",
        bbox=[40, 40, 180, 180],
        det_score=float(det_score),
        sharpness=float(sharpness),
        quality_score=q,
        embedding=unit(emb),
        kps=None,
        pose=np.array(pose, dtype=np.float32),
    )


# ======================================================================
# 1) Sentetik Vektör & kps Doğrulamaları (Kopya Eleme, Kümeleme, FPS, Bing)
# ======================================================================


def test_synthetic_dedup_clustering_and_fps() -> None:
    print("\n=== 1) Sentetik Kopya Eleme (>0.82), Çoğunluk Kümesi (0.30/0.15) ve FPS ===")
    rng = np.random.default_rng(2026)
    v_main = unit(rng.standard_normal(512))

    # 1a) Kopya eleme (0.87): > 0.87 olanlardan yalnızca en net/yüksek det_score olanı tut, 0.84 korunur
    c_low = make_candidate("dup_low", v_main, det_score=0.62, sharpness=110.0)
    c_high = make_candidate("dup_high", vector_with_cos(v_main, 0.91, rng), det_score=0.95, sharpness=220.0)
    c_mid = make_candidate("mid_angle", vector_with_cos(v_main, 0.84, rng), det_score=0.82, sharpness=170.0)
    c_distinct = make_candidate("distinct", vector_with_cos(v_main, 0.52, rng), det_score=0.80, sharpness=160.0)

    deduped, removed = deduplicate_candidates([c_low, c_high, c_mid, c_distinct], sim_threshold=0.87)
    kept_names = {c.image_path.stem for c in deduped}
    check(
        "Kopya eleme (>0.87) yalnızca en net/yüksek det_score olanı tutar, 0.84 hafif açıyı korur",
        kept_names == {"dup_high", "mid_angle", "distinct"}
        and len(removed) == 1
        and removed[0].image_path.stem == "dup_low",
        f"kept={sorted(kept_names)}, removed={[r.image_path.stem for r in removed]}",
    )

    # 1b) Çoğunluk kümesi (>= 0.30) + düşük eşik (>= 0.15):
    # 12 ana küme + 3 zorlu/şapkalı/gözlüklü (0.18-0.25) + 2 yabancı (< 0.10) = 15 ana havuz (>= 15 olduğu için yabancılar hariç)
    main_group = [
        make_candidate(
            f"main_{i}",
            vector_with_cos(v_main, 0.55 + (i % 4) * 0.06, rng),
            det_score=0.85 + i * 0.005,
            pose=(0.02 * (i % 3), 0.01, 0.0),
        )
        for i in range(12)
    ]
    hat_glasses = [
        make_candidate("hat_1", vector_with_cos(v_main, 0.18, rng), det_score=0.58, pose=(0.35, 0.10, 0.15)),
        make_candidate("glasses_1", vector_with_cos(v_main, 0.22, rng), det_score=0.61, pose=(-0.32, 0.08, -0.10)),
        make_candidate("side_1", vector_with_cos(v_main, 0.24, rng), det_score=0.56, pose=(0.05, 0.28, 0.05)),
    ]
    strangers = [
        make_candidate("stranger_1", vector_with_cos(v_main, 0.04, rng), det_score=0.90),
        make_candidate("stranger_2", vector_with_cos(v_main, -0.05, rng), det_score=0.88),
    ]

    primary_15, outliers_15, centroid = filter_by_majority_cluster(
        main_group + hat_glasses + strangers,
        cluster_threshold=0.30,
        min_main_sim=0.15,
        sufficient_count=15,
    )
    prim_names = {c.image_path.stem for c in primary_15}
    check(
        "Çoğunluk kümesi + 0.15 alt eşik: şapkalı/gözlüklü/yan profiller korunur, <0.15 yabancılar elenir",
        centroid is not None
        and len(primary_15) == 15
        and len(outliers_15) == 0
        and {"hat_1", "glasses_1", "side_1"}.issubset(prim_names)
        and "stranger_1" not in prim_names
        and "stranger_2" not in prim_names,
        f"primary={len(primary_15)}, outliers={len(outliers_15)}",
    )

    # Az aday varsa (<15) <0.15 olanlar en sona bırakılmalı
    primary_small, outliers_small, _ = filter_by_majority_cluster(
        main_group[:5] + strangers,
        cluster_threshold=0.30,
        min_main_sim=0.15,
        sufficient_count=15,
    )
    check(
        "Ana aday <15 olduğunda <0.15 yabancılar hariç tutulmaz, en sona bırakılmak üzere ayrılır",
        len(primary_small) == 5 and len(outliers_small) == 2,
        f"primary={len(primary_small)}, outliers={len(outliers_small)}",
    )

    # 1c) Farthest-Point Sampling çeşitlilik sıralaması:
    # İlk aday en net düz yüz (main_11), hemen ardından gelenler tekrarlı düz yüzler değil farklı açılar olmalı
    ranked = rank_by_farthest_point_diversity(primary_15)
    top5_names = [c.image_path.stem for c in ranked[:5]]
    diverse_in_top5 = sum(1 for n in top5_names if n in {"hat_1", "glasses_1", "side_1"})
    check(
        "FPS ilk adayı en net düz yüz seçer, sonraki adaylarda farklı açı/aksesuarları öne alır",
        ranked[0].image_path.stem.startswith("main_") and diverse_in_top5 >= 2,
        f"top5={top5_names}",
    )

    # 1d) İki katmanlı paralel arama: DDG >= 20 döndürse bile Bing HER ZAMAN paralel çekilip tekilleştirilir
    ddg_hits = [SearchImageHit(f"https://ddg.example/{i}.jpg", source="ddg") for i in range(30)]
    ddg_hits.append(SearchImageHit("https://shared.example/dup.jpg", source="ddg"))
    bing_hits = [SearchImageHit(f"https://bing.example/{i}.jpg", source="bing") for i in range(35)]
    bing_hits.append(SearchImageHit("https://shared.example/dup.jpg", source="bing"))
    with patch.object(wif_mod, "_search_ddg_images", return_value=ddg_hits), patch.object(
        wif_mod, "_search_bing_images", return_value=bing_hits
    ):
        merged_hits = collect_candidate_urls("Test Query", target_count=120)
    check(
        "DDG + Bing HER ZAMAN paralel çekilir ve URL bazlı tekilleştirilir",
        len(merged_hits) == 66
        and any(h.source == "ddg" for h in merged_hits)
        and any(h.source == "bing" for h in merged_hits),
        f"total={len(merged_hits)}",
    )

    # 1e) İlk turda < 24 geçerli aday gelirse 'portre'/'face' ek arama turu tetiklenir
    seen_queries: list[str] = []

    def fake_collect(query: str, **_kwargs):
        seen_queries.append(query)
        if query == "NadirKisi":
            return [SearchImageHit(f"https://ex.com/a_{i}.jpg") for i in range(10)]
        return [SearchImageHit(f"https://ex.com/b_{i}.jpg") for i in range(20)]

    def fake_dl(hits, temp_dir, **_kwargs):
        prefix = _kwargs.get("filename_prefix", "cand")
        out = []
        for idx, h in enumerate(hits):
            p = temp_dir / f"{prefix}_{idx:03d}.jpg"
            p.write_bytes(b"x")
            out.append((p, h.image_url))
        return out

    class FakeEng:
        model_ready = True

    finder_mock = WebImageFinder(FakeEng())  # type: ignore[arg-type]
    call_idx = {"n": 0}

    def fake_scan(_self, downloaded, **_kwargs):
        res = []
        for p, url in downloaded:
            i = call_idx["n"]
            call_idx["n"] += 1
            res.append(make_candidate(f"s_{i}", vector_with_cos(v_main, 0.55 + (i % 5) * 0.05, rng)))
            res[-1].image_path = p
            res[-1].source_url = url
        return res

    with patch.object(wif_mod, "collect_candidate_urls", side_effect=fake_collect), patch.object(
        wif_mod, "_download_candidates_parallel", side_effect=fake_dl
    ), patch.object(WebImageFinder, "_scan_downloaded_faces", fake_scan):
        supp_session = finder_mock.search_and_prepare("NadirKisi")
    supp_session.cleanup()
    check(
        "İlk turda < 24 aday gelirse 'portre' ek arama turu tetiklenir",
        "NadirKisi portre" in seen_queries and len(supp_session.candidates) == 30,
        f"queries={seen_queries}, candidates={len(supp_session.candidates)}",
    )


# ======================================================================
# 2) Gerçek İnternet + Doğrudan-ONNX FaceEngine Uçtan Uca Arama Testi
# ======================================================================


def test_live_internet_search_and_cleanup() -> None:
    print("\n=== 2) Gerçek İnternet Bağlantısı + Doğrudan-ONNX FaceEngine ('Albert Einstein') ===")
    engine = FaceEngine()
    loaded = engine.load_model()
    check("FaceEngine ONNX modeli yüklendi", loaded and engine.model_ready, f"provider={engine.provider}")
    if not loaded:
        return

    finder = WebImageFinder(engine)
    progress_events: list[tuple[int, str]] = []
    session = finder.search_and_prepare(
        query="Albert Einstein",
        progress_callback=lambda p, txt: progress_events.append((p, txt)),
    )
    temp_dir = session.temp_dir
    cand_count = len(session.candidates)
    all_exist = all(c.image_path.is_file() for c in session.candidates)
    check(
        "Canlı arama ('Albert Einstein') birleştirilmiş DDG + Bing hattıyla en az 20+ geçerli tek-yüzlü aday döndürdü",
        cand_count >= 20 and all_exist and session.urls_found >= 30,
        f"urls={session.urls_found}, downloaded={session.downloaded_count}, candidates={cand_count}",
    )

    session.cleanup()
    check(
        "session.cleanup() sonrası geçici klasör diskten tamamen silindi",
        temp_dir is None or not temp_dir.exists(),
    )


# ======================================================================
# 3) AutoFetchReviewDialog + AddProfileDialog + AddMediaDialog UI Testleri
# ======================================================================


def test_review_dialog_and_profile_media_flows(app: QApplication) -> None:
    print("\n=== 3) AutoFetchReviewDialog, AddProfileDialog ve AddMediaDialog (Dark/Light + TR/EN) ===")
    rng = np.random.default_rng(909)
    db = DatabaseManager(db_path=TMP_ROOT / "ui_autofind.db")

    cand_dir = TMP_ROOT / "review_cands"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_objs: list[WebFaceCandidate] = []
    for i in range(25):
        p = cand_dir / f"cand_{i:02d}.jpg"
        make_test_jpg(p, (30 + i * 5, 80, 160))
        cand_objs.append(
            WebFaceCandidate(
                image_path=p,
                source_url=f"https://example.com/{i}.jpg",
                bbox=[40, 40, 180, 180],
                det_score=0.90,
                sharpness=180.0,
                quality_score=100.0,
                embedding=unit(rng.standard_normal(512)),
                kps=None,
                pose=np.zeros((3,), dtype=np.float32),
                sim_to_main=0.70,
            )
        )

    # 3a) AutoFetchReviewDialog: TR + Dark, 5 Hayır + 20 Evet -> otomatik accept()
    i18n.set_language("tr")
    dlg_tr = AutoFetchReviewDialog("Test Person A", cand_objs, theme_name="dark")
    dlg_tr.show()
    QTest.qWaitForWindowExposed(dlg_tr)
    check(
        "AutoFetchReviewDialog TR + Dark: başlangıç 0/20, erken kaydet pasif, önizleme yüklü",
        dlg_tr.approved_count == 0
        and dlg_tr.counter_label.text() == "Onaylanan: 0 / 20"
        and not dlg_tr.finish_early_button.isEnabled()
        and not dlg_tr.preview_label.pixmap().isNull()
        and DARK_PALETTE.bg in dlg_tr.styleSheet(),
    )

    # Sol ok ile 5 adaya Hayır -> kalan havuzdan yenileri gelir
    for _ in range(5):
        QTest.keyClick(dlg_tr, Qt.Key_Left)
    check(
        "5 Hayır (←) sonrası indeks 5'e ilerledi, kalan 20 aday var",
        dlg_tr.current_index == 5 and dlg_tr.remaining_count == 20 and dlg_tr.approved_count == 0,
    )

    # Sağ ok ile 15 onay -> 15+ olunca goalReached='true' & recommended='true'
    for _ in range(15):
        QTest.keyClick(dlg_tr, Qt.Key_Right)
    check(
        "15 Evet (→) sonrası sayaç ve erken kaydetme butonu vurgu stiline geçer",
        dlg_tr.approved_count == 15
        and dlg_tr.counter_label.property("goalReached") == "true"
        and dlg_tr.finish_early_button.isEnabled()
        and dlg_tr.finish_early_button.property("recommended") == "true",
    )

    # 5 onay daha -> 20/20 olunca otomatik Accepted
    for _ in range(5):
        QTest.keyClick(dlg_tr, Qt.Key_Right)
    check(
        "20 onaya ulaşıldığında AutoFetchReviewDialog otomatik tamamlanır",
        dlg_tr.result() == QDialog.Accepted and dlg_tr.approved_count == 20,
    )
    dlg_tr.close()

    # 3b) EN + Light + Erken Kaydetme (1 onay)
    i18n.set_language("en")
    dlg_en = AutoFetchReviewDialog("Sample Profile", cand_objs[:10], theme_name="light")
    dlg_en.yes_button.click()
    check(
        "AutoFetchReviewDialog EN + Light: 1 onayda erken kaydetme aktifleşir",
        dlg_en.windowTitle() == "Auto Photo Review — Sample Profile"
        and dlg_en.approved_count == 1
        and dlg_en.finish_early_button.isEnabled()
        and dlg_en.finish_early_button.text() == "Save Approved (1)"
        and LIGHT_PALETTE.bg in dlg_en.styleSheet(),
    )
    dlg_en.finish_early_button.click()
    check("Erken kaydetme butonu diyaloğu Accepted ile kapatır", dlg_en.result() == QDialog.Accepted)
    dlg_en.close()
    i18n.set_language("tr")

    # 3c) AddProfileDialog mod geçişi + Profil/Arama terimi ayrımı + SuspiciousFaceDialog çıkmadan eğitim
    v_person = unit(rng.standard_normal(512))
    engine = FaceEngine(database=db)
    engine._model_ready = True  # noqa: SLF001
    engine._app = object()  # noqa: SLF001

    def fake_extract(_img: np.ndarray):
        return [{"bbox": [40, 40, 180, 180], "det_score": 0.92, "embedding": v_person, "kps": None}]

    add_dlg = AddProfileDialog(face_engine=engine, database=db, theme_name="dark")
    check("AddProfileDialog varsayılan olarak Otomatik Bul modunda açılır", add_dlg.current_mode == "auto")
    add_dlg._input_name.setText("Sample Profile")  # noqa: SLF001
    check(
        "Profil Adı yazıldığında Arama Terimi otomatik senkronize olur",
        add_dlg._input_search_query.text() == "Sample Profile",  # noqa: SLF001
    )
    add_dlg._input_search_query.setText("Test Query")  # noqa: SLF001
    add_dlg._on_search_query_edited("Test Query")  # noqa: SLF001
    add_dlg._input_name.setText("Test Person A")  # noqa: SLF001
    check(
        "Arama Terimi elle düzenlendikten sonra Profil Adı değişse de korunur",
        add_dlg._input_search_query.text() == "Test Query",  # noqa: SLF001
    )
    add_dlg.set_mode("manual")
    check("Mod seçici Manuel Yükle moduna geçer", add_dlg.current_mode == "manual")
    add_dlg.set_mode("auto")

    # Geçici klasördeki 3 aday ile tam onay -> SuspiciousFaceDialog açılmadan profil oluşmalı
    session_tmp = TMP_ROOT / "mock_session_add"
    session_tmp.mkdir(parents=True, exist_ok=True)
    mock_cands = []
    for i in range(3):
        p = session_tmp / f"ok_{i}.jpg"
        make_test_jpg(p, (80 + i * 20, 100, 120))
        mock_cands.append(
            WebFaceCandidate(
                image_path=p,
                source_url=f"https://example.com/ok_{i}.jpg",
                bbox=[40, 40, 180, 180],
                det_score=0.90,
                sharpness=180.0,
                quality_score=100.0,
                embedding=v_person,
                kps=None,
                pose=np.zeros((3,), dtype=np.float32),
            )
        )
    mock_session = WebSearchSessionResult(query="Test Query", candidates=mock_cands, temp_dir=session_tmp, urls_found=20, downloaded_count=3)

    class MockReview:
        def __init__(self, person_name, candidates, theme_name="dark", parent=None):
            self.approved_paths = [str(c.image_path) for c in candidates]

        def exec(self):
            return QDialog.Accepted

    suspicious_called = []

    class TrapSuspicious:
        def __init__(self, *a, **k):
            suspicious_called.append(True)

        def exec(self):
            return QDialog.Accepted

    with patch.object(WebImageFinder, "search_and_prepare", return_value=mock_session), patch.object(
        cw_mod, "AutoFetchReviewDialog", MockReview
    ), patch.object(cw_mod, "SuspiciousFaceDialog", TrapSuspicious), patch.object(
        engine, "extract_faces", side_effect=fake_extract
    ):
        add_dlg._on_auto_search_clicked()  # noqa: SLF001
        if add_dlg._search_worker is not None:  # noqa: SLF001
            add_dlg._search_worker.wait(10000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(30)
        if add_dlg._worker is not None:  # noqa: SLF001
            add_dlg._worker.wait(15000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(50)

    created_pid = add_dlg.created_result.profile_id if add_dlg.created_result else None
    check(
        "AddProfileDialog Otomatik Bul: SuspiciousFaceDialog çıkmadan profili eğitti ve temp klasörü sildi",
        add_dlg.created_result is not None
        and add_dlg.created_result.success
        and not suspicious_called
        and not session_tmp.exists()
        and created_pid is not None
        and len(list(config.get_profile_anchor_dir(created_pid).iterdir())) == 3,
        f"pid={created_pid}, suspicious={len(suspicious_called)}, tmp_exists={session_tmp.exists()}",
    )
    add_dlg.close()

    # 3d) AddMediaDialog: İsimle Otomatik Ekle sekmesi ile mevcut profili zenginleştirme
    session_tmp_2 = TMP_ROOT / "mock_session_media"
    session_tmp_2.mkdir(parents=True, exist_ok=True)
    extra_cands = []
    for i in range(2):
        p = session_tmp_2 / f"extra_{i}.jpg"
        make_test_jpg(p, (140 + i * 20, 70, 90))
        extra_cands.append(
            WebFaceCandidate(
                image_path=p,
                source_url=f"https://example.com/extra_{i}.jpg",
                bbox=[40, 40, 180, 180],
                det_score=0.91,
                sharpness=185.0,
                quality_score=105.0,
                embedding=v_person,
                kps=None,
                pose=np.zeros((3,), dtype=np.float32),
            )
        )
    mock_session_2 = WebSearchSessionResult(query="Test Query", candidates=extra_cands, temp_dir=session_tmp_2, urls_found=20, downloaded_count=2)

    media_dlg = AddMediaDialog(
        profile_id=created_pid,
        profile_name="Test Person A",
        face_engine=engine,
        database=db,
        theme_name="light",
    )
    media_dlg._switch_tab(1)  # noqa: SLF001
    check(
        "AddMediaDialog 3 sekmeli ve 'İsimle Otomatik Ekle' sekmesinde profil adı varsayılan gelir",
        media_dlg._stack.currentIndex() == 1  # noqa: SLF001
        and media_dlg._input_auto_query.text() == "Test Person A"  # noqa: SLF001
        and LIGHT_PALETTE.bg in media_dlg.styleSheet(),
    )

    with patch.object(WebImageFinder, "search_and_prepare", return_value=mock_session_2), patch.object(
        cw_mod, "AutoFetchReviewDialog", MockReview
    ), patch.object(cw_mod, "SuspiciousFaceDialog", TrapSuspicious), patch.object(
        engine, "extract_faces", side_effect=fake_extract
    ):
        media_dlg._on_auto_search_clicked()  # noqa: SLF001
        if media_dlg._search_worker is not None:  # noqa: SLF001
            media_dlg._search_worker.wait(10000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(30)
        if media_dlg._worker is not None:  # noqa: SLF001
            media_dlg._worker.wait(15000)  # noqa: SLF001
        QApplication.processEvents()
        QTest.qWait(50)

    check(
        "AddMediaDialog İsimle Otomatik Ekle mevcut profili 5 fotoğrafa çıkardı ve temp klasörü sildi",
        media_dlg.completed_result is not None
        and media_dlg.completed_result.success
        and not suspicious_called
        and not session_tmp_2.exists()
        and len(list(config.get_profile_anchor_dir(created_pid).iterdir())) == 5,
    )
    media_dlg.close()

    # 3e) ControlWindow üst başlıktan tepsiye küçült butonu kaldırıldı, X ile tepsiye inme çalışıyor
    class FakeApi:
        auto_collector = SafeAutoCollector(auto_dir=TMP_ROOT / "ac_tray_check")
        is_running = True

        def stop(self, timeout: float = 5.0) -> None:
            pass

    cw = ControlWindow(database=db, face_engine=engine, api_server=FakeApi(), enable_tray=True)
    cw._refresh_timer.stop()  # noqa: SLF001
    cw.show()
    QTest.qWaitForWindowExposed(cw)
    cw.close()
    QApplication.processEvents()
    check(
        "Üst başlıktaki tepsiye küçült butonu kaldırıldı, X ile tepsiye gizleme aktif",
        (not hasattr(cw, "_btn_to_tray"))
        and (not hasattr(cw, "to_tray_button"))
        and (not cw.isVisible())
        and (not cw._shutting_down),  # noqa: SLF001
    )
    cw.shutdown_resources()
    cw.close()

    # 3f) i18n TR/EN anahtar eşitliği
    check("i18n TR ve EN anahtarları birebir eşit", set(TRANSLATIONS["tr"].keys()) == set(TRANSLATIONS["en"].keys()))
    db.close()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_synthetic_dedup_clustering_and_fps()
        test_live_internet_search_and_cleanup()
        test_review_dialog_and_profile_media_flows(app)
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
