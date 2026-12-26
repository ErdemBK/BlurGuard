"""
BlurGuard - Yerel FastAPI Sunucusu (core/api_server.py).

Bu modül; Chromium/Brave tarayıcı eklentisiyle yalnızca 127.0.0.1:8765 üzerinden
haberleşen yerel HTTP API sunucusunu, chrome-extension://* CORS kısıtını ve Uvicorn
arka plan iş parçacığı yaşam döngüsünü yönetir. Açı-korumalı otomatik yüz
havuzu (SafeAutoCollector) core/auto_collector.py modülünde tanımlıdır ve geriye
uyumluluk için buradan da dışa aktarılır.

API sözleşmesi (/status, /toggle, /analyze-batch, /analyze-frame) değişmemiştir.
"""

import asyncio
import threading
import time
import uuid
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from config import (
    API_HOST,
    API_PORT,
    APP_NAME,
    APP_VERSION,
    MAX_BATCH_ITEMS,
)
from core.auto_collector import SafeAutoCollector
from core.database import DatabaseManager
from core.face_engine import FaceEngine
from core.image_fetcher import FetchedMedia, ImageFetcher
from core.logger import get_logger
from core.video_tracker import VideoTrackerRegistry

logger = get_logger("core.api_server")

SESSION_ID: str = str(uuid.uuid4())

__all__ = ["ApiServerManager", "SESSION_ID", "SafeAutoCollector", "create_api_app"]


# ======================================================================
# Pydantic API Contract Schemas
# ======================================================================


class StatusResponse(BaseModel):
    """GET /status yanıt şeması."""

    online: bool
    enabled: bool
    paused: bool = False
    model_ready: bool
    embedding_count: int
    provider: str
    threshold: float
    blocked_count: int
    blur_mode: str = "face"
    profile_blocked_counts: dict[str, int] = Field(default_factory=dict)
    session_id: str = ""
    state_revision: int = 1


class ToggleRequest(BaseModel):
    """POST /toggle istek gövdesi."""

    enabled: bool


class ToggleResponse(BaseModel):
    """POST /toggle yanıt şeması."""

    enabled: bool


class BatchItem(BaseModel):
    """POST /analyze-batch içindeki tek bir görsel öğesi."""

    id: str = Field(..., min_length=1, max_length=256)
    source: str = Field(..., min_length=1)


class AnalyzeBatchRequest(BaseModel):
    """POST /analyze-batch istek gövdesi (maksimum 25 öğe)."""

    items: list[BatchItem] = Field(default_factory=list, max_length=MAX_BATCH_ITEMS)


class BatchItemResult(BaseModel):
    """Tek bir görsel analizinin sonuç şeması."""

    match: bool
    score: float
    cached: bool
    boxes: list[list[float]] = Field(default_factory=list)
    failed: bool = False
    blur_mode: str = "face"


class AnalyzeBatchResponse(BaseModel):
    """POST /analyze-batch yanıt şeması."""

    results: dict[str, BatchItemResult]


class CropBox(BaseModel):
    """captureVisibleTab CORS yedeği için kırpma koordinatları."""

    x: float
    y: float
    width: float
    height: float


class AnalyzeFrameRequest(BaseModel):
    """POST /analyze-frame istek gövdesi."""

    frame_base64: str = Field(..., min_length=1)
    crop: Optional[CropBox] = None
    stream_id: Optional[str] = Field(default=None, max_length=128)
    reset: bool = False


class TrackedBox(BaseModel):
    """Video karesindeki kimliği sabitlenmiş yüz kutusu."""

    id: int
    box: list[float]
    profile_id: Optional[str] = None


class AnalyzeFrameResponse(BaseModel):
    """POST /analyze-frame yanıt şeması."""

    match: bool
    score: float
    boxes: list[list[float]] = Field(default_factory=list)
    tracks: list[TrackedBox] = Field(default_factory=list)
    should_mute: bool = False
    blur_mode: str = "face"


# ======================================================================
# FastAPI Uygulama Fabrikası ve Uç Noktalar
# ======================================================================


def create_api_app(
    database: DatabaseManager,
    face_engine: FaceEngine,
    image_fetcher: ImageFetcher,
    auto_collector: SafeAutoCollector,
    session_id: Optional[str] = None,
    video_tracker: Optional[VideoTrackerRegistry] = None,
) -> FastAPI:
    """
    Tüm bağımlılıkları enjekte edilmiş FastAPI uygulamasını oluşturur.
    """
    active_session_id = str(session_id or SESSION_ID)
    active_tracker = video_tracker or VideoTrackerRegistry()
    app = FastAPI(
        title=f"{APP_NAME} Yerel API",
        version=APP_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    # CORS Kısıtı: Yalnızca Chromium/Brave tarayıcı eklentilerinin kökenlerine
    # (chrome-extension://<id>) izin verilir; rastgele web siteleri erişemez.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=r"^chrome-extension://.*$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        allow_private_network=True,
    )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Beklenmeyen tüm API hatalarını loglar ve kontrollü 500 JSON yanıtı döner."""
        logger.error("API isteğinde beklenmeyen hata (%s): %s", request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Yerel analiz sunucusunda iç hata oluştu."},
        )

    @app.get("/status", response_model=StatusResponse)
    async def get_status() -> StatusResponse:
        """Sunucu, model, donanım, eşik ve sayaç durumunu döndürür."""
        try:
            is_paused = database.is_global_paused()
            effective_enabled = database.is_enabled() and (not is_paused)
            return StatusResponse(
                online=True,
                enabled=effective_enabled,
                paused=is_paused,
                model_ready=face_engine.model_ready,
                embedding_count=face_engine.embedding_count,
                provider=face_engine.provider,
                threshold=database.get_threshold(),
                blocked_count=database.get_blocked_count(),
                blur_mode=database.get_blur_mode(),
                profile_blocked_counts=database.get_profile_blocked_counts(),
                session_id=active_session_id,
                state_revision=database.get_state_revision(),
            )
        except Exception as exc:
            logger.error("/status okuma hatası: %s", exc)
            return StatusResponse(
                online=True,
                enabled=False,
                paused=False,
                model_ready=face_engine.model_ready,
                embedding_count=face_engine.embedding_count,
                provider=face_engine.provider,
                threshold=0.45,
                blocked_count=0,
                blur_mode="face",
                profile_blocked_counts={},
                session_id=active_session_id,
                state_revision=1,
            )

    @app.post("/toggle", response_model=ToggleResponse)
    async def post_toggle(payload: ToggleRequest) -> ToggleResponse:
        """
        Toggle protection on or off (contract: {"enabled": bool} -> {"enabled": bool}).

        Global state is derived from per-profile switches:
        - enabled=false -> pauses blocking while preserving per-profile switches
        - enabled=true  -> enables blocking only if at least one profile is enabled with embeddings
        """
        try:
            desired = bool(payload.enabled)
            if not desired:
                database.set_enabled(False)
            else:
                if database.list_profiles():
                    can_enable = database.sync_global_enabled_from_profiles() and face_engine.has_embeddings
                else:
                    # Profil tablosu boşsa eski tekil target_embeddings.npy modu (geriye uyumluluk)
                    can_enable = face_engine.has_embeddings
                if not can_enable:
                    database.set_enabled(False)
                    logger.warning("/toggle reddedildi: anahtarı açık ve vektörü hazır kişi yok.")
                    return ToggleResponse(enabled=False)
                database.set_enabled(True)

            current_state = database.is_enabled()
            logger.info("Engelleme durumu güncellendi: enabled=%s", current_state)
            return ToggleResponse(enabled=current_state)
        except Exception as exc:
            logger.error("/toggle hatası: %s", exc)
            return ToggleResponse(enabled=database.is_enabled())

    @app.post("/analyze-batch", response_model=AnalyzeBatchResponse)
    async def post_analyze_batch(payload: AnalyzeBatchRequest) -> AnalyzeBatchResponse:
        """
        Tarayıcıdan gelen en fazla 25 görseli önbellekten kontrol eder; önbellekte
        olmayanları eşzamanlı indirip/çözüp yüz tanıma motorundan geçirir.
        """
        if not payload.items:
            return AnalyzeBatchResponse(results={})

        # Sistem devre dışıysa veya genel duraklatma aktifse temiz döner; model hazır değilse failed=True döner.
        if not database.is_enabled() or database.is_global_paused():
            inactive_results = {
                item.id: BatchItemResult(match=False, score=0.0, cached=False, boxes=[], failed=False)
                for item in payload.items
            }
            return AnalyzeBatchResponse(results=inactive_results)

        if not face_engine.is_ready_for_blocking:
            not_ready_results = {
                item.id: BatchItemResult(match=False, score=0.0, cached=False, boxes=[], failed=True)
                for item in payload.items
            }
            return AnalyzeBatchResponse(results=not_ready_results)

        start_epoch = database.get_state_revision()
        threshold = database.get_threshold()
        item_hashes: dict[str, str] = {
            item.id: database.compute_source_hash(item.source)
            for item in payload.items
        }

        # 1. Tek SQLite IN sorgusuyla önbellekteki mevcut kayıtları çek
        cached_map = database.get_cached_results_bulk(list(item_hashes.values()))

        results: dict[str, BatchItemResult] = {}
        missing_sources_by_hash: dict[str, str] = {}
        matched_count = 0
        profile_match_counts: dict[str, int] = {}

        for item in payload.items:
            img_hash = item_hashes[item.id]
            cached_entry = cached_map.get(img_hash)
            if cached_entry is not None:
                is_match = bool(cached_entry["is_match"])
                cached_pids = list(cached_entry.get("profile_ids", []))
                if is_match:
                    matched_count += 1
                    for pid in cached_pids:
                        profile_match_counts[pid] = profile_match_counts.get(pid, 0) + 1
                item_blur_mode = (
                    database.resolve_blur_mode_for_profiles(cached_pids)
                    if is_match
                    else "face"
                )
                results[item.id] = BatchItemResult(
                    match=is_match,
                    score=round(float(cached_entry["max_score"]), 4),
                    cached=True,
                    boxes=list(cached_entry.get("boxes", [])),
                    blur_mode=item_blur_mode,
                )
            else:
                if img_hash not in missing_sources_by_hash:
                    missing_sources_by_hash[img_hash] = item.source

        # 2. Önbellekte bulunmayan tekil görselleri eşzamanlı indir/çöz ve analiz et
        if missing_sources_by_hash:
            if hasattr(image_fetcher, "fetch_batch_media"):
                fetched_media = await image_fetcher.fetch_batch_media(missing_sources_by_hash)
            else:
                raw_fetched = await image_fetcher.fetch_batch(missing_sources_by_hash)
                fetched_media = {
                    k: (FetchedMedia(frames=[img], is_animated=False) if img is not None else None)
                    for k, img in raw_fetched.items()
                }

            def _analyze_missing_sync() -> tuple[
                dict[str, tuple[bool, float, list[list[float]], list[str], bool]],
                list[tuple[str, bool, float, list[list[float]], list[str]]],
            ]:
                analyzed_by_hash: dict[str, tuple[bool, float, list[list[float]], list[str], bool]] = {}
                cache_entries: list[tuple[str, bool, float, list[list[float]], list[str]]] = []

                for img_hash, media in fetched_media.items():
                    if media is None or not media.frames:
                        # İndirme/çözme başarısızsa failed=True dön ve önbelleğe ASLA yazma.
                        analyzed_by_hash[img_hash] = (False, 0.0, [], [], True)
                        continue

                    best_score = 0.0
                    is_image_match = False
                    matched_boxes: list[list[float]] = []
                    matched_profile_ids: list[str] = []

                    for frame_img in media.frames:
                        detail = face_engine.analyze_image_detailed(
                            frame_img,
                            threshold=threshold,
                            enable_rotation_fallback=False,
                        )
                        frame_score = float(detail.get("score", 0.0))
                        if frame_score > best_score:
                            best_score = frame_score
                        if detail.get("match"):
                            is_image_match = True
                            matched_boxes = list(detail.get("boxes", []))
                            for pid in detail.get("profile_ids", []):
                                if pid and pid not in matched_profile_ids:
                                    matched_profile_ids.append(pid)
                            # Güvenli Otomatik Veri Toplama: Yalnızca /analyze-batch
                            # içinde ve eşleşen profilin kendi auto_collected/ klasörüne yazar;
                            # yeni anlamlı çeşitlilik eklendiğinde canlı bellekteki vektörü de günceller.
                            for mf in detail.get("matched_faces", []):
                                decision = auto_collector.try_collect_detailed(
                                    image=frame_img,
                                    bbox=mf["bbox"],
                                    det_score=float(mf["det_score"]),
                                    target_similarity=float(mf["score"]),
                                    norm_embedding=mf["embedding"],
                                    profile_id=mf.get("profile_id"),
                                    kps=mf.get("kps"),
                                )
                                if (
                                    decision.action in ("added", "replaced")
                                    and decision.embedding is not None
                                    and hasattr(face_engine, "sync_pool_embedding_to_profile")
                                ):
                                    face_engine.sync_pool_embedding_to_profile(
                                        mf.get("profile_id"),
                                        decision.embedding,
                                        decision.replaced_embedding,
                                    )
                            break

                    rounded_score = max(0.0, round(float(best_score), 4))
                    analyzed_by_hash[img_hash] = (
                        is_image_match,
                        rounded_score,
                        matched_boxes,
                        matched_profile_ids,
                        False,
                    )
                    # Animasyonlu görsellerde match=False sonucunu 14 günlük önbelleğe yazma.
                    if not media.is_animated or is_image_match:
                        cache_entries.append(
                            (img_hash, is_image_match, rounded_score, matched_boxes, matched_profile_ids)
                        )

                return analyzed_by_hash, cache_entries

            analyzed_map, cache_to_insert = await asyncio.to_thread(_analyze_missing_sync)
            if cache_to_insert and database.get_state_revision() == start_epoch:
                database.set_cached_results_bulk(cache_to_insert, expected_revision=start_epoch)

            for item in payload.items:
                if item.id in results:
                    continue
                img_hash = item_hashes[item.id]
                is_match, score, boxes, matched_pids, is_failed = analyzed_map.get(
                    img_hash, (False, 0.0, [], [], True)
                )
                if is_match:
                    matched_count += 1
                    for pid in matched_pids:
                        profile_match_counts[pid] = profile_match_counts.get(pid, 0) + 1
                item_blur_mode = (
                    database.resolve_blur_mode_for_profiles(matched_pids)
                    if is_match
                    else "face"
                )
                results[item.id] = BatchItemResult(
                    match=is_match,
                    score=score,
                    cached=False,
                    boxes=boxes,
                    failed=is_failed,
                    blur_mode=item_blur_mode,
                )

        if matched_count > 0:
            database.increment_blocked_count(matched_count)
        for pid, cnt in profile_match_counts.items():
            database.increment_profile_blocked_count(pid, cnt)

        return AnalyzeBatchResponse(results=results)

    @app.post("/analyze-frame", response_model=AnalyzeFrameResponse)
    async def post_analyze_frame(payload: AnalyzeFrameRequest) -> AnalyzeFrameResponse:
        """
        Aktif video oynatıcısından gelen anlık kareyi çözer (gerekirse kırpar) ve
        stream_id bazlı VideoFaceTracker ile analiz eder.
        Bu uç nokta kesinlikle önbelleğe yazmaz ve otomatik veri toplamaz.
        """
        if not database.is_enabled() or database.is_global_paused() or not face_engine.is_ready_for_blocking:
            active_tracker.clear_all()
            return AnalyzeFrameResponse(match=False, score=0.0, boxes=[], tracks=[], should_mute=False)

        threshold = database.get_threshold()
        state_revision = database.get_state_revision()
        crop_dict = payload.crop.model_dump() if payload.crop is not None else None
        has_custom_analyze = "analyze_image" in getattr(face_engine, "__dict__", {})

        def _analyze_frame_sync() -> dict[str, Any]:
            # decode_frame_base64 önce crop uygular, ardından en-boy oranını koruyarak
            # yeniden boyutlandırır; dolayısıyla frame.shape kırpılmış kareye aittir.
            frame = image_fetcher.decode_frame_base64(payload.frame_base64, crop=crop_dict)
            if frame is None:
                if payload.reset:
                    active_tracker.reset_stream(payload.stream_id)
                return {
                    "match": False,
                    "score": 0.0,
                    "boxes": [],
                    "tracks": [],
                    "profile_ids": [],
                    "newly_matched": False,
                }

            if has_custom_analyze:
                raw_res = face_engine.analyze_image(frame, threshold=threshold)
                raw_boxes = list(raw_res.get("boxes", []))
                raw_pid = raw_res.get("profile_id")
                raw_pids = raw_res.get("profile_ids")
                pids = (
                    [str(pid) for pid in raw_pids if pid]
                    if isinstance(raw_pids, list) and raw_pids
                    else ([str(raw_pid)] if raw_pid else [])
                )
                synth_tracks = [
                    {"id": idx + 1, "box": box, "profile_id": pids[0] if pids else None}
                    for idx, box in enumerate(raw_boxes)
                ]
                return {
                    "match": bool(raw_res.get("match", False)),
                    "score": float(raw_res.get("score", 0.0)),
                    "boxes": raw_boxes,
                    "tracks": synth_tracks,
                    "profile_ids": pids,
                    "newly_matched": bool(raw_res.get("match", False)),
                }

            faces = face_engine.extract_faces(frame)
            return active_tracker.update(
                stream_id=payload.stream_id,
                frame=frame,
                faces=faces,
                face_engine=face_engine,
                threshold=threshold,
                state_revision=state_revision,
                reset=payload.reset,
            )

        try:
            analysis = await asyncio.to_thread(_analyze_frame_sync)
            matched = bool(analysis.get("match", False))
            score = round(float(analysis.get("score", 0.0)), 4)
            boxes = list(analysis.get("boxes", []))
            tracks = [
                TrackedBox(
                    id=int(t["id"]),
                    box=list(t["box"]),
                    profile_id=t.get("profile_id"),
                )
                for t in analysis.get("tracks", [])
            ]
            matched_profile_id = analysis.get("profile_id")
            raw_pids = analysis.get("profile_ids")
            if isinstance(raw_pids, list) and raw_pids:
                matched_profile_ids = [str(pid) for pid in raw_pids if pid]
            elif matched_profile_id:
                matched_profile_ids = [str(matched_profile_id)]
            else:
                matched_profile_ids = []

            should_mute = (
                database.should_mute_for_profiles(matched_profile_ids)
                if matched and matched_profile_ids
                else False
            )
            frame_blur_mode = (
                database.resolve_blur_mode_for_profiles(matched_profile_ids)
                if matched
                else "face"
            )

            if analysis.get("newly_matched"):
                database.increment_blocked_count(1)
                for pid in matched_profile_ids:
                    database.increment_profile_blocked_count(pid, 1)

            return AnalyzeFrameResponse(
                match=matched,
                score=score,
                boxes=boxes,
                tracks=tracks,
                should_mute=should_mute,
                blur_mode=frame_blur_mode,
            )
        except Exception as exc:
            logger.error("/analyze-frame analiz hatası: %s", exc)
            return AnalyzeFrameResponse(match=False, score=0.0, boxes=[], tracks=[], should_mute=False)

    return app


# ======================================================================
# Uvicorn Arka Plan Thread Yöneticisi
# ======================================================================


class _ThreadedUvicornServer(uvicorn.Server):
    """
    PySide6 ana iş parçacığı dışında (daemon thread) çalışan Uvicorn sunucusunun
    sinyal işleyici (signal.signal) kurulumunu devre dışı bırakan alt sınıf.
    """

    def install_signal_handlers(self) -> None:
        """Arka plan thread'lerinde ValueError oluşmaması için sinyal bağlamaz."""
        return


class ApiServerManager:
    """
    FastAPI uygulamasını kendi asyncio döngüsüne sahip bir daemon thread içinde
    başlatan ve uygulama kapanışında port kilidi bırakmadan durduran yönetici.
    """

    def __init__(
        self,
        database: DatabaseManager,
        face_engine: FaceEngine,
        image_fetcher: ImageFetcher,
        auto_collector: Optional[SafeAutoCollector] = None,
        host: str = API_HOST,
        port: int = API_PORT,
    ) -> None:
        self._database = database
        self._face_engine = face_engine
        self._image_fetcher = image_fetcher
        self._auto_collector = auto_collector or SafeAutoCollector()
        self._host = host
        self._port = int(port)

        self._app = create_api_app(
            database=self._database,
            face_engine=self._face_engine,
            image_fetcher=self._image_fetcher,
            auto_collector=self._auto_collector,
        )
        self._server: Optional[_ThreadedUvicornServer] = None
        self._thread: Optional[threading.Thread] = None
        self._started_event = threading.Event()
        self._startup_error: Optional[BaseException] = None
        self._lock = threading.Lock()

    @property
    def auto_collector(self) -> SafeAutoCollector:
        """Otomatik veri toplayıcı örneğine erişim sağlar."""
        return self._auto_collector

    @property
    def is_running(self) -> bool:
        """Sunucu iş parçacığının ve Uvicorn döngüsünün aktif olup olmadığını döner."""
        return (
            self._thread is not None
            and self._thread.is_alive()
            and self._server is not None
            and getattr(self._server, "started", False)
            and not getattr(self._server, "should_exit", False)
        )

    def start(self, wait_timeout: float = 5.0) -> bool:
        """
        Uvicorn sunucusunu ayrı bir daemon thread içinde kendi asyncio event
        loop'u ile başlatır ve soket dinlemeye geçene kadar bekler.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True

            self._started_event.clear()
            self._startup_error = None

            uv_config = uvicorn.Config(
                app=self._app,
                host=self._host,
                port=self._port,
                log_level="warning",
                log_config=None,
                access_log=False,
                lifespan="off",
            )
            self._server = _ThreadedUvicornServer(uv_config)
            self._thread = threading.Thread(
                target=self._run_server_loop,
                name="BlurGuardApiServerThread",
                daemon=True,
            )
            self._thread.start()

        # Sunucu sokete bağlanana veya hata oluşana kadar bekle
        deadline = time.monotonic() + wait_timeout
        while time.monotonic() < deadline:
            if self._startup_error is not None:
                logger.error("API sunucusu başlatılamadı: %s", self._startup_error)
                return False
            if self._server is not None and getattr(self._server, "started", False):
                logger.info("Yerel API sunucusu dinlemede: http://%s:%d", self._host, self._port)
                return True
            if self._thread is not None and not self._thread.is_alive():
                break
            time.sleep(0.05)

        if self._startup_error is not None:
            logger.error("API sunucusu başlatma hatası: %s", self._startup_error)
            return False

        started = self._server is not None and getattr(self._server, "started", False)
        if started:
            logger.info("Yerel API sunucusu dinlemede: http://%s:%d", self._host, self._port)
        else:
            logger.error("API sunucusu %s:%d üzerinde zamanında açılamadı.", self._host, self._port)
        return started

    def _run_server_loop(self) -> None:
        """Daemon thread içinde izole asyncio döngüsüyle Uvicorn'u yürütür."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            assert self._server is not None
            loop.run_until_complete(self._server.serve())
        except BaseException as exc:
            self._startup_error = exc
            logger.error("Uvicorn sunucu döngüsü hatası: %s", exc)
        finally:
            try:
                # Açık aiohttp istemci oturumunu kendi event loop'u içinde kapatıyoruz.
                loop.run_until_complete(self._image_fetcher.close())
            except Exception as exc:
                logger.debug("ImageFetcher kapatma uyarısı: %s", exc)
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            try:
                loop.run_until_complete(loop.shutdown_default_executor())
            except Exception:
                pass
            asyncio.set_event_loop(None)
            loop.close()
            self._started_event.set()

    def stop(self, timeout: float = 5.0) -> None:
        """
        Uvicorn sunucusuna temiz çıkış sinyali (should_exit = True) gönderir ve
        arka plan thread'inin tamamen kapanmasını bekler.
        """
        with self._lock:
            server = self._server
            thread = self._thread

        if server is not None:
            server.should_exit = True

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning("API sunucu thread'i %.1f sn içinde kapanmadı.", timeout)
            else:
                logger.info("Yerel API sunucusu temiz şekilde durduruldu.")

        self._image_fetcher.shutdown_executor()

        with self._lock:
            self._server = None
            self._thread = None
