"""
BlurGuard - Çoklu Profilli Masaüstü Kontrol Penceresi (ui/control_window.py).

Bu modül; Linear / Raycast / Windows 11 Fluent 2 estetiğinde tasarlanmış,
karanlık (Nötr Mat Karbon) ve aydınlık (Temiz Kağıt) tema destekli, Türkçe /
İngilizce anlık dil geçişli PySide6 kontrol penceresini yönetir.

Mevcut tüm işlevler eksiksiz korunur:
- Çoklu profil ekleme, silme, '+ Foto/Video' ekleme, yeniden işleme
- Kişi bazlı engelleme ve 'Sesi Engelle' anahtarları, sayaç ve havuz takibi
- Bulanıklaştırma modu (Sadece Yüz / Tüm İçerik) ve Yüz Benzerlik Eşiği
- Önbellek temizleme ve zombi süreç bırakmayan temiz kapanış
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QFont,
    QHideEvent,
    QImage,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPixmap,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from config import (
    APP_NAME,
    APP_VERSION,
    AUTO_COLLECT_MAX_IMAGES,
    MAX_SIMILARITY_THRESHOLD,
    MIN_SIMILARITY_THRESHOLD,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    get_profile_anchor_dir,
    get_profile_auto_collected_dir,
    get_profile_dir,
    get_profile_embeddings_path,
    get_profile_videos_dir,
)
from core.database import DatabaseManager
from core.logger import get_logger
from core.startup_manager import WindowsStartupManager
from ui.i18n import format_percent, i18n, tr
from ui.theme import (
    apply_windows_titlebar_theme,
    build_stylesheet,
    get_palette,
    make_app_icon,
    make_clear_icon,
    make_pause_icon,
    make_play_icon,
    make_search_icon,
    make_theme_icon,
)
from ui.toggle_switch import ToggleSwitch

if TYPE_CHECKING:
    from core.api_server import ApiServerManager
    from core.face_engine import FaceEngine
    from core.trainer import FaceTrainer, TrainingResult
    from core.web_image_finder import WebFaceCandidate, WebImageFinder, WebSearchSessionResult

logger = get_logger("ui.control_window")


def _load_trainer_classes() -> tuple[type["FaceTrainer"], type["TrainingResult"]]:
    """
    scikit-learn/scipy/PIL gibi ağır eğitim bağımlılıklarını açılışta değil,
    yalnızca eğitim veya fotoğraf kontrolü gerektiğinde tembel olarak yükler.
    """
    from core.trainer import FaceTrainer, TrainingResult

    return FaceTrainer, TrainingResult


def _load_web_finder_classes() -> tuple[type["WebImageFinder"], type["WebSearchSessionResult"]]:
    """Web görsel arama ve çeşitlilik motorunu yalnızca gerektiğinde tembel yükler."""
    from core.web_image_finder import WebImageFinder, WebSearchSessionResult

    return WebImageFinder, WebSearchSessionResult


def make_circular_avatar_pixmap(
    avatar_path: Optional[str | Path],
    name: str,
    size: int = 44,
    theme_name: str = "dark",
) -> QPixmap:
    """
    Profilin avatar.jpg dosyasını bellekten okuyarak pürüzsüz yuvarlak maskeli
    QPixmap üretir; avatar yoksa profil adının baş harfinden aktif temaya uyumlu
    nötr yuvarlak rozet çizer.

    Not: Dosya kilidi bırakmamak için Path.read_bytes() -> QImage.fromData()
    kullanılır; böylece profil silinirken Windows'ta dosya kilitli kalmaz.
    """
    palette = get_palette(theme_name)
    output = QPixmap(size, size)
    output.fill(Qt.transparent)

    source_image: Optional[QImage] = None
    if avatar_path:
        path_obj = Path(avatar_path)
        if path_obj.is_file():
            try:
                raw_bytes = path_obj.read_bytes()
                img = QImage.fromData(raw_bytes)
                if not img.isNull():
                    source_image = img
            except Exception as exc:
                logger.debug("Avatar okunamadı (%s): %s", path_obj, exc)

    painter = QPainter(output)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

    clip_path = QPainterPath()
    clip_path.addEllipse(1, 1, size - 2, size - 2)
    painter.setClipPath(clip_path)

    if source_image is not None:
        scaled = source_image.scaled(
            size,
            size,
            Qt.KeepAspectRatioByExpanding,
            Qt.SmoothTransformation,
        )
        offset_x = (scaled.width() - size) // 2
        offset_y = (scaled.height() - size) // 2
        painter.drawImage(0, 0, scaled, offset_x, offset_y, size, size)
    else:
        painter.fillPath(clip_path, QColor(palette.elevated))
        painter.setPen(QColor(palette.text_primary))
        font = QFont("Segoe UI Variable", max(11, size // 3), QFont.DemiBold)
        painter.setFont(font)
        initial = (name.strip()[:1] or "?").upper()
        painter.drawText(0, 0, size, size, Qt.AlignCenter, initial)

    # İnce dairesel çerçeve çizgisi
    painter.setClipping(False)
    painter.setPen(QColor(palette.border))
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return output


_TURKISH_CHAR_MAP = str.maketrans(
    {
        "İ": "i",
        "I": "i",
        "ı": "i",
        "Ş": "s",
        "ş": "s",
        "Ğ": "g",
        "ğ": "g",
        "Ü": "u",
        "ü": "u",
        "Ö": "o",
        "ö": "o",
        "Ç": "c",
        "ç": "c",
    }
)


def normalize_search_text(text: str) -> str:
    """Türkçe karakter ve büyük/küçük harf duyarsız arama için metni normalleştirir."""
    return str(text or "").translate(_TURKISH_CHAR_MAP).casefold().strip()


class StatusDotWidget(QWidget):
    """Üst başlık çubuğundaki durum hapının solunda yer alan canlı durum noktası."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self._color = QColor("#8E8E93")

    def set_color(self, color_hex: str) -> None:
        new_color = QColor(color_hex)
        if new_color != self._color:
            self._color = new_color
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(1.5, 1.5, 7.0, 7.0)
        painter.end()


class StatusPillButton(QPushButton):
    """Üst başlıktaki tek tıkla duraklat / devam ettir durum hapı butonu."""

    def sizeHint(self) -> QSize:  # noqa: N802
        layout = self.layout()
        if layout is not None:
            return layout.sizeHint()
        return super().sizeHint()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()


def copy_files_unique_paths(src_paths: list[str], dst_dir: Path) -> list[Path]:
    """
    Seçilen dosyaları hedef klasöre kopyalar; aynı adlı dosya varsa üzerine
    yazmak yerine '_2', '_3' gibi son eklerle benzersiz ad üretir ve kopyalanan
    hedef yolların listesini döndürür.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied_paths: list[Path] = []
    for raw_src in src_paths:
        src = Path(raw_src)
        if not src.is_file():
            continue
        try:
            target = dst_dir / src.name
            if target.exists():
                idx = 2
                while (dst_dir / f"{src.stem}_{idx}{src.suffix}").exists():
                    idx += 1
                target = dst_dir / f"{src.stem}_{idx}{src.suffix}"
            shutil.copy2(str(src), str(target))
            copied_paths.append(target)
        except OSError as exc:
            logger.warning("Dosya kopyalanamadı (%s -> %s): %s", src, dst_dir, exc)
    return copied_paths


def copy_files_unique(src_paths: list[str], dst_dir: Path) -> int:
    """Seçilen dosyaları benzersiz adlarla kopyalar ve kopyalanan dosya sayısını döner."""
    return len(copy_files_unique_paths(src_paths, dst_dir))


def split_media_paths(paths: list[str]) -> tuple[list[str], list[str]]:
    """Seçilen dosya yollarını uzantıya göre (fotoğraflar, videolar) olarak ayırır."""
    image_exts = {ext.lower() for ext in SUPPORTED_IMAGE_EXTENSIONS}
    video_exts = {ext.lower() for ext in SUPPORTED_VIDEO_EXTENSIONS}
    photos = [p for p in paths if Path(p).suffix.lower() in image_exts]
    videos = [p for p in paths if Path(p).suffix.lower() in video_exts]
    return photos, videos


class MediaImportWorker(QThread):
    """
    '+ Foto/Video' ile seçilen fotoğrafları profilin anchor/, videoları raw_videos/
    klasörüne arayüzü dondurmadan kopyalayan QThread işçisi.
    """

    progress_changed = Signal(int, str)
    import_finished = Signal(str, int, int, str)  # profile_id, foto, video, hata_mesajı

    def __init__(
        self,
        profile_id: str,
        photo_paths: list[str],
        video_paths: list[str],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_id = profile_id
        self._photo_paths = list(photo_paths)
        self._video_paths = list(video_paths)

    def run(self) -> None:
        copied_photos = 0
        copied_videos = 0
        error_text = ""
        try:
            if self._photo_paths:
                self.progress_changed.emit(
                    10, tr("worker.copying_photos", count=len(self._photo_paths))
                )
                copied_photos = copy_files_unique(
                    self._photo_paths, get_profile_anchor_dir(self._profile_id)
                )
            if self._video_paths:
                self.progress_changed.emit(
                    50, tr("worker.copying_videos", count=len(self._video_paths))
                )
                copied_videos = copy_files_unique(
                    self._video_paths, get_profile_videos_dir(self._profile_id)
                )
            self.progress_changed.emit(100, tr("worker.copy_done"))
        except Exception as exc:
            logger.error("Medya içe aktarımı hatası (id=%s): %s", self._profile_id, exc)
            error_text = str(exc)
        self.import_finished.emit(self._profile_id, copied_photos, copied_videos, error_text)


class TrainingWorker(QThread):
    """
    Belirli bir profil için eğitim boru hattını arayüzü dondurmadan ayrı bir
    iş parçacığında yürüten ve iptal sinyali destekleyen QThread sınıfı.
    """

    progress_changed = Signal(int, str)
    training_finished = Signal(object)

    def __init__(
        self,
        face_engine: FaceEngine,
        database: DatabaseManager,
        profile_id: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._face_engine = face_engine
        self._database = database
        self._profile_id = profile_id
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Eğitim döngüsüne iptal sinyali gönderir."""
        self._cancel_event.set()

    def run(self) -> None:
        """Arka plan iş parçacığında FaceTrainer.train() metodunu çalıştırır."""
        face_trainer_cls, training_result_cls = _load_trainer_classes()
        try:
            trainer = face_trainer_cls(
                face_engine=self._face_engine,
                database=self._database,
                profile_id=self._profile_id,
            )
            result = trainer.train(
                progress_callback=self._emit_progress,
                cancel_event=self._cancel_event,
            )
        except Exception as exc:
            logger.error("Eğitim işçisinde beklenmeyen hata: %s", exc)
            result = training_result_cls(
                success=False,
                cancelled=False,
                message=tr("worker.train_error", error=exc),
                profile_id=self._profile_id,
            )
        self.training_finished.emit(result)

    def _emit_progress(self, percent: int, status_text: str) -> None:
        self.progress_changed.emit(int(percent), str(status_text))


class WebImageSearchWorker(QThread):
    """
    Kişi adı veya lakabına göre internetten aday fotoğrafları arayan, paralel
    indirip doğrudan-ONNX FaceEngine ile tarayan ve çeşitlilik sıralaması
    yapan arka plan QThread işçisi.
    """

    progress_changed = Signal(int, str)
    search_finished = Signal(object)

    def __init__(
        self,
        query: str,
        face_engine: FaceEngine,
        existing_embeddings: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._query = query
        self._face_engine = face_engine
        self._existing_embeddings = existing_embeddings
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Arama/indirme/tarama boru hattına anında iptal sinyali gönderir."""
        self._cancel_event.set()

    def run(self) -> None:
        finder_cls, session_result_cls = _load_web_finder_classes()
        try:
            finder = finder_cls(self._face_engine)
            result = finder.search_and_prepare(
                query=self._query,
                existing_embeddings=self._existing_embeddings,
                progress_callback=lambda p, txt: self.progress_changed.emit(int(p), str(txt)),
                cancel_event=self._cancel_event,
            )
        except Exception as exc:
            logger.error("Web fotoğraf arama işçisinde hata: %s", exc)
            result = session_result_cls(query=self._query, error=str(exc))
        self.search_finished.emit(result)


class EngineStartupWorker(QThread):
    """
    Loads FaceEngine (ONNX sessions + warmup) and starts the local FastAPI/Uvicorn
    server in a background QThread so the main window appears immediately.
    """

    startup_finished = Signal(object, object, bool, bool, str, float)

    def __init__(
        self,
        database: DatabaseManager,
        host: str,
        port: int,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._database = database
        self._host = host
        self._port = int(port)
        self._cancel_event = threading.Event()
        self.face_engine: Optional["FaceEngine"] = None
        self.api_server: Optional["ApiServerManager"] = None

    def cancel(self) -> None:
        """Signal early cancellation if the window closes before model load finishes."""
        self._cancel_event.set()

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            from core.api_server import ApiServerManager
            from core.face_engine import FaceEngine
            from core.image_fetcher import ImageFetcher

            if self._cancel_event.is_set():
                self.startup_finished.emit(None, None, False, False, "cancelled", 0.0)
                return

            fe = FaceEngine(
                model_name=self._database.get_model_name(),
                database=self._database,
            )
            self.face_engine = fe
            model_ok = fe.load_model(
                self._database.get_model_name(),
                cancel_event=self._cancel_event,
            )
            engine_ms = (time.perf_counter() - t0) * 1000.0
            if self._cancel_event.is_set() or not model_ok:
                self.startup_finished.emit(fe, None, model_ok, False, "", engine_ms)
                return

            fetcher = ImageFetcher()
            api = ApiServerManager(
                database=self._database,
                face_engine=fe,
                image_fetcher=fetcher,
                host=self._host,
                port=self._port,
            )
            api_ok = api.start()
            if self._cancel_event.is_set():
                api.stop(timeout=3.0)
                self.startup_finished.emit(fe, None, model_ok, False, "cancelled", engine_ms)
                return

            self.api_server = api
            self.startup_finished.emit(fe, api, True, api_ok, "", engine_ms)
        except Exception as exc:
            logger.exception("Background startup worker failed: %s", exc)
            engine_ms = (time.perf_counter() - t0) * 1000.0
            self.startup_finished.emit(self.face_engine, None, False, False, str(exc), engine_ms)


class AutoFetchReviewDialog(QDialog):
    """
    Otomatik Fotoğraf Bulucu tarafından getirilen çeşitli yüz adaylarını
    kullanıcıya tek tek gösterip 'Hayır (←)' / 'Evet (→)' ile 15-20 fotoğrafa
    kadar onaylatan kompakt, karanlık/aydınlık tema ve TR/EN uyumlu diyalog.
    """

    DEFAULT_TARGET_COUNT: int = 20
    RECOMMENDED_GOAL_COUNT: int = 15

    def __init__(
        self,
        person_name: str,
        candidates: list[Any],
        target_count: int = DEFAULT_TARGET_COUNT,
        goal_count: int = RECOMMENDED_GOAL_COUNT,
        theme_name: str = "dark",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._person_name = (person_name or "").strip() or "?"
        self._candidates = list(candidates or [])
        self._target_count = max(1, int(target_count))
        self._goal_count = max(1, min(self._target_count, int(goal_count)))
        self._theme_name = theme_name
        self._cursor: int = 0
        self._approved_paths: list[str] = []

        self._setup_ui()
        self._refresh_current_view()

    def _setup_ui(self) -> None:
        self.setWindowTitle(tr("review_dialog.title", name=self._person_name))
        self.setFixedSize(380, 486)
        self.setModal(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet(build_stylesheet(self._theme_name))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Üst bilgi satırı: Onaylanan sayacı + Kalan aday sayısı
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)

        self._lbl_counter = QLabel(self)
        self._lbl_counter.setObjectName("reviewCounterBadge")
        self._lbl_counter.setProperty("goalReached", "false")

        self._lbl_remaining = QLabel(self)
        self._lbl_remaining.setObjectName("profileMeta")
        self._lbl_remaining.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        top_row.addWidget(self._lbl_counter, 0, Qt.AlignVCenter)
        top_row.addStretch(1)
        top_row.addWidget(self._lbl_remaining, 0, Qt.AlignVCenter)
        layout.addLayout(top_row)

        # Ortada ~280x280 oran koruyan büyük fotoğraf önizleme kartı
        preview_card = QFrame(self)
        preview_card.setObjectName("reviewPreviewCard")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(10, 10, 10, 10)
        preview_layout.setAlignment(Qt.AlignCenter)

        self._lbl_preview = QLabel(preview_card)
        self._lbl_preview.setFixedSize(280, 280)
        self._lbl_preview.setAlignment(Qt.AlignCenter)
        preview_layout.addWidget(self._lbl_preview)
        layout.addWidget(preview_card, 0, Qt.AlignHCenter)

        # Soru metni
        self._lbl_question = QLabel(
            tr("review_dialog.question", name=self._person_name),
            self,
        )
        self._lbl_question.setObjectName("reviewQuestionLabel")
        self._lbl_question.setAlignment(Qt.AlignCenter)
        self._lbl_question.setWordWrap(True)
        self._lbl_question.setMinimumHeight(34)
        layout.addWidget(self._lbl_question)

        # İki belirgin karar butonu: Hayır (←) ve Evet (→)
        decision_row = QHBoxLayout()
        decision_row.setSpacing(10)

        self._btn_no = QPushButton(tr("review_dialog.btn_no"), self)
        self._btn_no.setObjectName("reviewNoBtn")
        self._btn_no.setToolTip(tr("review_dialog.btn_no_tip"))
        self._btn_no.setCursor(Qt.PointingHandCursor)
        self._btn_no.setFocusPolicy(Qt.NoFocus)
        self._btn_no.setAutoDefault(False)
        self._btn_no.setDefault(False)
        self._btn_no.clicked.connect(self.reject_current)

        self._btn_yes = QPushButton(tr("review_dialog.btn_yes"), self)
        self._btn_yes.setObjectName("reviewYesBtn")
        self._btn_yes.setToolTip(tr("review_dialog.btn_yes_tip"))
        self._btn_yes.setCursor(Qt.PointingHandCursor)
        self._btn_yes.setFocusPolicy(Qt.NoFocus)
        self._btn_yes.setAutoDefault(False)
        self._btn_yes.setDefault(False)
        self._btn_yes.clicked.connect(self.approve_current)

        decision_row.addWidget(self._btn_no, 1)
        decision_row.addWidget(self._btn_yes, 1)
        layout.addLayout(decision_row)

        # Alt satır: Vazgeç + Bu Kadar Yeterli, Kaydet (X)
        footer_row = QHBoxLayout()
        footer_row.setSpacing(8)

        self._btn_cancel = QPushButton(tr("review_dialog.btn_cancel"), self)
        self._btn_cancel.setCursor(Qt.PointingHandCursor)
        self._btn_cancel.setFocusPolicy(Qt.NoFocus)
        self._btn_cancel.setAutoDefault(False)
        self._btn_cancel.setDefault(False)
        self._btn_cancel.clicked.connect(self.reject)

        self._btn_finish_early = QPushButton(self)
        self._btn_finish_early.setObjectName("reviewEarlySaveBtn")
        self._btn_finish_early.setProperty("recommended", "false")
        self._btn_finish_early.setCursor(Qt.PointingHandCursor)
        self._btn_finish_early.setFocusPolicy(Qt.NoFocus)
        self._btn_finish_early.setAutoDefault(False)
        self._btn_finish_early.setDefault(False)
        self._btn_finish_early.clicked.connect(self._on_finish_early_clicked)

        footer_row.addWidget(self._btn_cancel)
        footer_row.addStretch(1)
        footer_row.addWidget(self._btn_finish_early)
        layout.addLayout(footer_row)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_titlebar_theme(self, self._theme_name)
        self.setFocus()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key_Left:
            if self._btn_no.isEnabled():
                self.reject_current()
            event.accept()
            return
        if key == Qt.Key_Right:
            if self._btn_yes.isEnabled():
                self.approve_current()
            event.accept()
            return
        if key == Qt.Key_Escape:
            self.reject()
            event.accept()
            return
        super().keyPressEvent(event)

    @staticmethod
    def _candidate_path(candidate: Any) -> Path:
        if hasattr(candidate, "image_path"):
            return Path(getattr(candidate, "image_path"))
        if isinstance(candidate, dict):
            return Path(str(candidate.get("image_path") or candidate.get("path") or ""))
        return Path(str(candidate))

    def _update_counters(self) -> None:
        approved = len(self._approved_paths)
        remaining = max(0, len(self._candidates) - self._cursor)
        goal_reached = approved >= self._goal_count

        self._lbl_counter.setText(
            tr("review_dialog.counter", approved=approved, target=self._target_count)
        )
        goal_prop = "true" if goal_reached else "false"
        if str(self._lbl_counter.property("goalReached") or "") != goal_prop:
            self._lbl_counter.setProperty("goalReached", goal_prop)
            self._lbl_counter.style().unpolish(self._lbl_counter)
            self._lbl_counter.style().polish(self._lbl_counter)

        self._lbl_remaining.setText(tr("review_dialog.remaining", remaining=remaining))

        self._btn_finish_early.setText(tr("review_dialog.btn_finish_early", count=approved))
        self._btn_finish_early.setEnabled(approved >= 1)
        rec_prop = "true" if goal_reached else "false"
        if str(self._btn_finish_early.property("recommended") or "") != rec_prop:
            self._btn_finish_early.setProperty("recommended", rec_prop)
            self._btn_finish_early.style().unpolish(self._btn_finish_early)
            self._btn_finish_early.style().polish(self._btn_finish_early)

    def _refresh_current_view(self) -> None:
        self._update_counters()
        if self._cursor >= len(self._candidates):
            self._btn_yes.setEnabled(False)
            self._btn_no.setEnabled(False)
            if self._approved_paths:
                self._lbl_question.setText(
                    tr("review_dialog.pool_exhausted", approved=len(self._approved_paths))
                )
            else:
                self._lbl_question.setText(tr("review_dialog.no_approved_body"))
            return

        self._btn_yes.setEnabled(True)
        self._btn_no.setEnabled(True)
        self._lbl_question.setText(tr("review_dialog.question", name=self._person_name))
        cand_path = self._candidate_path(self._candidates[self._cursor])
        pix = _load_qpixmap_safe(cand_path, 280, 280)
        if pix is not None:
            self._lbl_preview.setPixmap(pix)
        else:
            self._lbl_preview.clear()

    def approve_current(self) -> None:
        """Mevcut adayı onaylı listeye ekler; hedef (20) dolduysa otomatik tamamlar."""
        if self._cursor >= len(self._candidates):
            return
        cand_path = self._candidate_path(self._candidates[self._cursor])
        self._approved_paths.append(str(cand_path))
        self._cursor += 1
        if len(self._approved_paths) >= self._target_count:
            self._update_counters()
            self.accept()
            return
        self._refresh_current_view()

    def reject_current(self) -> None:
        """Mevcut adayı atlar ve havuzdaki sıradaki en farklı adayı getirir."""
        if self._cursor >= len(self._candidates):
            return
        self._cursor += 1
        self._refresh_current_view()
        if self._cursor >= len(self._candidates) and not self._approved_paths:
            QMessageBox.information(
                self,
                tr("review_dialog.no_approved_title"),
                tr("review_dialog.no_approved_body"),
            )
            self.reject()

    def _on_finish_early_clicked(self) -> None:
        if len(self._approved_paths) >= 1:
            self.accept()

    @property
    def approved_paths(self) -> list[str]:
        return list(self._approved_paths)

    @property
    def approved_count(self) -> int:
        return len(self._approved_paths)

    @property
    def current_index(self) -> int:
        return self._cursor

    @property
    def remaining_count(self) -> int:
        return max(0, len(self._candidates) - self._cursor)

    @property
    def counter_label(self) -> QLabel:
        return self._lbl_counter

    @property
    def remaining_label(self) -> QLabel:
        return self._lbl_remaining

    @property
    def preview_label(self) -> QLabel:
        return self._lbl_preview

    @property
    def question_label(self) -> QLabel:
        return self._lbl_question

    @property
    def yes_button(self) -> QPushButton:
        return self._btn_yes

    @property
    def no_button(self) -> QPushButton:
        return self._btn_no

    @property
    def finish_early_button(self) -> QPushButton:
        return self._btn_finish_early

    @property
    def cancel_button(self) -> QPushButton:
        return self._btn_cancel


class AddProfileWorker(QThread):
    """
    '+ Yeni Kişi Ekle' penceresinden seçilen fotoğraf ve videoları yeni profil
    klasörüne kopyalayıp FaceTrainer ile işleyen QThread işçisi.
    """

    progress_changed = Signal(int, str)
    finished_with_result = Signal(object)

    def __init__(
        self,
        profile_name: str,
        photo_paths: list[str],
        video_paths: list[str],
        face_engine: FaceEngine,
        database: DatabaseManager,
        user_verified: bool = False,
        cleanup_temp_dir: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_name = profile_name
        self._photo_paths = list(photo_paths)
        self._video_paths = list(video_paths)
        self._face_engine = face_engine
        self._database = database
        self._user_verified = bool(user_verified)
        self._cleanup_temp_dir = Path(cleanup_temp_dir) if cleanup_temp_dir else None
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @staticmethod
    def _copy_selected_files(src_paths: list[str], dst_dir: Path) -> int:
        return copy_files_unique(src_paths, dst_dir)

    def run(self) -> None:
        face_trainer_cls, training_result_cls = _load_trainer_classes()
        created_id: Optional[str] = None
        try:
            self.progress_changed.emit(2, tr("worker.creating_profile", name=self._profile_name))
            profile = self._database.create_profile(name=self._profile_name, enabled=True)
            if profile is None:
                self.finished_with_result.emit(
                    training_result_cls(
                        success=False,
                        cancelled=False,
                        message=tr("worker.db_create_failed"),
                    )
                )
                return

            created_id = profile["id"]
            self.progress_changed.emit(4, tr("worker.copying_selected"))
            copied_photo_paths = copy_files_unique_paths(
                self._photo_paths,
                get_profile_anchor_dir(created_id),
            )
            if self._video_paths:
                self._copy_selected_files(self._video_paths, get_profile_videos_dir(created_id))

            if self._cancel_event.is_set():
                self._database.delete_profile(created_id, remove_files=True)
                self.finished_with_result.emit(
                    training_result_cls(
                        success=False,
                        cancelled=True,
                        message=tr("worker.add_cancelled"),
                    )
                )
                return

            trainer = face_trainer_cls(
                face_engine=self._face_engine,
                database=self._database,
                profile_id=created_id,
            )
            result = trainer.train(
                progress_callback=lambda p, txt: self.progress_changed.emit(int(p), str(txt)),
                cancel_event=self._cancel_event,
                tracked_anchor_paths=copied_photo_paths if self._user_verified else None,
            )

            # Eğitim başarısızsa veya iptal edildiyse yarım kalmış profili temizle
            if not result.success:
                self._database.delete_profile(created_id, remove_files=True)
                self._face_engine.reload_embeddings()

            self.finished_with_result.emit(result)
        except Exception as exc:
            logger.error("Yeni profil oluşturma işçisinde hata: %s", exc)
            if created_id:
                self._database.delete_profile(created_id, remove_files=True)
            self.finished_with_result.emit(
                training_result_cls(
                    success=False,
                    cancelled=False,
                    message=tr("worker.add_error", error=exc),
                )
            )
        finally:
            if self._cleanup_temp_dir is not None:
                try:
                    if self._cleanup_temp_dir.exists():
                        shutil.rmtree(str(self._cleanup_temp_dir), ignore_errors=True)
                except OSError:
                    pass


class AddProfileDialog(QDialog):
    """
    '+ Yeni Kişi Ekle' butonuyla açılan, 'Otomatik Bul (İsimle)' ve
    'Manuel Yükle (Foto/Video)' modlarını destekleyen profil oluşturma penceresi.
    """

    def __init__(
        self,
        face_engine: FaceEngine,
        database: DatabaseManager,
        theme_name: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._face_engine = face_engine
        self._database = database
        self._theme_name = theme_name or database.get_theme()
        self._selected_photos: list[str] = []
        self._selected_videos: list[str] = []
        self._query_edited_manually: bool = False
        self._search_worker: Optional[WebImageSearchWorker] = None
        self._active_search_session: Optional["WebSearchSessionResult"] = None
        self._check_worker: Optional[PhotoPreCheckWorker] = None
        self._worker: Optional[AddProfileWorker] = None
        self.created_result: Optional["TrainingResult"] = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWindowTitle(tr("add_dialog.title"))
        self.setFixedSize(444, 464)
        self.setModal(True)
        self.setStyleSheet(build_stylesheet(self._theme_name))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Üst mod seçici (Segmented Pill): Otomatik Bul (İsimle) | Manuel Yükle (Foto/Video)
        self._mode_pill = QFrame(self)
        self._mode_pill.setObjectName("segmentedControl")
        mode_layout = QHBoxLayout(self._mode_pill)
        mode_layout.setContentsMargins(3, 3, 3, 3)
        mode_layout.setSpacing(4)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)

        self._btn_mode_auto = QPushButton(tr("add_dialog.mode_auto"), self._mode_pill)
        self._btn_mode_auto.setProperty("class", "segmentBtn")
        self._btn_mode_auto.setCheckable(True)
        self._btn_mode_auto.setChecked(True)
        self._btn_mode_auto.setCursor(Qt.PointingHandCursor)
        self._btn_mode_auto.clicked.connect(lambda: self.set_mode("auto"))

        self._btn_mode_manual = QPushButton(tr("add_dialog.mode_manual"), self._mode_pill)
        self._btn_mode_manual.setProperty("class", "segmentBtn")
        self._btn_mode_manual.setCheckable(True)
        self._btn_mode_manual.setCursor(Qt.PointingHandCursor)
        self._btn_mode_manual.clicked.connect(lambda: self.set_mode("manual"))

        self._mode_group.addButton(self._btn_mode_auto)
        self._mode_group.addButton(self._btn_mode_manual)
        mode_layout.addWidget(self._btn_mode_auto, 1)
        mode_layout.addWidget(self._btn_mode_manual, 1)
        layout.addWidget(self._mode_pill)

        # Ortak Kişi Adı alanı
        self._lbl_name = QLabel(tr("add_dialog.name_label"), self)
        self._lbl_name.setObjectName("sectionTitle")
        layout.addWidget(self._lbl_name)

        self._input_name = QLineEdit(self)
        self._input_name.setPlaceholderText(tr("add_dialog.name_placeholder"))
        self._input_name.textChanged.connect(self._on_name_text_changed)
        layout.addWidget(self._input_name)

        self._mode_stack = QStackedWidget(self)

        # --- Mod 0: Otomatik Bul (İsimle) ---
        auto_page = QWidget(self._mode_stack)
        auto_layout = QVBoxLayout(auto_page)
        auto_layout.setContentsMargins(0, 2, 0, 0)
        auto_layout.setSpacing(10)

        self._lbl_search_query = QLabel(tr("autofind.query_label"), auto_page)
        self._lbl_search_query.setObjectName("sectionTitle")
        auto_layout.addWidget(self._lbl_search_query)

        self._input_search_query = QLineEdit(auto_page)
        self._input_search_query.setPlaceholderText(tr("autofind.query_placeholder"))
        self._input_search_query.textEdited.connect(self._on_search_query_edited)
        auto_layout.addWidget(self._input_search_query)

        auto_guide_box = QFrame(auto_page)
        auto_guide_box.setObjectName("guideBox")
        auto_guide_layout = QVBoxLayout(auto_guide_box)
        auto_guide_layout.setContentsMargins(12, 9, 12, 9)
        self._lbl_auto_guide = QLabel(tr("autofind.guide_new"), auto_guide_box)
        self._lbl_auto_guide.setObjectName("guideLabel")
        self._lbl_auto_guide.setWordWrap(True)
        auto_guide_layout.addWidget(self._lbl_auto_guide)
        auto_layout.addWidget(auto_guide_box)

        self._auto_progress_bar = QProgressBar(auto_page)
        self._auto_progress_bar.setRange(0, 100)
        self._auto_progress_bar.setValue(0)
        auto_layout.addWidget(self._auto_progress_bar)

        self._lbl_auto_status = QLabel(tr("autofind.initial_status"), auto_page)
        self._lbl_auto_status.setObjectName("statusMessage")
        self._lbl_auto_status.setWordWrap(True)
        self._lbl_auto_status.setMinimumHeight(30)
        auto_layout.addWidget(self._lbl_auto_status)

        auto_layout.addStretch(1)

        auto_btns = QHBoxLayout()
        self._btn_auto_cancel = QPushButton(tr("add_dialog.cancel_btn"), auto_page)
        self._btn_auto_cancel.setCursor(Qt.PointingHandCursor)
        self._btn_auto_cancel.clicked.connect(self._on_cancel_clicked)

        self._btn_auto_search = QPushButton(tr("autofind.search_btn"), auto_page)
        self._btn_auto_search.setObjectName("primaryBtn")
        self._btn_auto_search.setCursor(Qt.PointingHandCursor)
        self._btn_auto_search.clicked.connect(self._on_auto_search_clicked)

        auto_btns.addWidget(self._btn_auto_cancel)
        auto_btns.addStretch(1)
        auto_btns.addWidget(self._btn_auto_search)
        auto_layout.addLayout(auto_btns)

        self._mode_stack.addWidget(auto_page)

        # --- Mod 1: Manuel Yükle (Foto/Video) ---
        manual_page = QWidget(self._mode_stack)
        manual_layout = QVBoxLayout(manual_page)
        manual_layout.setContentsMargins(0, 2, 0, 0)
        manual_layout.setSpacing(10)

        guide_box = QFrame(manual_page)
        guide_box.setObjectName("guideBox")
        guide_layout = QVBoxLayout(guide_box)
        guide_layout.setContentsMargins(12, 9, 12, 9)
        self._lbl_guide = QLabel(tr("add_dialog.guide"), guide_box)
        self._lbl_guide.setObjectName("guideLabel")
        self._lbl_guide.setWordWrap(True)
        guide_layout.addWidget(self._lbl_guide)
        manual_layout.addWidget(guide_box)

        files_grid = QGridLayout()
        files_grid.setSpacing(8)

        self._btn_photos = QPushButton(tr("add_dialog.pick_photos_btn"), manual_page)
        self._btn_photos.setCursor(Qt.PointingHandCursor)
        self._btn_photos.clicked.connect(self._on_pick_photos)
        self._lbl_photos_count = QLabel(tr("add_dialog.photos_count", count=0), manual_page)
        self._lbl_photos_count.setObjectName("profileMeta")

        self._btn_videos = QPushButton(tr("add_dialog.pick_videos_btn"), manual_page)
        self._btn_videos.setCursor(Qt.PointingHandCursor)
        self._btn_videos.clicked.connect(self._on_pick_videos)
        self._lbl_videos_count = QLabel(tr("add_dialog.videos_count", count=0), manual_page)
        self._lbl_videos_count.setObjectName("profileMeta")

        files_grid.addWidget(self._btn_photos, 0, 0)
        files_grid.addWidget(self._lbl_photos_count, 0, 1)
        files_grid.addWidget(self._btn_videos, 1, 0)
        files_grid.addWidget(self._lbl_videos_count, 1, 1)
        manual_layout.addLayout(files_grid)

        self._progress_bar = QProgressBar(manual_page)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        manual_layout.addWidget(self._progress_bar)

        self._lbl_status = QLabel(tr("add_dialog.initial_status"), manual_page)
        self._lbl_status.setObjectName("statusMessage")
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setMinimumHeight(30)
        manual_layout.addWidget(self._lbl_status)

        manual_layout.addStretch(1)

        buttons_row = QHBoxLayout()
        self._btn_cancel = QPushButton(tr("add_dialog.cancel_btn"), manual_page)
        self._btn_cancel.setCursor(Qt.PointingHandCursor)
        self._btn_cancel.clicked.connect(self._on_cancel_clicked)

        self._btn_save = QPushButton(tr("add_dialog.save_btn"), manual_page)
        self._btn_save.setObjectName("primaryBtn")
        self._btn_save.setCursor(Qt.PointingHandCursor)
        self._btn_save.clicked.connect(self._on_save_clicked)

        buttons_row.addWidget(self._btn_cancel)
        buttons_row.addStretch(1)
        buttons_row.addWidget(self._btn_save)
        manual_layout.addLayout(buttons_row)

        self._mode_stack.addWidget(manual_page)
        layout.addWidget(self._mode_stack, 1)

    def set_mode(self, mode: str) -> None:
        """'auto' (Otomatik Bul) ve 'manual' (Manuel Yükle) modları arasında geçiş yapar."""
        is_manual = (mode or "").strip().lower() == "manual"
        self._mode_stack.setCurrentIndex(1 if is_manual else 0)
        self._btn_mode_auto.setChecked(not is_manual)
        self._btn_mode_manual.setChecked(is_manual)

    @property
    def current_mode(self) -> str:
        return "manual" if self._mode_stack.currentIndex() == 1 else "auto"

    def _on_name_text_changed(self, text: str) -> None:
        if not self._query_edited_manually:
            self._input_search_query.setText(text)

    def _on_search_query_edited(self, text: str) -> None:
        self._query_edited_manually = bool(text.strip()) and (
            text.strip() != self._input_name.text().strip()
        )

    def _cleanup_active_search_session(self) -> None:
        if self._active_search_session is not None:
            self._active_search_session.cleanup()
            self._active_search_session = None

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_titlebar_theme(self, self._theme_name)

    def _on_pick_photos(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_IMAGE_EXTENSIONS)
        ext_filter = tr("add_dialog.pick_photos_filter", patterns=patterns)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("add_dialog.pick_photos_dialog"),
            "",
            ext_filter,
        )
        if files:
            self._selected_photos = files
            self._lbl_photos_count.setText(tr("add_dialog.photos_count", count=len(files)))

    def _on_pick_videos(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_VIDEO_EXTENSIONS)
        ext_filter = tr("add_dialog.pick_videos_filter", patterns=patterns)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("add_dialog.pick_videos_dialog"),
            "",
            ext_filter,
        )
        if files:
            self._selected_videos = files
            self._lbl_videos_count.setText(tr("add_dialog.videos_count", count=len(files)))

    def _on_auto_search_clicked(self) -> None:
        name = self._input_name.text().strip()
        if not name:
            QMessageBox.warning(
                self,
                tr("add_dialog.name_required_title"),
                tr("add_dialog.name_required_body"),
            )
            return

        query = self._input_search_query.text().strip() or name
        if not self._face_engine.model_ready:
            QMessageBox.warning(
                self,
                tr("dialog.model_not_ready_title"),
                tr("dialog.model_not_ready_body"),
            )
            return

        self._cleanup_active_search_session()
        self._set_busy(True)
        self._auto_progress_bar.setValue(2)
        self._lbl_auto_status.setText(tr("autofind.status_searching"))

        self._search_worker = WebImageSearchWorker(
            query=query,
            face_engine=self._face_engine,
            parent=self,
        )
        self._search_worker.progress_changed.connect(self._on_auto_progress)
        self._search_worker.search_finished.connect(self._on_auto_search_finished)
        self._search_worker.start()

    def _on_auto_progress(self, percent: int, text: str) -> None:
        self._auto_progress_bar.setValue(percent)
        self._lbl_auto_status.setText(text)

    def _on_auto_search_finished(self, session: "WebSearchSessionResult") -> None:
        if self._search_worker is not None:
            self._search_worker.deleteLater()
            self._search_worker = None

        if getattr(self, "_closing", False):
            session.cleanup()
            return

        if session.cancelled:
            session.cleanup()
            self._set_busy(False)
            self._auto_progress_bar.setValue(0)
            self._lbl_auto_status.setText(tr("autofind.cancelled"))
            return

        if not session.candidates:
            session.cleanup()
            self._set_busy(False)
            self._auto_progress_bar.setValue(0)
            msg = tr("autofind.no_results_body", query=session.query)
            self._lbl_auto_status.setText(msg)
            QMessageBox.information(self, tr("autofind.no_results_title"), msg)
            return

        self._active_search_session = session
        person_name = self._input_name.text().strip() or session.query
        review_dlg = AutoFetchReviewDialog(
            person_name=person_name,
            candidates=session.candidates,
            theme_name=self._theme_name,
            parent=self,
        )
        if review_dlg.exec() != QDialog.Accepted or not review_dlg.approved_paths:
            self._cleanup_active_search_session()
            self._set_busy(False)
            self._auto_progress_bar.setValue(0)
            self._lbl_auto_status.setText(tr("autofind.review_cancelled"))
            return

        approved_paths = review_dlg.approved_paths
        temp_dir = session.temp_dir
        self._active_search_session = None

        self._worker = AddProfileWorker(
            profile_name=person_name,
            photo_paths=approved_paths,
            video_paths=[],
            face_engine=self._face_engine,
            database=self._database,
            user_verified=True,
            cleanup_temp_dir=temp_dir,
            parent=self,
        )
        self._worker.progress_changed.connect(self._on_auto_progress)
        self._worker.finished_with_result.connect(self._on_worker_finished)
        self._worker.start()

    def _on_save_clicked(self) -> None:
        name = self._input_name.text().strip()
        if not name:
            QMessageBox.warning(
                self,
                tr("add_dialog.name_required_title"),
                tr("add_dialog.name_required_body"),
            )
            return

        if not self._selected_photos:
            QMessageBox.warning(
                self,
                tr("add_dialog.photos_required_title"),
                tr("add_dialog.photos_required_body"),
            )
            return

        if not self._face_engine.model_ready:
            QMessageBox.warning(
                self,
                tr("dialog.model_not_ready_title"),
                tr("dialog.model_not_ready_body"),
            )
            return

        self._set_busy(True)
        self._lbl_status.setText(tr("media_dialog.checking_photos"))
        self._progress_bar.setValue(5)
        self._check_worker = PhotoPreCheckWorker(
            profile_id=None,
            photo_paths=self._selected_photos,
            face_engine=self._face_engine,
            database=self._database,
            mode="new_profile",
            parent=self,
        )
        self._check_worker.check_finished.connect(self._on_precheck_finished)
        self._check_worker.start()

    def _on_precheck_finished(self, inspection: dict) -> None:
        if self._check_worker is not None:
            self._check_worker.deleteLater()
            self._check_worker = None

        skipped_items = list(inspection.get("skipped_items") or [])
        valid_paths = list(inspection.get("valid_paths") or [])
        suspicious_items = list(inspection.get("suspicious_items") or [])
        two_photo_mismatch = inspection.get("two_photo_mismatch")

        if skipped_items:
            SkippedPhotosDialog(
                skipped_items=skipped_items,
                theme_name=self._theme_name,
                parent=self,
            ).exec()

        if not valid_paths:
            self._set_busy(False)
            self._progress_bar.setValue(0)
            no_face = sum(1 for item in skipped_items if item.get("reason") == "no_face")
            multi_face = sum(1 for item in skipped_items if item.get("reason") == "multi_face")
            blurry = sum(1 for item in skipped_items if item.get("reason") == "blurry")
            msg = tr("trainer.no_usable_face", no_face=no_face, multi_face=multi_face, blurry=blurry)
            self._lbl_status.setText(msg)
            QMessageBox.warning(self, tr("add_dialog.failed_title"), msg)
            return

        if len(valid_paths) == 2 and isinstance(two_photo_mismatch, dict):
            mismatch_paths = two_photo_mismatch.get("paths") or valid_paths[:2]
            dlg = TwoPhotoMismatchDialog(
                photo_a=mismatch_paths[0],
                photo_b=mismatch_paths[1],
                theme_name=self._theme_name,
                parent=self,
            )
            if dlg.exec() != QDialog.Accepted:
                self._set_busy(False)
                self._progress_bar.setValue(0)
                self._lbl_status.setText(tr("add_dialog.initial_status"))
                return
        elif len(valid_paths) >= 3 and suspicious_items:
            rejected_paths: set[str] = set()
            total_suspicious = len(suspicious_items)
            profile_name = self._input_name.text().strip()
            for idx, item in enumerate(suspicious_items, start=1):
                img_path = str(item.get("path", ""))
                if not img_path:
                    continue
                dlg = SuspiciousFaceDialog(
                    profile_name=profile_name,
                    image_path=img_path,
                    index=idx,
                    total=total_suspicious,
                    theme_name=self._theme_name,
                    custom_message=tr("suspicious_dialog.new_profile_body"),
                    parent=self,
                )
                if dlg.exec() != QDialog.Accepted:
                    rejected_paths.add(img_path)
            if rejected_paths:
                valid_paths = [p for p in valid_paths if str(p) not in rejected_paths]

        if not valid_paths:
            self._set_busy(False)
            self._progress_bar.setValue(0)
            self._lbl_status.setText(tr("media_dialog.no_media_after_skip"))
            return

        name = self._input_name.text().strip()
        self._worker = AddProfileWorker(
            profile_name=name,
            photo_paths=valid_paths,
            video_paths=self._selected_videos,
            face_engine=self._face_engine,
            database=self._database,
            parent=self,
        )
        self._worker.progress_changed.connect(self._on_worker_progress)
        self._worker.finished_with_result.connect(self._on_worker_finished)
        self._worker.start()

    def _set_busy(self, busy: bool) -> None:
        self._btn_mode_auto.setEnabled(not busy)
        self._btn_mode_manual.setEnabled(not busy)
        self._input_name.setEnabled(not busy)
        self._input_search_query.setEnabled(not busy)
        self._btn_auto_search.setEnabled(not busy)
        self._btn_photos.setEnabled(not busy)
        self._btn_videos.setEnabled(not busy)
        self._btn_save.setEnabled(not busy)
        abort_txt = tr("add_dialog.abort_btn") if busy else tr("add_dialog.cancel_btn")
        self._btn_cancel.setText(abort_txt)
        self._btn_auto_cancel.setText(abort_txt)
        if not busy:
            self._btn_cancel.setEnabled(True)
            self._btn_auto_cancel.setEnabled(True)

    def _on_worker_progress(self, percent: int, text: str) -> None:
        self._progress_bar.setValue(percent)
        self._lbl_status.setText(text)
        self._auto_progress_bar.setValue(percent)
        self._lbl_auto_status.setText(text)

    def _on_worker_finished(self, result: "TrainingResult") -> None:
        self._set_busy(False)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

        if result.success:
            self.created_result = result
            self._progress_bar.setValue(100)
            self._auto_progress_bar.setValue(100)
            self.accept()
            return

        self._progress_bar.setValue(0)
        self._auto_progress_bar.setValue(0)
        self._lbl_status.setText(result.message)
        self._lbl_auto_status.setText(result.message)
        if not result.cancelled:
            QMessageBox.warning(self, tr("add_dialog.failed_title"), result.message)

    def _on_cancel_clicked(self) -> None:
        if self._search_worker is not None and self._search_worker.isRunning():
            self._search_worker.cancel()
            self._btn_auto_cancel.setEnabled(False)
            self._lbl_auto_status.setText(tr("add_dialog.cancelling"))
            return
        if self._check_worker is not None and self._check_worker.isRunning():
            self._check_worker.wait(3000)
            self._set_busy(False)
            self._progress_bar.setValue(0)
            self._lbl_status.setText(tr("add_dialog.initial_status"))
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._btn_cancel.setEnabled(False)
            self._btn_auto_cancel.setEnabled(False)
            self._lbl_status.setText(tr("add_dialog.cancelling"))
            self._lbl_auto_status.setText(tr("add_dialog.cancelling"))
            return
        self._cleanup_active_search_session()
        self.reject()

    def _stop_workers_and_cleanup(self) -> None:
        self._closing = True
        if self._search_worker is not None and self._search_worker.isRunning():
            self._search_worker.cancel()
            self._search_worker.wait(5000)
        if self._check_worker is not None and self._check_worker.isRunning():
            self._check_worker.wait(3000)
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(5000)
        self._cleanup_active_search_session()

    def reject(self) -> None:
        self._stop_workers_and_cleanup()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_workers_and_cleanup()
        event.accept()


def _load_qpixmap_safe(image_path: Path, width: int, height: int) -> Optional[QPixmap]:
    """Windows dosya kilidi bırakmadan bellekten ölçeklenmiş QPixmap üretir."""
    if not image_path.is_file():
        return None
    try:
        raw_bytes = image_path.read_bytes()
        img = QImage.fromData(raw_bytes)
        if img.isNull():
            return None
        return QPixmap.fromImage(img).scaled(
            width,
            height,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
    except Exception:
        return None


class SkippedPhotosDialog(QDialog):
    """
    Yüz bulunamayan, birden fazla yüz içeren veya çok bulanık olduğu için
    otomatik elenen fotoğrafları küçük önizleme ve sebep etiketiyle gösteren diyalog.
    """

    def __init__(
        self,
        skipped_items: list[dict[str, str]],
        theme_name: str = "dark",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._skipped_items = list(skipped_items or [])
        self._theme_name = theme_name
        self._setup_ui()

    @staticmethod
    def _reason_text(reason_code: str) -> str:
        mapping = {
            "no_face": tr("skipped_dialog.reason_no_face"),
            "multi_face": tr("skipped_dialog.reason_multi_face"),
            "blurry": tr("skipped_dialog.reason_blurry"),
        }
        return mapping.get(reason_code, tr("skipped_dialog.reason_no_face"))

    def _setup_ui(self) -> None:
        self.setWindowTitle(tr("skipped_dialog.title"))
        self.setFixedSize(420, 350)
        self.setModal(True)
        self.setStyleSheet(build_stylesheet(self._theme_name))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self._lbl_subtitle = QLabel(
            tr("skipped_dialog.subtitle", count=len(self._skipped_items)),
            self,
        )
        self._lbl_subtitle.setObjectName("guideLabel")
        self._lbl_subtitle.setWordWrap(True)
        layout.addWidget(self._lbl_subtitle)

        scroll = QScrollArea(self)
        scroll.setObjectName("profilesScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget(scroll)
        container.setObjectName("profilesContainer")
        list_layout = QVBoxLayout(container)
        list_layout.setContentsMargins(0, 2, 4, 2)
        list_layout.setSpacing(6)

        for item in self._skipped_items:
            img_path = Path(str(item.get("path", "")))
            reason_code = str(item.get("reason", "no_face"))

            row = QFrame(container)
            row.setObjectName("skippedPhotoRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(8, 6, 10, 6)
            row_layout.setSpacing(10)

            thumb = QLabel(row)
            thumb.setFixedSize(56, 56)
            thumb.setAlignment(Qt.AlignCenter)
            pix = _load_qpixmap_safe(img_path, 56, 56)
            if pix is not None:
                thumb.setPixmap(pix)
            row_layout.addWidget(thumb)

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(2)
            name_lbl = QLabel(img_path.name, row)
            name_lbl.setObjectName("profileName")
            reason_lbl = QLabel(self._reason_text(reason_code), row)
            reason_lbl.setObjectName("profileMeta")
            text_col.addWidget(name_lbl)
            text_col.addWidget(reason_lbl)
            row_layout.addLayout(text_col, 1)

            list_layout.addWidget(row)

        list_layout.addStretch(1)
        scroll.setWidget(container)
        layout.addWidget(scroll, 1)

        self._btn_continue = QPushButton(tr("skipped_dialog.continue_btn"), self)
        self._btn_continue.setObjectName("primaryBtn")
        self._btn_continue.setCursor(Qt.PointingHandCursor)
        self._btn_continue.clicked.connect(self.accept)
        layout.addWidget(self._btn_continue)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_titlebar_theme(self, self._theme_name)

    @property
    def continue_button(self) -> QPushButton:
        return self._btn_continue


class TwoPhotoMismatchDialog(QDialog):
    """
    İlk eklemede tam 2 geçerli fotoğraf seçildiğinde ve benzerlik < 0.22 olduğunda
    iki fotoğrafı yan yana gösterip kullanıcıdan onay isteyen pencere.
    """

    def __init__(
        self,
        photo_a: str | Path,
        photo_b: str | Path,
        theme_name: str = "dark",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._photo_a = Path(photo_a)
        self._photo_b = Path(photo_b)
        self._theme_name = theme_name
        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWindowTitle(tr("two_photo_dialog.title"))
        self.setFixedSize(436, 340)
        self.setModal(True)
        self.setStyleSheet(build_stylesheet(self._theme_name))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        thumbs_row = QHBoxLayout()
        thumbs_row.setSpacing(10)
        self._preview_labels: list[QLabel] = []
        for path in (self._photo_a, self._photo_b):
            frame = QFrame(self)
            frame.setObjectName("guideBox")
            frame_layout = QVBoxLayout(frame)
            frame_layout.setContentsMargins(6, 6, 6, 6)
            frame_layout.setAlignment(Qt.AlignCenter)
            lbl = QLabel(frame)
            lbl.setFixedSize(170, 150)
            lbl.setAlignment(Qt.AlignCenter)
            pix = _load_qpixmap_safe(path, 170, 150)
            if pix is not None:
                lbl.setPixmap(pix)
            frame_layout.addWidget(lbl)
            self._preview_labels.append(lbl)
            thumbs_row.addWidget(frame, 1)
        layout.addLayout(thumbs_row)

        self._lbl_message = QLabel(tr("two_photo_dialog.body"), self)
        self._lbl_message.setObjectName("guideLabel")
        self._lbl_message.setWordWrap(True)
        self._lbl_message.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._lbl_message, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_cancel = QPushButton(tr("two_photo_dialog.cancel_btn"), self)
        self._btn_cancel.setCursor(Qt.PointingHandCursor)
        self._btn_cancel.clicked.connect(self.reject)

        self._btn_accept = QPushButton(tr("two_photo_dialog.accept_btn"), self)
        self._btn_accept.setObjectName("primaryBtn")
        self._btn_accept.setCursor(Qt.PointingHandCursor)
        self._btn_accept.clicked.connect(self.accept)

        btn_row.addWidget(self._btn_cancel)
        btn_row.addStretch(1)
        btn_row.addWidget(self._btn_accept)
        layout.addLayout(btn_row)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_titlebar_theme(self, self._theme_name)

    @property
    def preview_labels(self) -> list[QLabel]:
        return self._preview_labels

    @property
    def cancel_button(self) -> QPushButton:
        return self._btn_cancel

    @property
    def accept_button(self) -> QPushButton:
        return self._btn_accept


class SuspiciousFaceDialog(QDialog):
    """
    Mevcut bir profile '+ Foto/Video' ile eklenen fotoğraftaki yüz mevcut
    profil vektörlerine < 0.25 benzediğinde açılan kompakt önizlemeli onay penceresi.
    """

    def __init__(
        self,
        profile_name: str,
        image_path: str | Path,
        index: int = 1,
        total: int = 1,
        theme_name: str = "dark",
        custom_message: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_name = profile_name
        self._image_path = Path(image_path)
        self._index = max(1, int(index))
        self._total = max(1, int(total))
        self._theme_name = theme_name
        self._custom_message = custom_message

        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWindowTitle(tr("suspicious_dialog.title"))
        self.setFixedSize(320, 360)
        self.setModal(True)
        self.setStyleSheet(build_stylesheet(self._theme_name))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self._lbl_counter = QLabel(f"{self._index} / {self._total}", self)
        self._lbl_counter.setObjectName("profileMeta")
        self._lbl_counter.setAlignment(Qt.AlignCenter)
        self._lbl_counter.setVisible(self._total > 1)
        layout.addWidget(self._lbl_counter)

        preview_frame = QFrame(self)
        preview_frame.setObjectName("guideBox")
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(6, 6, 6, 6)
        preview_layout.setAlignment(Qt.AlignCenter)

        self._lbl_preview = QLabel(preview_frame)
        self._lbl_preview.setFixedSize(220, 180)
        self._lbl_preview.setAlignment(Qt.AlignCenter)
        self._load_preview_pixmap()
        preview_layout.addWidget(self._lbl_preview)
        layout.addWidget(preview_frame, 0, Qt.AlignHCenter)

        self._lbl_message = QLabel(
            self._custom_message or tr("suspicious_dialog.body", name=self._profile_name),
            self,
        )
        self._lbl_message.setObjectName("guideLabel")
        self._lbl_message.setWordWrap(True)
        self._lbl_message.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._lbl_message, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_skip = QPushButton(tr("suspicious_dialog.skip_btn"), self)
        self._btn_skip.setCursor(Qt.PointingHandCursor)
        self._btn_skip.clicked.connect(self.reject)

        self._btn_add = QPushButton(tr("suspicious_dialog.add_btn"), self)
        self._btn_add.setObjectName("primaryBtn")
        self._btn_add.setCursor(Qt.PointingHandCursor)
        self._btn_add.clicked.connect(self.accept)

        btn_row.addWidget(self._btn_skip)
        btn_row.addStretch(1)
        btn_row.addWidget(self._btn_add)
        layout.addLayout(btn_row)

    def _load_preview_pixmap(self) -> None:
        if not self._image_path.is_file():
            return
        try:
            raw_bytes = self._image_path.read_bytes()
            img = QImage.fromData(raw_bytes)
            if img.isNull():
                return
            pix = QPixmap.fromImage(img).scaled(
                220,
                180,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self._lbl_preview.setPixmap(pix)
        except Exception as exc:
            logger.debug("Şüpheli fotoğraf önizlemesi yüklenemedi (%s): %s", self._image_path, exc)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_titlebar_theme(self, self._theme_name)

    @property
    def preview_label(self) -> QLabel:
        return self._lbl_preview

    @property
    def counter_label(self) -> QLabel:
        return self._lbl_counter

    @property
    def message_label(self) -> QLabel:
        return self._lbl_message

    @property
    def skip_button(self) -> QPushButton:
        return self._btn_skip

    @property
    def add_button(self) -> QPushButton:
        return self._btn_add


class PhotoPreCheckWorker(QThread):
    """
    Aday fotoğrafları diske kopyalamadan önce yüz varlığı, bulanıklık,
    çoklu yüz ve farklı kişi şüphesi açısından inceleyen arka plan işçisi.
    """

    check_finished = Signal(dict)

    def __init__(
        self,
        profile_id: Optional[str],
        photo_paths: list[str],
        face_engine: FaceEngine,
        database: DatabaseManager,
        mode: str = "add_media",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_id = profile_id
        self._photo_paths = list(photo_paths)
        self._face_engine = face_engine
        self._database = database
        self._mode = mode

    def run(self) -> None:
        face_trainer_cls, _ = _load_trainer_classes()
        try:
            trainer = face_trainer_cls(
                face_engine=self._face_engine,
                database=self._database,
                profile_id=self._profile_id,
            )
            inspection = trainer.inspect_candidate_photos(
                self._photo_paths,
                mode=self._mode,
            )
        except Exception as exc:
            logger.warning("Fotoğraf ön kontrolü hatası: %s", exc)
            inspection = {
                "valid_paths": list(self._photo_paths),
                "skipped_items": [],
                "suspicious_items": [],
                "two_photo_mismatch": None,
            }
        self.check_finished.emit(inspection)


class DeleteSavedPhotoWorker(QThread):
    """
    Kayıtlı bir çapa fotoğrafını diskten silip profili otomatik yeniden işleyen
    arka plan işçisi.
    """

    delete_finished = Signal(dict)

    def __init__(
        self,
        profile_id: str,
        photo_path: Path,
        face_engine: FaceEngine,
        database: DatabaseManager,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_id = profile_id
        self._photo_path = Path(photo_path)
        self._face_engine = face_engine
        self._database = database

    def run(self) -> None:
        face_trainer_cls, _ = _load_trainer_classes()
        try:
            trainer = face_trainer_cls(
                face_engine=self._face_engine,
                database=self._database,
                profile_id=self._profile_id,
            )
            outcome = trainer.delete_anchor_photo_and_retrain(self._photo_path)
        except Exception as exc:
            logger.error("Kayıtlı fotoğraf silme hatası (id=%s): %s", self._profile_id, exc)
            outcome = {"deleted": False, "last_photo_blocked": False, "result": None}
        self.delete_finished.emit(outcome)


class SavedPhotoTileWidget(QFrame):
    """80x80 küçük resim önizlemesi ve sağ üst köşede tek tıkla silme ('×') butonu."""

    delete_clicked = Signal(object)

    def __init__(self, photo_path: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._photo_path = Path(photo_path)
        self.setObjectName("savedPhotoTile")
        self.setFixedSize(84, 84)

        self._thumb = QLabel(self)
        self._thumb.setGeometry(2, 2, 80, 80)
        self._thumb.setAlignment(Qt.AlignCenter)
        pix = _load_qpixmap_safe(self._photo_path, 80, 80)
        if pix is not None:
            self._thumb.setPixmap(pix)
        self._thumb.setToolTip(self._photo_path.name)

        self._btn_delete = QPushButton("×", self)
        self._btn_delete.setObjectName("photoDeleteBtn")
        self._btn_delete.setFixedSize(20, 20)
        self._btn_delete.move(62, 2)
        self._btn_delete.setCursor(Qt.PointingHandCursor)
        self._btn_delete.setToolTip(tr("media_dialog.delete_photo_tip"))
        self._btn_delete.clicked.connect(lambda: self.delete_clicked.emit(self._photo_path))

    @property
    def delete_button(self) -> QPushButton:
        return self._btn_delete

    @property
    def photo_path(self) -> Path:
        return self._photo_path


class AddMediaWorker(QThread):
    """
    'Medya Ekle' penceresinden seçilen fotoğraf ve videoları profil klasörüne
    kopyalayıp otomatik olarak FaceTrainer ile yeniden işleyen QThread işçisi.
    """

    progress_changed = Signal(int, str)
    finished_with_result = Signal(object, int, int)  # TrainingResult, copied_photos, copied_videos

    def __init__(
        self,
        profile_id: str,
        photo_paths: list[str],
        video_paths: list[str],
        face_engine: FaceEngine,
        database: DatabaseManager,
        cleanup_temp_dir: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_id = profile_id
        self._photo_paths = list(photo_paths)
        self._video_paths = list(video_paths)
        self._face_engine = face_engine
        self._database = database
        self._cleanup_temp_dir = Path(cleanup_temp_dir) if cleanup_temp_dir else None
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @staticmethod
    def _cleanup_copied(paths: list[Path]) -> None:
        for p in paths:
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass

    def run(self) -> None:
        face_trainer_cls, training_result_cls = _load_trainer_classes()
        copied_photo_paths: list[Path] = []
        copied_video_paths: list[Path] = []
        try:
            if self._photo_paths:
                self.progress_changed.emit(
                    3, tr("worker.copying_photos", count=len(self._photo_paths))
                )
                copied_photo_paths = copy_files_unique_paths(
                    self._photo_paths, get_profile_anchor_dir(self._profile_id)
                )
            if self._video_paths:
                self.progress_changed.emit(
                    6, tr("worker.copying_videos", count=len(self._video_paths))
                )
                copied_video_paths = copy_files_unique_paths(
                    self._video_paths, get_profile_videos_dir(self._profile_id)
                )

            if self._cancel_event.is_set():
                self._cleanup_copied(copied_photo_paths + copied_video_paths)
                self.finished_with_result.emit(
                    training_result_cls(
                        success=False,
                        cancelled=True,
                        message=tr("media_dialog.cancelled"),
                        profile_id=self._profile_id,
                    ),
                    0,
                    0,
                )
                return

            trainer = face_trainer_cls(
                face_engine=self._face_engine,
                database=self._database,
                profile_id=self._profile_id,
            )
            result = trainer.train(
                progress_callback=lambda p, txt: self.progress_changed.emit(int(p), str(txt)),
                cancel_event=self._cancel_event,
                tracked_anchor_paths=copied_photo_paths,
            )
            if result.cancelled:
                self._cleanup_copied(copied_photo_paths + copied_video_paths)

            self.finished_with_result.emit(
                result,
                len(copied_photo_paths),
                len(copied_video_paths),
            )
        except Exception as exc:
            logger.error("Medya ekleme ve işleme işçisinde hata (id=%s): %s", self._profile_id, exc)
            self.finished_with_result.emit(
                training_result_cls(
                    success=False,
                    cancelled=False,
                    message=tr("worker.train_error", error=exc),
                    profile_id=self._profile_id,
                ),
                len(copied_photo_paths),
                len(copied_video_paths),
            )
        finally:
            if self._cleanup_temp_dir is not None:
                try:
                    if self._cleanup_temp_dir.exists():
                        shutil.rmtree(str(self._cleanup_temp_dir), ignore_errors=True)
                except OSError:
                    pass


class AddMediaDialog(QDialog):
    """
    Profil kartındaki '+ Foto/Video' butonuna basıldığında açılan,
    üç sekmeli ('Medya Ekle' + 'İsimle Otomatik Ekle' + 'Kayıtlı Fotoğraflar')
    medya yönetim penceresi.
    """

    def __init__(
        self,
        profile_id: str,
        profile_name: str,
        face_engine: FaceEngine,
        database: DatabaseManager,
        theme_name: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_id = profile_id
        self._profile_name = profile_name
        self._face_engine = face_engine
        self._database = database
        self._theme_name = theme_name or database.get_theme()
        self._selected_photos: list[str] = []
        self._selected_videos: list[str] = []
        self._pre_skipped_count: int = 0
        self._search_worker: Optional[WebImageSearchWorker] = None
        self._active_search_session: Optional["WebSearchSessionResult"] = None
        self._check_worker: Optional[PhotoPreCheckWorker] = None
        self._worker: Optional[AddMediaWorker] = None
        self._delete_worker: Optional[DeleteSavedPhotoWorker] = None
        self._saved_tiles: list[SavedPhotoTileWidget] = []
        self.completed_result: Optional["TrainingResult"] = None
        self.feedback_message: str = ""
        self.photos_modified: bool = False

        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWindowTitle(tr("media_dialog.title", name=self._profile_name))
        self.setFixedSize(484, 420)
        self.setModal(True)
        self.setStyleSheet(build_stylesheet(self._theme_name))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Üst sekme seçici (Medya Ekle | İsimle Otomatik Ekle | Kayıtlı Fotoğraflar)
        self._tab_pill = QFrame(self)
        self._tab_pill.setObjectName("segmentedControl")
        tab_layout = QHBoxLayout(self._tab_pill)
        tab_layout.setContentsMargins(3, 3, 3, 3)
        tab_layout.setSpacing(4)

        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)

        self._btn_tab_add = QPushButton(tr("media_dialog.tab_add"), self._tab_pill)
        self._btn_tab_add.setProperty("class", "segmentBtn")
        self._btn_tab_add.setCheckable(True)
        self._btn_tab_add.setChecked(True)
        self._btn_tab_add.setCursor(Qt.PointingHandCursor)
        self._btn_tab_add.clicked.connect(lambda: self._switch_tab(0))

        self._btn_tab_auto = QPushButton(tr("media_dialog.tab_auto"), self._tab_pill)
        self._btn_tab_auto.setProperty("class", "segmentBtn")
        self._btn_tab_auto.setCheckable(True)
        self._btn_tab_auto.setCursor(Qt.PointingHandCursor)
        self._btn_tab_auto.clicked.connect(lambda: self._switch_tab(1))

        self._btn_tab_saved = QPushButton("", self._tab_pill)
        self._btn_tab_saved.setProperty("class", "segmentBtn")
        self._btn_tab_saved.setCheckable(True)
        self._btn_tab_saved.setCursor(Qt.PointingHandCursor)
        self._btn_tab_saved.clicked.connect(lambda: self._switch_tab(2))

        self._tab_group.addButton(self._btn_tab_add)
        self._tab_group.addButton(self._btn_tab_auto)
        self._tab_group.addButton(self._btn_tab_saved)
        tab_layout.addWidget(self._btn_tab_add, 1)
        tab_layout.addWidget(self._btn_tab_auto, 1)
        tab_layout.addWidget(self._btn_tab_saved, 1)
        layout.addWidget(self._tab_pill)

        self._stack = QStackedWidget(self)

        # --- Sekme 0: Medya Ekle ---
        add_page = QWidget(self._stack)
        add_layout = QVBoxLayout(add_page)
        add_layout.setContentsMargins(0, 0, 0, 0)
        add_layout.setSpacing(10)

        guide_box = QFrame(add_page)
        guide_box.setObjectName("guideBox")
        guide_layout = QVBoxLayout(guide_box)
        guide_layout.setContentsMargins(12, 9, 12, 9)
        self._lbl_guide = QLabel(tr("media_dialog.guide"), guide_box)
        self._lbl_guide.setObjectName("guideLabel")
        self._lbl_guide.setWordWrap(True)
        guide_layout.addWidget(self._lbl_guide)
        add_layout.addWidget(guide_box)

        files_grid = QGridLayout()
        files_grid.setSpacing(8)

        self._btn_photos = QPushButton(tr("media_dialog.pick_photos_btn"), add_page)
        self._btn_photos.setCursor(Qt.PointingHandCursor)
        self._btn_photos.clicked.connect(self._on_pick_photos)
        self._lbl_photos_count = QLabel(tr("add_dialog.photos_count", count=0), add_page)
        self._lbl_photos_count.setObjectName("profileMeta")

        self._btn_videos = QPushButton(tr("media_dialog.pick_videos_btn"), add_page)
        self._btn_videos.setCursor(Qt.PointingHandCursor)
        self._btn_videos.clicked.connect(self._on_pick_videos)
        self._lbl_videos_count = QLabel(tr("add_dialog.videos_count", count=0), add_page)
        self._lbl_videos_count.setObjectName("profileMeta")

        files_grid.addWidget(self._btn_photos, 0, 0)
        files_grid.addWidget(self._lbl_photos_count, 0, 1)
        files_grid.addWidget(self._btn_videos, 1, 0)
        files_grid.addWidget(self._lbl_videos_count, 1, 1)
        add_layout.addLayout(files_grid)

        self._progress_bar = QProgressBar(add_page)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        add_layout.addWidget(self._progress_bar)

        self._lbl_status = QLabel(tr("media_dialog.initial_status"), add_page)
        self._lbl_status.setObjectName("statusMessage")
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setMinimumHeight(34)
        add_layout.addWidget(self._lbl_status)

        add_layout.addStretch(1)

        buttons_row = QHBoxLayout()
        self._btn_cancel = QPushButton(tr("media_dialog.cancel_btn"), add_page)
        self._btn_cancel.setCursor(Qt.PointingHandCursor)
        self._btn_cancel.clicked.connect(self._on_cancel_clicked)

        self._btn_save = QPushButton(tr("media_dialog.save_btn"), add_page)
        self._btn_save.setObjectName("primaryBtn")
        self._btn_save.setCursor(Qt.PointingHandCursor)
        self._btn_save.clicked.connect(self._on_save_clicked)

        buttons_row.addWidget(self._btn_cancel)
        buttons_row.addStretch(1)
        buttons_row.addWidget(self._btn_save)
        add_layout.addLayout(buttons_row)

        self._stack.addWidget(add_page)

        # --- Sekme 1: İsimle Otomatik Ekle ---
        auto_page = QWidget(self._stack)
        auto_layout = QVBoxLayout(auto_page)
        auto_layout.setContentsMargins(0, 0, 0, 0)
        auto_layout.setSpacing(10)

        self._lbl_auto_query = QLabel(tr("autofind.query_label"), auto_page)
        self._lbl_auto_query.setObjectName("sectionTitle")
        auto_layout.addWidget(self._lbl_auto_query)

        self._input_auto_query = QLineEdit(auto_page)
        self._input_auto_query.setText(self._profile_name)
        self._input_auto_query.setPlaceholderText(tr("autofind.query_placeholder"))
        auto_layout.addWidget(self._input_auto_query)

        auto_guide_box = QFrame(auto_page)
        auto_guide_box.setObjectName("guideBox")
        auto_guide_layout = QVBoxLayout(auto_guide_box)
        auto_guide_layout.setContentsMargins(12, 9, 12, 9)
        self._lbl_auto_guide = QLabel(
            tr("autofind.guide_existing", name=self._profile_name),
            auto_guide_box,
        )
        self._lbl_auto_guide.setObjectName("guideLabel")
        self._lbl_auto_guide.setWordWrap(True)
        auto_guide_layout.addWidget(self._lbl_auto_guide)
        auto_layout.addWidget(auto_guide_box)

        self._auto_progress_bar = QProgressBar(auto_page)
        self._auto_progress_bar.setRange(0, 100)
        self._auto_progress_bar.setValue(0)
        auto_layout.addWidget(self._auto_progress_bar)

        self._lbl_auto_status = QLabel(tr("autofind.initial_status"), auto_page)
        self._lbl_auto_status.setObjectName("statusMessage")
        self._lbl_auto_status.setWordWrap(True)
        self._lbl_auto_status.setMinimumHeight(34)
        auto_layout.addWidget(self._lbl_auto_status)

        auto_layout.addStretch(1)

        auto_btns = QHBoxLayout()
        self._btn_auto_cancel = QPushButton(tr("media_dialog.cancel_btn"), auto_page)
        self._btn_auto_cancel.setCursor(Qt.PointingHandCursor)
        self._btn_auto_cancel.clicked.connect(self._on_cancel_clicked)

        self._btn_auto_search = QPushButton(tr("autofind.search_btn"), auto_page)
        self._btn_auto_search.setObjectName("primaryBtn")
        self._btn_auto_search.setCursor(Qt.PointingHandCursor)
        self._btn_auto_search.clicked.connect(self._on_auto_search_clicked)

        auto_btns.addWidget(self._btn_auto_cancel)
        auto_btns.addStretch(1)
        auto_btns.addWidget(self._btn_auto_search)
        auto_layout.addLayout(auto_btns)

        self._stack.addWidget(auto_page)

        # --- Sekme 2: Kayıtlı Fotoğraflar ---
        saved_page = QWidget(self._stack)
        saved_layout = QVBoxLayout(saved_page)
        saved_layout.setContentsMargins(0, 0, 0, 0)
        saved_layout.setSpacing(8)

        self._saved_scroll = QScrollArea(saved_page)
        self._saved_scroll.setObjectName("profilesScroll")
        self._saved_scroll.setWidgetResizable(True)
        self._saved_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._saved_container = QWidget(self._saved_scroll)
        self._saved_container.setObjectName("profilesContainer")
        self._saved_grid_layout = QGridLayout(self._saved_container)
        self._saved_grid_layout.setContentsMargins(2, 2, 6, 2)
        self._saved_grid_layout.setSpacing(8)
        self._saved_scroll.setWidget(self._saved_container)
        saved_layout.addWidget(self._saved_scroll, 1)

        self._lbl_saved_status = QLabel("", saved_page)
        self._lbl_saved_status.setObjectName("statusMessage")
        self._lbl_saved_status.setWordWrap(True)
        saved_layout.addWidget(self._lbl_saved_status)

        self._stack.addWidget(saved_page)
        layout.addWidget(self._stack, 1)

        self._refresh_saved_photos_grid()

    def _switch_tab(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        self._btn_tab_add.setChecked(index == 0)
        self._btn_tab_auto.setChecked(index == 1)
        self._btn_tab_saved.setChecked(index == 2)
        if index == 2:
            self._refresh_saved_photos_grid()

    def _cleanup_active_search_session(self) -> None:
        if self._active_search_session is not None:
            self._active_search_session.cleanup()
            self._active_search_session = None

    def _refresh_saved_photos_grid(self) -> None:
        while self._saved_grid_layout.count():
            item = self._saved_grid_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._saved_tiles = []

        face_trainer_cls, _ = _load_trainer_classes()
        trainer = face_trainer_cls(
            face_engine=self._face_engine,
            database=self._database,
            profile_id=self._profile_id,
        )
        photos = trainer.list_anchor_photos()
        self._btn_tab_saved.setText(tr("media_dialog.tab_saved", count=len(photos)))

        if not photos:
            empty_lbl = QLabel(tr("media_dialog.saved_empty"), self._saved_container)
            empty_lbl.setObjectName("emptySubtitle")
            empty_lbl.setAlignment(Qt.AlignCenter)
            self._saved_grid_layout.addWidget(empty_lbl, 0, 0, 1, 4)
            return

        cols = 4
        for idx, photo_path in enumerate(photos):
            tile = SavedPhotoTileWidget(photo_path, parent=self._saved_container)
            tile.delete_clicked.connect(self._on_delete_saved_photo_clicked)
            self._saved_tiles.append(tile)
            self._saved_grid_layout.addWidget(tile, idx // cols, idx % cols)

    def _set_saved_grid_enabled(self, enabled: bool) -> None:
        for tile in self._saved_tiles:
            tile.delete_button.setEnabled(enabled)
        self._btn_tab_add.setEnabled(enabled)
        self._btn_tab_auto.setEnabled(enabled)

    def _on_delete_saved_photo_clicked(self, photo_path: Path) -> None:
        if (self._delete_worker is not None and self._delete_worker.isRunning()) or (
            self._worker is not None and self._worker.isRunning()
        ):
            return

        face_trainer_cls, _ = _load_trainer_classes()
        trainer = face_trainer_cls(
            face_engine=self._face_engine,
            database=self._database,
            profile_id=self._profile_id,
        )
        if len(trainer.list_anchor_photos()) <= 1:
            QMessageBox.warning(
                self,
                tr("media_dialog.last_photo_title"),
                tr("media_dialog.last_photo_body"),
            )
            return

        self._set_saved_grid_enabled(False)
        self._lbl_saved_status.setText(tr("media_dialog.deleting_photo"))
        self._delete_worker = DeleteSavedPhotoWorker(
            profile_id=self._profile_id,
            photo_path=photo_path,
            face_engine=self._face_engine,
            database=self._database,
            parent=self,
        )
        self._delete_worker.delete_finished.connect(self._on_delete_saved_photo_finished)
        self._delete_worker.start()

    def _on_delete_saved_photo_finished(self, outcome: dict) -> None:
        if self._delete_worker is not None:
            self._delete_worker.deleteLater()
            self._delete_worker = None
        self._set_saved_grid_enabled(True)

        if outcome.get("last_photo_blocked"):
            self._lbl_saved_status.setText("")
            QMessageBox.warning(
                self,
                tr("media_dialog.last_photo_title"),
                tr("media_dialog.last_photo_body"),
            )
            return

        if outcome.get("deleted"):
            self.photos_modified = True
            _, training_result_cls = _load_trainer_classes()
            res = outcome.get("result")
            if isinstance(res, training_result_cls):
                self.completed_result = res
            self._lbl_saved_status.setText(tr("media_dialog.photo_deleted"))
            self._refresh_saved_photos_grid()
            return

        self._lbl_saved_status.setText("")

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_titlebar_theme(self, self._theme_name)

    def _on_pick_photos(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_IMAGE_EXTENSIONS)
        ext_filter = tr("add_dialog.pick_photos_filter", patterns=patterns)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("add_dialog.pick_photos_dialog"),
            "",
            ext_filter,
        )
        if files:
            self._selected_photos = files
            self._lbl_photos_count.setText(tr("add_dialog.photos_count", count=len(files)))

    def _on_pick_videos(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_VIDEO_EXTENSIONS)
        ext_filter = tr("add_dialog.pick_videos_filter", patterns=patterns)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("add_dialog.pick_videos_dialog"),
            "",
            ext_filter,
        )
        if files:
            self._selected_videos = files
            self._lbl_videos_count.setText(tr("add_dialog.videos_count", count=len(files)))

    def _on_save_clicked(self) -> None:
        if not self._selected_photos and not self._selected_videos:
            QMessageBox.warning(
                self,
                tr("media_dialog.media_required_title"),
                tr("media_dialog.media_required_body"),
            )
            return

        if not self._face_engine.model_ready:
            QMessageBox.warning(
                self,
                tr("dialog.model_not_ready_title"),
                tr("dialog.model_not_ready_body"),
            )
            return

        self._pre_skipped_count = 0
        self._set_busy(True)
        if self._selected_photos:
            self._lbl_status.setText(tr("media_dialog.checking_photos"))
            self._progress_bar.setValue(5)
            self._check_worker = PhotoPreCheckWorker(
                profile_id=self._profile_id,
                photo_paths=self._selected_photos,
                face_engine=self._face_engine,
                database=self._database,
                mode="add_media",
                parent=self,
            )
            self._check_worker.check_finished.connect(self._on_precheck_finished)
            self._check_worker.start()
            return

        self._start_media_worker(self._selected_photos)

    def _on_precheck_finished(self, inspection: dict) -> None:
        if self._check_worker is not None:
            self._check_worker.deleteLater()
            self._check_worker = None

        skipped_items = list(inspection.get("skipped_items") or [])
        approved_photos = list(inspection.get("valid_paths") or [])
        suspicious_items = list(inspection.get("suspicious_items") or [])

        if skipped_items:
            self._pre_skipped_count = len(skipped_items)
            SkippedPhotosDialog(
                skipped_items=skipped_items,
                theme_name=self._theme_name,
                parent=self,
            ).exec()

        total_suspicious = len(suspicious_items)
        if total_suspicious > 0:
            rejected_paths: set[str] = set()
            for idx, item in enumerate(suspicious_items, start=1):
                img_path = str(item.get("path", ""))
                if not img_path:
                    continue
                dlg = SuspiciousFaceDialog(
                    profile_name=self._profile_name,
                    image_path=img_path,
                    index=idx,
                    total=total_suspicious,
                    theme_name=self._theme_name,
                    parent=self,
                )
                if dlg.exec() != QDialog.Accepted:
                    rejected_paths.add(img_path)

            if rejected_paths:
                approved_photos = [p for p in approved_photos if str(p) not in rejected_paths]

        if not approved_photos and not self._selected_videos:
            self._set_busy(False)
            self._progress_bar.setValue(0)
            self._lbl_status.setText(tr("media_dialog.no_media_after_skip"))
            return

        self._start_media_worker(approved_photos)

    def _on_auto_search_clicked(self) -> None:
        query = self._input_auto_query.text().strip()
        if not query:
            QMessageBox.warning(
                self,
                tr("autofind.query_required_title"),
                tr("autofind.query_required_body"),
            )
            return

        if not self._face_engine.model_ready:
            QMessageBox.warning(
                self,
                tr("dialog.model_not_ready_title"),
                tr("dialog.model_not_ready_body"),
            )
            return

        self._cleanup_active_search_session()
        self._set_busy(True)
        self._auto_progress_bar.setValue(2)
        self._lbl_auto_status.setText(tr("autofind.status_searching"))

        existing_mat = None
        try:
            existing_mat = self._face_engine._load_single_npy_matrix(  # noqa: SLF001
                get_profile_embeddings_path(self._profile_id)
            )
        except Exception:
            existing_mat = None

        self._search_worker = WebImageSearchWorker(
            query=query,
            face_engine=self._face_engine,
            existing_embeddings=existing_mat,
            parent=self,
        )
        self._search_worker.progress_changed.connect(self._on_auto_progress)
        self._search_worker.search_finished.connect(self._on_auto_search_finished)
        self._search_worker.start()

    def _on_auto_progress(self, percent: int, text: str) -> None:
        self._auto_progress_bar.setValue(percent)
        self._lbl_auto_status.setText(text)

    def _on_auto_search_finished(self, session: "WebSearchSessionResult") -> None:
        if self._search_worker is not None:
            self._search_worker.deleteLater()
            self._search_worker = None

        if getattr(self, "_closing", False):
            session.cleanup()
            return

        if session.cancelled:
            session.cleanup()
            self._set_busy(False)
            self._auto_progress_bar.setValue(0)
            self._lbl_auto_status.setText(tr("autofind.cancelled"))
            return

        if not session.candidates:
            session.cleanup()
            self._set_busy(False)
            self._auto_progress_bar.setValue(0)
            msg = tr("autofind.no_results_body", query=session.query)
            self._lbl_auto_status.setText(msg)
            QMessageBox.information(self, tr("autofind.no_results_title"), msg)
            return

        self._active_search_session = session
        review_dlg = AutoFetchReviewDialog(
            person_name=self._profile_name,
            candidates=session.candidates,
            theme_name=self._theme_name,
            parent=self,
        )
        if review_dlg.exec() != QDialog.Accepted or not review_dlg.approved_paths:
            self._cleanup_active_search_session()
            self._set_busy(False)
            self._auto_progress_bar.setValue(0)
            self._lbl_auto_status.setText(tr("autofind.review_cancelled"))
            return

        approved_paths = review_dlg.approved_paths
        temp_dir = session.temp_dir
        self._active_search_session = None

        self._pre_skipped_count = 0
        self._start_media_worker(
            approved_photos=approved_paths,
            video_paths=[],
            cleanup_temp_dir=temp_dir,
        )

    def _start_media_worker(
        self,
        approved_photos: list[str],
        video_paths: Optional[list[str]] = None,
        cleanup_temp_dir: Optional[Path] = None,
    ) -> None:
        self._set_busy(True)
        videos = self._selected_videos if video_paths is None else list(video_paths)
        self._worker = AddMediaWorker(
            profile_id=self._profile_id,
            photo_paths=approved_photos,
            video_paths=videos,
            face_engine=self._face_engine,
            database=self._database,
            cleanup_temp_dir=cleanup_temp_dir,
            parent=self,
        )
        self._worker.progress_changed.connect(self._on_worker_progress)
        self._worker.finished_with_result.connect(self._on_worker_finished)
        self._worker.start()

    def _set_busy(self, busy: bool) -> None:
        self._btn_photos.setEnabled(not busy)
        self._btn_videos.setEnabled(not busy)
        self._btn_save.setEnabled(not busy)
        self._input_auto_query.setEnabled(not busy)
        self._btn_auto_search.setEnabled(not busy)
        self._btn_tab_add.setEnabled(not busy)
        self._btn_tab_auto.setEnabled(not busy)
        self._btn_tab_saved.setEnabled(not busy)
        abort_txt = tr("media_dialog.abort_btn") if busy else tr("media_dialog.cancel_btn")
        self._btn_cancel.setText(abort_txt)
        self._btn_auto_cancel.setText(abort_txt)
        if not busy:
            self._btn_cancel.setEnabled(True)
            self._btn_auto_cancel.setEnabled(True)

    def _on_worker_progress(self, percent: int, text: str) -> None:
        self._progress_bar.setValue(percent)
        self._lbl_status.setText(text)
        self._auto_progress_bar.setValue(percent)
        self._lbl_auto_status.setText(text)

    @staticmethod
    def build_feedback_message(
        result: "TrainingResult",
        copied_photos: int,
        copied_videos: int,
        pre_skipped_photos: int = 0,
    ) -> str:
        total_photos = (result.added_photos_total or int(copied_photos)) + max(0, int(pre_skipped_photos))
        if total_photos > 0:
            detected = int(result.added_photos_accepted)
            failed = max(0, total_photos - detected)
            if copied_videos > 0:
                return tr(
                    "status.media_photo_video_feedback",
                    total=total_photos,
                    detected=detected,
                    failed=failed,
                    videos=copied_videos,
                )
            return tr(
                "status.media_photo_feedback",
                total=total_photos,
                detected=detected,
                failed=failed,
            )
        if copied_videos > 0:
            return tr("status.media_video_only_feedback", videos=copied_videos)
        return result.message

    def _on_worker_finished(
        self,
        result: "TrainingResult",
        copied_photos: int,
        copied_videos: int,
    ) -> None:
        self._set_busy(False)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

        if result.success:
            self.completed_result = result
            self.feedback_message = self.build_feedback_message(
                result,
                copied_photos,
                copied_videos,
                pre_skipped_photos=self._pre_skipped_count,
            )
            self._progress_bar.setValue(100)
            self._auto_progress_bar.setValue(100)
            self._lbl_status.setText(self.feedback_message)
            self._lbl_auto_status.setText(self.feedback_message)
            self.accept()
            return

        self._progress_bar.setValue(0)
        self._auto_progress_bar.setValue(0)
        self._lbl_status.setText(result.message)
        self._lbl_auto_status.setText(result.message)
        if not result.cancelled:
            QMessageBox.warning(self, tr("add_dialog.failed_title"), result.message)

    def _on_cancel_clicked(self) -> None:
        if self._search_worker is not None and self._search_worker.isRunning():
            self._search_worker.cancel()
            self._btn_auto_cancel.setEnabled(False)
            self._lbl_auto_status.setText(tr("add_dialog.cancelling"))
            return
        if self._check_worker is not None and self._check_worker.isRunning():
            self._check_worker.wait(3000)
            self._set_busy(False)
            self._progress_bar.setValue(0)
            self._lbl_status.setText(tr("media_dialog.cancelled"))
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._btn_cancel.setEnabled(False)
            self._btn_auto_cancel.setEnabled(False)
            self._lbl_status.setText(tr("add_dialog.cancelling"))
            self._lbl_auto_status.setText(tr("add_dialog.cancelling"))
            return
        self._cleanup_active_search_session()
        self.reject()

    def _stop_workers_and_cleanup(self) -> None:
        self._closing = True
        if self._search_worker is not None and self._search_worker.isRunning():
            self._search_worker.cancel()
            self._search_worker.wait(5000)
        if self._check_worker is not None and self._check_worker.isRunning():
            self._check_worker.wait(3000)
        if self._delete_worker is not None and self._delete_worker.isRunning():
            self._delete_worker.wait(5000)
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(5000)
        self._cleanup_active_search_session()

    def reject(self) -> None:
        self._stop_workers_and_cleanup()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_workers_and_cleanup()
        event.accept()


class ProfileCardWidget(QFrame):
    """
    Yatay ve kompakt kişi profili kartı:
    - Sol: 44x44 yuvarlak maskeli avatar.jpg (veya nötr baş harf rozeti)
    - Orta: Kişi adı (kalın) ve tek satırda engellenen sayacı + havuz bilgisi
    - Sağ: 'Sesi Engelle' ve 'Engelle' kaydırmalı anahtarları
    - Alt satır: Zarif ghost/outline aksiyon butonları ('+ Foto/Video', 'Yeniden İşle', 'Sil')
    """

    toggled = Signal(str, bool)
    mute_toggled = Signal(str, bool)
    blur_mode_changed = Signal(str, str)
    retrain_requested = Signal(str)
    delete_requested = Signal(str, str)
    media_requested = Signal(str, str)

    def __init__(
        self,
        profile: dict,
        auto_count: int,
        is_busy: bool = False,
        theme_name: str = "dark",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._profile_id = str(profile["id"])
        self._profile_name = str(profile["name"])
        self._avatar_path = profile.get("avatar_path")
        self._blocked_count = int(profile.get("blocked_count", 0))
        self._auto_count = int(auto_count)
        raw_blur_mode = str(profile.get("blur_mode", "face") or "face").strip().lower()
        self._blur_mode = raw_blur_mode if raw_blur_mode in ("face", "full") else "face"
        self._is_busy = bool(is_busy)
        self._theme_name = theme_name

        self.setObjectName("profileCard")
        self.setProperty("highlighted", "false")
        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.timeout.connect(self._clear_highlight)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # --- Üst Satır: Avatar + Bilgi + Anahtarlar ---
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(12)

        self._avatar_label = QLabel(self)
        self._avatar_label.setFixedSize(44, 44)
        self._avatar_label.setAlignment(Qt.AlignCenter)
        self._refresh_avatar()
        top_row.addWidget(self._avatar_label, 0, Qt.AlignVCenter)

        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(2)

        self._name_label = QLabel(self._profile_name, self)
        self._name_label.setObjectName("profileName")
        info_col.addWidget(self._name_label)

        self._meta_label = QLabel(self)
        self._meta_label.setObjectName("profileMeta")
        info_col.addWidget(self._meta_label)
        top_row.addLayout(info_col, 1)

        # Sağda Sesi Engelle + Engelle anahtarları
        switches_row = QHBoxLayout()
        switches_row.setContentsMargins(0, 0, 0, 0)
        switches_row.setSpacing(10)

        mute_group = QHBoxLayout()
        mute_group.setContentsMargins(0, 0, 0, 0)
        mute_group.setSpacing(5)
        self._lbl_mute_state = QLabel(self)
        self._mute_switch = ToggleSwitch(
            checked=bool(profile.get("mute_audio", False)),
            parent=self,
            track_width=34,
            track_height=18,
            theme_name=self._theme_name,
        )
        self._mute_switch.toggled.connect(self._on_mute_switch_toggled)
        mute_group.addWidget(self._lbl_mute_state)
        mute_group.addWidget(self._mute_switch)

        block_group = QHBoxLayout()
        block_group.setContentsMargins(0, 0, 0, 0)
        block_group.setSpacing(5)
        self._lbl_switch_state = QLabel(self)
        self._switch = ToggleSwitch(
            checked=bool(profile.get("enabled", True)),
            parent=self,
            track_width=38,
            track_height=20,
            theme_name=self._theme_name,
        )
        self._switch.toggled.connect(self._on_switch_toggled)
        block_group.addWidget(self._lbl_switch_state)
        block_group.addWidget(self._switch)

        switches_row.addLayout(mute_group)
        switches_row.addLayout(block_group)
        top_row.addLayout(switches_row)
        root_layout.addLayout(top_row)

        # --- Alt Satır: Zarif Ghost/Outline Aksiyon Butonları + Yüz/Tümü Seçicisi ---
        actions_row = QHBoxLayout()
        actions_row.setContentsMargins(56, 0, 0, 0)
        actions_row.setSpacing(6)

        self._btn_media = QPushButton(self)
        self._btn_media.setProperty("class", "cardGhostBtn")
        self._btn_media.setCursor(Qt.PointingHandCursor)
        self._btn_media.setEnabled(not is_busy)
        self._btn_media.clicked.connect(
            lambda: self.media_requested.emit(self._profile_id, self._profile_name)
        )

        self._btn_retrain = QPushButton(self)
        self._btn_retrain.setProperty("class", "cardGhostBtn")
        self._btn_retrain.setCursor(Qt.PointingHandCursor)
        self._btn_retrain.setEnabled(not is_busy)
        self._btn_retrain.clicked.connect(
            lambda: self.retrain_requested.emit(self._profile_id)
        )

        # Kişiye özel kompakt Yüz / Tümü segmented pill seçicisi
        self._blur_pill = QFrame(self)
        self._blur_pill.setObjectName("cardBlurPill")
        blur_pill_layout = QHBoxLayout(self._blur_pill)
        blur_pill_layout.setContentsMargins(2, 2, 2, 2)
        blur_pill_layout.setSpacing(2)

        self._blur_group = QButtonGroup(self)
        self._blur_group.setExclusive(True)

        self._btn_blur_face = QPushButton(self._blur_pill)
        self._btn_blur_face.setProperty("class", "cardSegBtn")
        self._btn_blur_face.setCheckable(True)
        self._btn_blur_face.setCursor(Qt.PointingHandCursor)
        self._btn_blur_face.clicked.connect(lambda: self._on_blur_mode_clicked("face"))

        self._btn_blur_full = QPushButton(self._blur_pill)
        self._btn_blur_full.setProperty("class", "cardSegBtn")
        self._btn_blur_full.setCheckable(True)
        self._btn_blur_full.setCursor(Qt.PointingHandCursor)
        self._btn_blur_full.clicked.connect(lambda: self._on_blur_mode_clicked("full"))

        self._blur_group.addButton(self._btn_blur_face)
        self._blur_group.addButton(self._btn_blur_full)
        self._btn_blur_full.setChecked(self._blur_mode == "full")
        self._btn_blur_face.setChecked(self._blur_mode != "full")

        blur_pill_layout.addWidget(self._btn_blur_face)
        blur_pill_layout.addWidget(self._btn_blur_full)

        self._btn_delete = QPushButton(self)
        self._btn_delete.setObjectName("dangerBtn")
        self._btn_delete.setCursor(Qt.PointingHandCursor)
        self._btn_delete.setEnabled(not is_busy)
        self._btn_delete.clicked.connect(
            lambda: self.delete_requested.emit(self._profile_id, self._profile_name)
        )

        actions_row.addWidget(self._btn_media)
        actions_row.addWidget(self._btn_retrain)
        actions_row.addStretch(1)
        actions_row.addWidget(self._blur_pill)
        actions_row.addWidget(self._btn_delete)
        root_layout.addLayout(actions_row)

        self._sync_mute_controls()
        self.retranslate_ui()

    # ------------------------------------------------------------------
    # Anahtar ve Bileşen Erişim Özellikleri
    # ------------------------------------------------------------------

    @property
    def profile_id(self) -> str:
        return self._profile_id

    @property
    def switch(self) -> ToggleSwitch:
        """Kartın ana engelleme anahtarına erişim."""
        return self._switch

    @property
    def mute_switch(self) -> ToggleSwitch:
        """Kartın 'Sesi Engelle' kaydırmalı anahtarına erişim."""
        return self._mute_switch

    @property
    def media_button(self) -> QPushButton:
        return self._btn_media

    @property
    def retrain_button(self) -> QPushButton:
        return self._btn_retrain

    @property
    def delete_button(self) -> QPushButton:
        return self._btn_delete

    @property
    def blur_face_button(self) -> QPushButton:
        return self._btn_blur_face

    @property
    def blur_full_button(self) -> QPushButton:
        return self._btn_blur_full

    @property
    def blur_pill(self) -> QFrame:
        return self._blur_pill

    @property
    def blur_mode(self) -> str:
        return self._blur_mode

    @property
    def meta_label(self) -> QLabel:
        return self._meta_label

    @property
    def is_highlighted(self) -> bool:
        return str(self.property("highlighted") or "") == "true"

    def flash_highlight(self, duration_ms: int = 1200) -> None:
        """Kart kenarlığını kısa süreliğine zümrüt vurgu rengiyle parlatır."""
        self.setProperty("highlighted", "true")
        self.style().unpolish(self)
        self.style().polish(self)
        self._highlight_timer.start(max(100, int(duration_ms)))

    def _clear_highlight(self) -> None:
        if str(self.property("highlighted") or "") != "false":
            self.setProperty("highlighted", "false")
            self.style().unpolish(self)
            self.style().polish(self)

    # ------------------------------------------------------------------
    # Tema, Dil ve Sayaç Güncellemeleri
    # ------------------------------------------------------------------

    def _refresh_avatar(self) -> None:
        pixmap = make_circular_avatar_pixmap(
            avatar_path=self._avatar_path,
            name=self._profile_name,
            size=44,
            theme_name=self._theme_name,
        )
        self._avatar_label.setPixmap(pixmap)

    def apply_theme(self, theme_name: str) -> None:
        """Karttaki avatar ve kaydırmalı anahtarların renklerini anında günceller."""
        self._theme_name = theme_name
        self._switch.apply_theme(theme_name)
        self._mute_switch.apply_theme(theme_name)
        self._refresh_avatar()

    def retranslate_ui(self) -> None:
        """Kart üzerindeki tüm metin ve ipuçlarını aktif dile göre günceller."""
        self.update_meta(self._blocked_count, self._auto_count)
        self._lbl_switch_state.setText(tr("card.block_label"))
        self._switch.setToolTip(tr("card.block_tip"))
        self._switch.setAccessibleName(tr("card.block_accessible"))

        self._lbl_mute_state.setText(tr("card.mute_label"))
        self._mute_switch.setToolTip(tr("card.mute_tip"))
        self._mute_switch.setAccessibleName(tr("card.mute_accessible"))

        self._btn_media.setText(tr("card.btn_media"))
        self._btn_media.setToolTip(tr("card.btn_media_tip"))
        self._btn_retrain.setText(tr("card.btn_retrain"))
        self._btn_retrain.setToolTip(tr("card.btn_retrain_tip"))
        self._btn_blur_face.setText(tr("card.blur_face"))
        self._btn_blur_face.setToolTip(tr("card.blur_face_tip"))
        self._btn_blur_full.setText(tr("card.blur_full"))
        self._btn_blur_full.setToolTip(tr("card.blur_full_tip"))
        self._btn_delete.setText(tr("card.btn_delete"))
        self._btn_delete.setToolTip(tr("card.btn_delete_tip"))
        self._update_switch_label(self._switch.isChecked())

    def update_meta(self, blocked_count: int, auto_count: int) -> None:
        """Kart üzerindeki engellenen sayacı ve havuz bilgisini günceller."""
        self._blocked_count = int(blocked_count)
        self._auto_count = int(auto_count)
        self._meta_label.setText(
            tr(
                "card.meta",
                blocked=self._blocked_count,
                pool=self._auto_count,
                max_pool=AUTO_COLLECT_MAX_IMAGES,
            )
        )

    def _update_switch_label(self, checked: bool) -> None:
        obj_name = "switchStateOn" if checked else "switchStateOff"
        if self._lbl_switch_state.objectName() != obj_name:
            self._lbl_switch_state.setObjectName(obj_name)
            self._lbl_switch_state.style().unpolish(self._lbl_switch_state)
            self._lbl_switch_state.style().polish(self._lbl_switch_state)

    def _sync_mute_controls(self) -> None:
        """Ana engelleme anahtarına göre 'Sesi Engelle' ve 'Yüz/Tümü' seçicisini aktif/pasif tutar."""
        main_enabled = self._switch.isChecked()
        can_use = main_enabled and not self._is_busy
        self._mute_switch.setEnabled(can_use)
        self._blur_pill.setEnabled(can_use)
        self._btn_blur_face.setEnabled(can_use)
        self._btn_blur_full.setEnabled(can_use)
        if not main_enabled:
            obj_name = "muteStateDisabled"
        elif self._mute_switch.isChecked():
            obj_name = "muteStateOn"
        else:
            obj_name = "muteStateOff"
        if self._lbl_mute_state.objectName() != obj_name:
            self._lbl_mute_state.setObjectName(obj_name)
            self._lbl_mute_state.style().unpolish(self._lbl_mute_state)
            self._lbl_mute_state.style().polish(self._lbl_mute_state)

    def _on_blur_mode_clicked(self, mode: str) -> None:
        normalized = "full" if mode == "full" else "face"
        if normalized == self._blur_mode:
            return
        self._blur_mode = normalized
        self.blur_mode_changed.emit(self._profile_id, normalized)

    def set_blur_mode_silent(self, mode: str) -> None:
        """Sinyal yaymadan karttaki Yüz / Tümü seçicisini günceller."""
        normalized = "full" if mode == "full" else "face"
        self._blur_mode = normalized
        self._btn_blur_full.setChecked(normalized == "full")
        self._btn_blur_face.setChecked(normalized != "full")

    def _on_switch_toggled(self, checked: bool) -> None:
        self._update_switch_label(bool(checked))
        self._sync_mute_controls()
        self.toggled.emit(self._profile_id, bool(checked))

    def _on_mute_switch_toggled(self, checked: bool) -> None:
        self._sync_mute_controls()
        self.mute_toggled.emit(self._profile_id, bool(checked))

    def set_switch_state_silent(self, checked: bool) -> None:
        """Sinyal yaymadan anahtarı ve etiketini verilen duruma getirir."""
        self._switch.set_checked_silent(bool(checked))
        self._update_switch_label(bool(checked))
        self._sync_mute_controls()

    def set_mute_state_silent(self, checked: bool) -> None:
        """Sinyal yaymadan 'Sesi Engelle' anahtarını verilen duruma getirir."""
        self._mute_switch.set_checked_silent(bool(checked))
        self._sync_mute_controls()


class ProfileSearchPopup(QFrame):
    """Arama kutusunun altında açılan avatarlı canlı kişi öneri listesi."""

    profile_selected = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("profileSearchPopup")
        self.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._list = QListWidget(self)
        self._list.setObjectName("profileSearchList")
        self._list.setFocusPolicy(Qt.NoFocus)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self._list)

    @property
    def list_widget(self) -> QListWidget:
        return self._list

    def populate(self, profiles: list[dict], theme_name: str) -> None:
        self._list.clear()
        palette = get_palette(theme_name)

        if not profiles:
            item = QListWidgetItem(self._list)
            item.setFlags(Qt.NoItemFlags)
            lbl = QLabel(tr("profiles.search_no_results"), self._list)
            lbl.setObjectName("searchEmptyLabel")
            item.setSizeHint(QSize(0, 32))
            self._list.setItemWidget(item, lbl)
            self.setFixedHeight(42)
            return

        row_h = 36
        for prof in profiles:
            pid = str(prof["id"])
            name = str(prof["name"])
            enabled = bool(prof.get("enabled", False))

            item = QListWidgetItem(self._list)
            item.setData(Qt.UserRole, pid)
            item.setSizeHint(QSize(0, row_h))

            row_widget = QWidget(self._list)
            row_widget.setFixedHeight(row_h)
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(8, 4, 10, 4)
            row_layout.setSpacing(8)

            avatar_lbl = QLabel(row_widget)
            avatar_lbl.setFixedSize(24, 24)
            avatar_lbl.setPixmap(
                make_circular_avatar_pixmap(
                    avatar_path=prof.get("avatar_path"),
                    name=name,
                    size=24,
                    theme_name=theme_name,
                )
            )

            name_lbl = QLabel(name, row_widget)
            name_lbl.setObjectName("searchRowName")

            dot = StatusDotWidget(row_widget)
            dot.set_color(palette.accent if enabled else palette.text_muted)

            row_layout.addWidget(avatar_lbl, 0, Qt.AlignVCenter)
            row_layout.addWidget(name_lbl, 1, Qt.AlignVCenter)
            row_layout.addWidget(dot, 0, Qt.AlignVCenter)
            self._list.setItemWidget(item, row_widget)

        self._list.setCurrentRow(0)
        visible_rows = min(len(profiles), 6)
        self.setFixedHeight(min(228, visible_rows * row_h + 10))

    def move_selection(self, delta: int) -> None:
        count = self._list.count()
        if count == 0:
            return
        cur = self._list.currentRow()
        if cur < 0:
            cur = 0
        nxt = max(0, min(count - 1, cur + delta))
        item = self._list.item(nxt)
        if item is not None and item.data(Qt.UserRole):
            self._list.setCurrentRow(nxt)

    def current_profile_id(self) -> Optional[str]:
        item = self._list.currentItem()
        if item is not None and item.data(Qt.UserRole):
            return str(item.data(Qt.UserRole))
        if self._list.count() > 0:
            first = self._list.item(0)
            if first is not None and first.data(Qt.UserRole):
                return str(first.data(Qt.UserRole))
        return None

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        pid = item.data(Qt.UserRole)
        if pid:
            self.profile_selected.emit(str(pid))


class ControlWindow(QMainWindow):
    """
    BlurGuard çoklu profilli masaüstü kontrol penceresi.
    """

    def __init__(
        self,
        database: DatabaseManager,
        face_engine: Optional["FaceEngine"] = None,
        api_server: Optional["ApiServerManager"] = None,
        enable_tray: Optional[bool] = None,
        defer_startup: bool = False,
        startup_t0: Optional[float] = None,
        startup_manager: Optional[WindowsStartupManager] = None,
    ) -> None:
        super().__init__()
        self._database = database
        self._face_engine = face_engine
        self._api_server = api_server
        self._startup_manager = startup_manager or WindowsStartupManager()
        self._model_loading: bool = bool(defer_startup)
        self._startup_t0: Optional[float] = startup_t0
        self._startup_worker: Optional[EngineStartupWorker] = None

        self._current_theme: str = self._database.get_theme()
        self._current_lang: str = self._database.get_language()
        i18n.set_language(self._current_lang)
        ToggleSwitch.set_default_theme(self._current_theme)

        self._training_worker: Optional[TrainingWorker] = None
        self._media_worker: Optional[MediaImportWorker] = None
        self._cards: dict[str, ProfileCardWidget] = {}
        self._empty_title_lbl: Optional[QLabel] = None
        self._empty_subtitle_lbl: Optional[QLabel] = None
        self._shutting_down: bool = False
        self._force_quit: bool = False
        self._tray_notice_shown: bool = False
        self._timer_paused_while_hidden: bool = False
        self._tray_enabled: bool = (
            bool(QSystemTrayIcon.isSystemTrayAvailable())
            if enable_tray is None
            else bool(enable_tray)
        )
        self._last_profiles_signature: tuple = ()
        self._last_status_i18n: Optional[tuple[str, dict[str, Any]]] = (
            ("status.loading_model", {}) if self._model_loading else ("status.ready", {})
        )

        self._threshold_debounce_timer = QTimer(self)
        self._threshold_debounce_timer.setSingleShot(True)
        self._threshold_debounce_timer.setInterval(250)
        self._threshold_debounce_timer.timeout.connect(self._commit_threshold_change)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1500)
        self._refresh_timer.timeout.connect(self.refresh_status_card)

        self.setWindowIcon(make_app_icon())
        self._setup_ui()
        self._setup_tray()
        self.apply_theme(self._current_theme, persist=False)
        self.retranslate_ui()
        self.rebuild_profile_cards()
        self.refresh_status_card()
        self._refresh_timer.start()

        if not self._model_loading:
            QTimer.singleShot(250, self._check_unprocessed_migrated_profiles)

    def start_startup_loader(self, host: str, port: int) -> None:
        """Start background FaceEngine initialization and API server startup."""
        if self._shutting_down or self._startup_worker is not None:
            return
        self._model_loading = True
        self._set_status_i18n("status.loading_model")
        self._update_protection_label()
        self._startup_worker = EngineStartupWorker(
            database=self._database,
            host=host,
            port=port,
            parent=self,
        )
        self._startup_worker.startup_finished.connect(self._on_startup_finished)
        self._startup_worker.start()

    def _on_startup_finished(
        self,
        face_engine: Any,
        api_server: Any,
        model_ok: bool,
        api_ok: bool,
        error_text: str,
        engine_ms: float,
    ) -> None:
        if self._startup_worker is not None:
            self._startup_worker.deleteLater()
            self._startup_worker = None

        if self._shutting_down:
            if api_server is not None:
                api_server.stop(timeout=3.0)
            return

        self._face_engine = face_engine
        self._api_server = api_server
        self._model_loading = False

        if not model_ok:
            self.refresh_status_card()
            QMessageBox.critical(
                self,
                "Yapay Zeka Motoru Başlatılamadı",
                "InsightFace modeli yüklenemedi. Ayrıntılar için logs/app.log dosyasını inceleyin.",
            )
            return

        if not api_ok:
            self.refresh_status_card()
            QMessageBox.critical(
                self,
                "API Sunucusu Başlatılamadı",
                f"Yerel API sunucusu dinlemeye açılamadı. {error_text}".strip(),
            )
            return

        total_ms = (time.perf_counter() - self._startup_t0) * 1000.0 if self._startup_t0 else engine_ms
        logger.info(
            "Background startup complete in %.1f ms (FaceEngine load+warmup: %.1f ms, provider=%s).",
            total_ms,
            engine_ms,
            face_engine.provider,
        )
        self._set_status_i18n("status.ready")
        self.rebuild_profile_cards()
        self.refresh_status_card()
        QTimer.singleShot(150, self._check_unprocessed_migrated_profiles)

    # ------------------------------------------------------------------
    # Arayüz Kurulumu
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.setMinimumSize(500, 560)
        self.resize(520, 620)

        central = QWidget(self)
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(16, 14, 16, 14)
        root_layout.setSpacing(12)

        # --- Üst Başlık Çubuğu (Header) ---
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(10)

        title_label = QLabel(APP_NAME, self)
        title_label.setObjectName("headerTitle")
        header_row.addWidget(title_label)

        # Başlıkta sade canlı durum rozeti + yanında belirgin Duraklat / Devam Et aksiyon butonu
        self._status_pill = QFrame(self)
        self._status_pill.setObjectName("statusPill")
        self._status_pill.setFixedHeight(30)
        self._status_pill.setMinimumWidth(124)
        pill_layout = QHBoxLayout(self._status_pill)
        pill_layout.setContentsMargins(10, 0, 11, 0)
        pill_layout.setSpacing(6)

        self._status_dot = StatusDotWidget(self._status_pill)
        self._lbl_protection_value = QLabel("-", self._status_pill)
        self._lbl_protection_value.setObjectName("protectionOff")
        pill_layout.addWidget(self._status_dot, 0, Qt.AlignVCenter)
        pill_layout.addWidget(self._lbl_protection_value, 1, Qt.AlignVCenter)
        header_row.addWidget(self._status_pill, 0, Qt.AlignVCenter)

        self._btn_pause_resume = QPushButton(self)
        self._btn_pause_resume.setObjectName("pauseResumeBtn")
        self._btn_pause_resume.setFixedHeight(30)
        self._btn_pause_resume.setIconSize(QSize(11, 11))
        self._btn_pause_resume.setCursor(Qt.PointingHandCursor)
        self._btn_pause_resume.clicked.connect(self._on_pause_resume_clicked)
        header_row.addWidget(self._btn_pause_resume, 0, Qt.AlignVCenter)

        header_row.addStretch(1)

        # Sağ: Kompakt tema değiştirici + TR / EN dil seçici hap kontrolü
        self._btn_theme = QPushButton(self)
        self._btn_theme.setObjectName("iconPillBtn")
        self._btn_theme.setCursor(Qt.PointingHandCursor)
        self._btn_theme.clicked.connect(self.toggle_theme)
        header_row.addWidget(self._btn_theme, 0, Qt.AlignVCenter)

        lang_pill = QFrame(self)
        lang_pill.setObjectName("langPill")
        lang_layout = QHBoxLayout(lang_pill)
        lang_layout.setContentsMargins(2, 2, 2, 2)
        lang_layout.setSpacing(2)

        self._lang_group = QButtonGroup(self)
        self._lang_group.setExclusive(True)

        self._btn_lang_tr = QPushButton("TR", lang_pill)
        self._btn_lang_tr.setProperty("class", "langSegBtn")
        self._btn_lang_tr.setCheckable(True)
        self._btn_lang_tr.setCursor(Qt.PointingHandCursor)
        self._btn_lang_tr.clicked.connect(lambda: self.set_language("tr"))

        self._btn_lang_en = QPushButton("EN", lang_pill)
        self._btn_lang_en.setProperty("class", "langSegBtn")
        self._btn_lang_en.setCheckable(True)
        self._btn_lang_en.setCursor(Qt.PointingHandCursor)
        self._btn_lang_en.clicked.connect(lambda: self.set_language("en"))

        self._lang_group.addButton(self._btn_lang_tr)
        self._lang_group.addButton(self._btn_lang_en)
        self._btn_lang_tr.setChecked(self._current_lang == "tr")
        self._btn_lang_en.setChecked(self._current_lang == "en")

        lang_layout.addWidget(self._btn_lang_tr)
        lang_layout.addWidget(self._btn_lang_en)
        header_row.addWidget(lang_pill)

        root_layout.addLayout(header_row)

        # --- Kişi Profilleri Başlık Satırı ---
        profiles_header = QHBoxLayout()
        profiles_header.setContentsMargins(0, 2, 0, 0)
        profiles_header.setSpacing(8)
        self._lbl_profiles_section = QLabel(self)
        self._lbl_profiles_section.setObjectName("sectionTitle")

        self._search_input = QLineEdit(self)
        self._search_input.setObjectName("profileSearchInput")
        self._search_input.setFixedHeight(28)
        self._search_input.setMinimumWidth(140)
        self._search_input.setMaximumWidth(230)
        self._search_icon_action = QAction(self)
        self._search_input.addAction(self._search_icon_action, QLineEdit.LeadingPosition)
        self._search_clear_action = QAction(self)
        self._search_clear_action.setVisible(False)
        self._search_clear_action.triggered.connect(self._clear_profile_search)
        self._search_input.addAction(self._search_clear_action, QLineEdit.TrailingPosition)
        self._search_input.textChanged.connect(self._on_search_text_changed)
        self._search_input.returnPressed.connect(self._on_search_return_pressed)
        self._search_input.installEventFilter(self)

        self._btn_add_profile = QPushButton(self)
        self._btn_add_profile.setObjectName("addProfileBtn")
        self._btn_add_profile.setCursor(Qt.PointingHandCursor)
        self._btn_add_profile.clicked.connect(self._on_add_profile_clicked)

        profiles_header.addWidget(self._lbl_profiles_section, 0, Qt.AlignVCenter)
        profiles_header.addStretch(1)
        profiles_header.addWidget(self._search_input, 0, Qt.AlignVCenter)
        profiles_header.addWidget(self._btn_add_profile, 0, Qt.AlignVCenter)
        root_layout.addLayout(profiles_header)

        self._search_popup = ProfileSearchPopup(self)
        self._search_popup.profile_selected.connect(self.focus_profile_card)
        central.installEventFilter(self)

        # --- Kişi Profilleri Alanı (QScrollArea, tek sütun kompakt yatay kartlar) ---
        self._scroll_area = QScrollArea(self)
        self._scroll_area.setObjectName("profilesScroll")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self._profiles_container = QWidget(self._scroll_area)
        self._profiles_container.setObjectName("profilesContainer")
        self._profiles_layout = QVBoxLayout(self._profiles_container)
        self._profiles_layout.setContentsMargins(0, 2, 4, 2)
        self._profiles_layout.setSpacing(8)
        self._scroll_area.setWidget(self._profiles_container)
        root_layout.addWidget(self._scroll_area, 1)

        # --- Eğitim / Medya İlerleme Çubuğu (yalnızca işlem varken görünür) ---
        progress_row = QHBoxLayout()
        progress_row.setSpacing(8)
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        self._btn_cancel_train = QPushButton(self)
        self._btn_cancel_train.setObjectName("dangerBtn")
        self._btn_cancel_train.setCursor(Qt.PointingHandCursor)
        self._btn_cancel_train.setVisible(False)
        self._btn_cancel_train.clicked.connect(self._on_cancel_retrain_clicked)
        progress_row.addWidget(self._progress_bar, 1)
        progress_row.addWidget(self._btn_cancel_train)
        root_layout.addLayout(progress_row)

        # --- Alt Ayarlar Paneli (Yüz Benzerlik Eşiği) ---
        settings_card = QFrame(self)
        settings_card.setObjectName("settingsCard")
        settings_layout = QVBoxLayout(settings_card)
        settings_layout.setContentsMargins(14, 12, 14, 12)
        settings_layout.setSpacing(10)

        # Yüz Benzerlik Eşiği (Slider + Sağda Rozet)
        slider_header = QHBoxLayout()
        slider_header.setContentsMargins(0, 0, 0, 0)
        slider_header.setSpacing(6)

        self._lbl_slider_title = QLabel(settings_card)
        self._lbl_slider_title.setProperty("class", "settingLabel")
        self._lbl_slider_hint = QLabel(settings_card)
        self._lbl_slider_hint.setProperty("class", "settingHint")

        current_threshold = self._database.get_threshold()
        self._lbl_threshold_value = QLabel(
            self.format_threshold_percent(current_threshold),
            settings_card,
        )
        self._lbl_threshold_value.setObjectName("thresholdBadge")

        slider_header.addWidget(self._lbl_slider_title)
        slider_header.addWidget(self._lbl_slider_hint)
        slider_header.addStretch(1)
        slider_header.addWidget(self._lbl_threshold_value)
        settings_layout.addLayout(slider_header)

        self._slider_threshold = QSlider(Qt.Horizontal, settings_card)
        self._slider_threshold.setMinimum(int(round(MIN_SIMILARITY_THRESHOLD * 100)))
        self._slider_threshold.setMaximum(int(round(MAX_SIMILARITY_THRESHOLD * 100)))
        self._slider_threshold.setSingleStep(1)
        self._slider_threshold.setPageStep(5)
        self._slider_threshold.setValue(int(round(current_threshold * 100)))
        self._slider_threshold.valueChanged.connect(self._on_threshold_slider_changed)
        self._slider_threshold.sliderReleased.connect(self._commit_threshold_change)
        settings_layout.addWidget(self._slider_threshold)

        settings_divider = QFrame(settings_card)
        settings_divider.setObjectName("settingsDivider")
        settings_layout.addWidget(settings_divider)

        self._chk_start_with_windows = QCheckBox(settings_card)
        self._chk_start_with_windows.setObjectName("startupCheckbox")
        self._chk_start_with_windows.setCursor(Qt.PointingHandCursor)
        self._chk_start_with_windows.blockSignals(True)
        self._chk_start_with_windows.setChecked(self._startup_manager.is_enabled())
        self._chk_start_with_windows.setEnabled(self._startup_manager.is_supported)
        self._chk_start_with_windows.blockSignals(False)
        self._chk_start_with_windows.toggled.connect(self._on_start_with_windows_toggled)
        settings_layout.addWidget(self._chk_start_with_windows)

        root_layout.addWidget(settings_card)

        # --- En Alt Çubuk: Önbelleği Temizle + Durum Bildirim Satırı ---
        footer_col = QVBoxLayout()
        footer_col.setContentsMargins(0, 0, 0, 0)
        footer_col.setSpacing(6)

        self._btn_clear_cache = QPushButton(self)
        self._btn_clear_cache.setObjectName("clearCacheBtn")
        self._btn_clear_cache.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._btn_clear_cache.setCursor(Qt.PointingHandCursor)
        self._btn_clear_cache.clicked.connect(self._on_clear_cache_clicked)
        footer_col.addWidget(self._btn_clear_cache)

        self._lbl_status_msg = QLabel(self)
        self._lbl_status_msg.setObjectName("statusMessage")
        self._lbl_status_msg.setWordWrap(True)
        footer_col.addWidget(self._lbl_status_msg)

        root_layout.addLayout(footer_col)

    def _setup_tray(self) -> None:
        """Sistem tepsisi (QSystemTrayIcon) ve dinamik sağ-tık bağlam menüsünü kurar."""
        app_icon = make_app_icon()
        self._tray_menu = QMenu(self)
        self._tray_action_show = QAction(self)
        self._tray_action_show.triggered.connect(self.restore_from_tray)

        self._tray_action_pause = QAction(self)
        self._tray_action_pause.triggered.connect(self._on_pause_resume_clicked)

        self._tray_action_quit = QAction(self)
        self._tray_action_quit.triggered.connect(self.request_quit)

        self._tray_menu.addAction(self._tray_action_show)
        self._tray_menu.addAction(self._tray_action_pause)
        self._tray_menu.addSeparator()
        self._tray_menu.addAction(self._tray_action_quit)

        self._tray_icon = QSystemTrayIcon(app_icon, self)
        self._tray_icon.setContextMenu(self._tray_menu)
        self._tray_icon.activated.connect(self._on_tray_activated)

        if self._tray_enabled and QSystemTrayIcon.isSystemTrayAvailable():
            self._tray_icon.show()

    @property
    def is_tray_enabled(self) -> bool:
        return self._tray_enabled

    @property
    def pause_resume_button(self) -> QPushButton:
        return self._btn_pause_resume

    @property
    def status_pill(self) -> QFrame:
        return self._status_pill

    @property
    def search_input(self) -> QLineEdit:
        return self._search_input

    @property
    def search_popup(self) -> ProfileSearchPopup:
        return self._search_popup

    @property
    def startup_checkbox(self) -> QCheckBox:
        return self._chk_start_with_windows

    def filter_profiles(self, query: str) -> list[dict]:
        """Tüm profillerde büyük/küçük harf ve Türkçe karakter duyarsız substring araması yapar."""
        q_norm = normalize_search_text(query)
        profiles = self._database.list_profiles()
        if not q_norm:
            return []
        prefix_matches: list[dict] = []
        sub_matches: list[dict] = []
        for prof in profiles:
            name_norm = normalize_search_text(prof.get("name", ""))
            if name_norm.startswith(q_norm):
                prefix_matches.append(prof)
            elif q_norm in name_norm:
                sub_matches.append(prof)
        return prefix_matches + sub_matches

    def _clear_profile_search(self) -> None:
        self._search_input.clear()
        self._search_popup.setVisible(False)

    def _position_search_popup(self) -> None:
        top_left = self._search_input.mapTo(self, QPoint(0, self._search_input.height() + 4))
        popup_w = max(230, self._search_input.width())
        max_x = max(8, self.width() - popup_w - 16)
        x = min(top_left.x(), max_x)
        self._search_popup.setFixedWidth(popup_w)
        self._search_popup.move(x, top_left.y())
        self._search_popup.raise_()

    def _on_search_text_changed(self, text: str) -> None:
        has_text = bool(text.strip())
        self._search_clear_action.setVisible(has_text)
        if not has_text:
            self._search_popup.setVisible(False)
            return
        matches = self.filter_profiles(text)
        self._search_popup.populate(matches, self._current_theme)
        self._position_search_popup()
        self._search_popup.setVisible(True)
        self._search_popup.raise_()

    def _on_search_return_pressed(self) -> None:
        if not self._search_popup.isVisible():
            return
        pid = self._search_popup.current_profile_id()
        if pid:
            self.focus_profile_card(pid)

    def focus_profile_card(self, profile_id: str) -> bool:
        """Açılır listeyi kapatır, ilgili kartı görünür alana kaydırır ve 1.2 sn vurgular."""
        self._search_popup.setVisible(False)
        card = self._cards.get(profile_id)
        if card is None:
            return False
        self._scroll_area.ensureWidgetVisible(card, 0, 24)
        card.flash_highlight(1200)
        return True

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self._search_input and event.type() == QEvent.KeyPress:
            key = event.key()
            if key == Qt.Key_Down and self._search_popup.isVisible():
                self._search_popup.move_selection(1)
                return True
            if key == Qt.Key_Up and self._search_popup.isVisible():
                self._search_popup.move_selection(-1)
                return True
            if key == Qt.Key_Escape:
                if self._search_popup.isVisible():
                    self._search_popup.setVisible(False)
                    return True
                if self._search_input.text():
                    self._clear_profile_search()
                    return True
        elif watched is self.centralWidget() and event.type() == QEvent.MouseButtonPress:
            if self._search_popup.isVisible():
                pos = self.mapFromGlobal(event.globalPosition().toPoint())
                in_input = self._search_input.geometry().contains(pos)
                in_popup = self._search_popup.geometry().contains(pos)
                if not in_input and not in_popup:
                    self._search_popup.setVisible(False)
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._search_popup.isVisible():
            self._position_search_popup()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_titlebar_theme(self, self._current_theme)
        # Tepsiden geri dönüldüğünde durdurulan UI yenileme zamanlayıcısını anında başlat
        if not self._shutting_down and self._timer_paused_while_hidden:
            self._timer_paused_while_hidden = False
            self.refresh_status_card()
            if not self._refresh_timer.isActive():
                self._refresh_timer.start()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        super().hideEvent(event)
        # Pencere gizliyken (isVisible() == False) 1.5 sn'lik UI yenileme zamanlayıcısını duraklat
        if not self._shutting_down and self._refresh_timer.isActive():
            self._timer_paused_while_hidden = True
            self._refresh_timer.stop()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.restore_from_tray()

    def _show_first_tray_notification(self) -> None:
        """İlk kez tepsiye küçültüldüğünde kısa bilgilendirme balonu gösterir."""
        try:
            if self._tray_icon.isVisible() or self._tray_enabled:
                self._tray_icon.showMessage(
                    tr("tray.minimized_notice_title"),
                    tr("tray.minimized_notice_body"),
                    QSystemTrayIcon.MessageIcon.Information,
                    4000,
                )
        except Exception as exc:
            logger.debug("Tepsi bildirimi gösterilemedi: %s", exc)

    def hide_to_tray(self) -> None:
        """Pencereyi kapatmadan sistem tepsisine gizler ve UI zamanlayıcısını duraklatır."""
        if self._refresh_timer.isActive():
            self._timer_paused_while_hidden = True
            self._refresh_timer.stop()
        self.hide()
        if not self._tray_notice_shown:
            self._tray_notice_shown = True
            self._show_first_tray_notification()

    def bring_to_front(self) -> None:
        """Pencere gizliyse, tepsideyse veya simge durumundaysa geri yükleyip öne getirir."""
        state = (self.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive
        self.setWindowState(state)
        self.showNormal()
        self.raise_()
        self.activateWindow()
        if not self._shutting_down:
            self._timer_paused_while_hidden = False
            self.refresh_status_card()
            if not self._refresh_timer.isActive():
                self._refresh_timer.start()

    def restore_from_tray(self) -> None:
        """Pencereyi sistem tepsisinden öne getirir ve UI zamanlayıcısını yeniden başlatır."""
        self.bring_to_front()

    def request_quit(self) -> None:
        """Tepsi menüsünden 'Tamamen Çıkış' seçildiğinde uygulamayı tamamen sonlandırır."""
        self._force_quit = True
        self.shutdown_resources()
        self.close()
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.quit()

    # ------------------------------------------------------------------
    # Tema ve Dil Değiştirme (Anlık, Yeniden Başlatma Gerektirmez)
    # ------------------------------------------------------------------

    @property
    def current_theme(self) -> str:
        return self._current_theme

    @property
    def current_language(self) -> str:
        return self._current_lang

    def toggle_theme(self) -> None:
        """Karanlık ve aydınlık tema arasında tek tıkla geçiş yapar."""
        next_theme = "light" if self._current_theme == "dark" else "dark"
        self.set_theme(next_theme)

    def set_theme(self, theme_name: str, persist: bool = True) -> None:
        """
        Temayı uygular; QSS stil sayfasını, Windows 11 pencere başlık çubuğunu,
        tema ikonunu, durum noktasını ve tüm profil kartlarını anında yeniler.
        """
        normalized = "light" if (theme_name or "").strip().lower() == "light" else "dark"
        self._current_theme = normalized
        if persist:
            self._database.set_theme(normalized)

        ToggleSwitch.set_default_theme(normalized)
        stylesheet = build_stylesheet(normalized)
        self.setStyleSheet(stylesheet)
        self._tray_menu.setStyleSheet(stylesheet)
        apply_windows_titlebar_theme(self, normalized)

        palette = get_palette(normalized)
        self._btn_theme.setIcon(make_theme_icon(normalized, palette.text_primary, size=15))
        self._search_icon_action.setIcon(make_search_icon(palette.text_secondary, size=14))
        self._search_clear_action.setIcon(make_clear_icon(palette.text_secondary, size=12))
        self._btn_theme.setToolTip(
            tr("header.theme_to_light_tip")
            if normalized == "dark"
            else tr("header.theme_to_dark_tip")
        )

        for card in self._cards.values():
            card.apply_theme(normalized)

        if self._search_popup.isVisible() and self._search_input.text().strip():
            self._search_popup.populate(
                self.filter_profiles(self._search_input.text()),
                normalized,
            )

        self._update_protection_label()

    def apply_theme(self, theme_name: str, persist: bool = False) -> None:
        """set_theme için açıklayıcı takma ad."""
        self.set_theme(theme_name, persist=persist)

    def toggle_language(self) -> None:
        """Türkçe ve İngilizce arayüz dilleri arasında geçiş yapar."""
        next_lang = "en" if self._current_lang == "tr" else "tr"
        self.set_language(next_lang)

    def set_language(self, language: str, persist: bool = True) -> None:
        """
        Aktif dili değiştirir ve penceredeki tüm metinleri yeniden başlatmadan
        anında günceller.
        """
        normalized = "en" if (language or "").strip().lower() == "en" else "tr"
        self._current_lang = normalized
        if persist:
            self._database.set_language(normalized)
        i18n.set_language(normalized)

        self._btn_lang_tr.setChecked(normalized == "tr")
        self._btn_lang_en.setChecked(normalized == "en")
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        """Tüm başlık, buton, tooltip, kart, boş durum, tepsi ve ayar metinlerini günceller."""
        self._btn_theme.setToolTip(
            tr("header.theme_to_light_tip")
            if self._current_theme == "dark"
            else tr("header.theme_to_dark_tip")
        )
        self._btn_lang_tr.setToolTip(tr("header.lang_tr_tip"))
        self._btn_lang_en.setToolTip(tr("header.lang_en_tip"))
        self._tray_action_show.setText(tr("tray.show"))
        self._tray_action_quit.setText(tr("tray.quit"))

        self._lbl_profiles_section.setText(tr("profiles.section_title"))
        self._search_input.setPlaceholderText(tr("profiles.search_placeholder"))
        self._search_clear_action.setToolTip(tr("profiles.search_clear_tip"))
        self._btn_add_profile.setText(tr("profiles.add_btn"))
        self._btn_add_profile.setToolTip(tr("profiles.add_btn_tip"))
        self._btn_cancel_train.setText(tr("footer.cancel_btn"))

        if self._empty_title_lbl is not None:
            self._empty_title_lbl.setText(tr("profiles.empty_title"))
        if self._empty_subtitle_lbl is not None:
            self._empty_subtitle_lbl.setText(tr("profiles.empty_subtitle"))

        for card in self._cards.values():
            card.retranslate_ui()

        self._lbl_slider_title.setText(tr("settings.threshold_label"))
        self._lbl_slider_hint.setText(tr("settings.threshold_hint"))
        self._slider_threshold.setToolTip(tr("settings.threshold_tip"))
        self._lbl_threshold_value.setText(
            format_percent(self._slider_threshold.value(), self._current_lang)
        )
        self._chk_start_with_windows.setText(tr("settings.start_with_windows"))
        self._chk_start_with_windows.setToolTip(tr("settings.start_with_windows_tip"))

        self._btn_clear_cache.setText(tr("footer.clear_cache_btn"))
        self._btn_clear_cache.setToolTip(tr("footer.clear_cache_tip"))

        self._update_protection_label()
        if self._last_status_i18n is not None:
            key, kwargs = self._last_status_i18n
            resolved = dict(kwargs)
            if key in ("status.blur_mode_updated", "status.profile_blur_mode_updated") and "mode_code" in resolved:
                mode_code = resolved.pop("mode_code")
                resolved["mode"] = (
                    tr("card.blur_face")
                    if mode_code == "face"
                    else tr("card.blur_full")
                )
            elif key == "status.threshold_updated" and "percent_int" in resolved:
                pct = resolved.pop("percent_int")
                resolved["percent"] = format_percent(pct, self._current_lang)
            self._lbl_status_msg.setText(tr(key, **resolved))

    def _set_status_i18n(self, key: str, **kwargs: Any) -> None:
        """Durum satırını çeviri anahtarıyla günceller ve dil değişimi için saklar."""
        self._last_status_i18n = (key, dict(kwargs))
        resolved = dict(kwargs)
        if key in ("status.blur_mode_updated", "status.profile_blur_mode_updated") and "mode_code" in resolved:
            mode_code = resolved.pop("mode_code")
            resolved["mode"] = (
                tr("card.blur_face")
                if mode_code == "face"
                else tr("card.blur_full")
            )
        elif key == "status.threshold_updated" and "percent_int" in resolved:
            pct = resolved.pop("percent_int")
            resolved["percent"] = format_percent(pct, self._current_lang)
        self._lbl_status_msg.setText(tr(key, **resolved))

    def _set_status_raw(self, text: str) -> None:
        """Arka plan işçilerinden gelen dinamik durum metinlerini gösterir."""
        self._last_status_i18n = None
        self._lbl_status_msg.setText(text)

    # ------------------------------------------------------------------
    # Profil Kartları ve Otomatik Göç Sonrası İşleme
    # ------------------------------------------------------------------

    def _get_auto_collected_count(self, profile_id: str) -> int:
        if self._api_server is not None:
            return self._api_server.auto_collector.get_collected_count(profile_id)
        auto_dir = get_profile_auto_collected_dir(profile_id)
        if not auto_dir.is_dir():
            return 0
        exts = {ext.lower() for ext in SUPPORTED_IMAGE_EXTENSIONS}
        try:
            return sum(1 for p in auto_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
        except OSError:
            return 0

    def _check_unprocessed_migrated_profiles(self) -> None:
        """Process any migrated profile that has anchor photos but no embeddings yet."""
        if self._shutting_down or self._training_worker is not None or self._face_engine is None:
            return

        profiles = self._database.list_profiles()
        for profile in profiles:
            pid = profile["id"]
            if profile["embedding_count"] == 0:
                anchor_dir = get_profile_anchor_dir(pid)
                has_photos = anchor_dir.is_dir() and any(anchor_dir.iterdir())
                if has_photos and self._face_engine.model_ready:
                    self._set_status_i18n(
                        "status.migrated_processing",
                        name=profile["name"],
                        model=self._face_engine.model_name,
                    )
                    self._start_retrain_profile(pid)
                    break

    def rebuild_profile_cards(self) -> None:
        """Veritabanındaki tüm profilleri okuyarak yatay kompakt kart listesini kurar."""
        while self._profiles_layout.count():
            item = self._profiles_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cards = {}
        self._empty_title_lbl = None
        self._empty_subtitle_lbl = None

        profiles = self._database.list_profiles()
        is_busy = self._is_background_busy()

        if not profiles:
            empty_card = QFrame(self._profiles_container)
            empty_card.setObjectName("emptyStateCard")
            empty_layout = QVBoxLayout(empty_card)
            empty_layout.setContentsMargins(18, 28, 18, 28)
            empty_layout.setSpacing(4)

            self._empty_title_lbl = QLabel(tr("profiles.empty_title"), empty_card)
            self._empty_title_lbl.setObjectName("emptyTitle")
            self._empty_title_lbl.setAlignment(Qt.AlignCenter)

            self._empty_subtitle_lbl = QLabel(tr("profiles.empty_subtitle"), empty_card)
            self._empty_subtitle_lbl.setObjectName("emptySubtitle")
            self._empty_subtitle_lbl.setAlignment(Qt.AlignCenter)
            self._empty_subtitle_lbl.setWordWrap(True)

            empty_layout.addWidget(self._empty_title_lbl)
            empty_layout.addWidget(self._empty_subtitle_lbl)
            self._profiles_layout.addWidget(empty_card)
            self._profiles_layout.addStretch(1)
            self._last_profiles_signature = ()
            return

        signature_parts = []
        for profile in profiles:
            pid = profile["id"]
            auto_count = self._get_auto_collected_count(pid)
            card = ProfileCardWidget(
                profile=profile,
                auto_count=auto_count,
                is_busy=is_busy,
                theme_name=self._current_theme,
                parent=self._profiles_container,
            )
            card.toggled.connect(self._on_profile_toggled)
            card.mute_toggled.connect(self._on_profile_mute_toggled)
            card.blur_mode_changed.connect(self._on_profile_blur_mode_changed)
            card.retrain_requested.connect(self._start_retrain_profile)
            card.delete_requested.connect(self._on_delete_profile_requested)
            card.media_requested.connect(self._on_add_media_requested)
            self._cards[pid] = card

            self._profiles_layout.addWidget(card)
            signature_parts.append(
                (
                    pid,
                    profile["name"],
                    profile["enabled"],
                    bool(profile.get("mute_audio", False)),
                    str(profile.get("blur_mode", "face")),
                    profile["embedding_count"],
                    str(profile.get("avatar_path") or ""),
                    int(profile.get("blocked_count", 0)),
                    auto_count,
                )
            )

        self._profiles_layout.addStretch(1)
        self._last_profiles_signature = tuple(signature_parts)

    def _is_background_busy(self) -> bool:
        """Eğitim veya medya kopyalama işçisinden biri çalışıyorsa True döner."""
        training = self._training_worker is not None and self._training_worker.isRunning()
        importing = self._media_worker is not None and self._media_worker.isRunning()
        return training or importing

    def _compute_profiles_signature(self, profiles: Optional[list[dict]] = None) -> tuple:
        """Kartların yeniden çizilmesi veya güncellenmesi gerekip gerekmediğini anlamak için profil imzası."""
        rows = profiles if profiles is not None else self._database.list_profiles()
        return tuple(
            (
                p["id"],
                p["name"],
                p["enabled"],
                bool(p.get("mute_audio", False)),
                str(p.get("blur_mode", "face")),
                p["embedding_count"],
                str(p.get("avatar_path") or ""),
                int(p.get("blocked_count", 0)),
                self._get_auto_collected_count(p["id"]),
            )
            for p in rows
        )

    @staticmethod
    def format_threshold_percent(threshold: float) -> str:
        """0.45 -> aktif dile göre '%45' veya '45%' biçiminde metin üretir."""
        return format_percent(int(round(float(threshold) * 100)))

    def refresh_status_card(self) -> None:
        """Başlık durum hapını ve değişmişse profil kartlarını günceller."""
        if self._shutting_down:
            return

        try:
            self._update_protection_label()

            profiles = self._database.list_profiles()
            current_sig = self._compute_profiles_signature(profiles)
            if current_sig != self._last_profiles_signature:
                current_struct = tuple(item[:7] for item in current_sig)
                last_struct = tuple(item[:7] for item in self._last_profiles_signature)
                if current_struct == last_struct and len(self._cards) == len(profiles):
                    for pid, _, _, _, _, _, _, blocked_count, auto_count in current_sig:
                        card = self._cards.get(pid)
                        if card is not None:
                            card.update_meta(blocked_count=blocked_count, auto_count=auto_count)
                    self._last_profiles_signature = current_sig
                else:
                    self.rebuild_profile_cards()
        except Exception as exc:
            logger.debug("Durum kartı güncellenirken uyarı: %s", exc)

    def _on_pause_resume_clicked(self) -> None:
        if self._model_loading:
            return
        if self._database.is_global_paused():
            self._database.set_global_paused(False)
            if not self._database.is_enabled() and self._database.count_blocking_profiles() > 0:
                self._database.sync_global_enabled_from_profiles()
            self._set_status_i18n("status.global_paused_off")
        elif self._database.is_enabled() or self._database.count_blocking_profiles() > 0:
            self._database.set_global_paused(True)
            self._set_status_i18n("status.global_paused_on")
        self.refresh_status_card()

    def _on_status_pill_clicked(self) -> None:
        """Geriye uyumluluk için ortak duraklat / devam ettir işleyicisine yönlendirir."""
        self._on_pause_resume_clicked()

    def _update_protection_label(self) -> None:
        """Update the header status badge, pause/resume button, and tray menu."""
        is_global_paused = self._database.is_global_paused()
        enabled = self._database.is_enabled()
        blocking_profiles = self._database.count_blocking_profiles()
        engine_ready = self._face_engine is not None and self._face_engine.is_ready_for_blocking
        has_active_profiles = (blocking_profiles > 0) or (enabled and engine_ready)
        palette = get_palette(self._current_theme)

        if self._model_loading:
            text = tr("header.status_loading_model")
            name = "protectionPaused"
            dot_color = palette.warning
            paused_prop = "false"
            badge_tip = tr("status.loading_model")

            btn_text = tr("header.btn_pause")
            btn_enabled = False
            btn_tip = tr("status.loading_model")
            tray_pause_text = tr("tray.pause")
        elif not has_active_profiles:
            text = tr("header.status_inactive")
            name = "protectionOff"
            dot_color = palette.text_muted
            paused_prop = "false"
            badge_tip = tr("header.status_badge_tip")

            btn_text = tr("header.btn_pause")
            btn_enabled = False
            btn_tip = tr("header.btn_pause_disabled_tip")
            tray_pause_text = tr("tray.pause")
        elif is_global_paused or not enabled:
            text = tr("header.status_paused")
            name = "protectionPaused"
            dot_color = palette.warning
            paused_prop = "true"
            badge_tip = tr("header.status_badge_tip")

            btn_text = tr("header.btn_resume")
            btn_enabled = True
            btn_tip = tr("header.status_toggle_pause_tip")
            tray_pause_text = tr("tray.resume")
        else:
            active_count = (
                self._face_engine.active_profile_count
                if self._face_engine is not None
                else blocking_profiles
            )
            if active_count == 1:
                text = tr("header.status_active_one")
            else:
                text = tr("header.status_active_many", count=active_count)
            name = "protectionOn"
            dot_color = palette.accent
            paused_prop = "false"
            badge_tip = tr("header.status_badge_tip")

            btn_text = tr("header.btn_pause")
            btn_enabled = True
            btn_tip = tr("header.status_toggle_pause_tip")
            tray_pause_text = tr("tray.pause")

        self._status_dot.setVisible(True)
        self._status_dot.set_color(dot_color)
        self._status_pill.setToolTip(badge_tip)

        if str(self._status_pill.property("paused") or "") != paused_prop:
            self._status_pill.setProperty("paused", paused_prop)
            self._status_pill.style().unpolish(self._status_pill)
            self._status_pill.style().polish(self._status_pill)

        if self._lbl_protection_value.text() != text or self._lbl_protection_value.objectName() != name:
            self._lbl_protection_value.setText(text)
            self._lbl_protection_value.setObjectName(name)
            self._lbl_protection_value.style().unpolish(self._lbl_protection_value)
            self._lbl_protection_value.style().polish(self._lbl_protection_value)
        self._status_pill.updateGeometry()

        if not btn_enabled:
            pause_icon_color = palette.text_muted
        elif paused_prop == "true":
            pause_icon_color = "#111113" if self._current_theme == "dark" else "#FFFFFF"
        else:
            pause_icon_color = palette.text_primary

        pause_icon = (
            make_play_icon(pause_icon_color, size=11)
            if paused_prop == "true"
            else make_pause_icon(pause_icon_color, size=11)
        )
        self._btn_pause_resume.setIcon(pause_icon)
        self._btn_pause_resume.setText(btn_text)
        self._btn_pause_resume.setEnabled(btn_enabled)
        self._btn_pause_resume.setToolTip(btn_tip)
        if str(self._btn_pause_resume.property("paused") or "") != paused_prop:
            self._btn_pause_resume.setProperty("paused", paused_prop)
            self._btn_pause_resume.style().unpolish(self._btn_pause_resume)
            self._btn_pause_resume.style().polish(self._btn_pause_resume)
        self._btn_pause_resume.updateGeometry()

        self._tray_action_pause.setText(tray_pause_text)
        self._tray_action_pause.setEnabled(btn_enabled)
        self._tray_icon.setToolTip(f"{APP_NAME} — {text}")

    # ------------------------------------------------------------------
    # Kullanıcı Etkileşimleri (Ekleme, Kişi Anahtarı, Medya, Yeniden İşleme, Silme)
    # ------------------------------------------------------------------

    def _on_add_profile_clicked(self) -> None:
        if self._model_loading or self._face_engine is None:
            QMessageBox.information(
                self,
                tr("dialog.model_loading_title"),
                tr("dialog.model_loading_body"),
            )
            return
        if self._is_background_busy():
            QMessageBox.information(
                self,
                tr("dialog.busy_title"),
                tr("dialog.busy_wait_profile"),
            )
            return

        dialog = AddProfileDialog(
            face_engine=self._face_engine,
            database=self._database,
            theme_name=self._current_theme,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted and dialog.created_result is not None:
            self.rebuild_profile_cards()
            self.refresh_status_card()
            self._set_status_raw(dialog.created_result.message)

    def _on_profile_toggled(self, profile_id: str, enabled: bool) -> None:
        """
        Kişi anahtarı kaydırıldığında profili açıp kapatır. Genel engelleme durumu
        veritabanında otomatik türetilir: en az 1 açık anahtar = enabled=true.
        """
        card = self._cards.get(profile_id)
        if self._model_loading or self._face_engine is None:
            if card is not None:
                card.set_switch_state_silent(not enabled)
            if not self._shutting_down:
                QMessageBox.information(
                    self,
                    tr("dialog.model_loading_title"),
                    tr("dialog.model_loading_body"),
                )
            return
        try:
            profile = self._database.get_profile(profile_id)
            if profile is None:
                return

            # Vektörü henüz üretilmemiş profil engelleme yapamaz; anahtarı geri al.
            if enabled and int(profile.get("embedding_count", 0)) <= 0:
                if card is not None:
                    card.set_switch_state_silent(False)
                if not self._shutting_down:
                    QMessageBox.information(
                        self,
                        tr("dialog.vector_not_ready_title"),
                        tr("dialog.vector_not_ready_body", name=profile["name"]),
                    )
                return

            if not self._database.set_profile_enabled(profile_id, enabled, clear_cache_on_change=False):
                if card is not None:
                    card.set_switch_state_silent(not enabled)
                self._set_status_i18n("status.switch_update_failed")
                return

            self._face_engine.reload_embeddings()
            global_enabled = self._database.sync_global_enabled_from_profiles()
            if global_enabled and not self._face_engine.has_embeddings:
                self._database.set_enabled(False)
                global_enabled = False
            if self._database.count_blocking_profiles() == 0 and self._database.is_global_paused():
                self._database.set_global_paused(False)
            self._database.bump_state_revision()
            self._database.clear_cache(bump_revision=False)

            name = profile["name"]
            if global_enabled:
                if enabled:
                    self._set_status_i18n(
                        "status.profile_enabled_active",
                        name=name,
                        count=self._face_engine.active_profile_count,
                    )
                else:
                    self._set_status_i18n(
                        "status.profile_disabled_still_active",
                        name=name,
                        count=self._face_engine.active_profile_count,
                    )
            elif enabled:
                self._set_status_i18n("status.profile_missing_vectors", name=name)
            else:
                self._set_status_i18n("status.all_disabled", name=name)

            self._last_profiles_signature = self._compute_profiles_signature()
            self.refresh_status_card()
        except Exception as exc:
            logger.error("Profil durumu değiştirilemedi (id=%s): %s", profile_id, exc)
            if card is not None:
                card.set_switch_state_silent(not enabled)

    def _on_profile_mute_toggled(self, profile_id: str, mute_audio: bool) -> None:
        """Kişiye özel 'Sesi Engelle' anahtarı değiştirildiğinde veritabanına anında kaydeder."""
        card = self._cards.get(profile_id)
        if self._model_loading or self._face_engine is None:
            if card is not None:
                card.set_switch_state_silent(not enabled)
            if not self._shutting_down:
                QMessageBox.information(
                    self,
                    tr("dialog.model_loading_title"),
                    tr("dialog.model_loading_body"),
                )
            return
        try:
            profile = self._database.get_profile(profile_id)
            if profile is None:
                return

            if not self._database.set_profile_mute_audio(profile_id, mute_audio):
                if card is not None:
                    card.set_mute_state_silent(not mute_audio)
                self._set_status_i18n("status.mute_update_failed")
                return

            self._set_status_i18n(
                "status.mute_enabled" if mute_audio else "status.mute_disabled",
                name=profile["name"],
            )
            self._last_profiles_signature = self._compute_profiles_signature()
        except Exception as exc:
            logger.error("Ses engelleme ayarı değiştirilemedi (id=%s): %s", profile_id, exc)
            if card is not None:
                card.set_mute_state_silent(not mute_audio)

    def _on_profile_blur_mode_changed(self, profile_id: str, mode: str) -> None:
        """Kişiye özel Yüz / Tümü bulanıklaştırma modunu veritabanına kaydeder."""
        card = self._cards.get(profile_id)
        if self._model_loading or self._face_engine is None:
            if card is not None:
                card.set_switch_state_silent(not enabled)
            if not self._shutting_down:
                QMessageBox.information(
                    self,
                    tr("dialog.model_loading_title"),
                    tr("dialog.model_loading_body"),
                )
            return
        try:
            profile = self._database.get_profile(profile_id)
            if profile is None:
                return

            if not self._database.set_profile_blur_mode(profile_id, mode):
                if card is not None:
                    card.set_blur_mode_silent(str(profile.get("blur_mode", "face")))
                self._set_status_i18n("status.profile_blur_mode_failed")
                return

            self._set_status_i18n(
                "status.profile_blur_mode_updated",
                name=profile["name"],
                mode_code=mode,
            )
            self._last_profiles_signature = self._compute_profiles_signature()
        except Exception as exc:
            logger.error("Profil bulanıklaştırma modu değiştirilemedi (id=%s): %s", profile_id, exc)
            if card is not None:
                profile = self._database.get_profile(profile_id)
                if profile is not None:
                    card.set_blur_mode_silent(str(profile.get("blur_mode", "face")))

    def _on_add_media_requested(self, profile_id: str, profile_name: str) -> None:
        if self._model_loading or self._face_engine is None:
            QMessageBox.information(
                self,
                tr("dialog.model_loading_title"),
                tr("dialog.model_loading_body"),
            )
            return
        if self._is_background_busy():
            QMessageBox.information(
                self,
                tr("dialog.busy_title"),
                tr("dialog.busy_wait_any"),
            )
            return

        dialog = AddMediaDialog(
            profile_id=profile_id,
            profile_name=profile_name,
            face_engine=self._face_engine,
            database=self._database,
            theme_name=self._current_theme,
            parent=self,
        )
        res_code = dialog.exec()
        if (res_code == QDialog.Accepted or dialog.photos_modified) and dialog.completed_result is not None:
            self.rebuild_profile_cards()
            self.refresh_status_card()
            if dialog.feedback_message:
                self._set_status_raw(dialog.feedback_message)
            else:
                self._set_status_raw(dialog.completed_result.message)
        elif dialog.photos_modified:
            self.rebuild_profile_cards()
            self.refresh_status_card()

    def _on_media_import_finished(
        self,
        profile_id: str,
        copied_photos: int,
        copied_videos: int,
        error_text: str,
    ) -> None:
        self._progress_bar.setVisible(False)
        self._btn_add_profile.setEnabled(True)
        if self._media_worker is not None:
            self._media_worker.deleteLater()
            self._media_worker = None
        self.rebuild_profile_cards()

        if self._shutting_down:
            return

        if error_text:
            QMessageBox.warning(
                self,
                tr("dialog.media_copy_error_title"),
                tr("dialog.media_copy_error_body", error=error_text),
            )

        total = copied_photos + copied_videos
        self._set_status_i18n("status.media_added", photos=copied_photos, videos=copied_videos)
        if total == 0:
            return

        answer = QMessageBox.question(
            self,
            tr("dialog.retrain_prompt_title"),
            tr("dialog.retrain_prompt_body", photos=copied_photos, videos=copied_videos),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if answer == QMessageBox.Yes:
            self._start_retrain_profile(profile_id)

    def _start_retrain_profile(self, profile_id: str) -> None:
        if self._model_loading or self._face_engine is None:
            QMessageBox.information(
                self,
                tr("dialog.model_loading_title"),
                tr("dialog.model_loading_body"),
            )
            return
        if self._is_background_busy():
            QMessageBox.information(
                self,
                tr("dialog.busy_title"),
                tr("dialog.busy_wait_train"),
            )
            return

        if not self._face_engine.model_ready:
            QMessageBox.warning(
                self,
                tr("dialog.model_not_ready_title"),
                tr("dialog.model_not_ready_body"),
            )
            return

        profile = self._database.get_profile(profile_id)
        profile_name = profile["name"] if profile else profile_id

        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(True)
        self._btn_cancel_train.setEnabled(True)
        self._btn_cancel_train.setVisible(True)
        self._btn_add_profile.setEnabled(False)
        self._set_status_i18n("status.retraining", name=profile_name)

        self._training_worker = TrainingWorker(
            face_engine=self._face_engine,
            database=self._database,
            profile_id=profile_id,
            parent=self,
        )
        self._training_worker.progress_changed.connect(self._on_retrain_progress)
        self._training_worker.training_finished.connect(self._on_retrain_finished)
        self._training_worker.start()
        self.rebuild_profile_cards()

    def _on_cancel_retrain_clicked(self) -> None:
        if self._training_worker is not None and self._training_worker.isRunning():
            self._training_worker.cancel()
            self._btn_cancel_train.setEnabled(False)
            self._set_status_i18n("status.cancelling")

    def _on_retrain_progress(self, percent: int, status_text: str) -> None:
        self._progress_bar.setValue(percent)
        self._set_status_raw(status_text)

    def _on_retrain_finished(self, result: "TrainingResult") -> None:
        self._progress_bar.setVisible(False)
        self._btn_cancel_train.setVisible(False)
        self._btn_add_profile.setEnabled(True)

        if result.success:
            self._set_status_raw(result.message)
        elif result.cancelled:
            self._set_status_raw(result.message)
        else:
            self._set_status_raw(result.message)
            if not self._shutting_down:
                QMessageBox.warning(self, tr("dialog.retrain_failed_title"), result.message)

        if self._training_worker is not None:
            self._training_worker.deleteLater()
            self._training_worker = None

        self.rebuild_profile_cards()
        self.refresh_status_card()

    def _on_delete_profile_requested(self, profile_id: str, profile_name: str) -> None:
        if self._model_loading or self._face_engine is None:
            QMessageBox.information(
                self,
                tr("dialog.model_loading_title"),
                tr("dialog.model_loading_body"),
            )
            return
        profile_dir = get_profile_dir(profile_id)
        answer = QMessageBox.question(
            self,
            tr("dialog.delete_title"),
            tr("dialog.delete_body", name=profile_name, path=profile_dir),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        try:
            if self._api_server is not None:
                self._api_server.auto_collector.clear_profile_session(profile_id)
            deleted = self._database.delete_profile(
                profile_id,
                remove_files=True,
                clear_cache_on_delete=True,
            )
            self._face_engine.reload_embeddings()

            if not self._face_engine.has_embeddings and self._database.is_enabled():
                self._database.set_enabled(False)
            if self._database.count_blocking_profiles() == 0 and self._database.is_global_paused():
                self._database.set_global_paused(False)

            if deleted:
                self._set_status_i18n("status.profile_deleted", name=profile_name)
            else:
                self._set_status_i18n("status.profile_delete_failed")

            self.rebuild_profile_cards()
            self.refresh_status_card()
        except Exception as exc:
            logger.error("Profil silme hatası (id=%s): %s", profile_id, exc)
            QMessageBox.critical(
                self,
                tr("dialog.delete_error_title"),
                tr("dialog.delete_error_body", error=exc),
            )

    def _on_threshold_slider_changed(self, int_value: int) -> None:
        self._lbl_threshold_value.setText(format_percent(int_value, self._current_lang))
        self._threshold_debounce_timer.start()

    def _commit_threshold_change(self) -> None:
        self._threshold_debounce_timer.stop()
        int_val = self._slider_threshold.value()
        float_val = round(int_val / 100.0, 2)
        previous = self._database.get_threshold()
        if abs(previous - float_val) < 1e-6:
            return

        if self._database.set_threshold(float_val, clear_cache_on_change=True):
            if self._face_engine is not None:
                self._face_engine.reload_embeddings()
            self._set_status_i18n("status.threshold_updated", percent_int=int_val)

    def _on_blur_mode_selected(self, mode: str) -> None:
        """Bulanıklaştırma modunu önbelleği temizlemeden veritabanına kaydeder."""
        if self._database.set_blur_mode(mode):
            self._set_status_i18n("status.blur_mode_updated", mode_code=mode)

    def _on_start_with_windows_toggled(self, checked: bool) -> None:
        """Windows ile birlikte başlatma ayarını anında kayıt defterine yazar."""
        ok, err = self._startup_manager.set_enabled(bool(checked))
        if ok:
            self._set_status_i18n("status.startup_enabled" if checked else "status.startup_disabled")
            return

        self._chk_start_with_windows.blockSignals(True)
        self._chk_start_with_windows.setChecked(not checked)
        self._chk_start_with_windows.blockSignals(False)
        QMessageBox.warning(
            self,
            tr("dialog.startup_error_title"),
            tr("dialog.startup_error_body", error=err or "Unknown error"),
        )

    def _on_clear_cache_clicked(self) -> None:
        try:
            deleted = self._database.clear_cache()
            self._set_status_i18n("status.cache_cleared", count=deleted)
        except Exception as exc:
            logger.error("Önbellek temizlenirken hata: %s", exc)
            self._set_status_i18n("status.cache_clear_failed")

    # ------------------------------------------------------------------
    # Temiz Kapanış (Zombi Süreç ve Port Kilidi Önleme)
    # ------------------------------------------------------------------

    def shutdown_resources(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        logger.info("Uygulama kaynakları temiz şekilde kapatılıyor...")

        try:
            self._refresh_timer.stop()
            self._threshold_debounce_timer.stop()
        except Exception:
            pass

        try:
            if hasattr(self, "_tray_icon") and self._tray_icon is not None:
                self._tray_icon.hide()
        except Exception:
            pass

        if self._startup_worker is not None:
            try:
                self._startup_worker.cancel()
                if self._startup_worker.isRunning() and not self._startup_worker.wait(15000):
                    logger.warning("Startup loader thread did not stop within 15s.")
                worker_api = getattr(self._startup_worker, "api_server", None)
                if worker_api is not None and worker_api is not self._api_server:
                    worker_api.stop(timeout=3.0)
            except Exception as exc:
                logger.warning("Startup loader shutdown warning: %s", exc)

        if self._training_worker is not None and self._training_worker.isRunning():
            try:
                self._training_worker.cancel()
                if not self._training_worker.wait(5000):
                    logger.warning("Training thread did not stop within 5s.")
            except Exception as exc:
                logger.warning("Training thread shutdown warning: %s", exc)

        if self._media_worker is not None and self._media_worker.isRunning():
            try:
                if not self._media_worker.wait(10000):
                    logger.warning("Media copy thread did not finish within 10s.")
            except Exception as exc:
                logger.warning("Media thread shutdown warning: %s", exc)

        if self._api_server is not None:
            try:
                self._api_server.stop(timeout=5.0)
            except Exception as exc:
                logger.warning("API server shutdown warning: %s", exc)

        try:
            self._database.close()
        except Exception as exc:
            logger.warning("Veritabanı kapatılırken uyarı: %s", exc)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._shutting_down and not self._force_quit and self._tray_enabled:
            event.ignore()
            self.hide_to_tray()
            return
        self.shutdown_resources()
        event.accept()
