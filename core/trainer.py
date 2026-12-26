"""
BlurGuard - İki Aşamalı Çapa + Video Eğitim Motoru (core/trainer.py).

Bu modül, hedef kişinin yüz temsillerini (embeddings) şu aşamalarla üretir:
1. Aşama (Çapa / Anchor): data/anchor/ içindeki tek kişilik, yüksek güvenli ve
   keskin fotoğraflardan temel kimlik matrisini oluşturur.
2. Aşama (Video Tarama): data/raw_videos/ içindeki videoları oynatmadan arka
   planda saniyede 2 kare örnekleyerek (grab/retrieve) çapa ile eşleşen net
   yüz açılarını havuza toplar; videodaki diğer kişileri otomatik eler.
2.5. Aşama (Opsiyonel Havuz): auto_collected/ içinde görsel varsa aynı
   kalite ve çapa benzerliği süzgecinden geçirerek havuzu zenginleştirir ve
   açı-korumalı havuz meta verisini (pool_metadata.npz) yeniden hesaplayıp birleştirir.
3. Aşama (K-Means + Atomik Kayıt): Toplanan yüz vektörlerini en fazla 45
   temsilci merkezde özetler, L2-normalize eder ve target_embeddings.npy
   dosyasına atomik olarak (geçici dosya + os.replace) yazar.
"""

import math
import os
import threading
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import (
    ANCHOR_DIR,
    ANCHOR_FALLBACK_MIN_DET_SCORE,
    ANCHOR_MIN_DET_SCORE,
    AUTO_COLLECTED_DIR,
    AUTO_COLLECT_MAX_IMAGES,
    AVATAR_MARGIN_RATIO,
    AVATAR_SIZE_PX,
    MAX_CLUSTER_COUNT,
    MIN_SHARPNESS_VARIANCE,
    RAW_VIDEOS_DIR,
    ROTATION_FALLBACK_ANGLES,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    TARGET_EMBEDDINGS_PATH,
    VIDEO_MATCH_ANCHOR_THRESHOLD,
    VIDEO_MIN_DET_SCORE,
    get_profile_anchor_dir,
    get_profile_auto_collected_dir,
    get_profile_avatar_path,
    get_profile_embeddings_path,
    get_profile_videos_dir,
)
from core.auto_collector import AutoCollectPool, estimate_head_pose
from core.database import DatabaseManager
from core.face_engine import FaceEngine
from core.face_quality import compute_face_quality_score as _shared_quality_score
from core.face_quality import compute_face_sharpness as _shared_face_sharpness
from core.logger import get_logger

logger = get_logger("core.trainer")

# Arayüze veya test betiklerine (percent, status_text) bildiren geri çağırma tipi
ProgressCallback = Callable[[int, str], None]

# Çok yüksek çözünürlüklü çapa fotoğraflarında (örn. 4K) gereksiz bellek
# tüketimini önlemek için uygulanan güvenli üst kenar sınırı.
_MAX_TRAINING_IMAGE_SIDE: int = 2560
# Mevcut profile eklenen fotoğrafta farklı kişi şüphesi uyandıran kosinüs benzerlik eşiği
SUSPICIOUS_FACE_SIMILARITY_THRESHOLD: float = 0.25
# Yeni profil oluştururken çoğunluk kümesi ve 2-foto uyumluluk kontrolü için kosinüs benzerlik eşiği
INITIAL_CLUSTER_SIMILARITY_THRESHOLD: float = 0.22


def _t(key: str, **kwargs: object) -> str:
    """Eğitim/hata metinlerini aktif arayüz diline göre yerelleştirir."""
    from ui.i18n import tr as _i18n_tr

    return _i18n_tr(key, **kwargs)


@dataclass
class TrainingResult:
    """
    Eğitim sürecinin sonunda arayüze ve çağıran modüllere döndürülen yapılandırılmış
    özet veri sınıfı (Data Transfer Object).
    """

    success: bool
    cancelled: bool
    message: str
    profile_id: Optional[str] = None
    anchor_total: int = 0
    anchor_accepted: int = 0
    anchor_skipped: int = 0
    anchor_skip_reasons: dict[str, int] = field(default_factory=dict)
    anchor_augmented_vectors: int = 0
    video_files_total: int = 0
    video_frames_sampled: int = 0
    video_faces_accepted: int = 0
    auto_collected_total: int = 0
    auto_collected_accepted: int = 0
    pooled_vectors_total: int = 0
    final_embedding_count: int = 0
    added_photos_total: int = 0
    added_photos_accepted: int = 0
    added_photos_rejected: int = 0
    output_path: Optional[Path] = None
    avatar_path: Optional[Path] = None


class FaceTrainer:
    """
    Çapa fotoğrafları, ham videolar ve opsiyonel otomatik toplanan görsellerden
    profil bazlı L2-normalize yüz vektör bankası ve en iyi avatar.jpg üreten
    eğitim yöneticisi.
    """

    def __init__(
        self,
        face_engine: FaceEngine,
        database: Optional[DatabaseManager] = None,
        profile_id: Optional[str] = None,
        anchor_dir: Optional[Path] = None,
        videos_dir: Optional[Path] = None,
        auto_collected_dir: Optional[Path] = None,
        output_path: Optional[Path] = None,
        avatar_path: Optional[Path] = None,
    ) -> None:
        """
        Eğitim motorunu bağımlılık enjeksiyonuyla başlatır.

        Args:
            face_engine: Yüz tespiti ve gömme vektörü çıkarımı için FaceEngine örneği.
            database: Eğitim tamamlandığında profili güncelleyen ve image_cache temizleyen DB.
            profile_id: Eğitilecek profilin kimliği (verilirse klasörler otomatik çözülür).
            anchor_dir: Net, tek kişilik çapa fotoğraflarının bulunduğu klasör.
            videos_dir: Hedef kişinin geçtiği video dosyalarının klasörü.
            auto_collected_dir: Opsiyonel otomatik toplanmış yüz görselleri klasörü.
            output_path: Üretilecek .npy vektör bankasının tam dosya yolu.
            avatar_path: Üretilecek 256x256 en iyi profil fotoğrafının (avatar.jpg) yolu.
        """
        self._face_engine = face_engine
        self._database = database
        self._profile_id = profile_id

        if profile_id:
            self._anchor_dir = Path(anchor_dir) if anchor_dir else get_profile_anchor_dir(profile_id)
            self._videos_dir = Path(videos_dir) if videos_dir else get_profile_videos_dir(profile_id)
            self._auto_collected_dir = (
                Path(auto_collected_dir)
                if auto_collected_dir
                else get_profile_auto_collected_dir(profile_id)
            )
            self._output_path = Path(output_path) if output_path else get_profile_embeddings_path(profile_id)
            self._avatar_path = Path(avatar_path) if avatar_path else get_profile_avatar_path(profile_id)
        else:
            self._anchor_dir = Path(anchor_dir) if anchor_dir else ANCHOR_DIR
            self._videos_dir = Path(videos_dir) if videos_dir else RAW_VIDEOS_DIR
            self._auto_collected_dir = Path(auto_collected_dir) if auto_collected_dir else AUTO_COLLECTED_DIR
            self._output_path = Path(output_path) if output_path else TARGET_EMBEDDINGS_PATH
            self._avatar_path = Path(avatar_path) if avatar_path else None

    # ------------------------------------------------------------------
    # Ortak Yardımcı Metotlar (Dosya Okuma, Keskinlik, İlerleme, İptal)
    # ------------------------------------------------------------------

    @staticmethod
    def _list_media_files(directory: Path, extensions: tuple[str, ...]) -> list[Path]:
        """
        Verilen klasördeki desteklenen medya dosyalarını uzantıya göre filtreleyip
        alfabetik sırada döndürür. Klasör yoksa boş liste verir.
        """
        if not directory.is_dir():
            return []

        normalized_exts = {ext.lower() for ext in extensions}
        try:
            files = [
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in normalized_exts
            ]
            return sorted(files, key=lambda p: p.name.lower())
        except OSError as exc:
            logger.error("Klasör taranamadı (%s): %s", directory, exc)
            return []

    @staticmethod
    def _read_image_safe(image_path: Path) -> Optional[np.ndarray]:
        """
        Görseli OpenCV BGR dizisi olarak güvenli biçimde okur.

        Not: Windows üzerinde cv2.imread() Türkçe karakter içeren dosya yollarında
        başarısız olabildiği için dosyayı ham bayt olarak okuyup bellek içinde
        cv2.imdecode() ile açıyoruz; başarısız olursa Pillow yedeğini kullanıyoruz.
        """
        try:
            raw_bytes = image_path.read_bytes()
            if not raw_bytes:
                return None

            np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
            image = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                # OpenCV çözemezse (ör. animasyonlu WebP/AVIF veya özel renk profili) Pillow'u tembel yükle
                from PIL import Image, ImageSequence

                with Image.open(BytesIO(raw_bytes)) as pil_img:
                    first_frame = next(ImageSequence.Iterator(pil_img), pil_img)
                    rgb = first_frame.convert("RGB")
                    image = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)

            if image is None or image.size == 0:
                return None

            # Aşırı büyük (ör. 4K+) fotoğraflarda bellek kullanımını sınırlamak için
            # yalnızca 2560 px sınırını aşanları küçültüyoruz; küçük webcam kırpıntılarını bozmuyoruz.
            h, w = image.shape[:2]
            longest = max(h, w)
            if longest > _MAX_TRAINING_IMAGE_SIDE:
                scale = _MAX_TRAINING_IMAGE_SIDE / float(longest)
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

            return image
        except Exception as exc:
            logger.warning("Görsel okunamadı (%s): %s", image_path.name, exc)
            return None

    @staticmethod
    def _compute_face_sharpness(image: np.ndarray, bbox: list[int]) -> float:
        """
        Tespit edilen yüz kutusunun (bbox) Laplacian varyansını hesaplar.

        Ortak core/face_quality.py fonksiyonuna devreder; hareket bulanıklığı olan
        veya odak dışı kalmış yüzlerde varyans 60.0 değerinin altına düşer ve elenir.
        """
        return _shared_face_sharpness(image, bbox)

    @staticmethod
    def compute_face_quality_score(
        det_score: float,
        sharpness: float,
        bbox: list[int],
    ) -> float:
        """
        Yüzün tespit güveni, Laplacian netliği ve piksel alanını birleştirerek
        ortak bir kalite skoru hesaplar (avatar seçimi ve açı-korumalı havuz ortak kullanır):
        det_score * log1p(laplacian_var) * log1p(face_area)
        """
        return _shared_quality_score(det_score, sharpness, bbox)

    @staticmethod
    def _report_progress(
        callback: Optional[ProgressCallback],
        percent: int,
        status_text: str,
    ) -> None:
        """Arayüz ilerleme geri çağrısını güvenli biçimde tetikler."""
        if callback is None:
            return
        clamped_percent = max(0, min(100, int(percent)))
        try:
            callback(clamped_percent, status_text)
        except Exception as exc:
            logger.debug("İlerleme bildirimi gönderilirken uyarı: %s", exc)

    @staticmethod
    def _is_cancelled(cancel_event: Optional[threading.Event]) -> bool:
        """Kullanıcının eğitim iptal sinyali gönderip göndermediğini kontrol eder."""
        return cancel_event is not None and cancel_event.is_set()

    def _has_existing_avatar(self) -> bool:
        """
        Profilin halihazırda diskte geçerli bir avatar dosyasına sahip olup
        olmadığını kontrol eder; mevcut avatar varsa üzerine yazılmaz.
        """
        if self._database is not None and self._profile_id:
            try:
                profile = self._database.get_profile(self._profile_id)
                if profile and profile.get("avatar_path"):
                    if Path(str(profile["avatar_path"])).is_file():
                        return True
            except Exception:
                pass
        if self._avatar_path is not None and self._avatar_path.is_file():
            return True
        return False

    def find_suspicious_photos(
        self,
        photo_paths: list[str | Path],
        similarity_threshold: float = SUSPICIOUS_FACE_SIMILARITY_THRESHOLD,
    ) -> list[dict[str, object]]:
        """
        Mevcut bir profile '+ Foto/Video' ile eklenmek istenen fotoğrafların
        yüz vektörlerini profilin mevcut vektörleriyle karşılaştırır.
        En yüksek kosinüs benzerliği similarity_threshold (0.25) altındaysa
        fotoğrafı kullanıcı onayına sunulmak üzere şüpheli listesine ekler.
        """
        if not photo_paths:
            return []
        existing_mat = self._face_engine._load_single_npy_matrix(self._output_path)  # noqa: SLF001
        if existing_mat is None or existing_mat.shape[0] == 0:
            return []
        if not self._face_engine.model_ready:
            return []

        suspicious: list[dict[str, object]] = []
        for raw_path in photo_paths:
            img_path = Path(raw_path)
            image = self._read_image_safe(img_path)
            if image is None:
                continue
            faces = self._face_engine.extract_faces(image)
            if len(faces) == 0:
                faces = self._face_engine.extract_faces_with_rotation_fallback(
                    image,
                    angles=ROTATION_FALLBACK_ANGLES,
                )
            if len(faces) != 1:
                continue

            max_sim = float(np.max(existing_mat @ faces[0]["embedding"]))
            if max_sim < float(similarity_threshold):
                suspicious.append({"path": str(img_path), "similarity": max_sim})
        return suspicious

    def inspect_candidate_photos(
        self,
        photo_paths: list[str | Path],
        mode: str = "new_profile",
        cluster_threshold: float = INITIAL_CLUSTER_SIMILARITY_THRESHOLD,
        suspicious_threshold: float = SUSPICIOUS_FACE_SIMILARITY_THRESHOLD,
    ) -> dict[str, Any]:
        """
        Seçilen aday fotoğrafları tek tek değerlendirir:
        - Yüz bulunamayan, birden fazla kişi içeren veya bulanık olanları `skipped_items`
          listesinde sebep etiketiyle (`no_face`, `multi_face`, `blurry`) döndürür.
        - `mode == "new_profile"` için:
          * Tam olarak 2 geçerli fotoğraf varsa ve benzerlik < cluster_threshold (0.22) ise
            `two_photo_mismatch` döndürür.
          * 3 veya daha fazla geçerli fotoğraf varsa >= cluster_threshold (0.22) bağlı
            bileşenlerinden en büyük çoğunluk kümesini seçer; dışarıda kalanları
            `suspicious_items` listesine ekler.
        - `mode == "add_media"` için:
          * Mevcut profil matrisine en yüksek kosinüs benzerliği < suspicious_threshold (0.25)
            olan geçerli fotoğrafları `suspicious_items` listesine ekler.
        """
        skipped_items: list[dict[str, str]] = []
        valid_items: list[dict[str, Any]] = []

        if not photo_paths or not self._face_engine.model_ready:
            return {
                "valid_paths": [str(Path(p)) for p in (photo_paths or [])],
                "skipped_items": [],
                "suspicious_items": [],
                "two_photo_mismatch": None,
            }

        for raw_path in photo_paths:
            img_path = Path(raw_path)
            image = self._read_image_safe(img_path)
            if image is None:
                skipped_items.append({"path": str(img_path), "reason": "no_face"})
                continue

            faces = self._face_engine.extract_faces(image)
            if len(faces) == 0:
                faces = self._face_engine.extract_faces_with_rotation_fallback(
                    image,
                    angles=ROTATION_FALLBACK_ANGLES,
                )

            if len(faces) == 0:
                skipped_items.append({"path": str(img_path), "reason": "no_face"})
                continue

            if len(faces) > 1:
                skipped_items.append({"path": str(img_path), "reason": "multi_face"})
                continue

            face = faces[0]
            det_score = float(face["det_score"])
            if det_score < ANCHOR_MIN_DET_SCORE and "rotated_angle" not in face:
                best_rot_face: Optional[dict] = None
                for angle in ROTATION_FALLBACK_ANGLES:
                    try:
                        rot_img, _ = self._face_engine.rotate_image_bound(image, float(angle))
                        rot_faces = self._face_engine.extract_faces(rot_img)
                        if len(rot_faces) == 1 and float(rot_faces[0]["det_score"]) > det_score:
                            cand = dict(rot_faces[0])
                            cand["rotated_angle"] = float(angle)
                            cand["rotated_image"] = rot_img
                            cand["rotated_bbox"] = list(rot_faces[0]["bbox"])
                            if best_rot_face is None or float(cand["det_score"]) > float(best_rot_face["det_score"]):
                                best_rot_face = cand
                    except Exception:
                        continue
                if best_rot_face is not None and float(best_rot_face["det_score"]) >= ANCHOR_MIN_DET_SCORE:
                    face = best_rot_face
                    det_score = float(face["det_score"])

            eval_image = face.get("rotated_image", image)
            eval_bbox = face.get("rotated_bbox", face["bbox"])
            sharpness = self._compute_face_sharpness(eval_image, eval_bbox)
            if sharpness < MIN_SHARPNESS_VARIANCE:
                skipped_items.append({"path": str(img_path), "reason": "blurry"})
                continue

            if det_score < ANCHOR_FALLBACK_MIN_DET_SCORE:
                skipped_items.append({"path": str(img_path), "reason": "no_face"})
                continue

            valid_items.append(
                {
                    "path": str(img_path),
                    "embedding": face["embedding"],
                }
            )

        valid_paths = [str(item["path"]) for item in valid_items]
        suspicious_items: list[dict[str, Any]] = []
        two_photo_mismatch: Optional[dict[str, Any]] = None

        if mode == "new_profile":
            n_valid = len(valid_items)
            if n_valid == 2:
                sim = float(np.dot(valid_items[0]["embedding"], valid_items[1]["embedding"]))
                if sim < float(cluster_threshold):
                    two_photo_mismatch = {
                        "paths": [valid_items[0]["path"], valid_items[1]["path"]],
                        "similarity": sim,
                    }
            elif n_valid >= 3:
                emb_mat = np.vstack([item["embedding"] for item in valid_items]).astype(np.float32)
                sim_mat = emb_mat @ emb_mat.T
                thr = float(cluster_threshold)
                visited = [False] * n_valid
                components: list[list[int]] = []
                for start_idx in range(n_valid):
                    if visited[start_idx]:
                        continue
                    stack = [start_idx]
                    visited[start_idx] = True
                    comp: list[int] = []
                    while stack:
                        cur = stack.pop()
                        comp.append(cur)
                        for nxt in range(n_valid):
                            if not visited[nxt] and float(sim_mat[cur, nxt]) >= thr:
                                visited[nxt] = True
                                stack.append(nxt)
                    comp.sort()
                    components.append(comp)

                def _comp_rank(comp: list[int]) -> tuple[int, float, int]:
                    if len(comp) > 1:
                        sub = sim_mat[np.ix_(comp, comp)]
                        total_sim = float(np.sum(sub))
                    else:
                        total_sim = 0.0
                    return (len(comp), total_sim, -comp[0])

                majority_comp = max(components, key=_comp_rank)
                majority_set = set(majority_comp)
                cluster_mat = emb_mat[majority_comp]
                for idx, item in enumerate(valid_items):
                    if idx not in majority_set:
                        max_sim = float(np.max(cluster_mat @ item["embedding"]))
                        suspicious_items.append(
                            {
                                "path": str(item["path"]),
                                "similarity": max_sim,
                            }
                        )
        elif mode == "add_media":
            existing_mat = self._face_engine._load_single_npy_matrix(self._output_path)  # noqa: SLF001
            if existing_mat is not None and existing_mat.shape[0] > 0:
                thr = float(suspicious_threshold)
                for item in valid_items:
                    max_sim = float(np.max(existing_mat @ item["embedding"]))
                    if max_sim < thr:
                        suspicious_items.append(
                            {
                                "path": str(item["path"]),
                                "similarity": max_sim,
                            }
                        )

        return {
            "valid_paths": valid_paths,
            "skipped_items": skipped_items,
            "suspicious_items": suspicious_items,
            "two_photo_mismatch": two_photo_mismatch,
        }

    def list_anchor_photos(self) -> list[Path]:
        """Profilin anchor/ klasöründeki kayıtlı fotoğrafları alfabetik döndürür."""
        return self._list_media_files(self._anchor_dir, SUPPORTED_IMAGE_EXTENSIONS)

    def delete_anchor_photo_and_retrain(
        self,
        photo_path: str | Path,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        """
        Kayıtlı bir çapa fotoğrafını diskten siler ve profili otomatik yeniden işler.
        Son fotoğraf veya son geçerli yüzlü fotoğraf silinmeye çalışılırsa işlemi
        reddeder ve dosyayı korur.
        """
        target = Path(photo_path).resolve()
        anchor_root = self._anchor_dir.resolve()
        if target.parent != anchor_root or not target.is_file():
            return {"deleted": False, "last_photo_blocked": False, "result": None}

        current_files = self.list_anchor_photos()
        if len(current_files) <= 1:
            return {"deleted": False, "last_photo_blocked": True, "result": None}

        try:
            backup_bytes = target.read_bytes()
        except OSError as exc:
            logger.warning("Silinecek fotoğraf yedeklenemedi (%s): %s", target, exc)
            return {"deleted": False, "last_photo_blocked": False, "result": None}

        try:
            target.unlink()
        except OSError as exc:
            logger.error("Kayıtlı fotoğraf silinemedi (%s): %s", target, exc)
            return {"deleted": False, "last_photo_blocked": False, "result": None}

        result = self.train(progress_callback=progress_callback)
        if not result.success and not result.cancelled:
            try:
                target.write_bytes(backup_bytes)
            except OSError as restore_exc:
                logger.error("Son geçerli fotoğraf geri yüklenemedi (%s): %s", target, restore_exc)
            return {"deleted": False, "last_photo_blocked": True, "result": result}

        return {"deleted": True, "last_photo_blocked": False, "result": result}

    # ------------------------------------------------------------------
    # Ana Eğitim İş Akışı
    # ------------------------------------------------------------------

    def train(
        self,
        progress_callback: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
        tracked_anchor_paths: Optional[list[Path]] = None,
    ) -> TrainingResult:
        """
        Üç aşamalı yüz eğitim boru hattını (Anchor -> Video -> AutoPool -> K-Means + Havuz Birleştirme)
        çalıştırır ve sonucu target_embeddings.npy dosyasına atomik olarak kaydeder.
        """
        self._report_progress(progress_callback, 0, _t("trainer.starting"))

        # Yapay zeka modeli henüz yüklenmediyse güvenli biçimde yüklemeyi dene.
        if not self._face_engine.model_ready:
            if not self._face_engine.load_model():
                msg = _t("trainer.model_failed")
                logger.error(msg)
                return TrainingResult(success=False, cancelled=False, message=msg)

        if self._is_cancelled(cancel_event):
            return self._build_cancelled_result(_t("trainer.cancelled"))

        # Mevcut avatar yoksa sonradan ekleme / yeniden işleme sırasında ilk geçerli fotoğraftan üretilir.
        needs_avatar = (self._avatar_path is not None) and (not self._has_existing_avatar())

        # --- AŞAMA 1: Çapa (Anchor) Fotoğraflardan Referans Matrisi Oluşturma ---
        anchor_vectors, anchor_stats, avatar_candidate, anchor_error = self._process_anchors(
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            tracked_anchor_paths=tracked_anchor_paths,
            need_avatar_candidate=needs_avatar,
        )
        if self._is_cancelled(cancel_event):
            return self._build_cancelled_result(
                _t("trainer.cancelled"),
                profile_id=self._profile_id,
                anchor_stats=anchor_stats,
            )

        if anchor_error is not None or not anchor_vectors:
            msg = anchor_error or _t("trainer.no_photos")
            logger.warning(msg)
            self._report_progress(progress_callback, 0, msg)
            return TrainingResult(
                success=False,
                cancelled=False,
                message=msg,
                profile_id=self._profile_id,
                anchor_total=anchor_stats["total"],
                anchor_accepted=anchor_stats["accepted"],
                anchor_skipped=anchor_stats["skipped"],
                anchor_skip_reasons=anchor_stats["reasons"],
                anchor_augmented_vectors=anchor_stats["augmented"],
                added_photos_total=anchor_stats.get("tracked_total", 0),
                added_photos_accepted=anchor_stats.get("tracked_accepted", 0),
                added_photos_rejected=anchor_stats.get("tracked_rejected", 0),
            )

        # (M, 512) boyutlu L2-normalize çapa matrisi: Videodaki ve ek havuzdaki
        # yüzlerin hedef kişiye ait olup olmadığını doğrulamak için kullanılır.
        anchor_matrix = np.vstack(anchor_vectors).astype(np.float32)

        # --- AŞAMA 2: Videolardan Arka Planda (Oynatmadan) Yüz Örnekleme ---
        # raw_videos/ boş olsa bile eğitim kesintisiz olarak fotoğraf vektörleriyle devam eder.
        video_vectors, video_stats = self._process_videos(
            anchor_matrix=anchor_matrix,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        if self._is_cancelled(cancel_event):
            return self._build_cancelled_result(
                _t("trainer.cancelled"),
                profile_id=self._profile_id,
                anchor_stats=anchor_stats,
                video_stats=video_stats,
            )

        # --- AŞAMA 2.5: Opsiyonel auto_collected/ (200'lük Çeşitli Havuz) Tara ---
        auto_vectors, auto_stats = self._process_auto_collected(
            anchor_matrix=anchor_matrix,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        if self._is_cancelled(cancel_event):
            return self._build_cancelled_result(
                _t("trainer.cancelled"),
                profile_id=self._profile_id,
                anchor_stats=anchor_stats,
                video_stats=video_stats,
                auto_stats=auto_stats,
            )

        # --- AŞAMA 3: Video K-Means + Manuel Çapa + 200'lük Havuz Birleştirme & Atomik Kayıt ---
        pooled_vectors = anchor_vectors + video_vectors + auto_vectors
        self._report_progress(progress_callback, 92, _t("trainer.saving"))

        saved_avatar_path: Optional[Path] = None
        try:
            final_matrix = self._build_final_embedding_matrix(
                anchor_vectors=anchor_vectors,
                video_vectors=video_vectors,
                auto_vectors=auto_vectors,
            )
            self._save_embeddings_atomically(final_matrix)
            if needs_avatar and avatar_candidate is not None:
                saved_avatar_path = self._generate_best_avatar(avatar_candidate)
        except Exception as exc:
            logger.error("Vektör kümeleme veya atomik kayıt sırasında hata oluştu: %s", exc)
            msg = _t("trainer.save_failed")
            self._report_progress(progress_callback, 0, msg)
            return TrainingResult(
                success=False,
                cancelled=False,
                message=msg,
                profile_id=self._profile_id,
                anchor_total=anchor_stats["total"],
                anchor_accepted=anchor_stats["accepted"],
                anchor_skipped=anchor_stats["skipped"],
                anchor_skip_reasons=anchor_stats["reasons"],
                anchor_augmented_vectors=anchor_stats["augmented"],
                video_files_total=video_stats["files_total"],
                video_frames_sampled=video_stats["frames_sampled"],
                video_faces_accepted=video_stats["faces_accepted"],
                auto_collected_total=auto_stats["total"],
                auto_collected_accepted=auto_stats["accepted"],
                pooled_vectors_total=len(pooled_vectors),
                added_photos_total=anchor_stats.get("tracked_total", 0),
                added_photos_accepted=anchor_stats.get("tracked_accepted", 0),
                added_photos_rejected=anchor_stats.get("tracked_rejected", 0),
            )

        profile_vector_count = int(final_matrix.shape[0])

        # Profil meta verisini güncelle (yeni vektör sayısı + eksikse yeni avatar.jpg),
        # genel engelleme durumunu senkronize et.
        if self._database is not None:
            if self._profile_id:
                self._database.update_profile(
                    self._profile_id,
                    embedding_count=profile_vector_count,
                    avatar_path=str(saved_avatar_path) if saved_avatar_path else None,
                )
            self._database.sync_global_enabled_from_profiles()

        # ÖNCE yeni vektörleri belleğe yükle (Hot Reload); SONRA sürümü artırıp
        # önbelleği temizle ki uçuş halindeki eski istekler önbelleği zehirleyemesin.
        if self._profile_id:
            self._face_engine.reload_embeddings()
        else:
            self._face_engine.reload_embeddings(self._output_path)

        if self._database is not None:
            self._database.bump_state_revision()
            cleared = self._database.clear_cache(bump_revision=False)
            logger.info(
                "Eğitim tamamlandığı için image_cache sıfırlandı (%d eski kayıt temizlendi).",
                cleared,
            )

        if video_stats["faces_accepted"] > 0:
            summary_msg = _t(
                "trainer.done_with_videos",
                photos=anchor_stats["accepted"],
                video_faces=video_stats["faces_accepted"],
            )
        else:
            summary_msg = _t("trainer.done", photos=anchor_stats["accepted"])

        logger.info(
            "Eğitim tamamlandı: %d/%d fotoğraf (+%d ayna), %d video karesi, %d havuz -> %d vektör.",
            anchor_stats["accepted"],
            anchor_stats["total"],
            anchor_stats["augmented"],
            video_stats["faces_accepted"],
            auto_stats["accepted"],
            profile_vector_count,
        )
        self._report_progress(progress_callback, 100, summary_msg)

        return TrainingResult(
            success=True,
            cancelled=False,
            message=summary_msg,
            profile_id=self._profile_id,
            anchor_total=anchor_stats["total"],
            anchor_accepted=anchor_stats["accepted"],
            anchor_skipped=anchor_stats["skipped"],
            anchor_skip_reasons=anchor_stats["reasons"],
            anchor_augmented_vectors=anchor_stats["augmented"],
            video_files_total=video_stats["files_total"],
            video_frames_sampled=video_stats["frames_sampled"],
            video_faces_accepted=video_stats["faces_accepted"],
            auto_collected_total=auto_stats["total"],
            auto_collected_accepted=auto_stats["accepted"],
            pooled_vectors_total=len(pooled_vectors),
            final_embedding_count=profile_vector_count,
            added_photos_total=anchor_stats.get("tracked_total", 0),
            added_photos_accepted=anchor_stats.get("tracked_accepted", 0),
            added_photos_rejected=anchor_stats.get("tracked_rejected", 0),
            output_path=self._output_path,
            avatar_path=saved_avatar_path,
        )

    # ------------------------------------------------------------------
    # Aşama 1: Çapa Fotoğraf İşleme
    # ------------------------------------------------------------------

    def _process_anchors(
        self,
        progress_callback: Optional[ProgressCallback],
        cancel_event: Optional[threading.Event],
        tracked_anchor_paths: Optional[list[Path]] = None,
        need_avatar_candidate: bool = True,
    ) -> tuple[list[np.ndarray], dict, Optional[dict], Optional[str]]:
        """
        Çapa klasöründeki fotoğrafları tek yüz, tespit güveni ve Laplacian
        keskinlik kurallarına göre süzer:
        - İlk taramada 0 yüz bulunursa ±35° döndürme yedek taraması uygular.
        - Zorlu/yatık açılarda 0.35 <= det_score < 0.50 aralığını da (±35° iyileştirme
          veya diğer çapa vektörleriyle kimlik doğrulaması ile) kabul eder.
        - need_avatar_candidate True ise yalnızca ilk geçerli fotoğraftan avatar
          adayını yakalar; mevcut avatar varsa gereksiz tarama yapmaz.
        - tracked_anchor_paths verilmişse sonradan eklenenlerden kaçında yüz
          algılandığını / algılanamadığını sayar ve geçersiz eklenenleri temizler.
        """
        anchor_files = self._list_media_files(self._anchor_dir, SUPPORTED_IMAGE_EXTENSIONS)
        tracked_names = {Path(p).name for p in (tracked_anchor_paths or [])}
        stats: dict = {
            "total": len(anchor_files),
            "accepted": 0,
            "skipped": 0,
            "augmented": 0,
            "tracked_total": len(tracked_names),
            "tracked_accepted": 0,
            "tracked_rejected": 0,
            "reasons": {
                "unreadable": 0,
                "no_face": 0,
                "multi_face": 0,
                "low_det_score": 0,
                "blurry": 0,
            },
        }

        if not anchor_files:
            return [], stats, None, _t("trainer.no_photos")

        accepted_vectors: list[np.ndarray] = []
        avatar_candidate: Optional[dict] = None
        total_files = len(anchor_files)
        deferred_low_det: list[tuple[Path, np.ndarray, dict, float]] = []
        rejected_tracked_paths: list[Path] = []

        for idx, image_path in enumerate(anchor_files, start=1):
            if self._is_cancelled(cancel_event):
                break

            percent = 5 + int((idx / total_files) * 20)
            self._report_progress(
                progress_callback,
                percent,
                _t("trainer.analyzing_photo", idx=idx, total=total_files),
            )

            image = self._read_image_safe(image_path)
            if image is None:
                stats["skipped"] += 1
                stats["reasons"]["unreadable"] += 1
                if image_path.name in tracked_names:
                    rejected_tracked_paths.append(image_path)
                logger.warning("Çapa fotoğrafı okunamadığı için atlandı: %s", image_path.name)
                continue

            faces = self._face_engine.extract_faces(image)
            if len(faces) == 0:
                faces = self._face_engine.extract_faces_with_rotation_fallback(
                    image,
                    angles=ROTATION_FALLBACK_ANGLES,
                )

            # Kural: Çapa fotoğrafında tam olarak 1 yüz bulunmalıdır (karışıklık önleme).
            if len(faces) == 0:
                stats["skipped"] += 1
                stats["reasons"]["no_face"] += 1
                if image_path.name in tracked_names:
                    rejected_tracked_paths.append(image_path)
                logger.warning("Çapa fotoğrafında yüz bulunamadı, atlandı: %s", image_path.name)
                continue

            if len(faces) > 1:
                stats["skipped"] += 1
                stats["reasons"]["multi_face"] += 1
                if image_path.name in tracked_names:
                    rejected_tracked_paths.append(image_path)
                logger.warning(
                    "Çapa fotoğrafında birden fazla yüz (%d) tespit edildi, atlandı: %s",
                    len(faces),
                    image_path.name,
                )
                continue

            face = faces[0]
            extra_tilted_emb: Optional[np.ndarray] = None
            det_score = float(face["det_score"])

            # İlk tespitte det_score < 0.50 ise ±35° döndürme ile daha net/dik tespit dene
            if det_score < ANCHOR_MIN_DET_SCORE and "rotated_angle" not in face:
                best_rot_face: Optional[dict] = None
                for angle in ROTATION_FALLBACK_ANGLES:
                    try:
                        rot_img, _ = self._face_engine.rotate_image_bound(image, float(angle))
                        rot_faces = self._face_engine.extract_faces(rot_img)
                        if len(rot_faces) == 1 and float(rot_faces[0]["det_score"]) > det_score:
                            cand = dict(rot_faces[0])
                            cand["rotated_angle"] = float(angle)
                            cand["rotated_image"] = rot_img
                            cand["rotated_bbox"] = list(rot_faces[0]["bbox"])
                            if best_rot_face is None or float(cand["det_score"]) > float(best_rot_face["det_score"]):
                                best_rot_face = cand
                    except Exception:
                        continue
                if best_rot_face is not None and float(best_rot_face["det_score"]) >= ANCHOR_MIN_DET_SCORE:
                    if det_score >= ANCHOR_FALLBACK_MIN_DET_SCORE:
                        extra_tilted_emb = face["embedding"]
                    face = best_rot_face
                    det_score = float(face["det_score"])

            eval_image = face.get("rotated_image", image)
            eval_bbox = face.get("rotated_bbox", face["bbox"])
            sharpness = self._compute_face_sharpness(eval_image, eval_bbox)
            if sharpness < MIN_SHARPNESS_VARIANCE:
                stats["skipped"] += 1
                stats["reasons"]["blurry"] += 1
                if image_path.name in tracked_names:
                    rejected_tracked_paths.append(image_path)
                logger.warning(
                    "Çapa fotoğrafı bulanık (Laplacian=%.1f < %.1f), atlandı: %s",
                    sharpness,
                    MIN_SHARPNESS_VARIANCE,
                    image_path.name,
                )
                continue

            if det_score < ANCHOR_FALLBACK_MIN_DET_SCORE:
                stats["skipped"] += 1
                stats["reasons"]["low_det_score"] += 1
                if image_path.name in tracked_names:
                    rejected_tracked_paths.append(image_path)
                logger.warning(
                    "Çapa fotoğrafı yüz güveni düşük (%.3f < %.2f), atlandı: %s",
                    det_score,
                    ANCHOR_FALLBACK_MIN_DET_SCORE,
                    image_path.name,
                )
                continue

            if det_score < ANCHOR_MIN_DET_SCORE:
                deferred_low_det.append((image_path, eval_image, face, sharpness))
                continue

            # 1. Orijinal/döndürülmüş çapa fotoğrafından çıkarılan vektörü ekle
            accepted_vectors.append(face["embedding"])
            if extra_tilted_emb is not None:
                accepted_vectors.append(extra_tilted_emb)
            stats["accepted"] += 1
            if image_path.name in tracked_names:
                stats["tracked_accepted"] += 1

            # 2. Yatay aynalama (Mirror Augmentation): Sağ/sol bakış açısı genellemesini güçlendir.
            try:
                flipped = cv2.flip(eval_image, 1)
                flipped_faces = self._face_engine.extract_faces(flipped)
                if len(flipped_faces) == 1:
                    accepted_vectors.append(flipped_faces[0]["embedding"])
                    stats["augmented"] += 1
            except Exception as exc:
                logger.debug("Yatay aynalama vektörü çıkarılamadı (%s): %s", image_path.name, exc)

            # 3. Profil avatarı yoksa geçerli yüz bulunan ilk fotoğraftan avatar adayı al
            if need_avatar_candidate and avatar_candidate is None:
                avatar_candidate = {
                    "image_path": image_path,
                    "bbox": list(eval_bbox),
                    "eval_image": eval_image,
                    "eval_bbox": list(eval_bbox),
                }

            logger.info(
                "Çapa fotoğrafı kabul edildi: %s (det=%.3f, keskinlik=%.1f)",
                image_path.name,
                det_score,
                sharpness,
            )

        # İkinci geçiş: 0.35 <= det_score < 0.50 aralığındaki zorlu/yatık/şapkalı çapa fotoğrafları
        if deferred_low_det:
            ref_mat = np.vstack(accepted_vectors).astype(np.float32) if accepted_vectors else None
            for image_path, eval_image, face, sharpness in deferred_low_det:
                det_score = float(face["det_score"])
                if ref_mat is not None and image_path.name not in tracked_names:
                    sim = float(np.max(ref_mat @ face["embedding"]))
                    if sim < 0.30:
                        stats["skipped"] += 1
                        stats["reasons"]["low_det_score"] += 1
                        continue
                accepted_vectors.append(face["embedding"])
                stats["accepted"] += 1
                if image_path.name in tracked_names:
                    stats["tracked_accepted"] += 1
                if need_avatar_candidate and avatar_candidate is None:
                    eb = face.get("rotated_bbox", face["bbox"])
                    avatar_candidate = {
                        "image_path": image_path,
                        "bbox": list(eb),
                        "eval_image": eval_image,
                        "eval_bbox": list(eb),
                    }
                try:
                    flipped = cv2.flip(eval_image, 1)
                    flipped_faces = self._face_engine.extract_faces(flipped)
                    if len(flipped_faces) == 1:
                        accepted_vectors.append(flipped_faces[0]["embedding"])
                        stats["augmented"] += 1
                except Exception:
                    pass
                logger.info(
                    "Zorlu açılı çapa fotoğrafı kabul edildi: %s (det=%.3f, keskinlik=%.1f)",
                    image_path.name,
                    det_score,
                    sharpness,
                )

        if tracked_names:
            stats["tracked_rejected"] = max(0, stats["tracked_total"] - stats["tracked_accepted"])
            for rpath in rejected_tracked_paths:
                try:
                    if rpath.is_file():
                        rpath.unlink()
                except OSError:
                    pass

        if not accepted_vectors:
            reasons = stats["reasons"]
            no_face_total = (
                reasons["no_face"] + reasons["low_det_score"] + reasons["unreadable"]
            )
            detail = _t(
                "trainer.no_usable_face",
                no_face=no_face_total,
                multi_face=reasons["multi_face"],
                blurry=reasons["blurry"],
            )
            return [], stats, None, detail

        return accepted_vectors, stats, avatar_candidate, None

    # ------------------------------------------------------------------
    # Aşama 2: Video Tarama (cap.grab + cap.retrieve)
    # ------------------------------------------------------------------

    def _process_videos(
        self,
        anchor_matrix: np.ndarray,
        progress_callback: Optional[ProgressCallback],
        cancel_event: Optional[threading.Event],
    ) -> tuple[list[np.ndarray], dict]:
        """
        data/raw_videos/ içindeki videoları oynatmadan tarar; aradaki kareleri
        cap.grab() ile çözmeden atlar, yalnızca saniyede ~2 karede cap.retrieve()
        çağırıp çapa matrisiyle eşleşen keskin yüzleri toplar.
        """
        video_files = self._list_media_files(self._videos_dir, SUPPORTED_VIDEO_EXTENSIONS)
        stats = {
            "files_total": len(video_files),
            "frames_sampled": 0,
            "faces_accepted": 0,
        }
        if not video_files:
            logger.info("Video klasörü (%s) boş; yalnızca çapa fotoğraflarla devam ediliyor.", self._videos_dir)
            self._report_progress(progress_callback, 80, "Video bulunamadı, sonraki aşamaya geçiliyor...")
            return [], stats

        collected_vectors: list[np.ndarray] = []
        total_videos = len(video_files)

        for vid_idx, video_path in enumerate(video_files):
            if self._is_cancelled(cancel_event):
                break

            base_pct = 25 + int((vid_idx / total_videos) * 55)
            span_pct = max(1, int(55 / total_videos))
            self._report_progress(
                progress_callback,
                base_pct,
                _t("trainer.scanning_video", idx=vid_idx + 1, total=total_videos),
            )

            cap: Optional[cv2.VideoCapture] = None
            try:
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    logger.warning("Video açılamadı, atlandı: %s", video_path.name)
                    continue

                raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
                # FPS bilgisi okunamazsa veya bozuksa standart 30 FPS kabul edilir.
                fps = raw_fps if math.isfinite(raw_fps) and 1.0 <= raw_fps <= 240.0 else 30.0
                # Saniyede yaklaşık 2 kare örneklemek için adım büyüklüğünü hesaplıyoruz.
                step = max(1, int(fps / 2))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

                frame_idx = 0
                vid_sampled = 0
                vid_accepted = 0

                while True:
                    if self._is_cancelled(cancel_event):
                        break

                    # cap.grab() yalnızca ham video paketini ilerletir; piksel çözme
                    # (decoding) yapmadığı için atlanan karelerde CPU yükünü çok düşürür.
                    grabbed = cap.grab()
                    if not grabbed:
                        break

                    if frame_idx % step == 0:
                        ok, frame = cap.retrieve()
                        if ok and frame is not None and frame.size > 0:
                            vid_sampled += 1
                            stats["frames_sampled"] += 1

                            faces = self._face_engine.extract_faces(frame)
                            for face in faces:
                                if float(face["det_score"]) < VIDEO_MIN_DET_SCORE:
                                    continue

                                sharpness = self._compute_face_sharpness(frame, face["bbox"])
                                if sharpness < MIN_SHARPNESS_VARIANCE:
                                    continue

                                # Çapa matrisiyle tek seferde matris çarpımı yaparak
                                # videodaki yabancı kişileri (yayın konukları vb.) eleriz.
                                anchor_scores = np.dot(anchor_matrix, face["embedding"])
                                max_anchor_sim = float(np.max(anchor_scores))
                                if max_anchor_sim >= VIDEO_MATCH_ANCHOR_THRESHOLD:
                                    collected_vectors.append(face["embedding"])
                                    vid_accepted += 1
                                    stats["faces_accepted"] += 1

                        if total_frames > 0 and vid_sampled % 10 == 0:
                            sub_pct = base_pct + min(
                                span_pct - 1,
                                int((frame_idx / total_frames) * span_pct),
                            )
                            self._report_progress(
                                progress_callback,
                                sub_pct,
                                f"Video {vid_idx + 1}/{total_videos} ({video_path.name}): "
                                f"{vid_accepted} yüz karesi toplandı",
                            )

                    frame_idx += 1

                logger.info(
                    "Video tamamlandı: %s | Örneklenen kare: %d | Kabul edilen yüz: %d",
                    video_path.name,
                    vid_sampled,
                    vid_accepted,
                )
            except Exception as exc:
                logger.error("Video işlenirken hata (%s): %s", video_path.name, exc)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        return collected_vectors, stats

    # ------------------------------------------------------------------
    # Aşama 2.5: Opsiyonel Otomatik Toplanan Havuz (data/auto_collected/)
    # ------------------------------------------------------------------

    def _process_auto_collected(
        self,
        anchor_matrix: np.ndarray,
        progress_callback: Optional[ProgressCallback],
        cancel_event: Optional[threading.Event],
    ) -> tuple[list[np.ndarray], dict]:
        """
        auto_collected/ havuzundaki (en fazla 200) görselleri tarar:
        - Havuz 200 sınırını aşıyorsa en yüksek benzerlikli kopyaları budar.
        - Tüm geçerli çeşitli yüz vektörlerini hem pool_metadata.npz dosyasına
          günceller hem de aktif profil vektörlerine (embeddings) eksiksiz dahil eder.
        """
        pool = AutoCollectPool(self._auto_collected_dir, max_images=AUTO_COLLECT_MAX_IMAGES)
        with pool.lock:
            snap = pool.snapshot()
            meta_by_name: dict[str, tuple[np.ndarray, float, np.ndarray]] = {
                name: (
                    snap.embeddings[i],
                    float(snap.qualities[i]),
                    snap.poses[i] if i < snap.poses.shape[0] else np.zeros((3,), dtype=np.float32),
                )
                for i, name in enumerate(snap.filenames)
            }

        auto_files = self._list_media_files(self._auto_collected_dir, SUPPORTED_IMAGE_EXTENSIONS)
        stats = {
            "total": len(auto_files),
            "accepted": 0,
        }
        if not auto_files:
            return [], stats

        collected_vectors: list[np.ndarray] = []
        metadata_entries: list[tuple[str, np.ndarray, float, np.ndarray]] = []
        total_files = len(auto_files)

        for idx, image_path in enumerate(auto_files, start=1):
            if self._is_cancelled(cancel_event):
                break

            percent = 80 + int((idx / total_files) * 10)
            self._report_progress(
                progress_callback,
                percent,
                _t("trainer.scanning_pool", idx=idx, total=total_files),
            )

            image = self._read_image_safe(image_path)
            best_entry: Optional[tuple[float, np.ndarray, float, np.ndarray]] = None

            if image is not None:
                faces = self._face_engine.extract_faces(image)
                if not faces:
                    # Sıkı kırpılmış havuz görselleri için kenar tamponu ekle ve tekrar tara
                    h_img, w_img = image.shape[:2]
                    pad_x = max(16, int(round(w_img * 0.35)))
                    pad_y = max(16, int(round(h_img * 0.35)))
                    padded = cv2.copyMakeBorder(
                        image, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE
                    )
                    faces = self._face_engine.extract_faces(padded)
                    eval_img = padded
                else:
                    eval_img = image

                for face in faces:
                    det_score = float(face["det_score"])
                    if det_score < 0.50:
                        continue

                    sharpness = self._compute_face_sharpness(eval_img, face["bbox"])
                    if sharpness < MIN_SHARPNESS_VARIANCE:
                        continue

                    anchor_scores = np.dot(anchor_matrix, face["embedding"])
                    anchor_sim = float(np.max(anchor_scores))
                    if anchor_sim >= VIDEO_MATCH_ANCHOR_THRESHOLD:
                        quality = self.compute_face_quality_score(det_score, sharpness, face["bbox"])
                        pose_vec, _ = estimate_head_pose(face.get("kps"), face.get("bbox"))
                        if best_entry is None or anchor_sim > best_entry[0]:
                            best_entry = (anchor_sim, face["embedding"], quality, pose_vec)

            # Yeniden çıkarım başarısızsa önceden doğrulanmış pool_metadata.npz vektörünü koru
            if best_entry is None and image_path.name in meta_by_name:
                cached_emb, cached_q, cached_pose = meta_by_name[image_path.name]
                anchor_sim = float(np.max(np.dot(anchor_matrix, cached_emb)))
                if anchor_sim >= 0.32:
                    best_entry = (anchor_sim, cached_emb, cached_q, cached_pose)

            if best_entry is not None:
                collected_vectors.append(best_entry[1])
                stats["accepted"] += 1
                metadata_entries.append((image_path.name, best_entry[1], best_entry[2], best_entry[3]))

        if metadata_entries and not self._is_cancelled(cancel_event):
            try:
                pool.merge_entries(metadata_entries)
                pool.prune_to_limit(AUTO_COLLECT_MAX_IMAGES)
                with pool.lock:
                    final_snap = pool.snapshot()
                if final_snap.embeddings.shape[0] > 0:
                    collected_vectors = [row.copy() for row in final_snap.embeddings]
                    stats["accepted"] = len(collected_vectors)
                logger.info(
                    "Havuz meta verisi güncellendi: %d kayıt (%s).",
                    len(collected_vectors),
                    self._auto_collected_dir,
                )
            except Exception as exc:
                logger.warning("Havuz meta verisi güncellenemedi: %s", exc)

        logger.info(
            "Otomatik havuz taraması tamamlandı: %d görselden %d geçerli yüz eklendi.",
            stats["total"],
            stats["accepted"],
        )
        return collected_vectors, stats

    # ------------------------------------------------------------------
    # Aşama 3: Video K-Means + Çapa + Havuz Birleştirme & Atomik Kayıt
    # ------------------------------------------------------------------

    @classmethod
    def _build_final_embedding_matrix(
        cls,
        anchor_vectors: list[np.ndarray],
        video_vectors: list[np.ndarray],
        auto_vectors: list[np.ndarray],
    ) -> np.ndarray:
        """
        Manuel çapa fotoğraflarını ve 200'lük çeşitli havuz vektörlerini K-Means ile
        ezmeden doğrudan korur; yalnızca yoğun video karelerini en fazla
        MAX_CLUSTER_COUNT (45) prototip merkeze indirger.
        """
        blocks: list[np.ndarray] = []
        if anchor_vectors:
            blocks.append(np.vstack(anchor_vectors).astype(np.float32))
        if video_vectors:
            blocks.append(cls._cluster_and_normalize(video_vectors))
        if auto_vectors:
            blocks.append(np.vstack(auto_vectors).astype(np.float32))

        if not blocks:
            raise ValueError("Birleştirilecek geçerli yüz vektörü bulunamadı.")

        combined = np.vstack(blocks).astype(np.float32)
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        valid_mask = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-8)
        if not np.any(valid_mask):
            raise ValueError("Birleştirme sonrası geçerli sıfır-dışı vektör elde edilemedi.")
        combined = combined[valid_mask] / norms[valid_mask]

        # Yalnızca sayısal olarak neredeyse özdeş (kosinüs > 0.995) kopyaları tekilleştir;
        # farklı açılı manuel ve otomatik havuz vektörlerinin tamamını koru.
        kept: list[np.ndarray] = []
        for row in combined:
            if not kept:
                kept.append(row)
                continue
            sims = np.asarray(kept, dtype=np.float32) @ row
            if float(np.max(sims)) <= 0.995:
                kept.append(row)

        return np.ascontiguousarray(np.vstack(kept), dtype=np.float32)

    @staticmethod
    def _cluster_and_normalize(vectors: list[np.ndarray]) -> np.ndarray:
        """
        Birleştirilmiş yüz vektörlerini en fazla MAX_CLUSTER_COUNT (45) küme
        merkezine indirger ve her merkezi tekrar L2-normalize (birim uzunluk) yapar.
        """
        matrix = np.vstack(vectors).astype(np.float32)

        # Sayısal olarak neredeyse özdeş kopyaları K-Means öncesi koruma altına almak
        # ve n_clusters sayısının benzersiz nokta sayısını aşmasını önlemek için
        # benzersiz satır sayısını kontrol ediyoruz.
        unique_rows = np.unique(np.round(matrix, decimals=5), axis=0)

        if matrix.shape[0] > MAX_CLUSTER_COUNT and unique_rows.shape[0] > MAX_CLUSTER_COUNT:
            # K-Means yalnızca 45+ benzersiz video vektörü kümeleneceğinde tembel içe aktarılır
            from sklearn.cluster import KMeans

            # K-Means, yüzlerce karedeki farklı açıları (ön, yan profil, gülümseme,
            # kulaklıklı/gözlüklü vb.) en iyi temsil eden 45 prototip vektöre özetler.
            kmeans = KMeans(
                n_clusters=MAX_CLUSTER_COUNT,
                random_state=42,
                n_init=10,
            )
            kmeans.fit(matrix)
            centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
        else:
            centers = matrix

        # Küme merkezleri aritmetik ortalama olduğu için normları 1.0'dan küçüktür;
        # kosinüs benzerliğinin doğru çalışması için tüm satırları tekrar L2-normalize ederiz.
        norms = np.linalg.norm(centers, axis=1, keepdims=True)
        valid_mask = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-8)
        if not np.any(valid_mask):
            raise ValueError("Kümeleme sonrası geçerli sıfır-dışı vektör elde edilemedi.")

        normalized_centers = centers[valid_mask] / norms[valid_mask]
        return np.ascontiguousarray(normalized_centers, dtype=np.float32)

    def _save_embeddings_atomically(self, matrix: np.ndarray) -> None:
        """
        Nihai (N, 512) vektör matrisini önce geçici bir dosyaya yazıp diske
        flush/fsync eder, ardından os.replace() ile hedef dosyanın üzerine atomik
        olarak taşır. Böylece yarım yazılmış bozuk .npy oluşma riski sıfırlanır.
        """
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self._output_path.with_name(f".{self._output_path.stem}.tmp.{os.getpid()}.npy")

        try:
            with open(temp_path, "wb") as fh:
                np.save(fh, matrix, allow_pickle=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(temp_path), str(self._output_path))
        except Exception as exc:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            raise RuntimeError(f"Atomik embedding kaydı başarısız: {exc}") from exc

    def _generate_best_avatar(self, candidate: dict) -> Optional[Path]:
        """
        En yüksek kalite puanlı çapa fotoğrafından yüzü 1:1 kare (kenarlardan %45
        paylı) olarak kırpar, 256x256 boyutlandırır ve atomik biçimde avatar.jpg
        olarak kaydeder.
        """
        if self._avatar_path is None:
            return None

        image_path = Path(candidate["image_path"])
        bbox = candidate.get("eval_bbox") or candidate["bbox"]
        image = candidate.get("eval_image")
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            image = self._read_image_safe(image_path)
        if image is None or len(bbox) != 4:
            return None

        try:
            img_h, img_w = image.shape[:2]
            x1, y1, x2, y2 = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)

            # Yüzün merkezini koruyarak kare pencere kenarını %45 payla hesapla
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            base_side = max(box_w, box_h)
            desired_side = int(round(base_side * (1.0 + 2.0 * AVATAR_MARGIN_RATIO)))
            square_side = max(16, min(desired_side, img_w, img_h))

            # Kare pencere görüntü sınırlarını aşarsa içeri kaydırarak 1:1 oranı koru
            sx1 = int(round(center_x - square_side / 2.0))
            sy1 = int(round(center_y - square_side / 2.0))
            sx1 = max(0, min(img_w - square_side, sx1))
            sy1 = max(0, min(img_h - square_side, sy1))

            square_crop = image[sy1 : sy1 + square_side, sx1 : sx1 + square_side]
            if square_crop.size == 0:
                return None

            interp = cv2.INTER_AREA if square_side >= AVATAR_SIZE_PX else cv2.INTER_CUBIC
            avatar_bgr = cv2.resize(
                square_crop,
                (AVATAR_SIZE_PX, AVATAR_SIZE_PX),
                interpolation=interp,
            )

            ok, jpg_bytes = cv2.imencode(
                ".jpg",
                avatar_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            if not ok:
                return None

            self._avatar_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self._avatar_path.with_name(
                f".{self._avatar_path.stem}.tmp.{os.getpid()}.jpg"
            )
            with open(temp_path, "wb") as fh:
                fh.write(jpg_bytes.tobytes())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(temp_path), str(self._avatar_path))
            logger.info(
                "Profil avatarı oluşturuldu (%dx%d): %s (kaynak: %s)",
                AVATAR_SIZE_PX,
                AVATAR_SIZE_PX,
                self._avatar_path,
                image_path.name,
            )
            return self._avatar_path
        except Exception as exc:
            logger.warning("Profil avatarı üretilemedi: %s", exc)
            return None

    @staticmethod
    def _build_cancelled_result(
        message: str,
        profile_id: Optional[str] = None,
        anchor_stats: Optional[dict] = None,
        video_stats: Optional[dict] = None,
        auto_stats: Optional[dict] = None,
    ) -> TrainingResult:
        """İptal edilen eğitim koşusu için tutarlı TrainingResult üretir."""
        logger.info(message)
        a = anchor_stats or {"total": 0, "accepted": 0, "skipped": 0, "augmented": 0, "reasons": {}}
        v = video_stats or {"files_total": 0, "frames_sampled": 0, "faces_accepted": 0}
        au = auto_stats or {"total": 0, "accepted": 0}
        return TrainingResult(
            success=False,
            cancelled=True,
            message=message,
            profile_id=profile_id,
            anchor_total=a["total"],
            anchor_accepted=a["accepted"],
            anchor_skipped=a["skipped"],
            anchor_skip_reasons=a["reasons"],
            anchor_augmented_vectors=a.get("augmented", 0),
            video_files_total=v["files_total"],
            video_frames_sampled=v["frames_sampled"],
            video_faces_accepted=v["faces_accepted"],
            auto_collected_total=au["total"],
            auto_collected_accepted=au["accepted"],
        )
