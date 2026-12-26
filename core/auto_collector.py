"""
BlurGuard - Çeşitlilik Odaklı Akıllı 200'lük Otomatik Yüz Havuzu (core/auto_collector.py).

Bu modül iki bileşen içerir:

1. AutoCollectPool
   Her profilin auto_collected/ klasörü için hafif bir meta veri dosyası
   (pool_metadata.npz) yönetir. Dosyada her havuz görseli için:
     - filenames  : .jpg dosya adı
     - embeddings : (N, 512) L2-normalize yüz vektörü
     - qualities  : det_score * log1p(laplacian_var) * log1p(face_area)
     - poses      : (N, 3) 5-nokta kps tabanlı [yaw, pitch, roll] kafa açısı özeti
   tutulur. Mevcut bir profilde 200'den fazla kayıt varsa en çok birbirine
   benzeyen (en yüksek kosinüs benzerlikli) kopyaları budayarak 200'e indirir.

2. SafeAutoCollector
   /analyze-batch içinde eşleşen yüzleri çeşitlilik öncelikli kurallarla havuza ekler:
     - Mevcut havuz vektörleriyle en yüksek kosinüs benzerliği > 0.84 ise
       (zaten çok benzer bir açı varsa) eklemez.
     - Sağ/sol/yukarı/aşağı bakan, yatık açılı, şapkalı veya gözlüklü yüzlere
       (farklı 5-nokta kps kafa açısı veya orta benzerlik aralığı) öncelik verir.
     - Havuz 200'e ulaştığında yeni gelen farklı açılı yüz, havuzdaki en tekrarlı
       (birbirine en çok benzeyen çiftten biri) kaydın yerine geçer.
"""

import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from config import (
    AUTO_COLLECTED_DIR,
    AUTO_COLLECT_DIVERSE_MIN_DET_SCORE,
    AUTO_COLLECT_EMBEDDING_DIM,
    AUTO_COLLECT_MAX_DUPLICATE_SIM,
    AUTO_COLLECT_MAX_IMAGES,
    AUTO_COLLECT_MAX_TARGET_SIM,
    AUTO_COLLECT_METADATA_FILENAME,
    AUTO_COLLECT_MIN_DET_SCORE,
    AUTO_COLLECT_MIN_SIMILARITY,
    MIN_SHARPNESS_VARIANCE,
    PROFILES_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    get_profile_auto_collected_dir,
)
from core.face_quality import compute_face_quality_score, compute_face_sharpness
from core.logger import get_logger

logger = get_logger("core.auto_collector")

# 5-nokta kps üzerinden "belirgin farklı açı" kabul edilen eşikler
_DIVERSE_YAW_THRESHOLD: float = 0.18
_DIVERSE_PITCH_THRESHOLD: float = 0.16
_DIVERSE_ROLL_DEG_THRESHOLD: float = 12.0


# ======================================================================
# Klasör Bazlı Paylaşılan Kilitler
# ======================================================================
# Hem API iş parçacığı (SafeAutoCollector) hem de eğitim iş parçacığı
# (FaceTrainer meta veri birleştirmesi) aynı havuz klasörüne yazabildiği için
# her klasörün çözümlenmiş yoluna bağlı tek bir RLock paylaşılır.
_POOL_LOCKS: dict[str, threading.RLock] = {}
_POOL_LOCKS_GUARD = threading.Lock()


def get_pool_lock(directory: Path) -> threading.RLock:
    """Verilen havuz klasörü için süreç genelinde tekil bir RLock döndürür."""
    try:
        key = str(Path(directory).resolve()).lower()
    except OSError:
        key = str(directory).lower()
    with _POOL_LOCKS_GUARD:
        lock = _POOL_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _POOL_LOCKS[key] = lock
        return lock


def estimate_head_pose(
    kps: Optional[Any],
    bbox: Optional[list[int]] = None,
) -> tuple[np.ndarray, bool]:
    """
    InsightFace 5-nokta yüz işaretlerinden (sol göz, sağ göz, burun, sol ağız,
    sağ ağız) normalize edilmiş [yaw, pitch, roll_norm] kafa açısını hesaplar.

    Returns:
        (pose_vec (3,), is_diverse_pose)
    """
    zero_pose = np.zeros((3,), dtype=np.float32)
    if kps is None:
        return zero_pose, False

    try:
        pts = np.asarray(kps, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
            return zero_pose, False

        left_eye = pts[0][:2]
        right_eye = pts[1][:2]
        nose = pts[2][:2]

        dx = float(right_eye[0] - left_eye[0])
        dy = float(right_eye[1] - left_eye[1])
        eye_dist = math.hypot(dx, dy)
        if eye_dist < 1e-3:
            return zero_pose, False

        eye_mid_x = 0.5 * float(left_eye[0] + right_eye[0])
        eye_mid_y = 0.5 * float(left_eye[1] + right_eye[1])

        # Yaw: burun ucunun iki göz orta noktasına yatay kayması
        yaw = (float(nose[0]) - eye_mid_x) / eye_dist

        # Pitch: burun ucunun göz-ağız dikey eksenindeki konumu
        if pts.shape[0] >= 5:
            mouth_mid_y = 0.5 * float(pts[3][1] + pts[4][1])
            face_span_y = max(eye_dist * 0.6, abs(mouth_mid_y - eye_mid_y))
            rel_nose_y = (float(nose[1]) - eye_mid_y) / face_span_y
            pitch = (rel_nose_y - 0.52) * 1.4
        else:
            box_h = max(eye_dist, float(bbox[3] - bbox[1])) if bbox and len(bbox) >= 4 else eye_dist * 2.0
            pitch = ((float(nose[1]) - eye_mid_y) / max(box_h * 0.45, 1e-3)) - 0.55

        roll_deg = math.degrees(math.atan2(dy, dx))
        roll_norm = roll_deg / 45.0

        pose_vec = np.array(
            [
                float(max(-2.0, min(2.0, yaw))),
                float(max(-2.0, min(2.0, pitch))),
                float(max(-2.0, min(2.0, roll_norm))),
            ],
            dtype=np.float32,
        )
        is_diverse = (
            abs(float(yaw)) >= _DIVERSE_YAW_THRESHOLD
            or abs(float(pitch)) >= _DIVERSE_PITCH_THRESHOLD
            or abs(float(roll_deg)) >= _DIVERSE_ROLL_DEG_THRESHOLD
        )
        return pose_vec, bool(is_diverse)
    except Exception:
        return zero_pose, False


# ======================================================================
# Havuz Meta Veri Yöneticisi
# ======================================================================


@dataclass
class PoolSnapshot:
    """Havuzun disk ile uzlaştırılmış anlık görüntüsü."""

    filenames: list[str]
    embeddings: np.ndarray  # (N, 512) float32
    qualities: np.ndarray  # (N,) float32
    poses: np.ndarray  # (N, 3) float32
    disk_files: list[str]  # Klasördeki tüm desteklenen görsel dosya adları
    det_scores: Optional[np.ndarray] = None  # (N,) float32

    @property
    def disk_count(self) -> int:
        return len(self.disk_files)


@dataclass
class CollectDecision:
    """SafeAutoCollector.try_collect_detailed sonucunu açıklayan veri sınıfı."""

    action: str  # "added" | "replaced" | "rejected"
    reason: str
    path: Optional[Path] = None
    replaced_path: Optional[Path] = None
    quality: float = 0.0
    old_quality: float = 0.0
    angle_similarity: float = 0.0
    embedding: Optional[np.ndarray] = None
    replaced_embedding: Optional[np.ndarray] = None


class AutoCollectPool:
    """
    Tek bir auto_collected/ klasörünün meta verisini (dosya adı, 512-d vektör,
    kalite skoru) okuyan, disk ile uzlaştıran ve atomik olarak kaydeden sınıf.
    """

    def __init__(self, directory: Path, max_images: int = AUTO_COLLECT_MAX_IMAGES) -> None:
        self._dir: Path = Path(directory)
        self._max_images: int = int(max_images)
        self._lock: threading.RLock = get_pool_lock(self._dir)

    # ------------------------------------------------------------------
    # Özellikler
    # ------------------------------------------------------------------

    @property
    def directory(self) -> Path:
        return self._dir

    @property
    def metadata_path(self) -> Path:
        return self._dir / AUTO_COLLECT_METADATA_FILENAME

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def max_images(self) -> int:
        return self._max_images

    # ------------------------------------------------------------------
    # Disk Okuma / Yazma
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.zeros((0, AUTO_COLLECT_EMBEDDING_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )

    def list_image_files(self) -> list[str]:
        """Klasördeki desteklenen görsel dosyalarının adlarını alfabetik döndürür."""
        if not self._dir.is_dir():
            return []
        allowed = {ext.lower() for ext in SUPPORTED_IMAGE_EXTENSIONS}
        try:
            return sorted(
                entry.name
                for entry in self._dir.iterdir()
                if entry.is_file() and entry.suffix.lower() in allowed
            )
        except OSError as exc:
            logger.debug("Havuz klasörü listelenemedi (%s): %s", self._dir, exc)
            return []

    def _load_full(self) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        pool_metadata.npz dosyasını okur (det_scores dahil). Dosya yoksa, bozuksa
        veya boyutlar tutarsızsa boş meta veri döner.
        """
        empty_emb, empty_q, empty_p = self._empty_arrays()
        empty_det = np.zeros((0,), dtype=np.float32)
        path = self.metadata_path
        if not path.is_file():
            return [], empty_emb, empty_q, empty_p, empty_det

        try:
            # allow_pickle=False: .npz içinde rastgele Python nesnesi çalıştırılmasını engeller.
            with np.load(str(path), allow_pickle=False) as data:
                names = [str(n) for n in data["filenames"].tolist()]
                embs = np.asarray(data["embeddings"], dtype=np.float32)
                quals = np.asarray(data["qualities"], dtype=np.float32).reshape(-1)
                if "poses" in data.files:
                    poses = np.asarray(data["poses"], dtype=np.float32).reshape(-1, 3)
                else:
                    poses = np.zeros((len(names), 3), dtype=np.float32)
                if "det_scores" in data.files:
                    det_scores = np.asarray(data["det_scores"], dtype=np.float32).reshape(-1)
                else:
                    det_scores = np.zeros((len(names),), dtype=np.float32)

            if embs.ndim != 2 or (embs.shape[0] > 0 and embs.shape[1] != AUTO_COLLECT_EMBEDDING_DIM):
                raise ValueError(f"Geçersiz embedding boyutu: {embs.shape}")
            if not (len(names) == embs.shape[0] == quals.shape[0] == poses.shape[0] == det_scores.shape[0]):
                raise ValueError("filenames / embeddings / qualities / poses / det_scores uzunlukları uyuşmuyor.")
            if embs.shape[0] == 0:
                return [], empty_emb, empty_q, empty_p, empty_det
            return names, embs, quals, poses, det_scores
        except Exception as exc:
            logger.warning("Havuz meta verisi okunamadı, sıfırdan başlanacak (%s): %s", path, exc)
            return [], empty_emb, empty_q, empty_p, empty_det

    def load(self) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        """
        pool_metadata.npz dosyasını okur. Dosya yoksa, bozuksa veya boyutlar
        tutarsızsa boş meta veri döner (sistem çökmez; havuz yeniden dolar).
        Eski sürümden kalma 'poses' alanı olmayan .npz dosyalarını da sorunsuz yükler.
        """
        names, embs, quals, poses, _det_scores = self._load_full()
        return names, embs, quals, poses

    def save(
        self,
        filenames: list[str],
        embeddings: np.ndarray,
        qualities: np.ndarray,
        poses: Optional[np.ndarray] = None,
        det_scores: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Meta veriyi önce geçici dosyaya yazar, flush/fsync eder ve os.replace ile
        atomik olarak asıl dosyanın üzerine taşır (yarım yazılmış .npz oluşmaz).
        """
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            embs = np.ascontiguousarray(embeddings, dtype=np.float32).reshape(
                -1, AUTO_COLLECT_EMBEDDING_DIM
            )
            quals = np.ascontiguousarray(qualities, dtype=np.float32).reshape(-1)
            poses_arr = (
                np.ascontiguousarray(poses, dtype=np.float32).reshape(-1, 3)
                if poses is not None
                else np.zeros((embs.shape[0], 3), dtype=np.float32)
            )
            det_arr = (
                np.ascontiguousarray(det_scores, dtype=np.float32).reshape(-1)
                if det_scores is not None
                else np.zeros((embs.shape[0],), dtype=np.float32)
            )
            names_arr = np.array(list(filenames), dtype=str) if filenames else np.zeros((0,), dtype="<U1")
            if not (names_arr.shape[0] == embs.shape[0] == quals.shape[0] == poses_arr.shape[0] == det_arr.shape[0]):
                raise ValueError("Kaydedilecek meta veri dizilerinin uzunlukları uyuşmuyor.")

            temp_path = self._dir / f".{self.metadata_path.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}.npz"
            with open(temp_path, "wb") as fh:
                np.savez(
                    fh,
                    filenames=names_arr,
                    embeddings=embs,
                    qualities=quals,
                    poses=poses_arr,
                    det_scores=det_arr,
                )
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(temp_path), str(self.metadata_path))
            return True
        except Exception as exc:
            logger.error("Havuz meta verisi kaydedilemedi (%s): %s", self.metadata_path, exc)
            try:
                if "temp_path" in locals() and temp_path.exists():
                    temp_path.unlink()
            except OSError:
                pass
            return False

    @staticmethod
    def _is_pose_diverse_row(pose_row: np.ndarray) -> bool:
        try:
            yaw = abs(float(pose_row[0]))
            pitch = abs(float(pose_row[1]))
            roll_deg = abs(float(pose_row[2]) * 45.0)
            return (
                yaw >= _DIVERSE_YAW_THRESHOLD
                or pitch >= _DIVERSE_PITCH_THRESHOLD
                or roll_deg >= _DIVERSE_ROLL_DEG_THRESHOLD
            )
        except Exception:
            return False

    @classmethod
    def _select_redundant_victim(
        cls,
        embeddings: np.ndarray,
        qualities: np.ndarray,
        poses: Optional[np.ndarray] = None,
    ) -> tuple[int, float]:
        """
        Havuzdaki en yüksek kosinüs benzerliğine sahip çifti (i, j) bulur ve
        ikisi arasından çeşitliliğe en az katkı sağlayan (ön cephe/tekrarlı/düşük
        kaliteli) kaydın indeksini ve çift benzerliğini döndürür.
        """
        n = int(embeddings.shape[0])
        if n <= 1:
            return 0, 0.0

        sim_mat = (embeddings @ embeddings.T).astype(np.float32, copy=True)
        np.fill_diagonal(sim_mat, -2.0)
        flat_idx = int(np.argmax(sim_mat))
        i, j = divmod(flat_idx, n)
        max_sim = float(sim_mat[i, j])

        div_i = cls._is_pose_diverse_row(poses[i]) if poses is not None and poses.shape[0] == n else False
        div_j = cls._is_pose_diverse_row(poses[j]) if poses is not None and poses.shape[0] == n else False
        if div_i != div_j:
            victim = j if div_i else i
            return victim, max_sim

        # İkincil benzerlik (kalan havuza daha çok benzeyen daha tekrarlıdır)
        row_i = np.delete(sim_mat[i], [i, j]) if n > 2 else np.array([max_sim], dtype=np.float32)
        row_j = np.delete(sim_mat[j], [i, j]) if n > 2 else np.array([max_sim], dtype=np.float32)
        sec_i = float(np.max(row_i)) if row_i.size > 0 else max_sim
        sec_j = float(np.max(row_j)) if row_j.size > 0 else max_sim
        if abs(sec_i - sec_j) > 1e-3:
            victim = i if sec_i > sec_j else j
            return victim, max_sim

        q_i = float(qualities[i]) if i < qualities.shape[0] else 0.0
        q_j = float(qualities[j]) if j < qualities.shape[0] else 0.0
        victim = i if q_i <= q_j else j
        return victim, max_sim

    def prune_to_limit(self, max_images: Optional[int] = None) -> int:
        """
        Mevcut havuzda max_images (varsayılan 200) sınırından fazla kayıt varsa,
        birbirine en çok benzeyen (en yüksek kosinüs benzerlikli) kopyaları
        budayarak disk ve meta veriyi sınıra indirir.
        """
        limit = max(1, int(max_images if max_images is not None else self._max_images))
        with self._lock:
            names, embs, quals, poses, det_scores = self._load_full()
            disk_files = self.list_image_files()
            disk_set = set(disk_files)

            if names:
                keep_idx = [idx for idx, name in enumerate(names) if name in disk_set]
                if len(keep_idx) != len(names):
                    names = [names[idx] for idx in keep_idx]
                    embs = embs[keep_idx] if keep_idx else self._empty_arrays()[0]
                    quals = quals[keep_idx] if keep_idx else self._empty_arrays()[1]
                    poses = poses[keep_idx] if keep_idx else self._empty_arrays()[2]
                    det_scores = det_scores[keep_idx] if keep_idx else np.zeros((0,), dtype=np.float32)

            removed = 0
            if len(names) > limit and embs.shape[0] == len(names):
                keep_mask = np.ones(len(names), dtype=bool)
                sim_mat = (embs @ embs.T).astype(np.float32, copy=True)
                np.fill_diagonal(sim_mat, -2.0)

                current_count = len(names)
                while current_count > limit:
                    flat_idx = int(np.argmax(sim_mat))
                    i, j = divmod(flat_idx, len(names))
                    if sim_mat[i, j] <= -1.5:
                        break

                    div_i = self._is_pose_diverse_row(poses[i])
                    div_j = self._is_pose_diverse_row(poses[j])
                    if div_i != div_j:
                        victim = j if div_i else i
                    else:
                        other_i = sim_mat[i].copy()
                        other_i[j] = -2.0
                        other_j = sim_mat[j].copy()
                        other_j[i] = -2.0
                        sec_i = float(np.max(other_i))
                        sec_j = float(np.max(other_j))
                        if abs(sec_i - sec_j) > 1e-3:
                            victim = i if sec_i > sec_j else j
                        else:
                            victim = i if float(quals[i]) <= float(quals[j]) else j

                    keep_mask[victim] = False
                    sim_mat[victim, :] = -2.0
                    sim_mat[:, victim] = -2.0
                    current_count -= 1

                removed_names = [names[idx] for idx, keep in enumerate(keep_mask) if not keep]
                kept_indices = [idx for idx, keep in enumerate(keep_mask) if keep]
                names = [names[idx] for idx in kept_indices]
                embs = embs[kept_indices] if kept_indices else self._empty_arrays()[0]
                quals = quals[kept_indices] if kept_indices else self._empty_arrays()[1]
                poses = poses[kept_indices] if kept_indices else self._empty_arrays()[2]
                det_scores = det_scores[kept_indices] if kept_indices else np.zeros((0,), dtype=np.float32)

                if self.save(names, embs, quals, poses, det_scores):
                    for rname in removed_names:
                        SafeAutoCollector._safe_unlink(self._dir / rname)
                        removed += 1

            # Meta veride kaydı olmayan artık disk dosyaları yüzünden 200 aşılıyorsa temizle
            remaining_disk = self.list_image_files()
            if len(remaining_disk) > limit:
                indexed_set = set(names)
                unindexed = [fn for fn in remaining_disk if fn not in indexed_set]
                excess = len(remaining_disk) - limit
                for fn in unindexed[:excess]:
                    SafeAutoCollector._safe_unlink(self._dir / fn)
                    removed += 1

            if removed > 0:
                logger.info(
                    "Otomatik havuz %d sınırına budandı (%d tekrarlı kayıt silindi): %s",
                    limit,
                    removed,
                    self._dir,
                )
            return removed

    def snapshot(self) -> PoolSnapshot:
        """
        Meta veriyi disk ile uzlaştırır: Diskte artık bulunmayan dosyaların
        kayıtlarını düşürür ve havuz max_images (200) sınırını aşıyorsa en benzer
        kopyaları budar. Çağıran taraf lock'u tutmalıdır.
        """
        names, embs, quals, poses, det_scores = self._load_full()
        disk_files = self.list_image_files()
        disk_set = set(disk_files)

        if names:
            keep_idx = [i for i, n in enumerate(names) if n in disk_set]
            if len(keep_idx) != len(names):
                names = [names[i] for i in keep_idx]
                embs = embs[keep_idx] if keep_idx else self._empty_arrays()[0]
                quals = quals[keep_idx] if keep_idx else self._empty_arrays()[1]
                poses = poses[keep_idx] if keep_idx else self._empty_arrays()[2]
                det_scores = det_scores[keep_idx] if keep_idx else np.zeros((0,), dtype=np.float32)
                self.save(names, embs, quals, poses, det_scores)

        if len(names) > self._max_images or len(disk_files) > self._max_images:
            self.prune_to_limit(self._max_images)
            names, embs, quals, poses, det_scores = self._load_full()
            disk_files = self.list_image_files()

        return PoolSnapshot(
            filenames=names,
            embeddings=embs,
            qualities=quals,
            poses=poses,
            disk_files=disk_files,
            det_scores=det_scores,
        )

    def merge_entries(self, entries: list[tuple[Any, ...]]) -> int:
        """
        Eğitim sırasında yeniden hesaplanan (dosya adı, vektör, kalite[, pose]) kayıtlarını
        mevcut meta veriyle birleştirir. Diskte bulunan dosyaların kaydı güncellenir
        veya eklenir; eğitim sürerken API'nin eklediği yeni kayıtlar korunur.

        Returns:
            Birleştirme sonrası meta veride bulunan toplam kayıt sayısı.
        """
        with self._lock:
            snap = self.snapshot()
            disk_set = set(snap.disk_files)
            index_of = {name: i for i, name in enumerate(snap.filenames)}
            names = list(snap.filenames)
            emb_rows = [row for row in snap.embeddings]
            quals = [float(q) for q in snap.qualities]
            pose_rows = [row for row in snap.poses]
            det_rows = (
                [float(d) for d in snap.det_scores]
                if snap.det_scores is not None and snap.det_scores.shape[0] == len(names)
                else [0.0] * len(names)
            )

            for entry in entries:
                name = str(entry[0])
                emb = entry[1]
                quality = float(entry[2])
                raw_pose = entry[3] if len(entry) > 3 and entry[3] is not None else np.zeros((3,), dtype=np.float32)
                det_val = float(entry[4]) if len(entry) > 4 and entry[4] is not None else 0.0
                if name not in disk_set or name == AUTO_COLLECT_METADATA_FILENAME:
                    continue
                vec = np.asarray(emb, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                if vec.shape[0] != AUTO_COLLECT_EMBEDDING_DIM or not np.isfinite(norm) or norm <= 1e-8:
                    continue
                vec = vec / norm
                pose_vec = np.asarray(raw_pose, dtype=np.float32).reshape(-1)
                if pose_vec.shape[0] != 3 or not np.all(np.isfinite(pose_vec)):
                    pose_vec = np.zeros((3,), dtype=np.float32)

                if name in index_of:
                    idx = index_of[name]
                    emb_rows[idx] = vec
                    quals[idx] = float(quality)
                    pose_rows[idx] = pose_vec
                    if det_val > 0.0:
                        det_rows[idx] = det_val
                else:
                    index_of[name] = len(names)
                    names.append(name)
                    emb_rows.append(vec)
                    quals.append(float(quality))
                    pose_rows.append(pose_vec)
                    det_rows.append(det_val)

            if emb_rows:
                matrix = np.vstack(emb_rows).astype(np.float32)
                q_arr = np.asarray(quals, dtype=np.float32)
                p_arr = np.vstack(pose_rows).astype(np.float32)
                d_arr = np.asarray(det_rows, dtype=np.float32)
            else:
                matrix, q_arr, p_arr = self._empty_arrays()
                d_arr = np.zeros((0,), dtype=np.float32)
            self.save(names, matrix, q_arr, p_arr, d_arr)
            return len(names)


# ======================================================================
# Güvenli Otomatik Veri Toplayıcı (Yalnızca /analyze-batch İçin)
# ======================================================================


class SafeAutoCollector:
    """
    Önbellekte olmayan fotoğraflarda yüksek güvenli yüz eşleşmesi yakalandığında
    yalnızca yüz kırpıntısını (%30 kenar payıyla) eşleşen profilin kendi
    auto_collected/ klasörüne kaydeden; 500 sınırında açı-korumalı akıllı
    değiştirme yapan thread-safe bileşen.
    """

    def __init__(
        self,
        auto_dir: Path = AUTO_COLLECTED_DIR,
        max_images: int = AUTO_COLLECT_MAX_IMAGES,
        profile_dir_resolver=None,
    ) -> None:
        """
        Args:
            auto_dir: Profil kimliği belirtilmediğinde kullanılacak yedek klasör.
            max_images: Profil başına havuz üst sınırı (varsayılan 500).
            profile_dir_resolver: Test/özelleştirme için profile_id -> Path fonksiyonu.
        """
        self._default_auto_dir: Path = Path(auto_dir)
        self._max_images: int = int(max_images)
        self._resolver = profile_dir_resolver or get_profile_auto_collected_dir
        self._pools: dict[str, AutoCollectPool] = {}
        self._pools_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Klasör / Havuz Çözümleme
    # ------------------------------------------------------------------

    def _resolve_target_dir(self, profile_id: Optional[str] = None) -> Path:
        """Profil kimliği verilmişse o profilin auto_collected/ klasörünü döner."""
        if profile_id and profile_id != "default":
            return Path(self._resolver(profile_id))
        return self._default_auto_dir

    def get_pool(self, profile_id: Optional[str] = None) -> AutoCollectPool:
        """Profil için önbelleğe alınmış AutoCollectPool örneğini döndürür."""
        key = profile_id or "default"
        with self._pools_lock:
            pool = self._pools.get(key)
            if pool is None:
                pool = AutoCollectPool(self._resolve_target_dir(profile_id), self._max_images)
                self._pools[key] = pool
            return pool

    @staticmethod
    def _count_images_in_dir(target_dir: Path) -> int:
        if not target_dir.is_dir():
            return 0
        allowed_exts = {ext.lower() for ext in SUPPORTED_IMAGE_EXTENSIONS}
        try:
            return sum(
                1
                for entry in target_dir.iterdir()
                if entry.is_file() and entry.suffix.lower() in allowed_exts
            )
        except OSError:
            return 0

    def get_collected_count(self, profile_id: Optional[str] = None) -> int:
        """
        Belirli bir profilin (veya profile_id None ise tüm profillerin) otomatik
        toplanan yüz görseli sayısını döndürür.
        """
        if profile_id is not None:
            return self._count_images_in_dir(self._resolve_target_dir(profile_id))

        total = 0
        try:
            if PROFILES_DIR.is_dir():
                for profile_dir in PROFILES_DIR.iterdir():
                    if profile_dir.is_dir():
                        total += self._count_images_in_dir(profile_dir / "auto_collected")
        except OSError as exc:
            logger.debug("Profil otomatik havuzları sayılamadı: %s", exc)

        if total == 0:
            total = self._count_images_in_dir(self._default_auto_dir)
        return total

    def clear_profile_session(self, profile_id: str) -> None:
        """Profil silindiğinde bellekteki havuz nesnesini bırakır."""
        with self._pools_lock:
            self._pools.pop(profile_id, None)

    # ------------------------------------------------------------------
    # Ana Toplama / Değiştirme Mantığı
    # ------------------------------------------------------------------

    def try_collect(
        self,
        image: np.ndarray,
        bbox: list[int],
        det_score: float,
        target_similarity: float,
        norm_embedding: np.ndarray,
        profile_id: Optional[str] = None,
        kps: Optional[Any] = None,
    ) -> Optional[Path]:
        """
        Geriye uyumlu sade arayüz: Yüz havuza eklendiyse veya eski bir yüzün
        yerine geçtiyse yeni dosya yolunu, aksi halde None döndürür.
        """
        decision = self.try_collect_detailed(
            image=image,
            bbox=bbox,
            det_score=det_score,
            target_similarity=target_similarity,
            norm_embedding=norm_embedding,
            profile_id=profile_id,
            kps=kps,
        )
        return decision.path if decision.action in ("added", "replaced") else None

    def try_collect_detailed(
        self,
        image: np.ndarray,
        bbox: list[int],
        det_score: float,
        target_similarity: float,
        norm_embedding: np.ndarray,
        profile_id: Optional[str] = None,
        kps: Optional[Any] = None,
    ) -> CollectDecision:
        """
        Çeşitlilik öncelikli 200'lük havuz kurallarıyla yüzü değerlendirir:
        - Mevcut havuz vektörleriyle en yüksek benzerlik > 0.84 ise reddeder.
        - Farklı kafa açısı (5-nokta kps) veya zorlu görünüm (orta benzerlik) önceliklidir.
        - Havuz 200'e ulaştığında yeni gelen farklı açılı yüz, havuzdaki en tekrarlı
          (birbirine en çok benzeyen çiftten biri) kaydın yerine geçer.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return CollectDecision("rejected", "invalid_image")
        if norm_embedding is None:
            return CollectDecision("rejected", "invalid_embedding")

        vec = np.asarray(norm_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if vec.shape[0] != AUTO_COLLECT_EMBEDDING_DIM or not np.isfinite(norm) or norm <= 1e-8:
            return CollectDecision("rejected", "invalid_embedding")
        vec = vec / norm

        # --- Ortak kimlik ve netlik kapıları ---
        sim_val = float(target_similarity)
        if sim_val < AUTO_COLLECT_MIN_SIMILARITY:
            return CollectDecision("rejected", "low_similarity")

        pose_vec, is_diverse_pose = estimate_head_pose(kps, bbox)
        min_det = AUTO_COLLECT_DIVERSE_MIN_DET_SCORE if is_diverse_pose else AUTO_COLLECT_MIN_DET_SCORE
        if float(det_score) < min_det:
            return CollectDecision("rejected", "low_det_score")

        sharpness = compute_face_sharpness(image, bbox)
        if sharpness < MIN_SHARPNESS_VARIANCE:
            return CollectDecision("rejected", "blurry")

        # Farklı açı / şapkalı / gözlüklü (orta benzerlik + farklı kafa açısı) yüzlere öncelik puanı
        base_quality = compute_face_quality_score(det_score, sharpness, bbox)
        diversity_boost = 1.0
        if is_diverse_pose:
            diversity_boost += 0.25
        if AUTO_COLLECT_MIN_SIMILARITY <= sim_val <= 0.78:
            diversity_boost += 0.15
        quality = float(base_quality * diversity_boost)

        pool = self.get_pool(profile_id)
        bucket_key = profile_id or "default"

        with pool.lock:
            snap = pool.snapshot()
            snap_dets = (
                snap.det_scores
                if snap.det_scores is not None and snap.det_scores.shape[0] == snap.embeddings.shape[0]
                else np.zeros((snap.embeddings.shape[0],), dtype=np.float32)
            )

            # Havuzda mevcut kayıtlar varsa kopya / aynı açı kontrolü:
            # En yüksek benzerlik 0.84'ün üzerindeyse zaten benzer açı havuzda var demektir.
            # Ancak yeni gelen yüz belirgin biçimde daha yüksek kaliteli/netse eski kaydı yerinde değiştirir.
            max_pool_sim = 0.0
            if snap.embeddings.shape[0] > 0:
                sims = snap.embeddings @ vec
                closest_idx = int(np.argmax(sims))
                max_pool_sim = float(sims[closest_idx])
                if max_pool_sim > AUTO_COLLECT_MAX_DUPLICATE_SIM:
                    old_quality = float(snap.qualities[closest_idx])
                    old_det = float(snap_dets[closest_idx]) if closest_idx < snap_dets.shape[0] else 0.0
                    new_det = float(det_score)

                    has_det_upgrade = (
                        old_det > 0.0
                        and new_det >= old_det + 0.05
                        and quality >= old_quality * 0.95
                    )
                    has_quality_upgrade = (
                        old_quality > 0.0
                        and quality >= old_quality * 1.15
                        and new_det >= old_det - 0.02
                    )
                    if old_quality <= 0.0 or has_det_upgrade or has_quality_upgrade:
                        old_name = snap.filenames[closest_idx]
                        old_path = pool.directory / old_name
                        old_vec = snap.embeddings[closest_idx].copy()

                        new_path = self._write_face_crop(pool.directory, image, bbox)
                        if new_path is None:
                            return CollectDecision(
                                "rejected",
                                "write_failed",
                                quality=quality,
                                old_quality=old_quality,
                                angle_similarity=max_pool_sim,
                            )

                        names = list(snap.filenames)
                        embs = snap.embeddings.copy()
                        quals = snap.qualities.copy()
                        poses = snap.poses.copy()
                        dets = snap_dets.copy()
                        names[closest_idx] = new_path.name
                        embs[closest_idx] = vec
                        quals[closest_idx] = quality
                        poses[closest_idx] = pose_vec
                        dets[closest_idx] = new_det

                        if not pool.save(names, embs, quals, poses, dets):
                            self._safe_unlink(new_path)
                            return CollectDecision(
                                "rejected",
                                "metadata_save_failed",
                                quality=quality,
                                old_quality=old_quality,
                                angle_similarity=max_pool_sim,
                            )

                        self._safe_unlink(old_path)
                        logger.info(
                            "Aynı açı daha kaliteli yüzle yerinde güncellendi [%s] "
                            "(sim=%.3f, det=%.3f->%.3f, kalite=%.2f->%.2f): %s -> %s",
                            bucket_key,
                            max_pool_sim,
                            old_det,
                            new_det,
                            old_quality,
                            quality,
                            old_name,
                            new_path.name,
                        )
                        return CollectDecision(
                            "replaced",
                            "replaced_same_angle_higher_quality",
                            path=new_path,
                            replaced_path=old_path,
                            quality=quality,
                            old_quality=old_quality,
                            angle_similarity=max_pool_sim,
                            embedding=vec,
                            replaced_embedding=old_vec,
                        )

                    return CollectDecision(
                        "rejected",
                        "duplicate_in_pool",
                        quality=quality,
                        old_quality=old_quality,
                        angle_similarity=max_pool_sim,
                    )
            elif (not is_diverse_pose) and sim_val >= AUTO_COLLECT_MAX_TARGET_SIM:
                # Havuz henüz tamamen boşken ön cephedeki neredeyse birebir kopyayı alma
                return CollectDecision("rejected", "duplicate_of_target", quality=quality)

            # ==========================================================
            # MOD 1: Havuz < 200 -> Çeşitli yeni açıyı havuza ekle
            # ==========================================================
            if snap.disk_count < pool.max_images:
                new_path = self._write_face_crop(pool.directory, image, bbox)
                if new_path is None:
                    return CollectDecision("rejected", "write_failed", quality=quality)

                names = snap.filenames + [new_path.name]
                embs = np.vstack([snap.embeddings, vec[None, :]]).astype(np.float32)
                quals = np.concatenate([snap.qualities, np.array([quality], dtype=np.float32)])
                poses = np.vstack([snap.poses, pose_vec[None, :]]).astype(np.float32)
                dets = np.concatenate([snap_dets, np.array([float(det_score)], dtype=np.float32)])
                if not pool.save(names, embs, quals, poses, dets):
                    self._safe_unlink(new_path)
                    return CollectDecision("rejected", "metadata_save_failed", quality=quality)

                logger.info(
                    "Otomatik havuza çeşitli yüz eklendi [%s] (%d/%d): %s "
                    "(sim=%.3f, havuz_max_sim=%.3f, diverse_kps=%s, det=%.3f, kalite=%.2f)",
                    bucket_key,
                    snap.disk_count + 1,
                    pool.max_images,
                    new_path.name,
                    sim_val,
                    max_pool_sim,
                    is_diverse_pose,
                    det_score,
                    quality,
                )
                return CollectDecision(
                    "added",
                    "added",
                    path=new_path,
                    quality=quality,
                    angle_similarity=max_pool_sim,
                    embedding=vec,
                )

            # ==========================================================
            # MOD 2: Havuz == 200 -> Yeni farklı açıyı en tekrarlı kaydın yerine koy
            # ==========================================================
            if snap.embeddings.shape[0] == 0:
                return CollectDecision("rejected", "pool_full_no_metadata", quality=quality)

            victim_idx, pair_sim = pool._select_redundant_victim(  # noqa: SLF001
                snap.embeddings,
                snap.qualities,
                snap.poses,
            )
            old_name = snap.filenames[victim_idx]
            old_path = pool.directory / old_name
            old_quality = float(snap.qualities[victim_idx])
            old_vec = snap.embeddings[victim_idx].copy()

            new_path = self._write_face_crop(pool.directory, image, bbox)
            if new_path is None:
                return CollectDecision("rejected", "write_failed", quality=quality)

            names = list(snap.filenames)
            embs = snap.embeddings.copy()
            quals = snap.qualities.copy()
            poses = snap.poses.copy()
            dets = snap_dets.copy()
            names[victim_idx] = new_path.name
            embs[victim_idx] = vec
            quals[victim_idx] = quality
            poses[victim_idx] = pose_vec
            dets[victim_idx] = float(det_score)

            # Önce meta veri atomik olarak kaydedilir; başarısızsa yeni dosya geri
            # alınır ve eski yüz korunur (havuz asla tutarsız kalmaz).
            if not pool.save(names, embs, quals, poses, dets):
                self._safe_unlink(new_path)
                return CollectDecision("rejected", "metadata_save_failed", quality=quality)

            self._safe_unlink(old_path)
            logger.info(
                "Havuz dolu [%s] (%d/%d): en tekrarlı kayıt (çift_sim=%.3f) yeni çeşitli açıyla "
                "(havuz_max_sim=%.3f, diverse_kps=%s) değiştirildi: %s -> %s",
                bucket_key,
                pool.max_images,
                pool.max_images,
                pair_sim,
                max_pool_sim,
                is_diverse_pose,
                old_name,
                new_path.name,
            )
            return CollectDecision(
                "replaced",
                "replaced_most_redundant",
                path=new_path,
                replaced_path=old_path,
                quality=quality,
                old_quality=old_quality,
                angle_similarity=max_pool_sim,
                embedding=vec,
                replaced_embedding=old_vec,
            )

    # ------------------------------------------------------------------
    # Yardımcılar
    # ------------------------------------------------------------------

    def _write_face_crop(self, target_dir: Path, image: np.ndarray, bbox: list[int]) -> Optional[Path]:
        """Yüzü %30 kenar payıyla kırpıp benzersiz adla .jpg olarak yazar."""
        cropped = self._crop_face_with_margin(image, bbox, margin_ratio=0.30)
        if cropped is None:
            return None
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            ok, jpg_buffer = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                return None
            filename = f"auto_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.jpg"
            target_path = target_dir / filename
            target_path.write_bytes(jpg_buffer.tobytes())
            return target_path
        except Exception as exc:
            logger.warning("Otomatik yüz kırpıntısı kaydedilemedi: %s", exc)
            return None

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except OSError as exc:
            logger.warning("Havuz dosyası silinemedi (%s): %s", path, exc)

    @staticmethod
    def _crop_face_with_margin(
        image: np.ndarray,
        bbox: list[int],
        margin_ratio: float = 0.30,
    ) -> Optional[np.ndarray]:
        """
        Yüz sınırlayıcı kutusunu her yönden verilen oran (%30) kadar genişleterek
        görüntü sınırları içinde güvenli biçimde kırpar.
        """
        if bbox is None or len(bbox) != 4:
            return None

        try:
            img_h, img_w = image.shape[:2]
            x1, y1, x2, y2 = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < 16 or box_h < 16:
                return None

            pad_x = int(round(box_w * margin_ratio))
            pad_y = int(round(box_h * margin_ratio))

            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(img_w, x2 + pad_x)
            cy2 = min(img_h, y2 + pad_y)

            if cx2 <= cx1 or cy2 <= cy1:
                return None
            return np.ascontiguousarray(image[cy1:cy2, cx1:cx2])
        except Exception:
            return None
