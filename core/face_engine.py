"""
BlurGuard - Yapay Zeka Yüz Tespit ve Eşleştirme Motoru (core/face_engine.py).

Bu modül; InsightFace modellerini proje içi izole klasöre (data/models/) yükler,
Windows üzerinde CUDA/cuDNN DLL'lerini otomatik bağlayarak CUDAExecutionProvider'ı
devreye alır (CUDA yoksa hatasız biçimde CPUExecutionProvider'a düşer), çıkarım
çağrılarını threading.Lock() ile korur ve L2-normalize kosinüs benzerliği hesaplar.
"""

import os
import sys
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import onnxruntime as ort

from config import (
    CUDA_CACHE_DIR,
    DEFAULT_MODEL_NAME,
    DEFAULT_SIMILARITY_THRESHOLD,
    DETECTION_SIZE,
    MODELS_DIR,
    ROTATION_FALLBACK_ANGLES,
    SUPPORTED_MODELS,
    TARGET_EMBEDDINGS_PATH,
    get_profile_embeddings_path,
)
from core.database import DatabaseManager
from core.logger import get_logger

logger = get_logger("core.face_engine")

# Yalnızca yüz tespiti ve 512-d vektör çıkarımı yüklenir; genderage, 2d106det,
# 1k3d68 gibi gereksiz alt modeller VRAM ve açılış süresinden tasarruf için dışlanır.
ALLOWED_FACE_MODULES: tuple[str, ...] = ("detection", "recognition")
WARMUP_FRAME_SIZE: tuple[int, int] = (320, 320)

# Yanlış pozitifleri azaltan yüz kalitesi ve profil bazlı top-3 eşleşme eşikleri:
# - det_score >= 0.50 normal eşikle değerlendirilir.
# - 0.35 <= det_score < 0.50 aralığındaki zorlu/yatık/şapkalı yüzler ise yalnızca
#   çok yüksek kimlik benzerliği (max(threshold + 0.15, 0.60)) sağlarsa kabul edilir.
# - max_sim >= max(threshold + 0.15, 0.65) ise top3_mean reddi baypas edilir.
MATCH_MIN_DET_SCORE: float = 0.50
MATCH_LOW_DET_SCORE_FLOOR: float = 0.35
LOW_DET_STRICT_SIM_MARGIN: float = 0.15
LOW_DET_STRICT_SIM_FLOOR: float = 0.60
TOP3_BYPASS_SIM_MARGIN: float = 0.15
TOP3_BYPASS_SIM_FLOOR: float = 0.65
MATCH_MIN_FACE_SIZE_PX: int = 20
TOP3_MIN_VECTOR_COUNT: int = 3
TOP3_THRESHOLD_MARGIN: float = 0.08
ROTATION_FALLBACK_MIN_SIDE_PX: int = 180

# Komşu yüz korumalı asimetrik kenar payı oranları (statik: üst/yan %30, alt %15; video: yan %35)
FACE_PAD_TOP_RATIO: float = 0.30
FACE_PAD_SIDE_RATIO: float = 0.30
VIDEO_FACE_PAD_SIDE_RATIO: float = 0.35
FACE_PAD_BOTTOM_RATIO: float = 0.15

# Doğrudan ONNX Runtime oturumuyla açılacak model paket dosyaları (yalnızca tespit + tanıma)
MODEL_ONNX_FILES: dict[str, tuple[str, str]] = {
    "buffalo_l": ("det_10g.onnx", "w600k_r50.onnx"),
    "buffalo_s": ("det_500m.onnx", "w600k_mbf.onnx"),
}

# Standart 112x112 ArcFace 5-nokta referans şablonu (gözler, burun, ağız köşeleri)
ARCFACE_DST_112: np.ndarray = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _umeyama_similarity_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    5 yüz anahtar noktasını (src) hedef ArcFace şablonuna (dst) eşleyen
    2x3 benzerlik dönüşüm matrisini (ölçek + döndürme + öteleme) saf NumPy
    SVD (Umeyama yöntemi) ile hesaplar; skimage bağımlılığı gerektirmez.
    """
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    num, dim = src_f.shape

    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_demean = src_f - src_mean
    dst_demean = dst_f - dst_mean

    cov = (dst_demean.T @ src_demean) / float(num)
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(cov) < 0.0:
        d[dim - 1] = -1.0

    u_mat, s_vals, vt_mat = np.linalg.svd(cov)
    rank = int(np.linalg.matrix_rank(cov))
    if rank == 0:
        return np.full((2, 3), np.nan, dtype=np.float64)

    if rank == dim - 1:
        if np.linalg.det(u_mat) * np.linalg.det(vt_mat) > 0.0:
            rot = u_mat @ vt_mat
        else:
            saved_d = d[dim - 1]
            d[dim - 1] = -1.0
            rot = u_mat @ np.diag(d) @ vt_mat
            d[dim - 1] = saved_d
    else:
        rot = u_mat @ np.diag(d) @ vt_mat

    var_sum = float(src_demean.var(axis=0).sum())
    if var_sum <= 1e-12:
        return np.full((2, 3), np.nan, dtype=np.float64)

    scale = float(s_vals @ d) / var_sum
    translation = dst_mean - scale * (rot @ src_mean)

    mat = np.zeros((2, 3), dtype=np.float64)
    mat[:, :dim] = scale * rot
    mat[:, dim] = translation
    return mat


def _norm_crop_arcface(img: np.ndarray, landmark: np.ndarray, image_size: int = 112) -> np.ndarray:
    """5-nokta yüz işaretlerine göre görseli 112x112 ArcFace hizalı kırpıntıya çevirir."""
    ratio = float(image_size) / 112.0
    dst = ARCFACE_DST_112 * ratio
    mat = _umeyama_similarity_2d(landmark, dst)
    if not np.all(np.isfinite(mat)):
        return cv2.resize(img, (image_size, image_size))
    return cv2.warpAffine(img, mat, (image_size, image_size), borderValue=0.0)


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """SCRFD çapa merkezlerinden sol/üst/sağ/alt mesafeleri [x1, y1, x2, y2] kutularına çözer."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """SCRFD çapa merkezlerinden 5 yüz anahtar noktasının (x, y) koordinatlarını çözer."""
    preds: list[np.ndarray] = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def _nms_boxes(dets: np.ndarray, thresh: float) -> list[int]:
    """Klasik açgözlü NMS (Non-Maximum Suppression) ile çakışan yüz kutularını eler."""
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        xx1 = np.maximum(x1[idx], x1[order[1:]])
        yy1 = np.maximum(y1[idx], y1[order[1:]])
        xx2 = np.minimum(x2[idx], x2[order[1:]])
        yy2 = np.minimum(y2[idx], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[idx] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


@dataclass(slots=True)
class _DetectedFace:
    """Tek bir tespit edilen yüzün kutu, skor, 5-nokta kps ve embedding verisi."""

    bbox: np.ndarray
    kps: Optional[np.ndarray]
    det_score: float
    embedding: Optional[np.ndarray] = None


class _DirectSCRFDDetector:
    """InsightFace paketi olmadan det_10g.onnx / det_500m.onnx çalıştıran SCRFD dedektörü."""

    _dlls_preloaded: bool = False
    _global_dll_dir_handles: list[Any] = []

    def __init__(
        self,
        model_path: Path,
        providers: list[Any],
        det_size: tuple[int, int] = DETECTION_SIZE,
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
    ) -> None:
        self.model_file = str(model_path)
        self.taskname = "detection"
        self.session = ort.InferenceSession(self.model_file, providers=providers)
        self.input_size = tuple(det_size)
        self.det_thresh = float(det_thresh)
        self.nms_thresh = float(nms_thresh)
        self.input_mean = 127.5
        self.input_std = 128.0
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}

        input_cfg = self.session.get_inputs()[0]
        self.input_name = input_cfg.name
        outputs = self.session.get_outputs()
        self.output_names = [o.name for o in outputs]
        self.batched = len(outputs[0].shape) == 3

        n_out = len(outputs)
        self.use_kps = n_out in (9, 15)
        if n_out in (6, 9):
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
        elif n_out in (10, 15):
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
        else:
            raise RuntimeError(f"Desteklenmeyen SCRFD çıktı sayısı: {n_out}")

    def _forward(self, img: np.ndarray, threshold: float) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []
        input_size = (img.shape[1], img.shape[0])
        blob = cv2.dnn.blobFromImage(
            img,
            1.0 / self.input_std,
            input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=True,
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        input_height = blob.shape[2]
        input_width = blob.shape[3]
        fmc = self.fmc
        for idx, stride in enumerate(self._feat_stride_fpn):
            if self.batched:
                scores = net_outs[idx][0]
                bbox_preds = net_outs[idx + fmc][0] * stride
                kps_preds = net_outs[idx + fmc * 2][0] * stride if self.use_kps else None
            else:
                scores = net_outs[idx]
                bbox_preds = net_outs[idx + fmc] * stride
                kps_preds = net_outs[idx + fmc * 2] * stride if self.use_kps else None

            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)
            anchor_centers = self._center_cache.get(key)
            if anchor_centers is None:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                if self._num_anchors > 1:
                    anchor_centers = np.stack([anchor_centers] * self._num_anchors, axis=1).reshape((-1, 2))
                if len(self._center_cache) < 100:
                    self._center_cache[key] = anchor_centers

            pos_inds = np.where(scores >= threshold)[0]
            bboxes = _distance2bbox(anchor_centers, bbox_preds)
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            if self.use_kps and kps_preds is not None:
                kpss = _distance2kps(anchor_centers, kps_preds)
                kpss = kpss.reshape((kpss.shape[0], -1, 2))
                kpss_list.append(kpss[pos_inds])

        return scores_list, bboxes_list, kpss_list

    def detect(self, img: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """BGR görselde yüz kutularını ve 5-nokta anahtarlarını tespit eder."""
        input_size = self.input_size
        im_ratio = float(img.shape[0]) / float(img.shape[1])
        model_ratio = float(input_size[1]) / float(input_size[0])
        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = max(1, int(new_height / im_ratio))
        else:
            new_width = input_size[0]
            new_height = max(1, int(new_width * im_ratio))

        det_scale = float(new_height) / float(img.shape[0])
        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized_img

        scores_list, bboxes_list, kpss_list = self._forward(det_img, self.det_thresh)
        scores = np.vstack(scores_list)
        if scores.shape[0] == 0:
            return np.zeros((0, 5), dtype=np.float32), None

        order = scores.ravel().argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = _nms_boxes(pre_det, self.nms_thresh)
        det = pre_det[keep, :]

        kpss: Optional[np.ndarray] = None
        if self.use_kps and kpss_list:
            kpss_all = np.vstack(kpss_list) / det_scale
            kpss = kpss_all[order, :, :][keep, :, :]
        return det, kpss


class _DirectArcFaceRecognizer:
    """InsightFace paketi olmadan w600k_r50.onnx / w600k_mbf.onnx çalıştıran ArcFace çıkarıcısı."""

    _dlls_preloaded: bool = False
    _global_dll_dir_handles: list[Any] = []

    def __init__(self, model_path: Path, providers: list[Any]) -> None:
        self.model_file = str(model_path)
        self.taskname = "recognition"
        self.session = ort.InferenceSession(self.model_file, providers=providers)
        self.input_mean = 127.5
        self.input_std = 127.5

        input_cfg = self.session.get_inputs()[0]
        self.input_name = input_cfg.name
        shape = input_cfg.shape
        if len(shape) >= 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_size = (int(shape[3]), int(shape[2]))
        else:
            self.input_size = (112, 112)
        self.output_names = [o.name for o in self.session.get_outputs()]

    def get_feat(self, imgs: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """112x112 hizalı yüz görsellerinden ham 512-d ArcFace vektörü üretir."""
        batch = imgs if isinstance(imgs, list) else [imgs]
        blob = cv2.dnn.blobFromImages(
            batch,
            1.0 / self.input_std,
            self.input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=True,
        )
        return self.session.run(self.output_names, {self.input_name: blob})[0]

    def get(self, img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """Görseli 5-noktadan hizalayıp 512-d vektörü çıkarır."""
        aligned = _norm_crop_arcface(img, kps, image_size=self.input_size[0])
        return self.get_feat(aligned).flatten()


class _DirectFaceApp:
    """Yalnızca detection + recognition ONNX oturumlarını saran hafif FaceAnalysis eşdeğeri."""

    _dlls_preloaded: bool = False
    _global_dll_dir_handles: list[Any] = []

    def __init__(self, det_model: _DirectSCRFDDetector, rec_model: _DirectArcFaceRecognizer) -> None:
        self.det_model = det_model
        self.rec_model = rec_model
        self.models: dict[str, Any] = {
            "detection": det_model,
            "recognition": rec_model,
        }

    def get(self, img: np.ndarray) -> list[_DetectedFace]:
        bboxes, kpss = self.det_model.detect(img)
        if bboxes.shape[0] == 0:
            return []
        faces: list[_DetectedFace] = []
        for idx in range(bboxes.shape[0]):
            bbox = bboxes[idx, 0:4]
            det_score = float(bboxes[idx, 4])
            kps = kpss[idx] if kpss is not None else None
            if kps is None:
                continue
            emb = self.rec_model.get(img, kps)
            faces.append(
                _DetectedFace(
                    bbox=bbox,
                    kps=kps,
                    det_score=det_score,
                    embedding=emb,
                )
            )
        return faces


def expand_and_clamp_boxes(
    matched_bboxes: list[Any],
    unmatched_bboxes: list[Any],
    img_w: int,
    img_h: int,
    pad_top: float = FACE_PAD_TOP_RATIO,
    pad_bottom: float = FACE_PAD_BOTTOM_RATIO,
    pad_side: Optional[float] = None,
    is_video: bool = False,
) -> list[list[float]]:
    """
    Eşleşen yüz kutularına asimetrik kenar payı (statik: üst/sol/sağ=%30, alt=%15;
    video: sol/sağ=%35, üst=%30, alt=%15) ekler; aynı karedeki eşleşmeyen geçerli
    yüz kutularıyla çakışan kenarları komşu yüz sınırına kadar kırpar (ham eşleşen
    kutuyu asla daraltmaz) ve [0.0, 1.0] aralığında normalize edilmiş koordinat
    listesi döndürür.
    """
    if img_w <= 0 or img_h <= 0 or not matched_bboxes:
        return []

    effective_pad_side = (
        float(pad_side)
        if pad_side is not None
        else (VIDEO_FACE_PAD_SIDE_RATIO if is_video else FACE_PAD_SIDE_RATIO)
    )

    w = float(img_w)
    h = float(img_h)

    valid_unmatched: list[tuple[float, float, float, float]] = []
    for ub in unmatched_bboxes or []:
        if ub is None or len(ub) < 4:
            continue
        try:
            ux1 = max(0.0, min(w, float(ub[0])))
            uy1 = max(0.0, min(h, float(ub[1])))
            ux2 = max(0.0, min(w, float(ub[2])))
            uy2 = max(0.0, min(h, float(ub[3])))
        except (TypeError, ValueError):
            continue
        if ux2 > ux1 and uy2 > uy1:
            valid_unmatched.append((ux1, uy1, ux2, uy2))

    normalized_boxes: list[list[float]] = []
    for mb in matched_bboxes:
        if mb is None or len(mb) < 4:
            continue
        try:
            rx1 = max(0.0, min(w, float(mb[0])))
            ry1 = max(0.0, min(h, float(mb[1])))
            rx2 = max(0.0, min(w, float(mb[2])))
            ry2 = max(0.0, min(h, float(mb[3])))
        except (TypeError, ValueError):
            continue

        bw = rx2 - rx1
        bh = ry2 - ry1
        if bw <= 0.0 or bh <= 0.0:
            continue

        px1 = max(0.0, rx1 - bw * effective_pad_side)
        px2 = min(w, rx2 + bw * effective_pad_side)
        py1 = max(0.0, ry1 - bh * float(pad_top))
        py2 = min(h, ry2 + bh * float(pad_bottom))

        mcx = 0.5 * (rx1 + rx2)
        mcy = 0.5 * (ry1 + ry2)

        for ux1, uy1, ux2, uy2 in valid_unmatched:
            if min(px2, ux2) <= max(px1, ux1) or min(py2, uy2) <= max(py1, uy1):
                continue

            # Durum A: Ham kutular ayrık ise komşuya taşmayan en az alan kaybettiren kesimi seç.
            candidates: list[tuple[float, float, float, float, float]] = []
            if rx2 <= ux1 and px2 > ux1:
                new_px2 = max(rx2, min(px2, ux1))
                loss = (px2 - new_px2) * (py2 - py1)
                candidates.append((loss, px1, py1, new_px2, py2))
            if ux2 <= rx1 and px1 < ux2:
                new_px1 = min(rx1, max(px1, ux2))
                loss = (new_px1 - px1) * (py2 - py1)
                candidates.append((loss, new_px1, py1, px2, py2))
            if ry2 <= uy1 and py2 > uy1:
                new_py2 = max(ry2, min(py2, uy1))
                loss = (px2 - px1) * (py2 - new_py2)
                candidates.append((loss, px1, py1, px2, new_py2))
            if uy2 <= ry1 and py1 < uy2:
                new_py1 = min(ry1, max(py1, uy2))
                loss = (px2 - px1) * (new_py1 - py1)
                candidates.append((loss, px1, new_py1, px2, py2))

            if candidates:
                candidates.sort(key=lambda item: item[0])
                _, px1, py1, px2, py2 = candidates[0]
            else:
                # Durum B: Ham kutular zaten kısmen örtüşüyorsa, komşu yönündeki padding'i
                # ham kutu sınırına geri çek (ham yüz kutusunu asla daraltma).
                ucx = 0.5 * (ux1 + ux2)
                ucy = 0.5 * (uy1 + uy2)
                dx = ucx - mcx
                dy = ucy - mcy
                if abs(dx) >= abs(dy):
                    if dx >= 0.0:
                        px2 = min(px2, rx2)
                    else:
                        px1 = max(px1, rx1)
                else:
                    if dy >= 0.0:
                        py2 = min(py2, ry2)
                    else:
                        py1 = max(py1, ry1)

        nx1 = max(0.0, min(1.0, px1 / w))
        ny1 = max(0.0, min(1.0, py1 / h))
        nx2 = max(0.0, min(1.0, px2 / w))
        ny2 = max(0.0, min(1.0, py2 / h))
        if nx2 > nx1 and ny2 > ny1:
            normalized_boxes.append([round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)])

    return normalized_boxes


class FaceEngine:
    """
    InsightFace + ONNX Runtime tabanlı, thread-safe yüz tespit ve vektör
    eşleştirme motoru.
    """

    _dlls_preloaded: bool = False
    _global_dll_dir_handles: list[Any] = []

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        embeddings_path: Path = TARGET_EMBEDDINGS_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        database: Optional[DatabaseManager] = None,
    ) -> None:
        """
        Yüz motoru örneğini hazırlar (henüz modeli VRAM'e yüklemez; load_model ile yüklenir).

        Args:
            models_dir: InsightFace model dosyalarının saklanacağı yerel klasör.
            embeddings_path: Tekil geriye uyumluluk için hedef vektör bankası (.npy) yolu.
            model_name: Varsayılan model paketi ('buffalo_l' veya 'buffalo_s').
            database: Çoklu aktif profil vektörlerini okumak için DatabaseManager örneği.
        """
        self._models_dir: Path = Path(models_dir)
        self._embeddings_path: Path = Path(embeddings_path)
        self._database: Optional[DatabaseManager] = database
        self._model_name: str = (
            model_name if model_name in SUPPORTED_MODELS else DEFAULT_MODEL_NAME
        )

        # ONNX Runtime GPU oturumları aynı anda birden fazla thread'den çağrıldığında
        # VRAM bellek çakışması yaşayabileceği için çıkarım ve model yükleme kilitlenir.
        self._inference_lock = threading.Lock()
        # Hot reload (target_embeddings.npy yenileme) sırasında okuma-yazma güvenliği sağlar.
        self._embeddings_lock = threading.RLock()

        self._app: Optional[Any] = None
        self._active_provider: str = "None"
        self._model_ready: bool = False
        self._target_embeddings: Optional[np.ndarray] = None
        # Her vektör satırının hangi profile_id'ye ait olduğunu tutan eşleme listesi
        self._embedding_profile_ids: list[str] = []
        # Her aktif profilin birleşik matristeki (profile_id, start_idx, end_idx) dilimi
        self._profile_slices: list[tuple[str, int, int]] = []
        self._active_profile_count: int = 0
        self._warmup_completed: bool = False
        # Windows'ta eklenen DLL dizin tanıtıcılarını çöp toplayıcı silmesin diye saklıyoruz.
        self._dll_dir_handles: list[Any] = []

    # ------------------------------------------------------------------
    # Salt Okunur Durum Özellikleri (API /status ve UI Durum Kartı İçin)
    # ------------------------------------------------------------------

    @property
    def model_ready(self) -> bool:
        """InsightFace modelinin belleğe başarıyla yüklenip yüklenmediğini döner."""
        return self._model_ready and self._app is not None

    @property
    def provider(self) -> str:
        """Aktif ONNX çalıştırma sağlayıcısını ('CUDAExecutionProvider' vb.) döner."""
        return self._active_provider

    @property
    def model_name(self) -> str:
        """Yüklü veya seçili InsightFace model paket adını döner."""
        return self._model_name

    @property
    def embedding_count(self) -> int:
        """Bellekte yüklü hedef yüz temsilci vektörlerinin sayısını döner."""
        with self._embeddings_lock:
            if self._target_embeddings is None:
                return 0
            return int(self._target_embeddings.shape[0])

    @property
    def has_embeddings(self) -> bool:
        """En az 1 adet hedef yüz vektörünün bellekte yüklü olup olmadığını döner."""
        return self.embedding_count > 0

    @property
    def is_ready_for_blocking(self) -> bool:
        """Hem modelin hem de hedef vektör bankasının engellemeye hazır olup olmadığını döner."""
        return self.model_ready and self.has_embeddings

    @property
    def active_profile_count(self) -> int:
        """Bellekte vektörü yüklü olan aktif profil sayısını döner."""
        with self._embeddings_lock:
            return self._active_profile_count

    @property
    def warmup_completed(self) -> bool:
        """Model hazırlığı sonrası dummy kare ön-ısıtmasının tamamlanıp tamamlanmadığını döner."""
        return self._warmup_completed

    @property
    def loaded_modules(self) -> list[str]:
        """Yüklü InsightFace alt modüllerinin ('detection', 'recognition') listesini döner."""
        if self._app is None:
            return []
        models_dict = getattr(self._app, "models", None)
        return list(models_dict.keys()) if isinstance(models_dict, dict) else []

    # ------------------------------------------------------------------
    # Model Yükleme ve GPU/CPU Sağlayıcı Yönetimi
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_nvidia_dll_dirs(extra_roots: Optional[list[Path]] = None) -> list[Path]:
        """
        Frozen (_MEIPASS / _internal) ve geliştirme (.venv site-packages)
        ortamlarında NVIDIA CUDA/cuDNN DLL dizinlerini sırayla ve tekilleştirerek toplar.
        """
        candidate_roots: list[Path] = []
        if extra_roots:
            candidate_roots.extend(Path(r) for r in extra_roots if r)

        if getattr(sys, "frozen", False):
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                candidate_roots.append(Path(meipass))
            exe_dir = Path(sys.executable).resolve().parent
            candidate_roots.append(exe_dir / "_internal")
            candidate_roots.append(exe_dir)

        for entry in sys.path:
            if entry:
                candidate_roots.append(Path(entry))

        dll_dirs: list[Path] = []
        seen: set[str] = set()

        def _add_dir(path_obj: Path) -> None:
            try:
                if not path_obj.is_dir():
                    return
                resolved = path_obj.resolve()
                key = str(resolved).lower()
                if key not in seen:
                    seen.add(key)
                    dll_dirs.append(resolved)
            except OSError:
                pass

        for root in candidate_roots:
            if not root.is_dir():
                continue
            nvidia_root = root / "nvidia"
            if nvidia_root.is_dir():
                for bin_dir in sorted(nvidia_root.glob("*/bin")):
                    _add_dir(bin_dir)
            if (
                any(root.glob("cudart64_*.dll"))
                or any(root.glob("cudnn64_*.dll"))
                or any(root.glob("cublas64_*.dll"))
            ):
                _add_dir(root)

        return dll_dirs

    def _preload_nvidia_dlls(self) -> None:
        """
        Ensure persistent CUDA compute cache env vars and register frozen
        (_MEIPASS/_internal) or pip-installed nvidia-*-cu12 DLL directories on
        Windows before ONNX Runtime loads CUDA.
        """
        try:
            CUDA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        os.environ.setdefault("CUDA_CACHE_DISABLE", "0")
        os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
        os.environ.setdefault("CUDA_CACHE_PATH", str(CUDA_CACHE_DIR))

        if sys.platform != "win32" or FaceEngine._dlls_preloaded:
            return

        dll_dirs = self._collect_nvidia_dll_dirs()
        current_path = os.environ.get("PATH", "")
        path_parts = [p for p in current_path.split(os.pathsep) if p]
        path_lower = {p.lower() for p in path_parts}

        for bin_dir in dll_dirs:
            bin_str = str(bin_dir)
            if bin_str.lower() not in path_lower:
                path_parts.insert(0, bin_str)
                path_lower.add(bin_str.lower())
            if hasattr(os, "add_dll_directory"):
                try:
                    handle = os.add_dll_directory(bin_str)
                    self._dll_dir_handles.append(handle)
                    FaceEngine._global_dll_dir_handles.append(handle)
                except OSError:
                    pass

        os.environ["PATH"] = os.pathsep.join(path_parts)

        try:
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
        except Exception as exc:
            logger.debug("ort.preload_dlls warning (ignorable): %s", exc)

        # Frozen modda DLL'leri bağımlılık sırasıyla doğrudan WinDLL ile ön yükle;
        # GPU/sürücü olmayan sistemlerde OSError sessizce yakalanır ve CPU yedeği çalışır.
        preload_patterns = (
            "cudart64_*.dll",
            "cublasLt64_*.dll",
            "cublas64_*.dll",
            "cufft64_*.dll",
            "nvrtc-builtins64_*.dll",
            "nvrtc64_*.dll",
            "cudnn_graph64_*.dll",
            "cudnn_ops64_*.dll",
            "cudnn_heuristic64_*.dll",
            "cudnn_cnn64_*.dll",
            "cudnn_adv64_*.dll",
            "cudnn_engines_precompiled64_*.dll",
            "cudnn_engines_runtime_compiled64_*.dll",
            "cudnn_engines_tensor_ir64_*.dll",
            "cudnn_ext64_*.dll",
            "cudnn64_*.dll",
        )
        try:
            import ctypes

            for pattern in preload_patterns:
                for bin_dir in dll_dirs:
                    for dll_file in sorted(bin_dir.glob(pattern)):
                        try:
                            ctypes.WinDLL(str(dll_file))
                        except OSError:
                            pass
        except Exception as exc:
            logger.debug("NVIDIA DLL preload warning: %s", exc)
        FaceEngine._dlls_preloaded = True

    def load_model(
        self,
        model_name: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """
        Load detection and recognition ONNX sessions into data/models/ with
        automatic CUDA -> CPU fallback.
        """
        if model_name:
            if model_name not in SUPPORTED_MODELS:
                logger.warning(
                    "Invalid model name '%s', falling back to '%s'.",
                    model_name,
                    DEFAULT_MODEL_NAME,
                )
                self._model_name = DEFAULT_MODEL_NAME
            else:
                self._model_name = model_name

        with self._inference_lock:
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._model_ready = False
            self._warmup_completed = False
            self._active_provider = "None"
            self._models_dir.mkdir(parents=True, exist_ok=True)
            self._preload_nvidia_dlls()
            if cancel_event is not None and cancel_event.is_set():
                return False

            available_providers = ort.get_available_providers()
            logger.info("ONNX Runtime available providers: %s", available_providers)

            if "CUDAExecutionProvider" in available_providers:
                cuda_providers: list[Any] = [
                    (
                        "CUDAExecutionProvider",
                        {
                            "cudnn_conv_algo_search": "HEURISTIC",
                            "arena_extend_strategy": "kSameAsRequested",
                        },
                    ),
                    "CPUExecutionProvider",
                ]
                init_kwargs: dict[str, Any] = {
                    "providers": cuda_providers,
                    "ctx_id": 0,
                }
                if cancel_event is not None:
                    init_kwargs["cancel_event"] = cancel_event
                if self._try_init_face_analysis(**init_kwargs):
                    self.reload_embeddings()
                    return True
                if cancel_event is not None and cancel_event.is_set():
                    return False
                logger.warning(
                    "CUDAExecutionProvider failed to initialize; falling back to CPUExecutionProvider."
                )

            cpu_kwargs: dict[str, Any] = {
                "providers": ["CPUExecutionProvider"],
                "ctx_id": -1,
            }
            if cancel_event is not None:
                cpu_kwargs["cancel_event"] = cancel_event
            if self._try_init_face_analysis(**cpu_kwargs):
                self.reload_embeddings()
                return True

            logger.error("Failed to initialize ONNX face model on both GPU and CPU.")
            return False

    def _download_model_onnx_files(self, det_name: str, rec_name: str) -> tuple[Path, Path]:
        """
        İlk kurulumda diskte model yoksa resmi InsightFace v0.7 sürüm arşivinden
        yalnızca gerekli detection ve recognition .onnx dosyalarını indirip çıkarır.
        """
        import requests

        models_root = self._models_dir / "models"
        target_dir = models_root / self._model_name
        target_dir.mkdir(parents=True, exist_ok=True)
        temp_zip = models_root / f"{self._model_name}.zip.part"
        url = f"https://github.com/deepinsight/insightface/releases/download/v0.7/{self._model_name}.zip"

        logger.info("Model paketi indiriliyor: %s -> %s", url, target_dir)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as resp:
                resp.raise_for_status()
                with open(temp_zip, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)

            with zipfile.ZipFile(temp_zip, "r") as zf:
                for member in zf.namelist():
                    base_name = Path(member).name
                    if base_name in (det_name, rec_name):
                        out_file = target_dir / base_name
                        tmp_out = target_dir / f"{base_name}.tmp"
                        tmp_out.write_bytes(zf.read(member))
                        tmp_out.replace(out_file)
        except Exception as exc:
            raise RuntimeError(
                f"'{self._model_name}' model dosyaları indirilemedi/çıkarılamadı: {exc}"
            ) from exc
        finally:
            if temp_zip.exists():
                try:
                    temp_zip.unlink()
                except OSError:
                    pass

        det_path = target_dir / det_name
        rec_path = target_dir / rec_name
        if not (det_path.is_file() and rec_path.is_file()):
            raise RuntimeError(
                f"İndirilen '{self._model_name}' arşivinde {det_name} veya {rec_name} bulunamadı."
            )
        return det_path, rec_path

    def _resolve_model_onnx_paths(self) -> tuple[Path, Path]:
        """
        Seçili model paketi (buffalo_l / buffalo_s) için yalnızca detection ve
        recognition .onnx dosya yollarını bulur. Dosyalar diskte yoksa arşivden
        çıkarır veya resmi sürümden yalnızca gerekli .onnx dosyalarını indirir.
        """
        det_name, rec_name = MODEL_ONNX_FILES.get(
            self._model_name, MODEL_ONNX_FILES[DEFAULT_MODEL_NAME]
        )
        candidate_dirs = (
            self._models_dir / "models" / self._model_name,
            self._models_dir / self._model_name,
        )
        for model_dir in candidate_dirs:
            det_path = model_dir / det_name
            rec_path = model_dir / rec_name
            if det_path.is_file() and rec_path.is_file():
                return det_path, rec_path

        # Diskte zip arşivi varsa sadece ihtiyacımız olan 2 ONNX dosyasını çıkar
        for zip_root in (self._models_dir / "models", self._models_dir):
            zip_path = zip_root / f"{self._model_name}.zip"
            if zip_path.is_file():
                target_dir = zip_root / self._model_name
                target_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.namelist():
                        base_name = Path(member).name
                        if base_name in (det_name, rec_name):
                            out_file = target_dir / base_name
                            if not out_file.is_file():
                                out_file.write_bytes(zf.read(member))
                det_path = target_dir / det_name
                rec_path = target_dir / rec_name
                if det_path.is_file() and rec_path.is_file():
                    return det_path, rec_path

        # İlk kurulumda model hiç indirilmemişse doğrudan resmi zip'ten gerekli 2 ONNX'i indir
        return self._download_model_onnx_files(det_name, rec_name)

    def _try_init_face_analysis(
        self,
        providers: list[Any],
        ctx_id: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """
        Initialize direct detection + recognition ONNX sessions, verify the active
        execution provider, and run a 320x320 warmup pass.
        """
        try:
            ort.set_default_logger_severity(3)
            effective_providers: list[Any] = (
                ["CPUExecutionProvider"] if ctx_id < 0 else list(providers)
            )
            det_path, rec_path = self._resolve_model_onnx_paths()
            if not det_path.is_file() or not rec_path.is_file():
                raise FileNotFoundError(f"ONNX model files not found: {det_path}, {rec_path}")

            if cancel_event is not None and cancel_event.is_set():
                return False
            det_model = _DirectSCRFDDetector(
                model_path=det_path,
                providers=effective_providers,
                det_size=DETECTION_SIZE,
            )
            if cancel_event is not None and cancel_event.is_set():
                return False
            rec_model = _DirectArcFaceRecognizer(
                model_path=rec_path,
                providers=effective_providers,
            )
            app = _DirectFaceApp(det_model=det_model, rec_model=rec_model)

            requested_names = [
                p[0] if isinstance(p, tuple) else str(p) for p in effective_providers
            ]
            detected_providers = self._inspect_active_providers(app)
            if (
                "CUDAExecutionProvider" in requested_names
                and "CUDAExecutionProvider" not in detected_providers
            ):
                logger.warning(
                    "CUDAExecutionProvider requested but ONNX sessions fell back to %s.",
                    detected_providers,
                )
                return False

            if cancel_event is not None and cancel_event.is_set():
                return False
            warm_h, warm_w = WARMUP_FRAME_SIZE
            dummy_frame = np.zeros((warm_h, warm_w, 3), dtype=np.uint8)
            app.get(dummy_frame)

            if cancel_event is not None and cancel_event.is_set():
                return False
            if hasattr(rec_model, "get_feat"):
                try:
                    dummy_face = np.zeros((112, 112, 3), dtype=np.uint8)
                    rec_model.get_feat(dummy_face)
                except Exception as rec_exc:
                    logger.debug("Recognition warmup warning: %s", rec_exc)

            if cancel_event is not None and cancel_event.is_set():
                return False

            self._app = app
            self._active_provider = (
                "CUDAExecutionProvider"
                if "CUDAExecutionProvider" in detected_providers
                else "CPUExecutionProvider"
            )
            self._warmup_completed = True
            self._model_ready = True
            logger.info(
                "Doğrudan ONNX '%s' modeli hazır (Sağlayıcı: %s, Modüller: %s, Dizin: %s).",
                self._model_name,
                self._active_provider,
                list(app.models.keys()),
                self._models_dir,
            )
            return True
        except Exception as exc:
            logger.warning(
                "Doğrudan ONNX model başlatma hatası (providers=%s, ctx_id=%d): %s",
                providers,
                ctx_id,
                exc,
            )
            self._app = None
            self._warmup_completed = False
            self._model_ready = False
            return False

    @staticmethod
    def _inspect_active_providers(app: Any) -> list[str]:
        """Yüklenmiş InsightFace alt modellerinin kullandığı ONNX sağlayıcılarını toplar."""
        active: list[str] = []
        try:
            models_dict = getattr(app, "models", {})
            if isinstance(models_dict, dict):
                for task_model in models_dict.values():
                    session = getattr(task_model, "session", None)
                    if session is not None and hasattr(session, "get_providers"):
                        for prov in session.get_providers():
                            if prov not in active:
                                active.append(prov)
        except Exception:
            pass
        return active

    # ------------------------------------------------------------------
    # Vektör Yönetimi ve Hot Reload
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_embedding(embedding: np.ndarray) -> Optional[np.ndarray]:
        """
        512 boyutlu yüz gömme vektörünü birim çembere (L2 norm = 1.0) normalize eder.

        L2-normalize iki vektörün iç çarpımı (dot product), doğrudan aralarındaki
        kosinüs benzerliğine eşittir; böylece eşleştirme tek matris çarpımına iner.
        """
        if embedding is None:
            return None
        try:
            vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(norm) or norm <= 1e-8:
                return None
            normalized = vec / norm
            if not np.all(np.isfinite(normalized)):
                return None
            return normalized.astype(np.float32, copy=False)
        except Exception as exc:
            logger.debug("Vektör L2 normalizasyon hatası: %s", exc)
            return None

    @staticmethod
    def _load_single_npy_matrix(target_path: Path) -> Optional[np.ndarray]:
        """Tek bir .npy dosyasını okuyup L2-normalize (N, 512) float32 matrise çevirir."""
        if not target_path.is_file():
            return None

        loaded = np.load(str(target_path), allow_pickle=False)
        matrix = np.asarray(loaded, dtype=np.float32)

        if matrix.ndim == 1 and matrix.size > 0:
            matrix = matrix.reshape(1, -1)

        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != 512:
            logger.error(
                "Geçersiz embedding matris boyutu (%s): %s",
                matrix.shape,
                target_path,
            )
            return None

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        valid_mask = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-8)
        if not np.any(valid_mask):
            return None

        return np.ascontiguousarray(matrix[valid_mask] / norms[valid_mask], dtype=np.float32)

    def reload_embeddings(self, embeddings_path: Optional[Path] = None) -> int:
        """
        Çoklu profil modunda veritabanındaki tüm aktif (enabled=1) profillerin
        target_embeddings.npy dosyalarını bellekte birleştirir (Hot Reload).

        embeddings_path açıkça verilmişse tekil mod uyumluluğu için yalnızca o
        dosyayı belleğe yükler.

        Returns:
            Belleğe yüklenen toplam geçerli temsilci vektör sayısı.
        """
        with self._embeddings_lock:
            # 1. Tekil dosya yolu açıkça verilmişse doğrudan yükle
            if embeddings_path is not None:
                target_path = Path(embeddings_path)
                try:
                    matrix = self._load_single_npy_matrix(target_path)
                    if matrix is None:
                        self._target_embeddings = None
                        self._embedding_profile_ids = []
                        self._profile_slices = []
                        self._active_profile_count = 0
                        return 0
                    count = int(matrix.shape[0])
                    self._target_embeddings = matrix
                    self._embedding_profile_ids = ["default"] * count
                    self._profile_slices = [("default", 0, count)]
                    self._active_profile_count = 1
                    logger.info("Tekil vektör bankası yüklendi: %d vektör (%s).", count, target_path)
                    return count
                except Exception as exc:
                    logger.error("Embedding dosyası yüklenemedi (%s): %s", target_path, exc)
                    self._target_embeddings = None
                    self._embedding_profile_ids = []
                    self._profile_slices = []
                    self._active_profile_count = 0
                    return 0

            # 2. Çoklu profil modu: Yalnızca enabled=1 profillerin vektörlerini birleştir
            if self._database is not None:
                all_profiles = self._database.list_profiles(only_enabled=False)
                if all_profiles:
                    active_profiles = [p for p in all_profiles if p["enabled"]]
                    matrices: list[np.ndarray] = []
                    owner_ids: list[str] = []
                    slices: list[tuple[str, int, int]] = []
                    loaded_profiles = 0
                    cursor = 0

                    for profile in active_profiles:
                        pid = profile["id"]
                        npy_path = get_profile_embeddings_path(pid)
                        try:
                            mat = self._load_single_npy_matrix(npy_path)
                            if mat is None:
                                continue
                            rows_cnt = int(mat.shape[0])
                            matrices.append(mat)
                            owner_ids.extend([pid] * rows_cnt)
                            slices.append((pid, cursor, cursor + rows_cnt))
                            cursor += rows_cnt
                            loaded_profiles += 1
                        except Exception as exc:
                            logger.error("Profil vektörü yüklenemedi (id=%s): %s", pid, exc)

                    if not matrices:
                        self._target_embeddings = None
                        self._embedding_profile_ids = []
                        self._profile_slices = []
                        self._active_profile_count = 0
                        logger.info("Belleğe yüklenecek aktif profil vektörü bulunamadı.")
                        return 0

                    self._target_embeddings = np.ascontiguousarray(
                        np.vstack(matrices),
                        dtype=np.float32,
                    )
                    self._embedding_profile_ids = owner_ids
                    self._profile_slices = slices
                    self._active_profile_count = loaded_profiles
                    total_count = int(self._target_embeddings.shape[0])
                    logger.info(
                        "Çoklu profil vektör bankası yüklendi: %d aktif profilden toplam %d vektör.",
                        loaded_profiles,
                        total_count,
                    )
                    return total_count

            # 3. DB boşsa ve eski tekil dosya mevcutsa geriye uyumlu yükle
            try:
                matrix = self._load_single_npy_matrix(self._embeddings_path)
                if matrix is None:
                    self._target_embeddings = None
                    self._embedding_profile_ids = []
                    self._profile_slices = []
                    self._active_profile_count = 0
                    logger.info("Hedef vektör dosyası henüz mevcut değil; eğitim bekleniyor.")
                    return 0
                count = int(matrix.shape[0])
                self._target_embeddings = matrix
                self._embedding_profile_ids = ["default"] * count
                self._profile_slices = [("default", 0, count)]
                self._active_profile_count = 1
                return count
            except Exception as exc:
                logger.error("Varsayılan embedding dosyası yüklenemedi: %s", exc)
                self._target_embeddings = None
                self._embedding_profile_ids = []
                self._profile_slices = []
                self._active_profile_count = 0
                return 0

    # ------------------------------------------------------------------
    # Thread-Safe Yüz Çıkarımı ve Kosinüs Benzerliği Eşleştirmesi
    # ------------------------------------------------------------------

    def extract_faces(self, image: np.ndarray) -> list[dict[str, Any]]:
        """
        Detect all faces in a BGR image and return bounding boxes, confidence
        scores, and L2-normalized 512-d embeddings.

        Shared by real-time inference and the training pipeline (trainer.py).
        """
        if not self.model_ready or self._app is None:
            return []
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return []

        try:
            # ONNX Runtime çıkarımını kilit içinde çalıştırarak VRAM çakışmasını önleriz.
            with self._inference_lock:
                raw_faces = self._app.get(image)
        except Exception as exc:
            logger.error("InsightFace çıkarım hatası: %s", exc)
            return []

        extracted: list[dict[str, Any]] = []
        for face in raw_faces:
            raw_emb = getattr(face, "embedding", None)
            if raw_emb is None:
                raw_emb = getattr(face, "normed_embedding", None)
            norm_emb = self.normalize_embedding(raw_emb)
            if norm_emb is None:
                continue

            det_score = float(getattr(face, "det_score", 0.0))
            bbox_raw = getattr(face, "bbox", None)
            bbox = (
                [int(round(float(coord))) for coord in bbox_raw]
                if bbox_raw is not None
                else [0, 0, 0, 0]
            )
            kps_raw = getattr(face, "kps", None)
            kps = None
            if kps_raw is not None:
                try:
                    kps_arr = np.asarray(kps_raw, dtype=np.float32)
                    if kps_arr.ndim == 2 and kps_arr.shape[0] >= 3 and kps_arr.shape[1] >= 2:
                        kps = kps_arr
                except Exception:
                    kps = None
            extracted.append(
                {
                    "bbox": bbox,
                    "det_score": det_score,
                    "embedding": norm_emb,
                    "kps": kps,
                }
            )
        return extracted

    @staticmethod
    def rotate_image_bound(image: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Görüntüyü köşeleri kırpmadan verilen açı (derece) kadar döndürür ve
        (dondurulmus_goruntu, 2x3_afin_matrisi) ikilisini döndürür.
        """
        h, w = image.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        mat = cv2.getRotationMatrix2D((cx, cy), float(angle_deg), 1.0)
        cos_v = abs(float(mat[0, 0]))
        sin_v = abs(float(mat[0, 1]))
        new_w = max(1, int(round((h * sin_v) + (w * cos_v))))
        new_h = max(1, int(round((h * cos_v) + (w * sin_v))))
        mat[0, 2] += (new_w * 0.5) - cx
        mat[1, 2] += (new_h * 0.5) - cy
        rotated = cv2.warpAffine(
            image,
            mat,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated, mat

    def extract_faces_with_rotation_fallback(
        self,
        image: np.ndarray,
        angles: tuple[float, ...] = ROTATION_FALLBACK_ANGLES,
    ) -> list[dict[str, Any]]:
        """
        Önce orijinal görselde yüz arar; 0 yüz bulunursa aşırı yatık yüzleri
        yakalamak için ±35° döndürmeyle yedek tarama yapar ve kutu/kps
        koordinatlarını orijinal görsel uzayına geri eşler.
        """
        faces = self.extract_faces(image)
        if faces:
            return faces
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return []

        img_h, img_w = image.shape[:2]
        theta = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)

        for angle in angles:
            try:
                rotated, mat = self.rotate_image_bound(image, float(angle))
            except Exception as exc:
                logger.debug("Görsel döndürme hatası (açı=%.1f): %s", angle, exc)
                continue

            rot_faces = self.extract_faces(rotated)
            if not rot_faces:
                continue

            inv_mat = cv2.invertAffineTransform(mat)
            mapped_faces: list[dict[str, Any]] = []
            for rface in rot_faces:
                rbbox = rface.get("bbox") or [0, 0, 0, 0]
                rx1, ry1, rx2, ry2 = (float(rbbox[0]), float(rbbox[1]), float(rbbox[2]), float(rbbox[3]))
                if rx2 <= rx1 or ry2 <= ry1:
                    continue

                # Döndürülmüş dikdörtgenin köşeleri orijinalde aşırı şişme yapabileceği için
                # iç teğet elips üzerindeki 16 noktayı geri eşleyip sıkı sınırlayıcı kutu çıkarıyoruz.
                rcx = 0.5 * (rx1 + rx2)
                rcy = 0.5 * (ry1 + ry2)
                half_w = 0.5 * (rx2 - rx1)
                half_h = 0.5 * (ry2 - ry1)
                pts = np.column_stack(
                    [
                        rcx + half_w * np.cos(theta),
                        rcy + half_h * np.sin(theta),
                        np.ones_like(theta),
                    ]
                )
                orig_pts = pts @ inv_mat.T
                ox1 = max(0, min(img_w - 1, int(round(float(np.min(orig_pts[:, 0]))))))
                oy1 = max(0, min(img_h - 1, int(round(float(np.min(orig_pts[:, 1]))))))
                ox2 = max(0, min(img_w, int(round(float(np.max(orig_pts[:, 0]))))))
                oy2 = max(0, min(img_h, int(round(float(np.max(orig_pts[:, 1]))))))
                if ox2 <= ox1 or oy2 <= oy1:
                    continue

                orig_kps = None
                rkps = rface.get("kps")
                if rkps is not None:
                    try:
                        kps_arr = np.asarray(rkps, dtype=np.float32)
                        if kps_arr.ndim == 2 and kps_arr.shape[1] >= 2:
                            hom_kps = np.hstack([kps_arr[:, :2], np.ones((kps_arr.shape[0], 1), dtype=np.float32)])
                            orig_kps = (hom_kps @ inv_mat.T).astype(np.float32)
                    except Exception:
                        orig_kps = None

                mapped_faces.append(
                    {
                        "bbox": [ox1, oy1, ox2, oy2],
                        "det_score": float(rface.get("det_score", 0.0)),
                        "embedding": rface["embedding"],
                        "kps": orig_kps,
                        "rotated_angle": float(angle),
                        "rotated_image": rotated,
                        "rotated_bbox": [int(round(rx1)), int(round(ry1)), int(round(rx2)), int(round(ry2))],
                    }
                )

            if mapped_faces:
                logger.debug("±35° yedek taramada %d yüz bulundu (açı=%.1f°).", len(mapped_faces), angle)
                return mapped_faces

        return []

    @staticmethod
    def is_face_valid_for_matching(det_score: float, bbox: Any) -> bool:
        """
        Çok düşük tespit güvenli (det_score < 0.35) veya çok küçük/bulanık (< 20x20 px)
        yüz tespitlerini eşleştirmeye sokmadan önce eler.
        0.35 <= det_score < 0.50 aralığı ise match_embedding_detailed içinde sıkı
        kimlik benzerliği kapısıyla (max(threshold + 0.15, 0.60)) değerlendirilir.
        """
        try:
            if float(det_score) < MATCH_LOW_DET_SCORE_FLOOR:
                return False
            if bbox is None or len(bbox) < 4:
                return False
            width = float(bbox[2]) - float(bbox[0])
            height = float(bbox[3]) - float(bbox[1])
            return width >= MATCH_MIN_FACE_SIZE_PX and height >= MATCH_MIN_FACE_SIZE_PX
        except (TypeError, ValueError):
            return False

    def match_embedding_detailed(
        self,
        norm_embedding: np.ndarray,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        det_score: Optional[float] = None,
    ) -> tuple[bool, float, Optional[str]]:
        """
        Tek bir L2-normalize yüz vektörünü tüm aktif profillerin birleştirilmiş
        hedef matrisiyle karşılaştırır ve eşleşen profil kimliğini de döndürür.

        Doğruluk Filtreleri:
        1. 0.35 <= det_score < 0.50 ise yalnızca max_sim >= max(threshold + 0.15, 0.60)
           sağlandığında eşleşme kabul edilir.
        2. Bir profilde 3 veya daha fazla vektör varsa top3_mean < threshold - 0.08
           durumunda reddedilir; ancak max_sim >= max(threshold + 0.15, 0.65) ise
           tekil aşırı açılı eşleşmelerin kaçmaması için top3_mean reddi baypas edilir.

        Returns:
            (eslesti_mi, en_yuksek_kosinus_benzerligi, eslesen_profile_id)
        """
        if det_score is not None:
            try:
                det_val = float(det_score)
            except (TypeError, ValueError):
                return False, 0.0, None
            if det_val < MATCH_LOW_DET_SCORE_FLOOR:
                return False, 0.0, None

        with self._embeddings_lock:
            target_matrix = self._target_embeddings
            profile_ids = self._embedding_profile_ids
            profile_slices = list(self._profile_slices)

        if target_matrix is None or target_matrix.shape[0] == 0:
            return False, 0.0, None

        norm_vec = self.normalize_embedding(norm_embedding)
        if norm_vec is None:
            return False, 0.0, None

        try:
            # Tek seferde (Total_N, 512) @ (512,) matris-vektör çarpımı ile tüm aktif
            # profillerin tüm küme merkezlerine olan kosinüs benzerlikleri hesaplanır.
            scores = np.dot(target_matrix, norm_vec)
            thr = float(threshold)
            effective_thr = thr
            if det_score is not None and float(det_score) < MATCH_MIN_DET_SCORE:
                effective_thr = max(thr + LOW_DET_STRICT_SIM_MARGIN, LOW_DET_STRICT_SIM_FLOOR)
            top3_bypass_thr = max(thr + TOP3_BYPASS_SIM_MARGIN, TOP3_BYPASS_SIM_FLOOR)
            min_top3 = thr - TOP3_THRESHOLD_MARGIN
            overall_max = float(np.max(scores))

            # Profil dilimleri matrisle uyumluysa doğrudan dilim bazlı kontrol yap;
            # değilse (örn. testlerde matris elle atanmışsa) profile_ids üzerinden grupla.
            groups: list[tuple[Optional[str], np.ndarray]] = []
            if profile_slices and profile_slices[-1][2] == target_matrix.shape[0]:
                for pid, start_idx, end_idx in profile_slices:
                    if end_idx > start_idx:
                        groups.append((pid, scores[start_idx:end_idx]))
            elif len(profile_ids) == target_matrix.shape[0]:
                indices_by_pid: dict[str, list[int]] = {}
                for idx, pid in enumerate(profile_ids):
                    indices_by_pid.setdefault(pid, []).append(idx)
                for pid, idx_list in indices_by_pid.items():
                    groups.append((pid, scores[idx_list]))
            else:
                groups.append((None, scores))

            best_matched_score = -1.0
            best_matched_pid: Optional[str] = None
            for pid, p_scores in groups:
                if p_scores.size == 0:
                    continue
                p_max = float(np.max(p_scores))
                if p_max < effective_thr:
                    continue
                if p_scores.size >= TOP3_MIN_VECTOR_COUNT and p_max < top3_bypass_thr:
                    top3_mean = float(np.mean(np.partition(p_scores, -TOP3_MIN_VECTOR_COUNT)[-TOP3_MIN_VECTOR_COUNT:]))
                    if top3_mean < (min_top3 - 1e-6):
                        continue
                if p_max > best_matched_score:
                    best_matched_score = p_max
                    best_matched_pid = pid

            if best_matched_score > -1.0:
                return True, best_matched_score, best_matched_pid
            return False, overall_max, None
        except Exception as exc:
            logger.error("Vektör benzerlik hesaplama hatası: %s", exc)
            return False, 0.0, None

    def match_embedding(
        self,
        norm_embedding: np.ndarray,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        det_score: Optional[float] = None,
    ) -> tuple[bool, float]:
        """
        Tek bir L2-normalize yüz vektörünü kayıtlı hedef matrisiyle karşılaştırır.

        Returns:
            (eslesti_mi, en_yuksek_kosinus_benzerligi)
        """
        is_match, max_score, _ = self.match_embedding_detailed(
            norm_embedding=norm_embedding,
            threshold=threshold,
            det_score=det_score,
        )
        return is_match, max_score

    def sync_pool_embedding_to_profile(
        self,
        profile_id: Optional[str],
        new_embedding: np.ndarray,
        replaced_embedding: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Otomatik havuza anlamlı çeşitlilik (yeni açı) eklendiğinde veya bir kayıt
        değiştirildiğinde, profilin aktif .npy vektör bankasını ve canlı bellekteki
        vektör matrisini yeniden eğitime gerek kalmadan günceller.
        """
        norm_vec = self.normalize_embedding(new_embedding)
        if norm_vec is None:
            return False

        is_single_default = not profile_id or profile_id == "default"
        npy_path = self._embeddings_path if is_single_default else get_profile_embeddings_path(profile_id)
        replaced_norm = (
            self.normalize_embedding(replaced_embedding)
            if replaced_embedding is not None
            else None
        )

        with self._embeddings_lock:
            try:
                existing = self._load_single_npy_matrix(npy_path)
                if existing is None:
                    updated = norm_vec.reshape(1, -1)
                else:
                    rows = [row for row in existing]
                    replaced_idx: Optional[int] = None
                    if replaced_norm is not None:
                        sims_old = existing @ replaced_norm
                        best_old_idx = int(np.argmax(sims_old))
                        if float(sims_old[best_old_idx]) >= 0.999:
                            replaced_idx = best_old_idx

                    if replaced_idx is not None:
                        rows[replaced_idx] = norm_vec
                    else:
                        max_sim = float(np.max(existing @ norm_vec))
                        if max_sim >= 0.985:
                            return False
                        rows.append(norm_vec)

                    updated = np.ascontiguousarray(np.vstack(rows), dtype=np.float32)

                npy_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = npy_path.with_name(f".{npy_path.stem}.tmp.{os.getpid()}.npy")
                with open(temp_path, "wb") as fh:
                    np.save(fh, updated, allow_pickle=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(str(temp_path), str(npy_path))

                new_count = int(updated.shape[0])
                if not is_single_default and self._database is not None:
                    self._database.update_profile(profile_id, embedding_count=new_count)
                self.reload_embeddings()
                return True
            except Exception as exc:
                logger.warning("Canlı havuz vektörü profile senkronize edilemedi (id=%s): %s", profile_id, exc)
                return False

    def score_for_profile(
        self,
        norm_embedding: np.ndarray,
        profile_id: Optional[str],
    ) -> float:
        """
        Tek bir L2-normalize yüz vektörünün yalnızca belirtilen profile_id
        dilimine (veya None/'default' ise tüm matrise) olan maksimum kosinüs
        benzerliğini döndürür.
        """
        with self._embeddings_lock:
            target_matrix = self._target_embeddings
            profile_ids = self._embedding_profile_ids
            profile_slices = list(self._profile_slices)

        if target_matrix is None or target_matrix.shape[0] == 0:
            return 0.0

        norm_vec = self.normalize_embedding(norm_embedding)
        if norm_vec is None:
            return 0.0

        try:
            slice_matrix: Optional[np.ndarray] = None
            if not profile_id or profile_id == "default":
                slice_matrix = target_matrix
            elif profile_slices and profile_slices[-1][2] == target_matrix.shape[0]:
                for pid, start_idx, end_idx in profile_slices:
                    if pid == profile_id and end_idx > start_idx:
                        slice_matrix = target_matrix[start_idx:end_idx]
                        break
            elif len(profile_ids) == target_matrix.shape[0]:
                idx_list = [idx for idx, pid in enumerate(profile_ids) if pid == profile_id]
                if idx_list:
                    slice_matrix = target_matrix[idx_list]

            if slice_matrix is None or slice_matrix.shape[0] == 0:
                return 0.0
            return float(np.max(np.dot(slice_matrix, norm_vec)))
        except Exception as exc:
            logger.debug("Profil benzerlik skoru hesaplama hatası (id=%s): %s", profile_id, exc)
            return 0.0

    @staticmethod
    def expand_and_clamp_boxes(
        matched_bboxes: list[Any],
        unmatched_bboxes: list[Any],
        img_w: int,
        img_h: int,
        pad_top: float = FACE_PAD_TOP_RATIO,
        pad_bottom: float = FACE_PAD_BOTTOM_RATIO,
        pad_side: Optional[float] = None,
        is_video: bool = False,
    ) -> list[list[float]]:
        """Modül düzeyindeki expand_and_clamp_boxes yardımcısına delege eder."""
        return expand_and_clamp_boxes(
            matched_bboxes=matched_bboxes,
            unmatched_bboxes=unmatched_bboxes,
            img_w=img_w,
            img_h=img_h,
            pad_top=pad_top,
            pad_bottom=pad_bottom,
            pad_side=pad_side,
            is_video=is_video,
        )

    @staticmethod
    def normalize_bbox(bbox: Any, img_width: int, img_height: int) -> Optional[list[float]]:
        """
        Piksel cinsinden [x1, y1, x2, y2] yüz kutusunu görsel boyutuna oranlayarak
        [0.0, 1.0] aralığında normalize koordinatlara dönüştürür.
        """
        if img_width <= 0 or img_height <= 0 or bbox is None:
            return None
        try:
            if len(bbox) < 4:
                return None
            w = float(img_width)
            h = float(img_height)
            x1 = max(0.0, min(1.0, float(bbox[0]) / w))
            y1 = max(0.0, min(1.0, float(bbox[1]) / h))
            x2 = max(0.0, min(1.0, float(bbox[2]) / w))
            y2 = max(0.0, min(1.0, float(bbox[3]) / h))
            if x2 <= x1 or y2 <= y1:
                return None
            return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        except (TypeError, ValueError):
            return None

    def analyze_image_detailed(
        self,
        image: np.ndarray,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        enable_rotation_fallback: bool = False,
    ) -> dict[str, Any]:
        """
        Bir görseldeki tüm geçerli yüzleri değerlendirir, eşleşenlere komşu yüz
        korumalı asimetrik kenar payı uygular ve /analyze-batch ile /analyze-frame
        için ortak detaylı analiz sözlüğü döndürür.

        enable_rotation_fallback=True verildiğinde ve görsel en az
        ROTATION_FALLBACK_MIN_SIDE_PX (180x180 px) boyutunda olduğunda ilk taramada
        0 yüz bulunursa ±35° döndürme yedek taraması devreye girer.
        """
        if not self.is_ready_for_blocking:
            return {
                "match": False,
                "score": 0.0,
                "face_count": 0,
                "profile_id": None,
                "profile_ids": [],
                "boxes": [],
                "matched_faces": [],
            }

        can_rotate_fallback = (
            enable_rotation_fallback
            and image is not None
            and isinstance(image, np.ndarray)
            and image.ndim >= 2
            and min(image.shape[0], image.shape[1]) >= ROTATION_FALLBACK_MIN_SIDE_PX
        )
        faces = (
            self.extract_faces_with_rotation_fallback(image)
            if can_rotate_fallback
            else self.extract_faces(image)
        )
        if not faces:
            return {
                "match": False,
                "score": 0.0,
                "face_count": 0,
                "profile_id": None,
                "profile_ids": [],
                "boxes": [],
                "matched_faces": [],
            }

        img_h, img_w = image.shape[:2]
        best_score = -1.0
        best_match_score = -1.0
        matched_profile_id: Optional[str] = None
        matched_profile_ids: list[str] = []
        matched = False
        matched_raw_bboxes: list[Any] = []
        unmatched_raw_bboxes: list[Any] = []
        matched_faces: list[dict[str, Any]] = []

        for face in faces:
            det_score = float(face.get("det_score", 0.0))
            if not self.is_face_valid_for_matching(det_score, face.get("bbox")):
                continue

            is_match, score, profile_id = self.match_embedding_detailed(
                face["embedding"],
                threshold=threshold,
                det_score=det_score,
            )
            if score > best_score:
                best_score = score
            if is_match:
                matched = True
                if profile_id and profile_id not in matched_profile_ids:
                    matched_profile_ids.append(profile_id)
                matched_raw_bboxes.append(face.get("bbox"))
                matched_faces.append(
                    {
                        "bbox": face.get("bbox"),
                        "det_score": det_score,
                        "score": float(score),
                        "embedding": face["embedding"],
                        "kps": face.get("kps"),
                        "profile_id": profile_id,
                    }
                )
                if score > best_match_score:
                    best_match_score = score
                    matched_profile_id = profile_id
            elif det_score >= MATCH_MIN_DET_SCORE:
                unmatched_raw_bboxes.append(face.get("bbox"))

        matched_boxes = self.expand_and_clamp_boxes(
            matched_raw_bboxes,
            unmatched_raw_bboxes,
            img_w,
            img_h,
        )
        final_score = max(0.0, round(float(best_score), 4)) if best_score > -1.0 else 0.0
        return {
            "match": matched,
            "score": final_score,
            "face_count": len(faces),
            "profile_id": matched_profile_id,
            "profile_ids": matched_profile_ids,
            "boxes": matched_boxes,
            "matched_faces": matched_faces,
        }

    def analyze_image(
        self,
        image: np.ndarray,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> dict[str, Any]:
        """
        Bir görseldeki tüm yüzleri çıkarır ve aktif profillerden herhangi biriyle
        eşleşip eşleşmediğini tek bir sonuç sözlüğü olarak döndürür.

        Returns:
            {
                "match": bool,
                "score": float,
                "face_count": int,
                "profile_id": Optional[str],
                "boxes": list[list[float]],
            }
        """
        detailed = self.analyze_image_detailed(image=image, threshold=threshold)
        return {
            "match": detailed["match"],
            "score": detailed["score"],
            "face_count": detailed["face_count"],
            "profile_id": detailed["profile_id"],
            "profile_ids": detailed["profile_ids"],
            "boxes": detailed["boxes"],
        }
