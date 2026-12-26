"""
BlurGuard - Yüz Kalite Ölçüm Yardımcıları (core/face_quality.py).

Bu modül; eğitim motoru (trainer.py) ve güvenli otomatik veri toplayıcının
(auto_collector.py) ortak kullandığı iki saf fonksiyonu barındırır:
1. compute_face_sharpness: Yüz kutusunun Laplacian varyansı (netlik ölçüsü).
2. compute_face_quality_score: det_score * log1p(laplacian_var) * log1p(face_area)

Ayrı bir modülde tutulmaları, trainer <-> auto_collector arasında döngüsel
(circular) import oluşmasını engeller.
"""

import math

import cv2
import numpy as np

from core.logger import get_logger

logger = get_logger("core.face_quality")

# 12x12 pikselden küçük yüz kırpıntıları güvenilir netlik ölçümü için yetersizdir.
_MIN_FACE_SIDE_PX: int = 12


def compute_face_sharpness(image: np.ndarray, bbox: list[int]) -> float:
    """
    Tespit edilen yüz kutusunun (bbox) Laplacian varyansını hesaplar.

    Laplacian operatörü görüntüdeki ikinci türev (kenar/detay yoğunluğu)
    değişimini ölçer. Hareket bulanıklığı olan veya odak dışı kalmış yüzlerde
    varyans düşer (ör. < 60.0) ve bu yüzler eğitim/havuz kalitesini korumak için elenir.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return 0.0
    if bbox is None or len(bbox) != 4:
        return 0.0

    try:
        img_h, img_w = image.shape[:2]
        x1 = max(0, min(img_w, int(bbox[0])))
        y1 = max(0, min(img_h, int(bbox[1])))
        x2 = max(0, min(img_w, int(bbox[2])))
        y2 = max(0, min(img_h, int(bbox[3])))

        if (x2 - x1) < _MIN_FACE_SIDE_PX or (y2 - y1) < _MIN_FACE_SIDE_PX:
            return 0.0

        face_crop = image[y1:y2, x1:x2]
        if face_crop.ndim == 3:
            gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray_crop = face_crop
        variance = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
        return variance if math.isfinite(variance) else 0.0
    except Exception as exc:
        logger.debug("Laplacian keskinlik hesabı hatası: %s", exc)
        return 0.0


def compute_face_quality_score(det_score: float, sharpness: float, bbox: list[int]) -> float:
    """
    Yüzün tespit güveni, Laplacian netliği ve piksel alanını tek bir kalite
    skorunda birleştirir:

        kalite = det_score * log1p(laplacian_var) * log1p(face_area)

    log1p kullanımı; çok büyük alan/netlik değerlerinin skoru doğrusal olarak
    domine etmesini engeller (azalan getiri), det_score ise çarpan olarak kalır.
    """
    if bbox is None or len(bbox) != 4:
        return 0.0
    try:
        face_w = max(1, int(bbox[2]) - int(bbox[0]))
        face_h = max(1, int(bbox[3]) - int(bbox[1]))
        face_area = float(face_w * face_h)
        score = (
            max(0.0, float(det_score))
            * math.log1p(max(0.0, float(sharpness)))
            * math.log1p(face_area)
        )
        return float(score) if math.isfinite(score) else 0.0
    except Exception:
        return 0.0
