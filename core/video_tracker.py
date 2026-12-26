"""
BlurGuard - Video Kimlik Kalıcılığı ve Sahne Kesilmesi Takipçisi (core/video_tracker.py).

Bu modül /analyze-frame hattı için stream_id bazlı izole takip sağlar:
1. Sahne Kesilmesi (Scene Cut): 64x36 küçültülmüş kareler arası MAD ve renk
   histogramı farkıyla sahne değişimini anında algılayıp eski track'leri sıfırlar.
2. Yan Profilde Kesintisiz Takip: Bir kez eşleşen yüz (track_id + profile_id),
   yan profile dönüp embedding skoru eşik altına düşse bile IoU / merkez mesafesi
   ile aynı yüze bağlandığı sürece kilitli kalır.
3. Kimlik Devralma (ID Hijacking) Koruması: Yüz yüksek det_score ile tekrar
   öne döndüğünde veya art arda çok düşük skor (< 0.15) geldiğinde kilidi kırar.
4. Anlık Kaybolma Toleransı: Tespit kaçırıldığında track missed_frames <= 5
   (yaklaşık 1.25 sn) boyunca son kutusuyla korunur, 6. karede düşürülür.
"""

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import DEFAULT_SIMILARITY_THRESHOLD
from core.face_engine import MATCH_MIN_DET_SCORE, FaceEngine, expand_and_clamp_boxes
from core.logger import get_logger

logger = get_logger("core.video_tracker")

DEFAULT_STREAM_TTL_SECONDS: float = 30.0
DEFAULT_MAX_MISSED_FRAMES: int = 5
DEFAULT_MAX_ACTIVE_STREAMS: int = 64
SCENE_CUT_THUMB_SIZE: tuple[int, int] = (64, 36)
SCENE_CUT_MAD_THRESHOLD: float = 35.0
SCENE_CUT_HIST_MAD_FLOOR: float = 20.0
SCENE_CUT_HIST_L1_THRESHOLD: float = 0.45

ASSOC_MIN_IOU: float = 0.20
ASSOC_MAX_NORM_DIST: float = 0.55
ASSOC_MIN_AREA_RATIO: float = 0.25
ASSOC_MAX_AREA_RATIO: float = 4.0

VERY_LOW_SIM_THRESHOLD: float = 0.15
VERY_LOW_SIM_MAX_STREAK: int = 2
FRONTAL_DET_SCORE_NO_KPS: float = 0.85
FRONTAL_DET_SCORE_WITH_KPS: float = 0.82
HIJACK_FRONTAL_MARGIN: float = 0.12
HIJACK_MIN_FRONTAL_FLOOR: float = 0.25


@dataclass
class _TrackEntry:
    """Tek bir aktif video yüz izi."""

    id: int
    profile_id: Optional[str]
    raw_bbox: list[float]
    score: float
    missed_frames: int = 0
    low_sim_streak: int = 0


@dataclass
class _DetectionCandidate:
    """Mevcut kareden çıkarılan geçerli yüz adayı."""

    bbox: list[float]
    det_score: float
    embedding: np.ndarray
    kps: Optional[np.ndarray]
    is_match: bool
    score: float
    profile_id: Optional[str]


def _bbox_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _normalized_center_distance(a: list[float], b: list[float]) -> float:
    acx = 0.5 * (a[0] + a[2])
    acy = 0.5 * (a[1] + a[3])
    bcx = 0.5 * (b[0] + b[2])
    bcy = 0.5 * (b[1] + b[3])
    dist = math.hypot(acx - bcx, acy - bcy)
    diag_a = math.hypot(max(0.0, a[2] - a[0]), max(0.0, a[3] - a[1]))
    diag_b = math.hypot(max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1]))
    scale = max(diag_a, diag_b, 1.0)
    return dist / scale


def _is_frontal_face(det_score: float, bbox: list[float], kps: Optional[np.ndarray]) -> bool:
    """Yüzün yüksek güvenle ön cepheye dönüp dönmediğini kontrol eder."""
    if kps is not None:
        try:
            kps_arr = np.asarray(kps, dtype=np.float32)
            if kps_arr.ndim == 2 and kps_arr.shape[0] >= 3 and kps_arr.shape[1] >= 2:
                if float(det_score) < FRONTAL_DET_SCORE_WITH_KPS:
                    return False
                box_w = max(1.0, float(bbox[2]) - float(bbox[0]))
                left_eye_x = float(kps_arr[0][0])
                right_eye_x = float(kps_arr[1][0])
                nose_x = float(kps_arr[2][0])
                eye_dx = abs(right_eye_x - left_eye_x)
                if eye_dx < 0.24 * box_w:
                    return False
                min_eye_x = min(left_eye_x, right_eye_x)
                nose_ratio = (nose_x - min_eye_x) / max(eye_dx, 1e-6)
                return 0.28 <= nose_ratio <= 0.72
        except Exception:
            pass
    return float(det_score) >= FRONTAL_DET_SCORE_NO_KPS


def _compute_scene_signature(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """64x36 küçültülmüş kare ve kanal başına 8-bin L1-normalize renk histogramı üretir."""
    if frame.ndim == 2:
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    else:
        bgr = frame

    thumb = cv2.resize(bgr, SCENE_CUT_THUMB_SIZE, interpolation=cv2.INTER_AREA)
    hists: list[np.ndarray] = []
    for ch in range(3):
        hist = np.bincount(thumb[:, :, ch].ravel() >> 5, minlength=8).astype(np.float32)
        hists.append(hist)
    vec = np.concatenate(hists)
    total = float(np.sum(vec))
    if total > 0.0:
        vec /= total
    return thumb, vec


class VideoFaceTracker:
    """Tek bir video akışı (stream_id) için sabit track_id ve kimlik kalıcılığı yöneticisi."""

    def __init__(self, max_missed_frames: int = DEFAULT_MAX_MISSED_FRAMES) -> None:
        self._max_missed_frames = max(0, int(max_missed_frames))
        self._tracks: dict[int, _TrackEntry] = {}
        self._next_track_id: int = 1
        self._was_matched: bool = False
        self._prev_thumb: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self._prev_aspect: Optional[float] = None
        self.last_seen: float = 0.0

    def reset(self) -> None:
        """Aktif track'leri ve sahne geçmişini sıfırlar."""
        self._tracks.clear()
        self._was_matched = False
        self._prev_thumb = None
        self._prev_hist = None
        self._prev_aspect = None

    def _detect_scene_cut(self, frame: np.ndarray) -> bool:
        """64x36 MAD + renk histogramı L1 farkı ve en-boy oranı değişimiyle sahne kesilmesini saptar."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return False

        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return False

        aspect = float(w) / float(h)
        thumb, hist = _compute_scene_signature(frame)
        is_cut = False

        if self._prev_aspect is not None and abs(aspect - self._prev_aspect) > 0.35:
            is_cut = True
        elif self._prev_thumb is not None and self._prev_hist is not None:
            mad = float(np.mean(np.abs(thumb.astype(np.float32) - self._prev_thumb.astype(np.float32))))
            hist_l1 = 0.5 * float(np.sum(np.abs(hist - self._prev_hist)))
            if mad >= SCENE_CUT_MAD_THRESHOLD or (
                mad >= SCENE_CUT_HIST_MAD_FLOOR and hist_l1 >= SCENE_CUT_HIST_L1_THRESHOLD
            ):
                is_cut = True

        self._prev_thumb = thumb
        self._prev_hist = hist
        self._prev_aspect = aspect
        return is_cut

    def update(
        self,
        frame: np.ndarray,
        faces: list[dict[str, Any]],
        face_engine: FaceEngine,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> dict[str, Any]:
        """
        Karedeki yüz tespitlerini mevcut track'lerle eşleştirir; yan profil kilidi,
        ID hijacking kırıcı, 5 kare tolerans ve komşu yüz korumalı kutu üretir.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "match": False,
                "score": 0.0,
                "boxes": [],
                "tracks": [],
                "profile_ids": [],
                "newly_matched": False,
                "scene_cut": False,
            }

        img_h, img_w = frame.shape[:2]
        scene_cut = self._detect_scene_cut(frame)
        if scene_cut:
            self._tracks.clear()
            self._was_matched = False

        # 1. Geçerli yüz adaylarını değerlendir
        candidates: list[_DetectionCandidate] = []
        best_overall_score = -1.0
        for face in faces or []:
            det_score = float(face.get("det_score", 0.0))
            raw_bbox = face.get("bbox")
            if not face_engine.is_face_valid_for_matching(det_score, raw_bbox):
                continue
            emb = face.get("embedding")
            if emb is None:
                continue

            bbox = [float(raw_bbox[i]) for i in range(4)]
            is_match, score, matched_pid = face_engine.match_embedding_detailed(
                emb,
                threshold=threshold,
                det_score=det_score,
            )
            if score > best_overall_score:
                best_overall_score = float(score)
            candidates.append(
                _DetectionCandidate(
                    bbox=bbox,
                    det_score=det_score,
                    embedding=emb,
                    kps=face.get("kps"),
                    is_match=bool(is_match),
                    score=float(score),
                    profile_id=matched_pid,
                )
            )

        # 2. Mevcut track'ler ile yüz adaylarını IoU + merkez mesafesine göre 1-1 eşleştir
        track_ids = sorted(self._tracks.keys())
        pair_scores: list[tuple[float, int, int]] = []
        for tid in track_ids:
            track = self._tracks[tid]
            t_area = max(_bbox_area(track.raw_bbox), 1.0)
            for det_idx, det in enumerate(candidates):
                d_area = max(_bbox_area(det.bbox), 1.0)
                area_ratio = d_area / t_area
                if area_ratio < ASSOC_MIN_AREA_RATIO or area_ratio > ASSOC_MAX_AREA_RATIO:
                    continue
                iou = _bbox_iou(track.raw_bbox, det.bbox)
                norm_dist = _normalized_center_distance(track.raw_bbox, det.bbox)
                if iou >= ASSOC_MIN_IOU or norm_dist <= ASSOC_MAX_NORM_DIST:
                    assoc_score = iou + max(0.0, 1.0 - norm_dist) * 0.5
                    pair_scores.append((assoc_score, tid, det_idx))

        pair_scores.sort(key=lambda item: item[0], reverse=True)
        matched_track_to_det: dict[int, int] = {}
        used_det_indices: set[int] = set()
        for _score, tid, det_idx in pair_scores:
            if tid in matched_track_to_det or det_idx in used_det_indices:
                continue
            matched_track_to_det[tid] = det_idx
            used_det_indices.add(det_idx)

        unmatched_bboxes: list[list[float]] = []
        min_frontal_sim = max(HIJACK_MIN_FRONTAL_FLOOR, float(threshold) - HIJACK_FRONTAL_MARGIN)

        # 3. Eşleşen track'leri güncelle ve ID hijacking kontrolü uygula
        for tid in track_ids:
            track = self._tracks[tid]
            det_idx = matched_track_to_det.get(tid)
            if det_idx is None:
                track.missed_frames += 1
                if track.missed_frames > self._max_missed_frames:
                    del self._tracks[tid]
                continue

            det = candidates[det_idx]
            if det.is_match:
                if det.profile_id:
                    track.profile_id = det.profile_id
                track.raw_bbox = det.bbox
                track.score = det.score
                track.missed_frames = 0
                track.low_sim_streak = 0
                continue

            # Hedef kişi yan profile döndüğünde benzerlik eşik altına düşebilir.
            # Kilidi korumadan önce iki anti-hijacking kuralını kontrol ediyoruz.
            prof_sim = (
                face_engine.score_for_profile(det.embedding, track.profile_id)
                if track.profile_id
                else det.score
            )
            if prof_sim < VERY_LOW_SIM_THRESHOLD:
                track.low_sim_streak += 1
            else:
                track.low_sim_streak = 0

            hijacked_by_low_sim = track.low_sim_streak >= VERY_LOW_SIM_MAX_STREAK
            hijacked_by_frontal = (
                _is_frontal_face(det.det_score, det.bbox, det.kps)
                and prof_sim < min_frontal_sim
            )
            if hijacked_by_low_sim or hijacked_by_frontal:
                del self._tracks[tid]
                unmatched_bboxes.append(det.bbox)
                continue

            track.raw_bbox = det.bbox
            track.score = max(0.0, float(prof_sim))
            track.missed_frames = 0

        # 4. Eşleşmeyen yeni yüz tespitlerini işle
        for det_idx, det in enumerate(candidates):
            if det_idx in used_det_indices:
                continue
            if det.is_match:
                new_id = self._next_track_id
                self._next_track_id += 1
                self._tracks[new_id] = _TrackEntry(
                    id=new_id,
                    profile_id=det.profile_id,
                    raw_bbox=det.bbox,
                    score=det.score,
                    missed_frames=0,
                    low_sim_streak=0,
                )
            elif det.det_score >= MATCH_MIN_DET_SCORE:
                unmatched_bboxes.append(det.bbox)

        # 5. Hayatta kalan track'ler için komşu-korumalı asimetrik kutuları üret (video yan payı %35)
        active_tracks = [self._tracks[tid] for tid in sorted(self._tracks.keys())]
        boxes = expand_and_clamp_boxes(
            [t.raw_bbox for t in active_tracks],
            unmatched_bboxes,
            img_w,
            img_h,
            is_video=True,
        )

        tracks_out: list[dict[str, Any]] = []
        profile_ids: list[str] = []
        best_track_score = -1.0
        for track, box in zip(active_tracks, boxes):
            tracks_out.append(
                {
                    "id": track.id,
                    "box": box,
                    "profile_id": track.profile_id,
                }
            )
            if track.profile_id and track.profile_id not in profile_ids:
                profile_ids.append(track.profile_id)
            if track.score > best_track_score:
                best_track_score = track.score

        matched = len(tracks_out) > 0
        newly_matched = matched and not self._was_matched
        self._was_matched = matched

        raw_score = best_track_score if matched else best_overall_score
        final_score = max(0.0, round(float(raw_score), 4)) if raw_score > -1.0 else 0.0

        return {
            "match": matched,
            "score": final_score,
            "boxes": boxes,
            "tracks": tracks_out,
            "profile_ids": profile_ids,
            "newly_matched": newly_matched,
            "scene_cut": scene_cut,
        }


class VideoTrackerRegistry:
    """stream_id bazlı izole VideoFaceTracker havuzu (TTL temizliği + state_revision senkronu)."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_STREAM_TTL_SECONDS,
        max_missed_frames: int = DEFAULT_MAX_MISSED_FRAMES,
        max_active_streams: int = DEFAULT_MAX_ACTIVE_STREAMS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._max_missed_frames = max(0, int(max_missed_frames))
        self._max_active_streams = max(4, int(max_active_streams))
        self._clock = clock
        self._lock = threading.Lock()
        self._trackers: dict[str, VideoFaceTracker] = {}
        self._last_revision: Optional[int] = None

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, tracker in self._trackers.items()
            if (now - tracker.last_seen) > self._ttl_seconds
        ]
        for sid in expired:
            del self._trackers[sid]

        # TTL dolmadan ani çoklu sekme/akış artışında belleği sınırlı tut
        while len(self._trackers) > self._max_active_streams:
            oldest_sid = min(
                self._trackers,
                key=lambda sid: self._trackers[sid].last_seen,
            )
            del self._trackers[oldest_sid]

    def clear_all(self) -> None:
        """Tüm stream takipçilerini temizler (sistem kapatıldığında veya duraklatıldığında)."""
        with self._lock:
            self._trackers.clear()

    def reset_stream(self, stream_id: Optional[str]) -> None:
        """Belirli bir stream_id'ye ait takipçiyi sıfırlar."""
        key = (stream_id or "default").strip() or "default"
        with self._lock:
            tracker = self._trackers.get(key)
            if tracker is not None:
                tracker.reset()

    def active_stream_count(self) -> int:
        """Bellekte tutulan aktif stream sayısını döndürür."""
        with self._lock:
            self._prune_expired_locked(self._clock())
            return len(self._trackers)

    def update(
        self,
        stream_id: Optional[str],
        frame: np.ndarray,
        faces: list[dict[str, Any]],
        face_engine: FaceEngine,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        state_revision: Optional[int] = None,
        reset: bool = False,
    ) -> dict[str, Any]:
        """stream_id için izole takipçiyi alır/oluşturur ve kareyi işler."""
        key = (stream_id or "default").strip() or "default"
        now = self._clock()

        with self._lock:
            if state_revision is not None:
                rev = int(state_revision)
                if self._last_revision is not None and rev != self._last_revision:
                    self._trackers.clear()
                self._last_revision = rev

            self._prune_expired_locked(now)

            tracker = self._trackers.get(key)
            if tracker is None:
                tracker = VideoFaceTracker(max_missed_frames=self._max_missed_frames)
                self._trackers[key] = tracker
            elif reset:
                tracker.reset()

            tracker.last_seen = now
            return tracker.update(
                frame=frame,
                faces=faces,
                face_engine=face_engine,
                threshold=threshold,
            )
