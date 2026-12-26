"""
BlurGuard - İnternetten Otomatik Fotoğraf Bulucu ve Çeşitlilik Motoru (core/web_image_finder.py).

Bu modül; kullanıcının girdiği kişi adı veya lakabı üzerinden iki katmanlı ücretsiz
görsel arama (DuckDuckGo Görseller + Bing Görseller HTTP yedeği) yapar, adayları
paralel indirip doğrudan-ONNX FaceEngine ile tarar, kopyaları (> 0.82) eler,
çoğunluk kümesi (>= 0.30) + düşük eşik (>= 0.15) ile ana kişiyi izole eder ve
Farthest-Point Sampling (kosinüs mesafesi + 5-nokta kps kafa açısı farkı) ile
en çeşitli 20-30 fotoğrafı kullanıcı onayına hazırlar.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import html
import inspect
from io import BytesIO
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import quote_plus

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter

from config import DEFAULT_USER_AGENT
from core.auto_collector import estimate_head_pose
from core.face_engine import FaceEngine
from core.face_quality import compute_face_quality_score, compute_face_sharpness
from core.logger import get_logger

logger = get_logger("core.web_image_finder")

# --- Arama, İndirme ve Kalite Sabitleri ---
TARGET_CANDIDATE_URLS: int = 140
SUPPLEMENT_TARGET_URLS: int = 55
MIN_VALID_CANDIDATES_FOR_SUPPLEMENT: int = 24
DOWNLOAD_MAX_WORKERS: int = 16
DOWNLOAD_TIMEOUT_SECONDS: float = 4.0
MAX_CANDIDATE_IMAGE_BYTES: int = 6 * 1024 * 1024  # 6 MB
MIN_IMAGE_SIDE_PX: int = 60
MAX_SAVED_IMAGE_SIDE_PX: int = 1600

# --- Yüz Filtreleme, Kopya Eleme ve Çeşitlilik Sabitleri ---
WEB_MIN_DET_SCORE: float = 0.45
WEB_MIN_FACE_SIZE_PX: int = 45
WEB_MIN_SHARPNESS: float = 65.0
DUPLICATE_SIMILARITY_THRESHOLD: float = 0.87
MAJORITY_CLUSTER_SIM_THRESHOLD: float = 0.30
MIN_MAIN_PERSON_SIMILARITY: float = 0.15
SUFFICIENT_PRIMARY_CANDIDATES: int = 15
STALE_TEMP_MAX_AGE_SECONDS: float = 2 * 3600.0
TEMP_DIR_PREFIX: str = "blurguard_webfind_"

ProgressCallback = Callable[[int, str], None]

# Bing Görseller HTML/async çıktısındaki m="{...}" meta veri bloklarından murl/turl yakalama
_BING_MURL_RE = re.compile(r'"murl"\s*:\s*"(https?:[^"\\]+)"')
_BING_TURL_RE = re.compile(r'"turl"\s*:\s*"(https?:[^"\\]+)"')


def _t(key: str, **kwargs: object) -> str:
    """Durum metinlerini aktif arayüz diline (TR/EN) göre tembel yerelleştirir."""
    from ui.i18n import tr as _i18n_tr

    return _i18n_tr(key, **kwargs)


@dataclass(slots=True)
class SearchImageHit:
    """Arama motorundan dönen tek bir görsel aday URL'si ve opsiyonel küçük resim yedeği."""

    image_url: str
    thumbnail_url: Optional[str] = None
    source: str = "ddg"


@dataclass(slots=True)
class WebFaceCandidate:
    """
    İndirilip doğrudan-ONNX FaceEngine ile doğrulanmış tek-yüzlü aday görsel.
    """

    image_path: Path
    source_url: str
    bbox: list[int]
    det_score: float
    sharpness: float
    quality_score: float
    embedding: np.ndarray  # (512,) L2-normalize float32
    kps: Optional[np.ndarray]
    pose: np.ndarray  # (3,) [yaw, pitch, roll_norm]
    sim_to_main: float = 0.0


@dataclass
class WebSearchSessionResult:
    """
    Web arama, indirme, analiz ve çeşitlilik sıralaması oturumunun sonucu.
    Kullanıcı onayından sonra `cleanup()` çağrılarak geçici klasör silinir.
    """

    query: str
    candidates: list[WebFaceCandidate] = field(default_factory=list)
    temp_dir: Optional[Path] = None
    urls_found: int = 0
    downloaded_count: int = 0
    cancelled: bool = False
    error: str = ""

    def cleanup(self) -> None:
        """Geçici indirme klasörünü diskten güvenli biçimde temizler."""
        if self.temp_dir is None:
            return
        try:
            if self.temp_dir.exists():
                shutil.rmtree(str(self.temp_dir), ignore_errors=True)
        except OSError as exc:
            logger.debug("Geçici web arama klasörü silinemedi (%s): %s", self.temp_dir, exc)
        finally:
            self.temp_dir = None


def _is_valid_http_url(url: Optional[str]) -> bool:
    """Yalnızca geçerli http/https URL'lerini kabul eder; data: ve boş değerleri eler."""
    if not url or not isinstance(url, str):
        return False
    lowered = url.strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def _cleanup_stale_temp_dirs(max_age_seconds: float = STALE_TEMP_MAX_AGE_SECONDS) -> None:
    """Önceki çökmelerden kalmış eski geçici arama klasörlerini temizler."""
    try:
        root = Path(tempfile.gettempdir())
        now = time.time()
        for entry in root.iterdir():
            if not entry.is_dir() or not entry.name.startswith(TEMP_DIR_PREFIX):
                continue
            try:
                age = now - entry.stat().st_mtime
                if age >= max_age_seconds:
                    shutil.rmtree(str(entry), ignore_errors=True)
            except OSError:
                continue
    except OSError:
        pass


def _safe_unlink(path: Optional[Path]) -> None:
    """Tek bir geçici görsel dosyasını hata fırlatmadan siler."""
    if path is None:
        return
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


# ======================================================================
# 1. İki Katmanlı Ücretsiz Web Görsel URL Arama (DuckDuckGo + Bing)
# ======================================================================


def _search_ddg_images(query: str, max_results: int = TARGET_CANDIDATE_URLS) -> list[SearchImageHit]:
    """
    1. Katman: API anahtarı gerektirmeyen `ddgs` paketiyle DuckDuckGo Görseller'den
    aday görsel URL'leri çeker. Farklı ddgs sürümlerindeki `query`/`keywords`
    parametre adını otomatik algılar.
    """
    from ddgs import DDGS

    hits: list[SearchImageHit] = []
    seen_urls: set[str] = set()

    with DDGS() as client:
        # ddgs 9.x `query` parametresini, eski sürümler `keywords` parametresini kullanır.
        sig = inspect.signature(client.images)
        kwargs: dict[str, Any] = {
            "max_results": int(max_results),
            "safesearch": "moderate",
        }
        if "keywords" in sig.parameters and "query" not in sig.parameters:
            raw_results = client.images(keywords=query, **kwargs)
        else:
            raw_results = client.images(query, **kwargs)

        for item in raw_results or []:
            if not isinstance(item, dict):
                continue
            img_url = str(item.get("image") or "").strip()
            thumb_url = str(item.get("thumbnail") or "").strip() or None
            if not _is_valid_http_url(img_url) or img_url in seen_urls:
                continue
            seen_urls.add(img_url)
            hits.append(
                SearchImageHit(
                    image_url=img_url,
                    thumbnail_url=thumb_url if _is_valid_http_url(thumb_url) else None,
                    source="ddg",
                )
            )
            if len(hits) >= max_results:
                break

    return hits


def _extract_bing_hits_from_html(raw_html: str) -> list[SearchImageHit]:
    """
    Bing Görseller HTML/async yanıtındaki `m="{...}"` JSON parçalarından
    yüksek çözünürlüklü (`murl`) ve küçük resim (`turl`) URL'lerini ayıklar.
    """
    decoded = html.unescape(raw_html).replace("\\/", "/")
    murls = _BING_MURL_RE.findall(decoded)
    turls = _BING_TURL_RE.findall(decoded)

    hits: list[SearchImageHit] = []
    seen: set[str] = set()
    for idx, murl in enumerate(murls):
        clean_url = murl.strip()
        if not _is_valid_http_url(clean_url) or clean_url in seen:
            continue
        seen.add(clean_url)
        thumb = turls[idx].strip() if idx < len(turls) else None
        hits.append(
            SearchImageHit(
                image_url=clean_url,
                thumbnail_url=thumb if _is_valid_http_url(thumb) else None,
                source="bing",
            )
        )
    return hits


def _search_bing_images(
    query: str,
    max_results: int = TARGET_CANDIDATE_URLS,
    cancel_event: Optional[threading.Event] = None,
) -> list[SearchImageHit]:
    """
    2. Katman (Yedek): DuckDuckGo hata verdiğinde veya < 20 URL döndürdüğünde
    Bing Görseller HTTP uç noktalarından ek aday URL toplar.
    """
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    encoded_q = quote_plus(query.strip())
    candidate_endpoints = (
        f"https://www.bing.com/images/async?q={encoded_q}&first=0&count=50&adlt=moderate",
        f"https://www.bing.com/images/async?q={encoded_q}&first=50&count=50&adlt=moderate",
        f"https://www.bing.com/images/async?q={encoded_q}&first=100&count=50&adlt=moderate",
        f"https://www.bing.com/images/async?q={encoded_q}&first=150&count=50&adlt=moderate",
        f"https://www.bing.com/images/async?q={encoded_q}&first=200&count=50&adlt=moderate",
        f"https://www.bing.com/images/async?q={encoded_q}&first=250&count=50&adlt=moderate",
        f"https://www.bing.com/images/search?q={encoded_q}&form=HDRSC2&first=1",
    )

    collected: list[SearchImageHit] = []
    seen: set[str] = set()

    with requests.Session() as session:
        session.headers.update(headers)
        for url in candidate_endpoints:
            if cancel_event is not None and cancel_event.is_set():
                break
            if len(collected) >= max_results:
                break
            try:
                resp = session.get(url, timeout=5.0)
                if resp.status_code != 200 or not resp.text:
                    continue
                for hit in _extract_bing_hits_from_html(resp.text):
                    if hit.image_url in seen:
                        continue
                    seen.add(hit.image_url)
                    collected.append(hit)
                    if len(collected) >= max_results:
                        break
            except Exception as exc:
                logger.debug("Bing Görseller yedek isteği başarısız (%s): %s", url, exc)
                continue

    return collected


def collect_candidate_urls(
    query: str,
    target_count: int = TARGET_CANDIDATE_URLS,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> list[SearchImageHit]:
    """
    Collect and deduplicate candidate image URLs in parallel from DuckDuckGo
    and Bing, including a round-1 portrait sub-query for higher face yield.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    if progress_callback is not None:
        progress_callback(4, _t("autofind.status_searching"))

    per_source_target = max(40, int(target_count))
    portrait_target = max(45, int(target_count * 0.6))
    lowered_q = clean_query.lower()
    add_portrait_query = not lowered_q.endswith((" portrait", " portre", " face"))

    source_lists: list[list[SearchImageHit]] = []
    max_workers = 4 if add_portrait_query else 2

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: list[tuple[str, Any]] = [
            ("DuckDuckGo", executor.submit(_search_ddg_images, clean_query, per_source_target)),
            ("Bing", executor.submit(_search_bing_images, clean_query, per_source_target, cancel_event)),
        ]
        if add_portrait_query:
            portrait_q = f"{clean_query} portrait"
            futures.append(
                ("Bing portrait", executor.submit(_search_bing_images, portrait_q, portrait_target, cancel_event))
            )
            futures.append(
                ("DuckDuckGo portrait", executor.submit(_search_ddg_images, portrait_q, portrait_target))
            )

        for label, fut in futures:
            try:
                res = fut.result()
                source_lists.append(res)
                logger.info("%s returned %d candidate URLs for '%s'.", label, len(res), clean_query)
            except Exception as exc:
                source_lists.append([])
                logger.warning("%s search failed: %s", label, exc)

    if cancel_event is not None and cancel_event.is_set():
        return []

    # Interleave results round-robin across sources while preserving order and deduplicating URLs.
    hits: list[SearchImageHit] = []
    seen_urls: set[str] = set()
    max_len = max((len(lst) for lst in source_lists), default=0)
    for i in range(max_len):
        for source_list in source_lists:
            if i >= len(source_list):
                continue
            item = source_list[i]
            if item.image_url in seen_urls:
                continue
            seen_urls.add(item.image_url)
            hits.append(item)
            if len(hits) >= target_count:
                return hits

    return hits[:target_count]


# ======================================================================
# 2. Paralel İndirme ve Güvenli Görsel Çözme
# ======================================================================


def _decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    """
    Ham ağ baytlarını OpenCV BGR dizisine çevirir; WebP/AVIF/EXIF yönlü görseller
    için Pillow yedeğini ve EXIF döndürme düzeltmesini uygular.
    """
    if not raw_bytes:
        return None
    try:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            h, w = img.shape[:2]
            if h >= MIN_IMAGE_SIDE_PX and w >= MIN_IMAGE_SIDE_PX:
                return img
    except Exception:
        pass

    try:
        from PIL import Image, ImageOps, ImageSequence

        with Image.open(BytesIO(raw_bytes)) as pil_img:
            first_frame = next(ImageSequence.Iterator(pil_img), pil_img)
            transposed = ImageOps.exif_transpose(first_frame)
            rgb = transposed.convert("RGB")
            img = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            if img is not None and img.size > 0:
                h, w = img.shape[:2]
                if h >= MIN_IMAGE_SIDE_PX and w >= MIN_IMAGE_SIDE_PX:
                    return img
    except Exception:
        return None
    return None


def _fetch_single_image_bytes(
    session: requests.Session,
    url: str,
    timeout_sec: float,
    max_bytes: int,
    cancel_event: Optional[threading.Event],
) -> Optional[bytes]:
    """
    Tek bir URL'yi zaman aşımı (maks 4 sn), boyut sınırı (maks 6 MB) ve
    iptal sinyali denetimiyle güvenli biçimde indirir.
    """
    start_ts = time.monotonic()
    resp: Optional[requests.Response] = None
    try:
        connect_timeout = min(2.0, timeout_sec)
        read_timeout = max(1.0, timeout_sec - 0.5)
        resp = session.get(
            url,
            stream=True,
            timeout=(connect_timeout, read_timeout),
            allow_redirects=True,
        )
        if resp.status_code != 200:
            return None

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if content_type and not (
            content_type.startswith("image/")
            or "octet-stream" in content_type
            or "binary" in content_type
        ):
            return None

        content_len_raw = resp.headers.get("Content-Length")
        if content_len_raw:
            try:
                if int(content_len_raw) > max_bytes:
                    return None
            except ValueError:
                pass

        chunks: list[bytes] = []
        total_bytes = 0
        for chunk in resp.iter_content(chunk_size=32768):
            if cancel_event is not None and cancel_event.is_set():
                return None
            if (time.monotonic() - start_ts) > timeout_sec:
                return None
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                return None
            chunks.append(chunk)

        return b"".join(chunks) if chunks else None
    except Exception:
        return None
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass


def _create_shared_download_session(pool_size: int = DOWNLOAD_MAX_WORKERS) -> requests.Session:
    """Create a thread-safe pooled requests.Session for concurrent image downloads."""
    size = max(16, int(pool_size))
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=size, pool_maxsize=size, max_retries=0)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(
        {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
    )
    return session


def _download_single_hit(
    idx: int,
    hit: SearchImageHit,
    temp_dir: Path,
    timeout_sec: float,
    max_bytes: int,
    cancel_event: Optional[threading.Event],
    filename_prefix: str = "cand",
    session: Optional[requests.Session] = None,
) -> Optional[tuple[Path, str]]:
    """
    Download a SearchImageHit using the shared pooled session, decode/validate
    it, and save a normalized JPEG to temp_dir.
    """
    if cancel_event is not None and cancel_event.is_set():
        return None

    urls_to_try = [hit.image_url]
    if hit.thumbnail_url and hit.thumbnail_url != hit.image_url:
        urls_to_try.append(hit.thumbnail_url)

    owns_session = session is None
    active_session = _create_shared_download_session(1) if owns_session else session
    assert active_session is not None

    try:
        for candidate_url in urls_to_try:
            if cancel_event is not None and cancel_event.is_set():
                return None
            raw_bytes = _fetch_single_image_bytes(
                session=active_session,
                url=candidate_url,
                timeout_sec=timeout_sec,
                max_bytes=max_bytes,
                cancel_event=cancel_event,
            )
            if not raw_bytes:
                continue

            image = _decode_image_bytes(raw_bytes)
            if image is None:
                continue

            h, w = image.shape[:2]
            longest = max(h, w)
            if longest > MAX_SAVED_IMAGE_SIDE_PX:
                scale = MAX_SAVED_IMAGE_SIDE_PX / float(longest)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

            ok, jpg_buf = cv2.imencode(
                ".jpg",
                image,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            if not ok:
                continue

            out_path = temp_dir / f"{filename_prefix}_{idx:03d}.jpg"
            try:
                out_path.write_bytes(jpg_buf.tobytes())
                return out_path, candidate_url
            except OSError:
                return None
    finally:
        if owns_session:
            active_session.close()

    return None


def _download_candidates_parallel(
    hits: list[SearchImageHit],
    temp_dir: Path,
    max_workers: int = DOWNLOAD_MAX_WORKERS,
    timeout_sec: float = DOWNLOAD_TIMEOUT_SECONDS,
    max_bytes: int = MAX_CANDIDATE_IMAGE_BYTES,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    filename_prefix: str = "cand",
) -> list[tuple[Path, str]]:
    """Download candidate URLs concurrently via a shared connection-pooled Session."""
    if not hits:
        return []

    downloaded: list[tuple[int, Path, str]] = []
    total = len(hits)
    completed = 0

    with _create_shared_download_session(max_workers) as shared_session:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _download_single_hit,
                    idx,
                    hit,
                    temp_dir,
                    timeout_sec,
                    max_bytes,
                    cancel_event,
                    filename_prefix,
                    shared_session,
                ): idx
                for idx, hit in enumerate(hits)
            }

            for future in as_completed(futures):
                completed += 1
                if cancel_event is not None and cancel_event.is_set():
                    for pending in futures:
                        pending.cancel()
                    break
                try:
                    res = future.result()
                    if res is not None:
                        out_path, used_url = res
                        downloaded.append((futures[future], out_path, used_url))
                except Exception:
                    pass

                if progress_callback is not None:
                    pct = 12 + int((completed / max(1, total)) * 38)
                    progress_callback(pct, _t("autofind.status_downloading", done=completed, total=total))

    downloaded.sort(key=lambda item: item[0])
    return [(path, url) for _, path, url in downloaded]


# ======================================================================
# 3. Kopya Eleme, Çoğunluk Kümesi ve Farthest-Point Çeşitlilik Sıralaması
# ======================================================================


def deduplicate_candidates(
    candidates: list[WebFaceCandidate],
    sim_threshold: float = DUPLICATE_SIMILARITY_THRESHOLD,
    existing_embeddings: Optional[np.ndarray] = None,
) -> tuple[list[WebFaceCandidate], list[WebFaceCandidate]]:
    """
    Birbirine kosinüs benzerliği > `sim_threshold` (0.82) olan görsellerden
    yalnızca en net / en yüksek `det_score` olanı tutar; tekrarlı adayları ayırır.
    Mevcut profil vektörleri (`existing_embeddings`) verilmişse zaten profilde
    bulunan aynı açı kopyaları da eler.
    """
    if not candidates:
        return [], []

    # En yüksek kalite -> en yüksek det_score -> en yüksek netlik sırasıyla gezerek
    # her benzerlik öbeğinden ilk (en iyi) adayı koruyoruz.
    ordered = sorted(
        candidates,
        key=lambda c: (float(c.quality_score), float(c.det_score), float(c.sharpness)),
        reverse=True,
    )

    existing_mat: Optional[np.ndarray] = None
    if existing_embeddings is not None and isinstance(existing_embeddings, np.ndarray):
        if existing_embeddings.ndim == 2 and existing_embeddings.shape[0] > 0:
            norms = np.linalg.norm(existing_embeddings, axis=1, keepdims=True)
            valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-8)
            if np.any(valid):
                existing_mat = (existing_embeddings[valid] / norms[valid]).astype(np.float32)

    kept: list[WebFaceCandidate] = []
    kept_vecs: list[np.ndarray] = []
    removed: list[WebFaceCandidate] = []

    for cand in ordered:
        if existing_mat is not None:
            max_existing_sim = float(np.max(existing_mat @ cand.embedding))
            if max_existing_sim > sim_threshold:
                removed.append(cand)
                continue

        if kept_vecs:
            sims = np.asarray(kept_vecs, dtype=np.float32) @ cand.embedding
            if float(np.max(sims)) > sim_threshold:
                removed.append(cand)
                continue

        kept.append(cand)
        kept_vecs.append(cand.embedding)

    return kept, removed


def filter_by_majority_cluster(
    candidates: list[WebFaceCandidate],
    cluster_threshold: float = MAJORITY_CLUSTER_SIM_THRESHOLD,
    min_main_sim: float = MIN_MAIN_PERSON_SIMILARITY,
    sufficient_count: int = SUFFICIENT_PRIMARY_CANDIDATES,
) -> tuple[list[WebFaceCandidate], list[WebFaceCandidate], Optional[np.ndarray]]:
    """
    Adaylar arasında birbirine >= 0.30 benzeyen en büyük bağlı bileşeni ana kişi
    kümesi kabul eder ve merkez vektörünü (centroid) hesaplar.
    Şapkalı/gözlüklü/yan profilli kareleri kaybetmemek için `sim_to_main >= 0.15`
    olan tüm adaylar ana havuza alınır; `< 0.15` olan alakasız kişiler ise
    yeterli aday (>= 15) varsa hariç tutulur, aksi halde en sona bırakılır.
    """
    if not candidates:
        return [], [], None

    if len(candidates) == 1:
        candidates[0].sim_to_main = 1.0
        return list(candidates), [], candidates[0].embedding.copy()

    emb_mat = np.vstack([c.embedding for c in candidates]).astype(np.float32)
    sim_mat = emb_mat @ emb_mat.T
    n = len(candidates)

    # >= 0.30 benzerlik eşiğiyle bağlı bileşenleri (connected components) bul
    visited = [False] * n
    components: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in range(n):
                if not visited[nxt] and float(sim_mat[cur, nxt]) >= cluster_threshold:
                    visited[nxt] = True
                    stack.append(nxt)
        comp.sort()
        components.append(comp)

    # En büyük kümeyi seç; eşitlikte iç tutarlılığı ve kaliteyi yüksek tutanı tercih et
    def _comp_rank(comp: list[int]) -> tuple[int, float, float]:
        sub = sim_mat[np.ix_(comp, comp)]
        total_sim = float(np.sum(sub))
        total_q = sum(float(candidates[i].quality_score) for i in comp)
        return (len(comp), total_sim, total_q)

    majority_indices = max(components, key=_comp_rank)

    # Ana küme merkez vektörü (centroid) -> L2-normalize
    raw_centroid = np.mean(emb_mat[majority_indices], axis=0).astype(np.float32)
    c_norm = float(np.linalg.norm(raw_centroid))
    if not np.isfinite(c_norm) or c_norm <= 1e-8:
        centroid = emb_mat[majority_indices[0]].copy()
    else:
        centroid = (raw_centroid / c_norm).astype(np.float32)

    primary_pool: list[WebFaceCandidate] = []
    outlier_pool: list[WebFaceCandidate] = []
    sims_to_centroid = emb_mat @ centroid

    for idx, cand in enumerate(candidates):
        sim_val = float(sims_to_centroid[idx])
        cand.sim_to_main = sim_val
        if sim_val >= min_main_sim:
            primary_pool.append(cand)
        else:
            outlier_pool.append(cand)

    # Yeterli ana aday yoksa (< 15), < 0.15 olanları tamamen atmak yerine en sona bırak
    outlier_pool.sort(key=lambda c: float(c.sim_to_main), reverse=True)
    if len(primary_pool) >= sufficient_count:
        return primary_pool, [], centroid
    return primary_pool, outlier_pool, centroid


def rank_by_farthest_point_diversity(
    primary_candidates: list[WebFaceCandidate],
    outlier_candidates: Optional[list[WebFaceCandidate]] = None,
    majority_sim_floor: float = MAJORITY_CLUSTER_SIM_THRESHOLD,
) -> list[WebFaceCandidate]:
    """
    Farthest-Point Sampling (En Uzak Nokta Örneklemesi) ile maksimum çeşitlilik sıralaması:
    1. İlk aday (Seed): Ana kümedeki en net, düz bakan (düşük yaw/pitch/roll) yüz seçilir.
    2. Sonraki her aday: O ana kadar seçilenlere göre `(1 - max_sim_to_selected)` ve
       5-nokta `kps` kafa açısı (`pose`) farkının bileşimini maksimize edecek
       şekilde seçilir. Böylece ilk 20-30 aday birbirinin aynısı düz yüzler değil,
       sağ/sol/yukarı/aşağı/şapkalı/gözlüklü en çeşitli karelerden oluşur.
    """
    if not primary_candidates:
        return list(outlier_candidates or [])

    pool = list(primary_candidates)

    # İlk aday için ana kümeye yakın (sim_to_main >= 0.30) adayları önceliklendir;
    # hiçbiri >= 0.30 değilse tüm primary_candidates içinden en net düz yüzü seç.
    seed_pool_indices = [
        idx for idx, c in enumerate(pool) if float(c.sim_to_main) >= majority_sim_floor
    ]
    if not seed_pool_indices:
        seed_pool_indices = list(range(len(pool)))

    def _seed_score(idx: int) -> float:
        cand = pool[idx]
        pose_norm = float(np.linalg.norm(cand.pose))
        frontal_weight = 1.0 / (1.0 + 2.5 * pose_norm)
        identity_weight = 0.7 + 0.3 * max(0.0, float(cand.sim_to_main))
        return float(cand.quality_score) * frontal_weight * identity_weight

    seed_idx = max(seed_pool_indices, key=_seed_score)

    selected: list[WebFaceCandidate] = [pool.pop(seed_idx)]
    selected_embs = np.vstack([selected[0].embedding]).astype(np.float32)
    selected_poses = np.vstack([selected[0].pose]).astype(np.float32)

    while pool:
        best_idx = 0
        best_score = -1e9

        remaining_embs = np.vstack([c.embedding for c in pool]).astype(np.float32)
        remaining_poses = np.vstack([c.pose for c in pool]).astype(np.float32)

        # (R, S) benzerlik matrisi -> her aday için seçilenlere maksimum benzerlik
        sim_to_sel = remaining_embs @ selected_embs.T
        max_sims = np.max(sim_to_sel, axis=1)

        # (R, S, 3) kafa açısı farkı -> her aday için seçilenlere en yakın açı mesafesi
        pose_diffs = remaining_poses[:, None, :] - selected_poses[None, :, :]
        pose_dists = np.linalg.norm(pose_diffs, axis=2)
        min_pose_dists = np.min(pose_dists, axis=1)

        for idx, cand in enumerate(pool):
            # 0.78 doyumu: 0.16 benzerlikli uç adayların, gerçek kişinin 0.35-0.55
            # benzerlikli şapkalı/gözlüklü/yan profilli karelerini ezmesini engeller.
            emb_div = min(1.0 - float(max_sims[idx]), 0.78)
            pose_div = min(1.2, float(min_pose_dists[idx]))
            identity_bonus = 0.06 if float(cand.sim_to_main) >= 0.25 else 0.0
            fps_score = (
                0.60 * emb_div
                + 0.40 * pose_div
                + identity_bonus
                + 1e-4 * float(cand.det_score)
            )
            if fps_score > best_score:
                best_score = fps_score
                best_idx = idx

        chosen = pool.pop(best_idx)
        selected.append(chosen)
        selected_embs = np.vstack([selected_embs, chosen.embedding]).astype(np.float32)
        selected_poses = np.vstack([selected_poses, chosen.pose]).astype(np.float32)

    if outlier_candidates:
        selected.extend(outlier_candidates)

    return selected


# ======================================================================
# 4. Ana Orkestratör Sınıf (WebImageFinder)
# ======================================================================


class WebImageFinder:
    """
    Kişi adı/lakabı üzerinden internetten aday görselleri arayan, paralel indirip
    doğrudan-ONNX FaceEngine ile süzen ve Farthest-Point Sampling ile çeşitlilik
    sıralaması yapan ana sınıf.
    """

    def __init__(self, face_engine: FaceEngine) -> None:
        self._face_engine = face_engine

    def search_and_prepare(
        self,
        query: str,
        target_urls: int = TARGET_CANDIDATE_URLS,
        existing_embeddings: Optional[np.ndarray] = None,
        progress_callback: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> WebSearchSessionResult:
        """
        Tam arama -> indirme -> yüz tarama -> kopya eleme -> çoğunluk kümesi ->
        çeşitlilik sıralaması boru hattını çalıştırır.
        """
        _cleanup_stale_temp_dirs()
        clean_query = (query or "").strip()
        if not clean_query:
            return WebSearchSessionResult(query=clean_query, error="empty_query")

        if not self._face_engine.model_ready:
            return WebSearchSessionResult(query=clean_query, error="model_not_ready")

        temp_dir = Path(tempfile.mkdtemp(prefix=TEMP_DIR_PREFIX))
        session_result = WebSearchSessionResult(query=clean_query, temp_dir=temp_dir)

        try:
            # 1. İki katmanlı paralel URL arama (DDG + Bing birlikte, ~110-130 ham URL)
            hits = collect_candidate_urls(
                query=clean_query,
                target_count=target_urls,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            seen_urls: set[str] = {h.image_url for h in hits}
            session_result.urls_found = len(hits)

            if cancel_event is not None and cancel_event.is_set():
                session_result.cancelled = True
                session_result.cleanup()
                return session_result

            valid_candidates: list[WebFaceCandidate] = []
            if hits:
                # 2. Paralel indirme (ThreadPoolExecutor(max_workers=8), maks 4 sn, maks 6 MB)
                downloaded = _download_candidates_parallel(
                    hits=hits,
                    temp_dir=temp_dir,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                    filename_prefix="cand",
                )
                session_result.downloaded_count = len(downloaded)

                if cancel_event is not None and cancel_event.is_set():
                    session_result.cancelled = True
                    session_result.cleanup()
                    return session_result

                if downloaded:
                    # 3. Doğrudan-ONNX FaceEngine ile tek-yüzlü net adayları çıkar
                    valid_candidates = self._scan_downloaded_faces(
                        downloaded=downloaded,
                        progress_callback=progress_callback,
                        cancel_event=cancel_event,
                    )

            if cancel_event is not None and cancel_event.is_set():
                session_result.cancelled = True
                session_result.cleanup()
                return session_result

            # 4. İlk tur kopya elemesi (> 0.87); geçerli tek-yüzlü aday < 24 ise
            # "portre" ve "face" ek sorgularıyla havuzu 25-35+ adaya tamamla
            deduped, dup_removed = deduplicate_candidates(
                valid_candidates,
                sim_threshold=DUPLICATE_SIMILARITY_THRESHOLD,
                existing_embeddings=existing_embeddings,
            )
            for rem in dup_removed:
                _safe_unlink(rem.image_path)

            if (
                len(deduped) < MIN_VALID_CANDIDATES_FOR_SUPPLEMENT
                and not (cancel_event is not None and cancel_event.is_set())
            ):
                if progress_callback is not None:
                    progress_callback(86, _t("autofind.status_searching_fallback"))
                supp_hits: list[SearchImageHit] = []
                for suffix in ("portre", "face"):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    extra = collect_candidate_urls(
                        query=f"{clean_query} {suffix}",
                        target_count=SUPPLEMENT_TARGET_URLS,
                        progress_callback=None,
                        cancel_event=cancel_event,
                    )
                    for eh in extra:
                        if eh.image_url not in seen_urls:
                            seen_urls.add(eh.image_url)
                            supp_hits.append(eh)
                    if len(supp_hits) >= SUPPLEMENT_TARGET_URLS:
                        break

                if cancel_event is not None and cancel_event.is_set():
                    session_result.cancelled = True
                    session_result.cleanup()
                    return session_result

                if supp_hits:
                    session_result.urls_found += len(supp_hits)
                    supp_downloaded = _download_candidates_parallel(
                        hits=supp_hits[:SUPPLEMENT_TARGET_URLS],
                        temp_dir=temp_dir,
                        progress_callback=None,
                        cancel_event=cancel_event,
                        filename_prefix="supp",
                    )
                    session_result.downloaded_count += len(supp_downloaded)

                    if cancel_event is not None and cancel_event.is_set():
                        session_result.cancelled = True
                        session_result.cleanup()
                        return session_result

                    if supp_downloaded:
                        supp_valid = self._scan_downloaded_faces(
                            downloaded=supp_downloaded,
                            progress_callback=None,
                            cancel_event=cancel_event,
                        )
                        if supp_valid:
                            deduped, dup_removed_2 = deduplicate_candidates(
                                deduped + supp_valid,
                                sim_threshold=DUPLICATE_SIMILARITY_THRESHOLD,
                                existing_embeddings=existing_embeddings,
                            )
                            for rem in dup_removed_2:
                                _safe_unlink(rem.image_path)

            if cancel_event is not None and cancel_event.is_set():
                session_result.cancelled = True
                session_result.cleanup()
                return session_result

            if not deduped:
                session_result.cleanup()
                return session_result

            if progress_callback is not None:
                progress_callback(92, _t("autofind.status_ranking"))

            # 5. Çoğunluk kümesi (>= 0.30) + düşük eşik (>= 0.15) ile ana kişiyi izole et
            primary_pool, outlier_pool, _centroid = filter_by_majority_cluster(
                deduped,
                cluster_threshold=MAJORITY_CLUSTER_SIM_THRESHOLD,
                min_main_sim=MIN_MAIN_PERSON_SIMILARITY,
                sufficient_count=SUFFICIENT_PRIMARY_CANDIDATES,
            )

            kept_set = {id(c) for c in primary_pool} | {id(c) for c in outlier_pool}
            for cand in deduped:
                if id(cand) not in kept_set:
                    _safe_unlink(cand.image_path)

            # 6. Farthest-Point Sampling ile maksimum açı/aksesuar çeşitliliği sıralaması
            ranked = rank_by_farthest_point_diversity(
                primary_candidates=primary_pool,
                outlier_candidates=outlier_pool,
            )

            session_result.candidates = ranked
            if progress_callback is not None:
                progress_callback(100, _t("autofind.status_ranking"))
            return session_result

        except Exception as exc:
            logger.error("Otomatik fotoğraf bulma sırasında beklenmeyen hata: %s", exc)
            session_result.error = str(exc)
            session_result.cleanup()
            return session_result

    def _scan_downloaded_faces(
        self,
        downloaded: list[tuple[Path, str]],
        progress_callback: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> list[WebFaceCandidate]:
        """
        İndirilen görselleri doğrudan-ONNX FaceEngine ile tarar:
        - Yalnızca tek geçerli yüz içeren (`len(faces) == 1`)
        - `det_score >= 0.45`
        - Yüz genişliği ve yüksekliği `>= 55 px`
        - Aşırı bulanık olmayan (`Laplacian >= 65.0`)
        görselleri aday listesine alır; diğer geçici dosyaları diskten siler.
        """
        valid: list[WebFaceCandidate] = []
        total = len(downloaded)

        for idx, (img_path, src_url) in enumerate(downloaded, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break

            if progress_callback is not None:
                pct = 50 + int((idx / max(1, total)) * 40)
                progress_callback(pct, _t("autofind.status_analyzing", done=idx, total=total))

            try:
                raw_bytes = img_path.read_bytes()
                image = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.size == 0:
                    _safe_unlink(img_path)
                    continue

                faces = self._face_engine.extract_faces(image)
                if len(faces) != 1:
                    _safe_unlink(img_path)
                    continue

                face = faces[0]
                det_score = float(face.get("det_score", 0.0))
                bbox = list(face.get("bbox") or [0, 0, 0, 0])
                if len(bbox) != 4:
                    _safe_unlink(img_path)
                    continue

                face_w = int(bbox[2]) - int(bbox[0])
                face_h = int(bbox[3]) - int(bbox[1])
                if det_score < WEB_MIN_DET_SCORE or face_w < WEB_MIN_FACE_SIZE_PX or face_h < WEB_MIN_FACE_SIZE_PX:
                    _safe_unlink(img_path)
                    continue

                sharpness = compute_face_sharpness(image, bbox)
                if sharpness < WEB_MIN_SHARPNESS:
                    _safe_unlink(img_path)
                    continue

                emb = face.get("embedding")
                if emb is None:
                    _safe_unlink(img_path)
                    continue

                kps = face.get("kps")
                pose_vec, _ = estimate_head_pose(kps, bbox)
                quality_score = compute_face_quality_score(det_score, sharpness, bbox)

                valid.append(
                    WebFaceCandidate(
                        image_path=img_path,
                        source_url=src_url,
                        bbox=bbox,
                        det_score=det_score,
                        sharpness=sharpness,
                        quality_score=quality_score,
                        embedding=np.asarray(emb, dtype=np.float32),
                        kps=kps,
                        pose=pose_vec,
                    )
                )
            except Exception as exc:
                logger.debug("İndirilen aday yüz taranamadı (%s): %s", img_path.name, exc)
                _safe_unlink(img_path)
                continue

        return valid
