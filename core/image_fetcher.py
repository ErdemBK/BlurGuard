"""
BlurGuard - Görsel İndirme ve Çözümleme Modülü (core/image_fetcher.py).

Bu modül; tarayıcı eklentisinden gelen HTTP/HTTPS URL'lerini aiohttp ile
asenkron ve eşzamanlı indirir, data:image/... biçimindeki Base64 verilerini ağ
isteği yapmadan doğrudan bellekte çözer, animasyonlu WebP/AVIF gibi formatlarda
Pillow desteğini devreye sokar ve çıkarım öncesi boyut optimizasyonu uygular.
"""

import asyncio
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Optional

import aiohttp
import cv2
import numpy as np
from PIL import Image, ImageSequence

from config import (
    DEFAULT_USER_AGENT,
    FETCH_MAX_CONCURRENCY,
    FETCH_TIMEOUT_SECONDS,
    MAX_IMAGE_DOWNLOAD_BYTES,
    MAX_INFERENCE_DIMENSION,
)
from core.logger import get_logger

logger = get_logger("core.image_fetcher")

DEFAULT_DECODE_WORKERS: int = 6


@dataclass
class FetchedMedia:
    """Çözümlenmiş statik veya çok kareli (animasyonlu) görsel çıktısı."""

    frames: list[np.ndarray]
    is_animated: bool = False


class ImageFetcher:
    """
    Görsel kaynaklarını (URL veya Base64 Data URI) OpenCV BGR numpy dizisine
    dönüştüren asenkron ve hata toleranslı sınıf.
    """

    def __init__(
        self,
        max_concurrency: int = FETCH_MAX_CONCURRENCY,
        timeout_seconds: float = FETCH_TIMEOUT_SECONDS,
        max_bytes: int = MAX_IMAGE_DOWNLOAD_BYTES,
        max_dimension: int = MAX_INFERENCE_DIMENSION,
        decode_workers: int = DEFAULT_DECODE_WORKERS,
    ) -> None:
        """
        Görsel getirici yapılandırmasını başlatır.

        Args:
            max_concurrency: Aynı anda açık tutulabilecek maksimum HTTP bağlantısı.
            timeout_seconds: İstek başına toplam zaman aşımı (saniye).
            max_bytes: İndirilecek veya çözümlenecek maksimum bayt sınırı (8 MB).
            max_dimension: Uzun kenar için maksimum piksel boyutu (960 px).
            decode_workers: Paralel görsel çözümleme iş parçacığı sayısı (varsayılan: 6).
        """
        self._max_concurrency = max(1, int(max_concurrency))
        self._timeout_seconds = float(timeout_seconds)
        self._max_bytes = int(max_bytes)
        self._max_dimension = int(max_dimension)
        self._decode_workers = max(1, int(decode_workers))

        # Eşzamanlı ağ isteklerini sınırlandırmak için asyncio.Semaphore kullanılır.
        self._semaphore = asyncio.Semaphore(self._max_concurrency)
        self._session: Optional[aiohttp.ClientSession] = None
        self._session_loop: Optional[asyncio.AbstractEventLoop] = None
        self._decode_executor: Optional[ThreadPoolExecutor] = None

    def _get_decode_executor(self) -> ThreadPoolExecutor:
        """Paralel görsel çözümleme için ThreadPoolExecutor havuzunu tembel başlatır."""
        if self._decode_executor is None:
            self._decode_executor = ThreadPoolExecutor(
                max_workers=self._decode_workers,
                thread_name_prefix="BlurGuardImgWorker",
            )
        return self._decode_executor

    async def _get_session(self) -> aiohttp.ClientSession:
        """
        Aktif olay döngüsüne (event loop) bağlı aiohttp.ClientSession örneğini
        tembel (lazy) biçimde oluşturur veya mevcut açık oturumu döndürür.
        """
        current_loop = asyncio.get_running_loop()
        if (
            self._session is None
            or self._session.closed
            or self._session_loop is not current_loop
        ):
            if self._session is not None and not self._session.closed:
                try:
                    await self._session.close()
                except Exception:
                    pass

            timeout = aiohttp.ClientTimeout(total=self._timeout_seconds)
            connector = aiohttp.TCPConnector(limit=self._max_concurrency, ttl_dns_cache=300)
            headers = {
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
            }
            self._session = aiohttp.ClientSession(
                timeout=timeout,
                connector=connector,
                headers=headers,
            )
            self._session_loop = current_loop
        return self._session

    def shutdown_executor(self) -> None:
        """Görsel çözümleme ThreadPoolExecutor havuzunu senkron kapatır."""
        if self._decode_executor is not None:
            try:
                self._decode_executor.shutdown(wait=False)
            except Exception as exc:
                logger.debug("Decode executor kapatma uyarısı: %s", exc)
            self._decode_executor = None

    async def close(self) -> None:
        """Açık olan aiohttp oturumunu ve çözümleme havuzunu temiz biçimde kapatır."""
        if self._session is not None and not self._session.closed:
            try:
                await self._session.close()
            except Exception as exc:
                logger.warning("aiohttp oturumu kapatılırken uyarı: %s", exc)
        self._session = None
        self._session_loop = None
        self.shutdown_executor()

    def _decode_and_resize_bytes(self, raw_bytes: bytes) -> Optional[np.ndarray]:
        """Ham baytları BGR dizisine çözer ve çıkarım boyutuna ölçekler."""
        image = self.decode_image_bytes(raw_bytes)
        if image is None:
            return None
        return self.resize_for_inference(image)

    async def fetch_one(self, source: str) -> Optional[np.ndarray]:
        """
        Tek bir görsel kaynağını (Data URI veya HTTP/HTTPS URL) çözümler ve
        analize hazır BGR numpy dizisi olarak döndürür.
        """
        if not source or not isinstance(source, str):
            return None

        cleaned = source.strip()
        loop = asyncio.get_running_loop()
        if cleaned.startswith("data:image/"):
            # Base64 Data URI'ler ağ isteği gerektirmez; iş parçacığı havuzunda paralel çözülür.
            return await loop.run_in_executor(
                self._get_decode_executor(),
                self.decode_base64_image,
                cleaned,
                True,
            )

        if cleaned.startswith(("http://", "https://")):
            raw_bytes = await self._download_url(cleaned)
            if raw_bytes is None:
                return None
            return await loop.run_in_executor(
                self._get_decode_executor(),
                self._decode_and_resize_bytes,
                raw_bytes,
            )

        logger.debug("Desteklenmeyen görsel kaynak şeması atlandı: %.80s", cleaned)
        return None

    async def fetch_one_media(self, source: str) -> Optional[FetchedMedia]:
        """
        Tek bir görsel kaynağını çözümler; animasyonlu WebP/GIF/APNG ise en fazla
        3 örnek kare (baş, orta, son) içeren FetchedMedia döndürür.
        """
        if not source or not isinstance(source, str):
            return None

        cleaned = source.strip()
        loop = asyncio.get_running_loop()
        if cleaned.startswith("data:image/"):
            raw_bytes = self._extract_base64_bytes(cleaned)
            if raw_bytes is None:
                return None
            return await loop.run_in_executor(
                self._get_decode_executor(),
                self.decode_image_frames,
                raw_bytes,
                True,
            )

        if cleaned.startswith(("http://", "https://")):
            raw_bytes = await self._download_url(cleaned)
            if raw_bytes is None:
                return None
            return await loop.run_in_executor(
                self._get_decode_executor(),
                self.decode_image_frames,
                raw_bytes,
                True,
            )

        logger.debug("Desteklenmeyen görsel kaynak şeması atlandı: %.80s", cleaned)
        return None

    async def fetch_batch_media(self, items: dict[str, str]) -> dict[str, Optional[FetchedMedia]]:
        """
        Birden fazla {kimlik: kaynak} çiftini eşzamanlı olarak indirir/çözümler
        ve çok kareli görselleri FetchedMedia olarak döndürür.
        """
        if not items:
            return {}

        item_ids = list(items.keys())
        tasks = [self.fetch_one_media(items[item_id]) for item_id in item_ids]
        results_list = await asyncio.gather(*tasks, return_exceptions=True)

        resolved: dict[str, Optional[FetchedMedia]] = {}
        for item_id, result in zip(item_ids, results_list):
            if isinstance(result, Exception):
                logger.warning("Görsel toplu getirme hatası (id=%s): %s", item_id, result)
                resolved[item_id] = None
            else:
                resolved[item_id] = result
        return resolved

    async def fetch_batch(self, items: dict[str, str]) -> dict[str, Optional[np.ndarray]]:
        """
        Birden fazla {kimlik: kaynak} çiftini eşzamanlı olarak indirir/çözümler.

        asyncio.gather(..., return_exceptions=True) sayesinde tek bir URL'nin
        zaman aşımına uğraması paketteki diğer görsellerin işlenmesini durdurmaz.
        """
        if not items:
            return {}

        item_ids = list(items.keys())
        tasks = [self.fetch_one(items[item_id]) for item_id in item_ids]
        results_list = await asyncio.gather(*tasks, return_exceptions=True)

        resolved: dict[str, Optional[np.ndarray]] = {}
        for item_id, result in zip(item_ids, results_list):
            if isinstance(result, Exception):
                logger.warning("Görsel toplu getirme hatası (id=%s): %s", item_id, result)
                resolved[item_id] = None
            else:
                resolved[item_id] = result
        return resolved

    async def _download_url(self, url: str) -> Optional[bytes]:
        """
        HTTP/HTTPS URL'sinden görsel baytlarını güvenli sınırlar içinde indirir.

        Content-Length 8 MB üzerindeyse indirme başlatılmaz; akış sırasında
        boyut 8 MB'ı aşarsa okuma derhal kesilir.
        """
        async with self._semaphore:
            try:
                session = await self._get_session()
                async with session.get(url, allow_redirects=True) as response:
                    if response.status != 200:
                        logger.debug(
                            "Görsel HTTP %d yanıtı verdi, atlandı: %.100s",
                            response.status,
                            url,
                        )
                        return None

                    content_length = response.headers.get("Content-Length")
                    if content_length is not None:
                        try:
                            if int(content_length) > self._max_bytes:
                                logger.debug(
                                    "Görsel boyut sınırını (%d B) aşıyor (%s B), atlandı: %.100s",
                                    self._max_bytes,
                                    content_length,
                                    url,
                                )
                                return None
                        except ValueError:
                            pass

                    # Sunucu Content-Length bildirmediyse belleği korumak için
                    # veriyi 64 KB'lık parçalar (chunk) halinde okuyup sayıyoruz.
                    chunks: list[bytes] = []
                    total_read = 0
                    async for chunk in response.content.iter_chunked(65536):
                        total_read += len(chunk)
                        if total_read > self._max_bytes:
                            logger.debug(
                                "Görsel akış sırasında %d B sınırını aştı, kesildi: %.100s",
                                self._max_bytes,
                                url,
                            )
                            return None
                        chunks.append(chunk)

                    return b"".join(chunks)
            except asyncio.TimeoutError:
                logger.debug("Görsel indirme zaman aşımına uğradı: %.100s", url)
                return None
            except aiohttp.ClientError as exc:
                logger.debug("Görsel indirme ağ hatası (%.100s): %s", url, exc)
                return None
            except Exception as exc:
                logger.warning("Beklenmeyen görsel indirme hatası (%.100s): %s", url, exc)
                return None

    def _extract_base64_bytes(self, data_uri_or_b64: str) -> Optional[bytes]:
        """Data URI veya ham Base64 dizgisini güvenli sınırlar içinde ham baytlara çözer."""
        if not data_uri_or_b64 or not isinstance(data_uri_or_b64, str):
            return None

        try:
            payload = data_uri_or_b64.strip()
            if "," in payload and payload.startswith("data:"):
                header, payload = payload.split(",", 1)
                if ";base64" not in header.lower():
                    logger.debug("Base64 olmayan Data URI desteklenmiyor: %.60s", header)
                    return None

            cleaned_b64 = "".join(payload.split())
            if not cleaned_b64:
                return None

            padding = len(cleaned_b64) % 4
            if padding != 0:
                cleaned_b64 += "=" * (4 - padding)

            estimated_bytes = (len(cleaned_b64) * 3) // 4
            if estimated_bytes > self._max_bytes:
                logger.debug("Base64 görsel boyut sınırını (%d B) aşıyor.", self._max_bytes)
                return None

            raw_bytes = base64.b64decode(cleaned_b64, validate=False)
            if not raw_bytes or len(raw_bytes) > self._max_bytes:
                return None
            return raw_bytes
        except (binascii.Error, ValueError) as exc:
            logger.debug("Base64 çözümleme hatası: %s", exc)
            return None
        except Exception as exc:
            logger.warning("Base64 görsel işlenirken beklenmeyen hata: %s", exc)
            return None

    def decode_base64_image(
        self,
        data_uri_or_b64: str,
        apply_resize: bool = True,
    ) -> Optional[np.ndarray]:
        """
        'data:image/...;base64,...' veya ham Base64 metnini OpenCV BGR dizisine çözer.

        Google Görseller arama sonuçları yoğun biçimde inline Base64 görsel
        kullandığı için bu adım ağ gecikmesi olmadan doğrudan RAM'de çalışır.
        """
        raw_bytes = self._extract_base64_bytes(data_uri_or_b64)
        if raw_bytes is None:
            return None

        image = self.decode_image_bytes(raw_bytes)
        if image is None:
            return None

        return self.resize_for_inference(image) if apply_resize else image

    def decode_frame_base64(
        self,
        frame_base64: str,
        crop: Optional[dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """
        Video karesini (/analyze-frame) çözer, CORS captureVisibleTab yedeği için
        crop koordinatı verilmişse kırpar ve ardından çıkarım boyutuna ölçekler.
        """
        # Kırpma işlemi tam ekran çözünürlüğünde doğru koordinatlarla yapılabilmesi
        # için önce resize olmadan çözümlüyoruz.
        image = self.decode_base64_image(frame_base64, apply_resize=False)
        if image is None:
            return None

        if crop is not None:
            image = self.crop_image(image, crop)
            if image is None:
                return None

        return self.resize_for_inference(image)

    @staticmethod
    def _is_potentially_animated_bytes(raw_bytes: bytes) -> bool:
        """GIF, animasyonlu WebP (VP8X/ANIM), APNG veya AVIF dizisi başlığını tespit eder."""
        if not raw_bytes or len(raw_bytes) < 12:
            return False
        if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
            return True
        if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
            if len(raw_bytes) >= 21 and raw_bytes[12:16] == b"VP8X" and (raw_bytes[20] & 0x02):
                return True
            header_slice = raw_bytes[:128]
            if b"ANIM" in header_slice or b"ANMF" in header_slice:
                return True
        if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n") and b"acTL" in raw_bytes[:256]:
            return True
        if b"ftypavis" in raw_bytes[:64]:
            return True
        return False

    def decode_image_frames(
        self,
        raw_bytes: bytes,
        apply_resize: bool = True,
        max_frames: int = 3,
    ) -> Optional[FetchedMedia]:
        """
        Ham görsel baytlarını çözer; çok kareli (animasyonlu WebP/GIF/APNG) ise
        baş, orta ve son karelerden en fazla max_frames (3) örnek kare döndürür.
        """
        if not raw_bytes:
            return None

        is_header_animated = self._is_potentially_animated_bytes(raw_bytes)
        if is_header_animated:
            try:
                with Image.open(BytesIO(raw_bytes)) as pil_img:
                    n_frames = int(getattr(pil_img, "n_frames", 1) or 1)
                    if n_frames > 1:
                        if max_frames <= 1:
                            target_indices = [0]
                        elif max_frames == 2:
                            target_indices = list(dict.fromkeys([0, n_frames - 1]))
                        else:
                            target_indices = list(dict.fromkeys([0, n_frames // 2, n_frames - 1]))[:max_frames]

                        frames: list[np.ndarray] = []
                        for idx in target_indices:
                            try:
                                pil_img.seek(idx)
                                rgb_image = pil_img.convert("RGB")
                                bgr = cv2.cvtColor(np.asarray(rgb_image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                                if bgr is not None and bgr.size > 0:
                                    frames.append(self.resize_for_inference(bgr) if apply_resize else bgr)
                            except Exception:
                                continue
                        if frames:
                            return FetchedMedia(frames=frames, is_animated=True)
            except Exception as exc:
                logger.debug("Çok kareli görsel çözümleme uyarısı: %s", exc)

        single = self.decode_image_bytes(raw_bytes)
        if single is None:
            return None
        final_img = self.resize_for_inference(single) if apply_resize else single
        return FetchedMedia(frames=[final_img], is_animated=is_header_animated)

    def decode_image_bytes(self, raw_bytes: bytes) -> Optional[np.ndarray]:
        """
        Ham görsel baytlarını önce OpenCV (hızlı yol) ile, başarısız olursa
        animasyonlu WebP/AVIF/GIF desteği için Pillow ile BGR dizisine dönüştürür.
        """
        if not raw_bytes:
            return None

        # 1. Hızlı Yol: OpenCV C++ çözücü (JPEG, PNG, statik WebP vb.)
        try:
            np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
            image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
            if image is not None and image.size > 0:
                return image
        except Exception as exc:
            logger.debug("OpenCV imdecode başarısız, Pillow yedeğine geçiliyor: %s", exc)

        # 2. Yedek Yol: Pillow (animasyonlu WebP, GIF, AVIF veya sıra dışı renk profilleri)
        try:
            with Image.open(BytesIO(raw_bytes)) as pil_img:
                # Animasyonlu görsellerde ilk kareyi seçiyoruz.
                first_frame = next(ImageSequence.Iterator(pil_img), pil_img)
                rgb_image = first_frame.convert("RGB")
                np_rgb = np.asarray(rgb_image, dtype=np.uint8)
                # InsightFace ve OpenCV BGR kanal sırası beklediği için RGB -> BGR çeviriyoruz.
                return cv2.cvtColor(np_rgb, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            logger.debug("Pillow görsel çözümleme de başarısız oldu: %s", exc)
            return None

    @staticmethod
    def crop_image(image: np.ndarray, crop: dict[str, Any]) -> Optional[np.ndarray]:
        """
        Verilen {x, y, width, height} sözlüğüne göre görüntüyü güvenli sınırlar
        içinde kırpar (captureVisibleTab tam sekme yakalamaları için).
        """
        if image is None or image.size == 0 or not isinstance(crop, dict):
            return image

        try:
            img_h, img_w = image.shape[:2]
            x = int(round(float(crop.get("x", 0))))
            y = int(round(float(crop.get("y", 0))))
            width = int(round(float(crop.get("width", 0))))
            height = int(round(float(crop.get("height", 0))))

            if width <= 0 or height <= 0:
                logger.debug("Geçersiz kırpma boyutu atlandı: %s", crop)
                return None

            # Koordinatları görüntü sınırlarına (0..img_w, 0..img_h) sıkıştır.
            x1 = max(0, min(img_w, x))
            y1 = max(0, min(img_h, y))
            x2 = max(0, min(img_w, x + width))
            y2 = max(0, min(img_h, y + height))

            if x2 <= x1 or y2 <= y1:
                logger.debug("Kırpma alanı görüntü sınırları dışında kaldı: %s", crop)
                return None

            return np.ascontiguousarray(image[y1:y2, x1:x2])
        except (TypeError, ValueError) as exc:
            logger.warning("Kırpma parametreleri geçersiz (%s): %s", crop, exc)
            return None

    def resize_for_inference(self, image: np.ndarray) -> np.ndarray:
        """
        Görselin uzun kenarı MAX_INFERENCE_DIMENSION (960 px) değerini aşıyorsa
        en-boy oranını koruyarak cv2.INTER_AREA ile küçültür.

        INTER_AREA algoritması yüksek çözünürlüklü görselleri küçültürken
        kenar bozulmalarını (aliasing) en aza indirir ve VRAM kullanımını düşürür.
        """
        if image is None or image.size == 0:
            return image

        height, width = image.shape[:2]
        longest_side = max(height, width)
        if longest_side <= self._max_dimension:
            return image

        scale = self._max_dimension / float(longest_side)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
