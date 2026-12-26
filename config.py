"""
BlurGuard - Merkezi Yapılandırma ve Sabitler Modülü.

Bu modül; proje dizin yollarını, yerel API sunucu ayarlarını, yüz tanıma eşik
değerlerini, önbellek sınırlarını ve loglama parametrelerini tek bir merkezde
toplar. Diğer tüm modüller sabitlere buradan erişir.
"""

import os
import re
import sys
from pathlib import Path
from typing import Optional

# --- Uygulama Kimliği ---
# Arayüz başlığı, log mesajları ve FastAPI başlığında kullanılan marka adı.
APP_NAME: str = "BlurGuard"
APP_VERSION: str = "2.1.0"
APP_TAGLINE: str = "Yüz bulanıklaştırma ve engelleme koruması"

# --- Temel Dizin Yolları ---
# Frozen (PyInstaller .exe) modunda yazılabilir uygulama kökü exe'nin yanındaki
# klasördür; salt-okunur paket içi kaynaklar (_MEIPASS) RESOURCE_DIR üzerinden
# ayrı tutulur. Kaynak kod modunda her ikisi de proje köküne işaret eder.
def resolve_app_paths(
    frozen: Optional[bool] = None,
    executable: Optional[str | Path] = None,
    meipass: Optional[str | Path] = None,
    module_file: Optional[str | Path] = None,
) -> tuple[Path, Path]:
    """
    Uygulamanın yazılabilir kök dizinini (APP_DIR) ve salt-okunur kaynak
    dizinini (RESOURCE_DIR) çalışma moduna (frozen / kaynak kod) göre çözer.
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    if is_frozen:
        exe_target = sys.executable if executable is None else executable
        app_dir = Path(exe_target).resolve().parent
        raw_meipass = getattr(sys, "_MEIPASS", None) if meipass is None else meipass
        resource_dir = Path(raw_meipass).resolve() if raw_meipass else app_dir
        return app_dir, resource_dir

    source_target = __file__ if module_file is None else module_file
    app_dir = Path(source_target).resolve().parent
    return app_dir, app_dir


IS_FROZEN: bool = bool(getattr(sys, "frozen", False))
APP_DIR, RESOURCE_DIR = resolve_app_paths()
BASE_DIR: Path = APP_DIR

# Log dosyalarının tutulacağı klasör ve dönen log dosyasının tam yolu
LOGS_DIR: Path = APP_DIR / "logs"
LOG_FILE_PATH: Path = LOGS_DIR / "app.log"

# Veri, model, eğitim, profil ve veritabanı dosyalarının kök klasörü
DATA_DIR: Path = APP_DIR / "data"
PROFILES_DIR: Path = DATA_DIR / "profiles"
# Legacy single-profile paths retained for backward compatibility and migration
ANCHOR_DIR: Path = DATA_DIR / "anchor"
RAW_VIDEOS_DIR: Path = DATA_DIR / "raw_videos"
AUTO_COLLECTED_DIR: Path = DATA_DIR / "auto_collected"
EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
TARGET_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "target_embeddings.npy"
MODELS_DIR: Path = DATA_DIR / "models"
CUDA_CACHE_DIR: Path = DATA_DIR / "cuda_cache"
DB_PATH: Path = DATA_DIR / "blurguard.db"

# Profil klasörü içinde üretilecek standart dosya adları ve avatar parametreleri
PROFILE_EMBEDDINGS_FILENAME: str = "target_embeddings.npy"
AVATAR_FILENAME: str = "avatar.jpg"
AVATAR_SIZE_PX: int = 256
AVATAR_MARGIN_RATIO: float = 0.45

# Salt-okunur paket içi kaynak klasörleri (tarayıcı eklentisi ve arayüz)
EXTENSION_DIR: Path = RESOURCE_DIR / "extension"
UI_DIR: Path = RESOURCE_DIR / "ui"

# --- Yerel API Sunucusu Ayarları (Yalnızca Localhost) ---
# Dış ağ erişimini tamamen kapatmak için yalnızca 127.0.0.1 arayüzüne bağlanır.
API_HOST: str = "127.0.0.1"
API_PORT: int = 8765

# --- Yüz Tanıma ve Benzerlik Eşik Değerleri ---
# Kosinüs benzerliği (L2-normalize vektörlerin iç çarpımı) [-1.0, 1.0] aralığındadır.
DEFAULT_SIMILARITY_THRESHOLD: float = 0.45
MIN_SIMILARITY_THRESHOLD: float = 0.35
MAX_SIMILARITY_THRESHOLD: float = 0.65

# --- Bulanıklaştırma Modu ---
DEFAULT_BLUR_MODE: str = "face"
SUPPORTED_BLUR_MODES: tuple[str, ...] = ("face", "full")

# --- Arayüz Tema ve Dil Seçenekleri ---
DEFAULT_THEME: str = "dark"
SUPPORTED_THEMES: tuple[str, ...] = ("dark", "light")
DEFAULT_LANGUAGE: str = "tr"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("tr", "en")

# --- İki Aşamalı Eğitim (Anchor + Video) Sabitleri ---
# Çapa fotoğraflarda yüz tespit güven skoru alt sınırı (zorlu açılar için 0.50;
# ±35° döndürme/doğrulamalı yedek taramada en az 0.35 kabul edilir).
ANCHOR_MIN_DET_SCORE: float = 0.50
ANCHOR_FALLBACK_MIN_DET_SCORE: float = 0.35
# Video karelerindeki yüz tespit güven skoru alt sınırı
VIDEO_MIN_DET_SCORE: float = 0.60
# Videodaki yüzün çapa matrisiyle minimum kosinüs benzerliği
VIDEO_MATCH_ANCHOR_THRESHOLD: float = 0.40
# Laplacian varyansı alt sınırı; hareket bulanıklığı olan kareleri eler
MIN_SHARPNESS_VARIANCE: float = 60.0
# K-Means kümeleme ile üretilecek maksimum temsilci vektör sayısı
MAX_CLUSTER_COUNT: int = 45
# Statik görsellerde ve manuel çapa fotoğraflarda 0 yüz bulunduğunda denenecek döndürme açıları
ROTATION_FALLBACK_ANGLES: tuple[float, ...] = (35.0, -35.0)

# --- Akıllı ve Çeşitlilik Odaklı Otomatik Toplama (Auto-Collection) Sabitleri ---
# Tarayıcıdan otomatik toplanan yüz kırpıntılarının taşmasını önleyen üst sınır (200)
AUTO_COLLECT_MAX_IMAGES: int = 200
# Havuza otomatik eklenecek yüzün mevcut çapa/hedef vektörle minimum kosinüs benzerliği
AUTO_COLLECT_MIN_SIMILARITY: float = 0.60
# Otomatik toplama için standart ve farklı kafa açısı (kps) minimum yüz tespit güven skoru
AUTO_COLLECT_MIN_DET_SCORE: float = 0.70
AUTO_COLLECT_DIVERSE_MIN_DET_SCORE: float = 0.55
# Havuzdaki mevcut yüzlerden herhangi birine 0.84 üzerinde benzeyen (aynı açı) kopyaları eler
AUTO_COLLECT_MAX_DUPLICATE_SIM: float = 0.84
# Havuz henüz boşken ön cephedeki neredeyse birebir kopyaların (>= 0.94) eklenmesini önler
AUTO_COLLECT_MAX_TARGET_SIM: float = 0.94
# Havuz 200 sınırına ulaştığında çeşitlilik ve açı korumalı değiştirme için meta veri sabitleri
AUTO_COLLECT_METADATA_FILENAME: str = "pool_metadata.npz"
AUTO_COLLECT_SAME_ANGLE_SIM: float = 0.85
AUTO_COLLECT_QUALITY_IMPROVEMENT_RATIO: float = 1.15
AUTO_COLLECT_EMBEDDING_DIM: int = 512

# --- Görsel İndirme ve Ön İşleme Limitleri ---
# 8 MB üzerindeki görseller RAM ve ağ darboğazı yaratmamak için indirilmez.
MAX_IMAGE_DOWNLOAD_BYTES: int = 8 * 1024 * 1024
# Görselin uzun kenarı 960 px'den büyükse analiz öncesi orantılı küçültülür.
MAX_INFERENCE_DIMENSION: int = 960
# /analyze-batch isteğinde tek seferde kabul edilen maksimum görsel sayısı
MAX_BATCH_ITEMS: int = 25
# aiohttp eşzamanlı bağlantı sınırı ve istek başına zaman aşımı (saniye)
FETCH_MAX_CONCURRENCY: int = 8
FETCH_TIMEOUT_SECONDS: float = 3.0
# Sunucuların bot engellemesine takılmamak için standart masaüstü tarayıcı kimliği
DEFAULT_USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# --- Veritabanı ve Önbellek Sabitleri ---
# SQLite URL/hash önbelleğinin geçerlilik süresi (gün) ve maksimum satır sayısı
CACHE_TTL_DAYS: int = 14
MAX_CACHE_ROWS: int = 50000
DB_TIMEOUT_SECONDS: float = 10.0

# --- AI Model Configuration ---
# High-accuracy buffalo_l (det_10g + w600k_r50) is the default model package.
DEFAULT_MODEL_NAME: str = "buffalo_l"
SUPPORTED_MODELS: tuple[str, ...] = ("buffalo_l", "buffalo_s")
DETECTION_SIZE: tuple[int, int] = (640, 640)

# --- Loglama Sabitleri ---
# Maksimum 5 MB boyutunda dosya ve 3 yedek (app.log.1, .2, .3)
LOG_MAX_BYTES: int = 5 * 1024 * 1024
LOG_BACKUP_COUNT: int = 3

# --- Desteklenen Medya Uzantıları ---
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mkv", ".mov", ".webm")

# --- Varsayılan Ayarlar Sözlüğü (Veritabanı İlk Kurulumu) ---
DEFAULT_SETTINGS: dict[str, str] = {
    "enabled": "false",
    "global_paused": "0",
    "threshold": f"{DEFAULT_SIMILARITY_THRESHOLD:.2f}",
    "model_name": DEFAULT_MODEL_NAME,
    "blocked_count": "0",
    "blur_mode": DEFAULT_BLUR_MODE,
    "theme": DEFAULT_THEME,
    "language": DEFAULT_LANGUAGE,
}


def ensure_directories() -> None:
    """
    Projenin ihtiyaç duyduğu tüm çalışma klasörlerini güvenli biçimde oluşturur.

    Herhangi bir izin veya dosya sistemi hatasında istisnayı yakalayıp
    anlamlı bir RuntimeError yükseltir; böylece başlangıçta sessiz çökme önlenir.
    """
    writable_dirs: list[Path] = [
        LOGS_DIR,
        DATA_DIR,
        PROFILES_DIR,
        ANCHOR_DIR,
        RAW_VIDEOS_DIR,
        AUTO_COLLECTED_DIR,
        EMBEDDINGS_DIR,
        MODELS_DIR,
        CUDA_CACHE_DIR,
    ]
    if not IS_FROZEN:
        writable_dirs.extend([EXTENSION_DIR, UI_DIR])
    for directory in writable_dirs:
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"Gerekli proje klasörü oluşturulamadı ({directory}): {exc}"
            ) from exc


# --- Çoklu Profil Yol Yardımcıları ---
_TURKISH_CHAR_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "c",
        "ğ": "g",
        "Ğ": "g",
        "ı": "i",
        "İ": "i",
        "ö": "o",
        "Ö": "o",
        "ş": "s",
        "Ş": "s",
        "ü": "u",
        "Ü": "u",
    }
)


def slugify_profile_id(name: str, existing_ids: Optional[set[str]] = None) -> str:
    """
    Kullanıcının girdiği kişi adından güvenli, küçük harfli ve dosya sistemi
    dostu benzersiz bir profil kimliği (slug) üretir.
    """
    normalized = (name or "").translate(_TURKISH_CHAR_MAP).lower().strip()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", normalized).strip("_-")
    base_slug = cleaned[:40] if cleaned else "profil"

    taken = {item.lower() for item in (existing_ids or set())}
    if base_slug not in taken:
        return base_slug

    suffix = 2
    while f"{base_slug}_{suffix}" in taken:
        suffix += 1
    return f"{base_slug}_{suffix}"


def _sanitize_profile_id(profile_id: str) -> str:
    """Dizin dışına taşmayı (path traversal) önlemek için profil kimliğini doğrular."""
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", (profile_id or "").strip()).strip("._-")
    if not safe:
        raise ValueError("Geçersiz profil kimliği.")
    return safe


def get_profile_dir(profile_id: str) -> Path:
    """Belirtilen profile ait kök klasör yolunu (data/profiles/<id>/) döner."""
    return PROFILES_DIR / _sanitize_profile_id(profile_id)


def get_profile_anchor_dir(profile_id: str) -> Path:
    """Profilin çapa fotoğraflarının tutulduğu anchor/ alt klasörünü döner."""
    return get_profile_dir(profile_id) / "anchor"


def get_profile_videos_dir(profile_id: str) -> Path:
    """Profilin ham videolarının tutulduğu raw_videos/ alt klasörünü döner."""
    return get_profile_dir(profile_id) / "raw_videos"


def get_profile_auto_collected_dir(profile_id: str) -> Path:
    """Profilin otomatik toplanan yüzlerinin tutulduğu auto_collected/ klasörünü döner."""
    return get_profile_dir(profile_id) / "auto_collected"


def get_profile_embeddings_path(profile_id: str) -> Path:
    """Profilin eğitilmiş .npy vektör bankası dosya yolunu döner."""
    return get_profile_dir(profile_id) / PROFILE_EMBEDDINGS_FILENAME


def get_profile_avatar_path(profile_id: str) -> Path:
    """Profilin otomatik seçilen 256x256 avatar.jpg dosya yolunu döner."""
    return get_profile_dir(profile_id) / AVATAR_FILENAME


def get_profile_pool_metadata_path(profile_id: str) -> Path:
    """Profilin auto_collected/ havuzuna ait hafif meta veri (.npz) dosya yolunu döner."""
    return get_profile_auto_collected_dir(profile_id) / AUTO_COLLECT_METADATA_FILENAME


def ensure_profile_directories(profile_id: str) -> Path:
    """
    Bir profil için gerekli anchor/, raw_videos/ ve auto_collected/ alt
    klasörlerini güvenli biçimde oluşturur ve profil kök yolunu döner.
    """
    profile_root = get_profile_dir(profile_id)
    for folder in (
        profile_root,
        get_profile_anchor_dir(profile_id),
        get_profile_videos_dir(profile_id),
        get_profile_auto_collected_dir(profile_id),
    ):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"Profil klasörü oluşturulamadı ({folder}): {exc}") from exc
    return profile_root
