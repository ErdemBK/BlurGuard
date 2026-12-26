"""
BlurGuard - SQLite Database Manager (core/database.py).

Manages application settings, person profiles, and the SHA-256 image analysis
result cache in WAL mode with thread-safe locking.

The global 'enabled' flag is derived from per-profile switches: true when at
least one profile is enabled with embeddings, false otherwise.
"""

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import threading
from pathlib import Path
from typing import Any, Optional

from config import (
    ANCHOR_DIR,
    AUTO_COLLECTED_DIR,
    CACHE_TTL_DAYS,
    DB_PATH,
    DB_TIMEOUT_SECONDS,
    DEFAULT_BLUR_MODE,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL_NAME,
    DEFAULT_SETTINGS,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_THEME,
    MAX_CACHE_ROWS,
    MAX_SIMILARITY_THRESHOLD,
    MIN_SIMILARITY_THRESHOLD,
    PROFILES_DIR,
    RAW_VIDEOS_DIR,
    SUPPORTED_BLUR_MODES,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MODELS,
    SUPPORTED_THEMES,
    SUPPORTED_VIDEO_EXTENSIONS,
    TARGET_EMBEDDINGS_PATH,
    ensure_profile_directories,
    get_profile_anchor_dir,
    get_profile_auto_collected_dir,
    get_profile_dir,
    get_profile_videos_dir,
    slugify_profile_id,
)
from core.logger import get_logger

logger = get_logger("core.database")


class DatabaseManager:
    """
    SQLite veritabanı bağlantısını, şema oluşturmayı, ayar yönetimini ve
    TTL tabanlı önbellek temizliğini kapsülleyen yönetici sınıf.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        """
        Veritabanı yöneticisini başlatır, WAL modunu etkinleştirir ve tabloları kurar.

        Args:
            db_path: SQLite veritabanı dosyasının tam yolu.
        """
        self._db_path: Path = Path(db_path)
        # FastAPI asenkron iş parçacıkları ve PySide6 arayüzünün aynı anda
        # veritabanına erişmesi durumunda yarış koşullarını (race condition) önler.
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._closed: bool = False
        self._connect()
        self.initialize()

    def _connect(self) -> None:
        """
        SQLite bağlantısını açar ve yüksek eşzamanlılık için WAL PRAGMA
        ayarlarını uygular.
        """
        with self._lock:
            self._closed = False
            try:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                self._conn = sqlite3.connect(
                    str(self._db_path),
                    timeout=DB_TIMEOUT_SECONDS,
                    check_same_thread=False,
                )
                # Satırlara sütun adıyla (row["key"]) erişebilmek için Row fabrikası
                self._conn.row_factory = sqlite3.Row

                # PRAGMA journal_mode=WAL: Okuma ve yazma işlemlerinin birbirini
                # kilitlemeden eşzamanlı ilerlemesini sağlar.
                self._conn.execute("PRAGMA journal_mode=WAL;")
                # PRAGMA synchronous=NORMAL: WAL modunda veri güvenliğini koruyarak
                # disk senkronizasyon gecikmesini ciddi oranda düşürür.
                self._conn.execute("PRAGMA synchronous=NORMAL;")
                # Geçici sıralama/indeks işlemlerini RAM üzerinde tutar.
                self._conn.execute("PRAGMA temp_store=MEMORY;")
                self._conn.commit()
            except sqlite3.Error as exc:
                logger.error("SQLite bağlantısı açılamadı (%s): %s", self._db_path, exc)
                raise RuntimeError(f"Veritabanı bağlantısı kurulamadı: {exc}") from exc

    def _ensure_connection(self) -> sqlite3.Connection:
        """Bağlantı kapalıysa yeniden açar ve aktif Connection nesnesini döner."""
        if self._closed:
            raise sqlite3.ProgrammingError("Veritabanı bağlantısı kapatılmış durumda.")
        if self._conn is None:
            self._connect()
        assert self._conn is not None
        return self._conn

    def initialize(self) -> None:
        """
        Gerekli tabloları, indeksleri ve varsayılan ayar satırlarını oluşturur.
        Ardından süresi dolmuş önbellek kayıtlarını temizler.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                # Tablo 1: Uygulama durum ve ayarlarını anahtar-değer çifti olarak tutar.
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS settings (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )

                # Tablo 2: Analiz edilen görsel URL/Base64 SHA-256 özetlerini ve
                # yüz eşleşme sonuçlarını saklayarak tekrarlı GPU çıkarımını önler.
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS image_cache (
                        image_hash TEXT PRIMARY KEY,
                        is_match INTEGER NOT NULL,
                        max_score REAL NOT NULL,
                        boxes_json TEXT NOT NULL DEFAULT '[]',
                        profile_ids_json TEXT NOT NULL DEFAULT '[]',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )

                # Eski image_cache şemasında boxes_json sütunu yoksa sütunu ekle
                # ve kutu bilgisi eksik eski önbelleği temizle (temiz geçiş).
                cache_cols = {
                    str(row["name"])
                    for row in conn.execute("PRAGMA table_info(image_cache);").fetchall()
                }
                if "boxes_json" not in cache_cols:
                    conn.execute(
                        "ALTER TABLE image_cache ADD COLUMN boxes_json TEXT NOT NULL DEFAULT '[]';"
                    )
                    conn.execute("DELETE FROM image_cache;")
                    logger.info(
                        "image_cache tablosu boxes_json sütunuyla güncellendi ve eski önbellek temizlendi."
                    )
                if "profile_ids_json" not in cache_cols:
                    conn.execute(
                        "ALTER TABLE image_cache ADD COLUMN profile_ids_json TEXT NOT NULL DEFAULT '[]';"
                    )
                    logger.info(
                        "image_cache tablosu profile_ids_json sütunuyla güncellendi."
                    )

                # TTL (tarih bazlı) silme ve en eski kayıtları bulma sorgularını
                # hızlandırmak için created_at sütununa B-Tree indeksi eklenir.
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_image_cache_created_at
                    ON image_cache(created_at);
                    """
                )

                # Multi-person profiles table
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS profiles (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        enabled INTEGER DEFAULT 1,
                        mute_audio INTEGER DEFAULT 0,
                        blur_mode TEXT DEFAULT 'face',
                        embedding_count INTEGER DEFAULT 0,
                        avatar_path TEXT,
                        blocked_count INTEGER DEFAULT 0,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )

                profile_cols = {
                    str(row["name"])
                    for row in conn.execute("PRAGMA table_info(profiles);").fetchall()
                }
                if "blocked_count" not in profile_cols:
                    conn.execute(
                        "ALTER TABLE profiles ADD COLUMN blocked_count INTEGER DEFAULT 0;"
                    )
                    logger.info("profiles tablosu blocked_count sütunuyla güncellendi.")
                if "mute_audio" not in profile_cols:
                    conn.execute(
                        "ALTER TABLE profiles ADD COLUMN mute_audio INTEGER DEFAULT 0;"
                    )
                    logger.info("profiles tablosu mute_audio sütunuyla güncellendi.")
                if "blur_mode" not in profile_cols:
                    # Eski DB'de mevcut global blur_mode ayarını okuyup tüm mevcut profillere aktar
                    global_mode_row = conn.execute(
                        "SELECT value FROM settings WHERE key = 'blur_mode';"
                    ).fetchone()
                    raw_global_mode = (
                        str(global_mode_row["value"]).strip().lower()
                        if global_mode_row is not None
                        else DEFAULT_BLUR_MODE
                    )
                    initial_blur_mode = (
                        raw_global_mode
                        if raw_global_mode in SUPPORTED_BLUR_MODES
                        else DEFAULT_BLUR_MODE
                    )
                    conn.execute(
                        "ALTER TABLE profiles ADD COLUMN blur_mode TEXT DEFAULT 'face';"
                    )
                    conn.execute(
                        "UPDATE profiles SET blur_mode = ?;",
                        (initial_blur_mode,),
                    )
                    logger.info(
                        "profiles tablosu blur_mode sütunuyla güncellendi (varsayılan: %s).",
                        initial_blur_mode,
                    )

                # INSERT OR IGNORE: Kayıt zaten varsa kullanıcının mevcut ayarını ezmez,
                # yalnızca ilk kurulumda eksik varsayılan anahtarları ekler.
                for key, value in DEFAULT_SETTINGS.items():
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO settings (key, value)
                        VALUES (?, ?);
                        """,
                        (key, value),
                    )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO settings (key, value)
                    VALUES ('state_revision', '1');
                    """
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO settings (key, value)
                    VALUES ('global_paused', '0');
                    """
                )

                # Schema upgrade: migrate legacy model_name to buffalo_l and clear incompatible cache.
                ver_row = conn.execute(
                    "SELECT value FROM settings WHERE key = 'schema_version';"
                ).fetchone()
                current_version = str(ver_row["value"]) if ver_row is not None else "1"
                if current_version != "2":
                    conn.execute(
                        """
                        INSERT INTO settings (key, value, updated_at)
                        VALUES ('model_name', ?, CURRENT_TIMESTAMP)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at = CURRENT_TIMESTAMP;
                        """,
                        (DEFAULT_MODEL_NAME,),
                    )
                    conn.execute(
                        """
                        INSERT INTO settings (key, value, updated_at)
                        VALUES ('schema_version', '2', CURRENT_TIMESTAMP)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at = CURRENT_TIMESTAMP;
                        """
                    )
                    conn.execute("DELETE FROM image_cache;")
                    logger.info(
                        "Database schema upgraded to version 2 (default model: %s).",
                        DEFAULT_MODEL_NAME,
                    )

                # Eski pad'siz kutuların önbellekte kalmaması için cache_box_version kontrolü
                box_ver_row = conn.execute(
                    "SELECT value FROM settings WHERE key = 'cache_box_version';"
                ).fetchone()
                box_ver = str(box_ver_row["value"]) if box_ver_row is not None else "1"
                if box_ver != "2":
                    conn.execute("DELETE FROM image_cache;")
                    conn.execute(
                        """
                        INSERT INTO settings (key, value, updated_at)
                        VALUES ('cache_box_version', '2', CURRENT_TIMESTAMP)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at = CURRENT_TIMESTAMP;
                        """
                    )
                    logger.info("image_cache komşu-korumalı asimetrik kutu sürümüne (v2) güncellendi.")

                conn.commit()
                logger.info("SQLite veritabanı hazırlandı (WAL modu): %s", self._db_path)
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Veritabanı şeması oluşturulamadı: %s", exc)
                raise RuntimeError(f"Veritabanı şema hatası: {exc}") from exc

        # Eski tek kişilik data/anchor ve data/raw_videos verilerini 'Default Profile' profiline taşı.
        self.migrate_legacy_data_if_needed()
        # Ana "Engelle" butonu kaldırıldığı için açılışta genel durumu kişi anahtarlarından türet.
        self.sync_global_enabled_from_profiles()
        # Açılışta 14 günden eski veya 50.000 satırı aşan önbellek girdilerini temizle.
        self.cleanup_expired_cache()

    def get_journal_mode(self) -> str:
        """Aktif SQLite günlükleme modunu (örn. 'wal') sorgular."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute("PRAGMA journal_mode;")
                row = cursor.fetchone()
                return str(row[0]).lower() if row else "unknown"
            except sqlite3.Error as exc:
                logger.error("PRAGMA journal_mode sorgulanamadı: %s", exc)
                return "error"

    def get_table_names(self) -> list[str]:
        """Veritabanındaki mevcut tabloların isim listesini döndürür."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    """
                    SELECT name FROM sqlite_master
                    WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                    ORDER BY name;
                    """
                )
                return [str(row["name"]) for row in cursor.fetchall()]
            except sqlite3.Error as exc:
                logger.error("Tablo listesi okunamadı: %s", exc)
                return []

    # ------------------------------------------------------------------
    # Ayar Yönetimi (settings tablosu)
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Verilen anahtarın metin değerini okur; bulunamazsa varsayılanı döner."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                # Parametreli sorgu (?) SQL enjeksiyon riskini tamamen ortadan kaldırır.
                cursor = conn.execute(
                    "SELECT value FROM settings WHERE key = ?;",
                    (key,),
                )
                row = cursor.fetchone()
                return str(row["value"]) if row is not None else default
            except sqlite3.Error as exc:
                logger.error("Ayar okuma hatası (key=%s): %s", key, exc)
                return default

    def set_setting(self, key: str, value: str) -> bool:
        """
        Ayar anahtarını günceller veya yoksa oluşturur (UPSERT).
        updated_at alanı otomatik olarak CURRENT_TIMESTAMP ile yenilenir.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                # ON CONFLICT(key) DO UPDATE: Kayıt varsa değerini ve zaman damgasını günceller.
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = CURRENT_TIMESTAMP;
                    """,
                    (key, str(value)),
                )
                conn.commit()
                return True
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Ayar yazma hatası (key=%s): %s", key, exc)
                return False

    def get_all_settings(self) -> dict[str, str]:
        """settings tablosundaki tüm anahtar-değer çiftlerini sözlük olarak döner."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute("SELECT key, value FROM settings;")
                return {str(row["key"]): str(row["value"]) for row in cursor.fetchall()}
            except sqlite3.Error as exc:
                logger.error("Tüm ayarlar okunamadı: %s", exc)
                return dict(DEFAULT_SETTINGS)

    def is_enabled(self) -> bool:
        """Engelleme sisteminin aktif olup olmadığını boolean olarak döner."""
        raw = self.get_setting("enabled", "false")
        return str(raw).strip().lower() in ("true", "1", "yes")

    def is_global_paused(self) -> bool:
        """Tüm korumanın tek tıkla geçici olarak duraklatılıp duraklatılmadığını döner."""
        raw = self.get_setting("global_paused", "0")
        return str(raw).strip().lower() in ("1", "true", "yes")

    def set_global_paused(self, paused: bool) -> bool:
        """
        Genel duraklatma durumunu ('1' / '0') kaydeder; değiştiyse state_revision artırır.
        Bireysel profil anahtarlarına ve settings.enabled değerine dokunmaz.
        """
        with self._lock:
            previous = self.is_global_paused()
            desired = bool(paused)
            ok = self.set_setting("global_paused", "1" if desired else "0")
            if ok and previous != desired:
                self.bump_state_revision()
            return ok

    def get_state_revision(self) -> int:
        """Durum sürüm sayacını (state_revision) güvenli biçimde >= 1 tamsayı olarak döner."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                row = conn.execute(
                    "SELECT value FROM settings WHERE key = 'state_revision';"
                ).fetchone()
                if row is not None:
                    rev = int(str(row["value"]).strip())
                    if rev >= 1:
                        return rev
            except (sqlite3.Error, TypeError, ValueError):
                pass
            try:
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES ('state_revision', '1', CURRENT_TIMESTAMP)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = CURRENT_TIMESTAMP;
                    """
                )
                conn.commit()
            except sqlite3.Error as exc:
                logger.error("state_revision varsayılana yazılamadı: %s", exc)
            return 1

    def _bump_state_revision_locked(self, conn: sqlite3.Connection) -> int:
        """Kilit alınmışken state_revision sayacını 1 artırıp transaction içinde yazar."""
        current = 1
        try:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = 'state_revision';"
            ).fetchone()
            if row is not None:
                parsed = int(str(row["value"]).strip())
                if parsed >= 1:
                    current = parsed
        except (sqlite3.Error, TypeError, ValueError):
            current = 1

        next_rev = current + 1
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at)
            VALUES ('state_revision', ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP;
            """,
            (str(next_rev),),
        )
        return next_rev

    def bump_state_revision(self) -> int:
        """Durum sürüm sayacını (state_revision) atomik olarak 1 artırır ve yeni değeri döner."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                next_rev = self._bump_state_revision_locked(conn)
                conn.commit()
                return next_rev
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("state_revision artırılamadı: %s", exc)
                return self.get_state_revision()

    def set_enabled(self, enabled: bool) -> bool:
        """Engelleme durumunu ('true' / 'false') veritabanına kaydeder; değiştiyse sürümü artırır."""
        with self._lock:
            previous = self.is_enabled()
            desired = bool(enabled)
            ok = self.set_setting("enabled", "true" if desired else "false")
            if ok and previous != desired:
                self.bump_state_revision()
            return ok

    def count_blocking_profiles(self) -> int:
        """
        Anahtarı açık (enabled=1) VE eğitilmiş vektörü bulunan (embedding_count > 0)
        profil sayısını döner. Yalnızca bu profiller gerçek engelleme yapabilir.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                # COUNT(*) ile hem anahtarı açık hem de vektörü hazır profilleri sayıyoruz.
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM profiles
                    WHERE enabled = 1 AND embedding_count > 0;
                    """
                ).fetchone()
                return int(row["cnt"]) if row else 0
            except sqlite3.Error as exc:
                logger.error("Engelleyen profil sayısı okunamadı: %s", exc)
                return 0

    def sync_global_enabled_from_profiles(self) -> bool:
        """
        Genel 'enabled' ayarını kişi anahtarlarından türetir:
        - En az 1 profilin anahtarı açık ve vektörü hazırsa -> enabled = true
        - Hiçbiri açık değilse (veya hiç profil yoksa)       -> enabled = false

        Not: Profil tablosu tamamen boşsa ve eski tekil target_embeddings.npy
        kullanılıyorsa mevcut genel ayara dokunulmaz (geriye uyumluluk).

        Returns:
            Senkronizasyon sonrası genel engelleme durumu.
        """
        with self._lock:
            profiles = self.list_profiles()
            if not profiles and TARGET_EMBEDDINGS_PATH.is_file():
                return self.is_enabled()

            desired = self.count_blocking_profiles() > 0
            if self.is_enabled() != desired:
                self.set_enabled(desired)
                logger.info(
                    "Genel engelleme durumu kişi anahtarlarından senkronize edildi: enabled=%s",
                    desired,
                )
            return desired

    def get_threshold(self) -> float:
        """Kayıtlı benzerlik eşiğini float olarak güvenli sınırlar içinde döner."""
        raw = self.get_setting("threshold", str(DEFAULT_SIMILARITY_THRESHOLD))
        try:
            value = float(raw) if raw is not None else DEFAULT_SIMILARITY_THRESHOLD
        except (TypeError, ValueError):
            logger.warning("Geçersiz threshold değeri (%s), varsayılana dönülüyor.", raw)
            return DEFAULT_SIMILARITY_THRESHOLD
        return max(MIN_SIMILARITY_THRESHOLD, min(MAX_SIMILARITY_THRESHOLD, value))

    def set_threshold(self, threshold: float, clear_cache_on_change: bool = True) -> bool:
        """
        Update similarity threshold and clear image_cache when the threshold
        changes so stale match decisions are not reused.
        """
        try:
            clamped = round(
                max(MIN_SIMILARITY_THRESHOLD, min(MAX_SIMILARITY_THRESHOLD, float(threshold))),
                4,
            )
        except (TypeError, ValueError) as exc:
            logger.error("Geçersiz eşik değeri (%s): %s", threshold, exc)
            return False

        with self._lock:
            previous = self.get_threshold()
            success = self.set_setting("threshold", f"{clamped:.2f}")
            if success and abs(previous - clamped) > 1e-6:
                if clear_cache_on_change:
                    deleted = self.clear_cache(bump_revision=True)
                    logger.info(
                        "Eşik %.2f -> %.2f olarak güncellendi; %d önbellek kaydı temizlendi.",
                        previous,
                        clamped,
                        deleted,
                    )
                else:
                    self.bump_state_revision()
            return success

    def get_model_name(self) -> str:
        """Aktif InsightFace model paket adını (buffalo_s / buffalo_l) döner."""
        name = self.get_setting("model_name", DEFAULT_MODEL_NAME) or DEFAULT_MODEL_NAME
        return name if name in SUPPORTED_MODELS else DEFAULT_MODEL_NAME

    def set_model_name(self, model_name: str) -> bool:
        """InsightFace model adını doğrular ve veritabanına kaydeder."""
        if model_name not in SUPPORTED_MODELS:
            logger.warning("Desteklenmeyen model adı: %s", model_name)
            return False
        return self.set_setting("model_name", model_name)

    def get_blur_mode(self) -> str:
        """Aktif bulanıklaştırma modunu ('face' veya 'full') döner."""
        mode = (self.get_setting("blur_mode", DEFAULT_BLUR_MODE) or DEFAULT_BLUR_MODE).strip().lower()
        return mode if mode in SUPPORTED_BLUR_MODES else DEFAULT_BLUR_MODE

    def set_blur_mode(self, blur_mode: str) -> bool:
        """Bulanıklaştırma modunu doğrular ve önbelleği temizlemeden kaydeder; değiştiyse sürümü artırır."""
        normalized = (blur_mode or "").strip().lower()
        if normalized not in SUPPORTED_BLUR_MODES:
            logger.warning("Desteklenmeyen bulanıklaştırma modu: %s", blur_mode)
            return False
        with self._lock:
            previous = self.get_blur_mode()
            ok = self.set_setting("blur_mode", normalized)
            if ok and previous != normalized:
                self.bump_state_revision()
            return ok

    def get_theme(self) -> str:
        """Aktif arayüz temasını ('dark' veya 'light') güvenli biçimde döner."""
        try:
            raw = self.get_setting("theme", DEFAULT_THEME) or DEFAULT_THEME
            normalized = str(raw).strip().lower()
            return normalized if normalized in SUPPORTED_THEMES else DEFAULT_THEME
        except Exception as exc:
            logger.error("Tema ayarı okunamadı: %s", exc)
            return DEFAULT_THEME

    def set_theme(self, theme: str) -> bool:
        """Arayüz temasını doğrular ve önbelleği temizlemeden veritabanına kaydeder."""
        normalized = (theme or "").strip().lower()
        if normalized not in SUPPORTED_THEMES:
            logger.warning("Desteklenmeyen tema adı: %s", theme)
            return False
        try:
            return self.set_setting("theme", normalized)
        except Exception as exc:
            logger.error("Tema ayarı kaydedilemedi (%s): %s", normalized, exc)
            return False

    def get_language(self) -> str:
        """Aktif arayüz dilini ('tr' veya 'en') güvenli biçimde döner."""
        try:
            raw = self.get_setting("language", DEFAULT_LANGUAGE) or DEFAULT_LANGUAGE
            normalized = str(raw).strip().lower()
            return normalized if normalized in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE
        except Exception as exc:
            logger.error("Dil ayarı okunamadı: %s", exc)
            return DEFAULT_LANGUAGE

    def set_language(self, language: str) -> bool:
        """Arayüz dilini doğrular ve önbelleği temizlemeden veritabanına kaydeder."""
        normalized = (language or "").strip().lower()
        if normalized not in SUPPORTED_LANGUAGES:
            logger.warning("Desteklenmeyen dil kodu: %s", language)
            return False
        try:
            return self.set_setting("language", normalized)
        except Exception as exc:
            logger.error("Dil ayarı kaydedilemedi (%s): %s", normalized, exc)
            return False

    def get_blocked_count(self) -> int:
        """Toplam engellenen içerik sayacını güvenli biçimde okur."""
        raw = self.get_setting("blocked_count", "0")
        try:
            return max(0, int(raw)) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    def increment_blocked_count(self, delta: int = 1) -> int:
        """
        Engellenen içerik sayacını atomik olarak artırır ve yeni değeri döner.

        Okuma ve yazma işlemi tek bir kilit (self._lock) altında yapıldığı için
        eşzamanlı isteklerde sayaç kaybı yaşanmaz.
        """
        if delta <= 0:
            return self.get_blocked_count()

        with self._lock:
            conn = self._ensure_connection()
            try:
                current = self.get_blocked_count()
                updated = current + int(delta)
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES ('blocked_count', ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = CURRENT_TIMESTAMP;
                    """,
                    (str(updated),),
                )
                conn.commit()
                return updated
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Engelleme sayacı artırılamadı: %s", exc)
                return self.get_blocked_count()

    def reset_blocked_count(self) -> bool:
        """Engellenen içerik sayacını sıfırlar."""
        return self.set_setting("blocked_count", "0")

    # ------------------------------------------------------------------
    # Çoklu Profil Yönetimi (profiles tablosu) ve Otomatik Göç
    # ------------------------------------------------------------------

    @staticmethod
    def _has_media_files(directory: Path, extensions: tuple[str, ...]) -> bool:
        """Klasörde belirtilen uzantılardan en az bir dosya olup olmadığını döner."""
        if not directory.is_dir():
            return False
        ext_set = {ext.lower() for ext in extensions}
        try:
            return any(
                entry.is_file() and entry.suffix.lower() in ext_set
                for entry in directory.iterdir()
            )
        except OSError:
            return False

    @staticmethod
    def _move_directory_files(src_dir: Path, dst_dir: Path, extensions: tuple[str, ...]) -> int:
        """
        Kaynak klasördeki desteklenen dosyaları isim çakışması yaratmadan hedef
        profil klasörüne taşır (shutil.move).
        """
        if not src_dir.is_dir():
            return 0

        dst_dir.mkdir(parents=True, exist_ok=True)
        ext_set = {ext.lower() for ext in extensions}
        moved = 0

        try:
            for item in sorted(src_dir.iterdir(), key=lambda p: p.name.lower()):
                if not item.is_file() or item.suffix.lower() not in ext_set:
                    continue
                target = dst_dir / item.name
                if target.exists():
                    stem = item.stem
                    suffix = item.suffix
                    idx = 2
                    while (dst_dir / f"{stem}_{idx}{suffix}").exists():
                        idx += 1
                    target = dst_dir / f"{stem}_{idx}{suffix}"
                shutil.move(str(item), str(target))
                moved += 1
        except Exception as exc:
            logger.error("Eski dosyalar taşınırken hata (%s -> %s): %s", src_dir, dst_dir, exc)

        return moved

    def migrate_legacy_data_if_needed(self) -> Optional[str]:
        """
        If data/profiles/ is empty and legacy single-profile directories contain
        media, migrate them automatically into 'Default Profile'.
        """
        with self._lock:
            existing_profiles = self.list_profiles()
            has_profile_dirs = PROFILES_DIR.is_dir() and any(
                entry.is_dir() for entry in PROFILES_DIR.iterdir()
            )
            if existing_profiles or has_profile_dirs:
                return None

            has_anchor = self._has_media_files(ANCHOR_DIR, SUPPORTED_IMAGE_EXTENSIONS)
            has_videos = self._has_media_files(RAW_VIDEOS_DIR, SUPPORTED_VIDEO_EXTENSIONS)
            has_auto = self._has_media_files(AUTO_COLLECTED_DIR, SUPPORTED_IMAGE_EXTENSIONS)

            if not (has_anchor or has_videos or has_auto):
                return None

            profile_id = "default_profile"
            try:
                ensure_profile_directories(profile_id)
                moved_anchors = self._move_directory_files(
                    ANCHOR_DIR,
                    get_profile_anchor_dir(profile_id),
                    SUPPORTED_IMAGE_EXTENSIONS,
                )
                moved_videos = self._move_directory_files(
                    RAW_VIDEOS_DIR,
                    get_profile_videos_dir(profile_id),
                    SUPPORTED_VIDEO_EXTENSIONS,
                )
                moved_auto = self._move_directory_files(
                    AUTO_COLLECTED_DIR,
                    get_profile_auto_collected_dir(profile_id),
                    SUPPORTED_IMAGE_EXTENSIONS,
                )

                # Eski tekil buffalo_s embedding dosyası varsa buffalo_l ile
                # karıştırılmaması için temizlenir (yeniden işlenecektir).
                if TARGET_EMBEDDINGS_PATH.is_file():
                    try:
                        TARGET_EMBEDDINGS_PATH.unlink()
                    except OSError:
                        pass

                created = self.create_profile(
                    name="Default Profile",
                    profile_id=profile_id,
                    enabled=True,
                )
                if created is None:
                    return None

                logger.info(
                    "Legacy data migration completed -> 'Default Profile' "
                    "(%d anchor photos, %d videos, %d auto-collected images).",
                    moved_anchors,
                    moved_videos,
                    moved_auto,
                )
                return profile_id
            except Exception as exc:
                logger.error("Otomatik veri göçü başarısız oldu: %s", exc)
                return None

    def create_profile(
        self,
        name: str,
        profile_id: Optional[str] = None,
        enabled: bool = True,
        mute_audio: bool = False,
        blur_mode: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Yeni bir kişi profili oluşturur, disk klasörlerini hazırlar ve veritabanına ekler.
        """
        clean_name = (name or "").strip()
        if not clean_name:
            logger.warning("Boş profil adıyla kayıt oluşturulamaz.")
            return None

        normalized_mode = (blur_mode or DEFAULT_BLUR_MODE).strip().lower()
        if normalized_mode not in SUPPORTED_BLUR_MODES:
            normalized_mode = DEFAULT_BLUR_MODE

        with self._lock:
            conn = self._ensure_connection()
            try:
                existing_ids = {p["id"] for p in self.list_profiles()}
                final_id = (
                    slugify_profile_id(profile_id, existing_ids)
                    if profile_id
                    else slugify_profile_id(clean_name, existing_ids)
                )

                ensure_profile_directories(final_id)
                conn.execute(
                    """
                    INSERT INTO profiles (
                        id, name, enabled, mute_audio, blur_mode, embedding_count, avatar_path, blocked_count
                    )
                    VALUES (?, ?, ?, ?, ?, 0, NULL, 0);
                    """,
                    (final_id, clean_name, 1 if enabled else 0, 1 if mute_audio else 0, normalized_mode),
                )
                self._bump_state_revision_locked(conn)
                conn.commit()
                logger.info("Yeni profil oluşturuldu: id=%s, name=%s", final_id, clean_name)
                return self.get_profile(final_id)
            except (sqlite3.Error, RuntimeError, ValueError) as exc:
                conn.rollback()
                logger.error("Profil oluşturulamadı (%s): %s", clean_name, exc)
                return None

    def get_profile(self, profile_id: str) -> Optional[dict[str, Any]]:
        """Tek bir profilin tüm meta verilerini sözlük olarak döner."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                row = conn.execute(
                    """
                    SELECT id, name, enabled, mute_audio, blur_mode, embedding_count, avatar_path, blocked_count, created_at
                    FROM profiles
                    WHERE id = ?;
                    """,
                    (profile_id,),
                ).fetchone()
                if row is None:
                    return None
                return self._row_to_profile_dict(row)
            except sqlite3.Error as exc:
                logger.error("Profil okunamadı (id=%s): %s", profile_id, exc)
                return None

    def list_profiles(self, only_enabled: bool = False) -> list[dict[str, Any]]:
        """
        Kayıtlı tüm profilleri (veya yalnızca enabled=1 olanları) oluşturma
        sırasına göre döndürür.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                if only_enabled:
                    cursor = conn.execute(
                        """
                        SELECT id, name, enabled, mute_audio, blur_mode, embedding_count, avatar_path, blocked_count, created_at
                        FROM profiles
                        WHERE enabled = 1
                        ORDER BY created_at ASC, name ASC;
                        """
                    )
                else:
                    cursor = conn.execute(
                        """
                        SELECT id, name, enabled, mute_audio, blur_mode, embedding_count, avatar_path, blocked_count, created_at
                        FROM profiles
                        ORDER BY created_at ASC, name ASC;
                        """
                    )
                return [self._row_to_profile_dict(row) for row in cursor.fetchall()]
            except sqlite3.Error as exc:
                logger.error("Profil listesi okunamadı: %s", exc)
                return []

    def update_profile(
        self,
        profile_id: str,
        name: Optional[str] = None,
        embedding_count: Optional[int] = None,
        avatar_path: Optional[str] = None,
    ) -> bool:
        """Profilin adını, vektör sayısını veya avatar dosya yolunu günceller."""
        updates: list[str] = []
        params: list[Any] = []

        if name is not None and name.strip():
            updates.append("name = ?")
            params.append(name.strip())
        if embedding_count is not None:
            updates.append("embedding_count = ?")
            params.append(max(0, int(embedding_count)))
        if avatar_path is not None:
            updates.append("avatar_path = ?")
            params.append(avatar_path)

        if not updates:
            return True

        params.append(profile_id)
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    f"UPDATE profiles SET {', '.join(updates)} WHERE id = ?;",
                    params,
                )
                conn.commit()
                return cursor.rowcount > 0
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Profil güncellenemedi (id=%s): %s", profile_id, exc)
                return False

    def set_profile_enabled(
        self,
        profile_id: str,
        enabled: bool,
        clear_cache_on_change: bool = True,
    ) -> bool:
        """
        Profili kişi bazlı aktif/pasif yapar. Aktiflik değiştiğinde önceki
        engelleme sonuçları geçersiz olacağından image_cache temizlenir.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                existing = self.get_profile(profile_id)
                if existing is None:
                    return False

                new_flag = 1 if enabled else 0
                conn.execute(
                    "UPDATE profiles SET enabled = ? WHERE id = ?;",
                    (new_flag, profile_id),
                )
                conn.commit()

                if clear_cache_on_change and bool(existing["enabled"]) != bool(enabled):
                    self.clear_cache(bump_revision=True)

                # Kişi anahtarı değiştiğinde genel engelleme durumunu otomatik türet.
                self.sync_global_enabled_from_profiles()
                logger.info("Profil durumu güncellendi: id=%s, enabled=%s", profile_id, bool(enabled))
                return True
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Profil aktiflik durumu güncellenemedi (id=%s): %s", profile_id, exc)
                return False

    def set_profile_mute_audio(self, profile_id: str, mute_audio: bool) -> bool:
        """
        Kişiye özel 'Sesi Engelle' ayarını veritabanına kaydeder.
        Görsel yüz eşleşme sonuçlarını değiştirmediği için image_cache silinmez.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    "UPDATE profiles SET mute_audio = ? WHERE id = ?;",
                    (1 if mute_audio else 0, profile_id),
                )
                conn.commit()
                if cursor.rowcount <= 0:
                    return False
                logger.info(
                    "Profil ses engelleme ayarı güncellendi: id=%s, mute_audio=%s",
                    profile_id,
                    bool(mute_audio),
                )
                return True
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Profil ses engelleme ayarı güncellenemedi (id=%s): %s", profile_id, exc)
                return False

    def set_profile_blur_mode(self, profile_id: str, mode: str) -> bool:
        """
        Kişiye özel bulanıklaştırma modunu ('face' veya 'full') kaydeder.
        Değişiklik varsa tarayıcıyı ve önbelleği güncellemek için state_revision
        sayacını artırıp image_cache tablosunu temizler.
        """
        normalized = (mode or "").strip().lower()
        if normalized not in SUPPORTED_BLUR_MODES:
            logger.warning("Desteklenmeyen profil bulanıklaştırma modu: %s", mode)
            return False

        with self._lock:
            conn = self._ensure_connection()
            try:
                existing = self.get_profile(profile_id)
                if existing is None:
                    return False

                previous = str(existing.get("blur_mode", DEFAULT_BLUR_MODE)).strip().lower()
                conn.execute(
                    "UPDATE profiles SET blur_mode = ? WHERE id = ?;",
                    (normalized, profile_id),
                )
                conn.commit()
                if previous != normalized:
                    self.clear_cache(bump_revision=True)
                logger.info(
                    "Profil bulanıklaştırma modu güncellendi: id=%s, blur_mode=%s",
                    profile_id,
                    normalized,
                )
                return True
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Profil bulanıklaştırma modu güncellenemedi (id=%s): %s", profile_id, exc)
                return False

    def resolve_blur_mode_for_profiles(self, profile_ids: list[str]) -> str:
        """
        Eşleşen profil kimliklerinden herhangi biri aktif (enabled=1) ve
        blur_mode='full' ise 'full', aksi halde 'face' döndürür.
        """
        clean_ids: list[str] = []
        has_default_marker = False
        for pid in (profile_ids or []):
            s = str(pid).strip() if pid is not None else ""
            if not s:
                continue
            if s == "default":
                has_default_marker = True
                continue
            if s not in clean_ids:
                clean_ids.append(s)

        if not clean_ids:
            if has_default_marker and not self.list_profiles():
                return self.get_blur_mode()
            return DEFAULT_BLUR_MODE

        placeholders = ",".join("?" for _ in clean_ids)
        with self._lock:
            conn = self._ensure_connection()
            try:
                row = conn.execute(
                    f"""
                    SELECT 1
                    FROM profiles
                    WHERE id IN ({placeholders})
                      AND enabled = 1
                      AND blur_mode = 'full'
                    LIMIT 1;
                    """,
                    clean_ids,
                ).fetchone()
                return "full" if row is not None else "face"
            except sqlite3.Error as exc:
                logger.error("Profil bulanıklaştırma modu sorgusu hatası: %s", exc)
                return DEFAULT_BLUR_MODE

    def should_mute_for_profiles(self, profile_ids: list[str]) -> bool:
        """
        Eşleşen profil kimliklerinden en az birinin hem ana engeli (enabled=1)
        hem de ses engeli (mute_audio=1) açıksa True döner.
        """
        clean_ids = [str(pid).strip() for pid in (profile_ids or []) if pid and str(pid).strip()]
        if not clean_ids:
            return False

        unique_ids = list(dict.fromkeys(clean_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        with self._lock:
            conn = self._ensure_connection()
            try:
                row = conn.execute(
                    f"""
                    SELECT 1
                    FROM profiles
                    WHERE id IN ({placeholders})
                      AND enabled = 1
                      AND mute_audio = 1
                    LIMIT 1;
                    """,
                    unique_ids,
                ).fetchone()
                return row is not None
            except sqlite3.Error as exc:
                logger.error("Profil ses engelleme sorgusu hatası: %s", exc)
                return False

    def delete_profile(
        self,
        profile_id: str,
        remove_files: bool = True,
        clear_cache_on_delete: bool = True,
    ) -> bool:
        """
        Profili veritabanından siler ve remove_files=True ise data/profiles/<id>/
        klasörünü (tüm fotoğraf, video, avatar ve vektörleriyle) diskten kaldırır.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    "DELETE FROM profiles WHERE id = ?;",
                    (profile_id,),
                )
                conn.commit()
                deleted_from_db = cursor.rowcount > 0
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Profil veritabanından silinemedi (id=%s): %s", profile_id, exc)
                return False

            if remove_files:
                try:
                    profile_dir = get_profile_dir(profile_id).resolve()
                    profiles_root = PROFILES_DIR.resolve()
                    # Güvenlik kontrolü: Yalnızca data/profiles/ altındaki alt klasör silinir.
                    if profile_dir != profiles_root and profiles_root in profile_dir.parents:
                        if profile_dir.exists():
                            shutil.rmtree(profile_dir, onerror=self._handle_remove_readonly)
                            logger.info("Profil klasörü diskten tamamen silindi: %s", profile_dir)
                except Exception as exc:
                    logger.error("Profil klasörü silinirken hata (id=%s): %s", profile_id, exc)

            if clear_cache_on_delete:
                self.clear_cache(bump_revision=True)
            else:
                self.bump_state_revision()
            self.sync_global_enabled_from_profiles()
            return deleted_from_db

    @staticmethod
    def _handle_remove_readonly(func: Any, path: str, _exc_info: Any) -> None:
        """Windows üzerinde salt okunur dosya özniteliği varsa kaldırıp yeniden dener."""
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except OSError:
            pass

    def increment_profile_blocked_count(self, profile_id: str, delta: int = 1) -> int:
        """
        Belirtilen profilin engellenen içerik sayacını atomik olarak artırır
        ve güncel değeri döndürür.
        """
        clean_id = (profile_id or "").strip()
        if not clean_id or delta <= 0:
            return 0

        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    """
                    UPDATE profiles
                    SET blocked_count = COALESCE(blocked_count, 0) + ?
                    WHERE id = ?;
                    """,
                    (int(delta), clean_id),
                )
                conn.commit()
                if cursor.rowcount <= 0:
                    return 0
                row = conn.execute(
                    "SELECT blocked_count FROM profiles WHERE id = ?;",
                    (clean_id,),
                ).fetchone()
                return int(row["blocked_count"] or 0) if row is not None else 0
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Profil engelleme sayacı artırılamadı (id=%s): %s", clean_id, exc)
                return 0

    def get_profile_blocked_counts(self) -> dict[str, int]:
        """Tüm profillerin {profile_id: blocked_count} eşlemesini döndürür."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    """
                    SELECT id, blocked_count
                    FROM profiles
                    ORDER BY created_at ASC, name ASC;
                    """
                )
                return {
                    str(row["id"]): max(0, int(row["blocked_count"] or 0))
                    for row in cursor.fetchall()
                }
            except sqlite3.Error as exc:
                logger.error("Profil engelleme sayaçları okunamadı: %s", exc)
                return {}

    @staticmethod
    def _row_to_profile_dict(row: sqlite3.Row) -> dict[str, Any]:
        """SQLite profil satırını tipli Python sözlüğüne dönüştürür."""
        raw_mode = (
            str(row["blur_mode"]).strip().lower()
            if "blur_mode" in row.keys() and row["blur_mode"] is not None
            else DEFAULT_BLUR_MODE
        )
        blur_mode = raw_mode if raw_mode in SUPPORTED_BLUR_MODES else DEFAULT_BLUR_MODE
        return {
            "id": str(row["id"]),
            "name": str(row["name"]),
            "enabled": bool(row["enabled"]),
            "mute_audio": bool(row["mute_audio"]) if "mute_audio" in row.keys() else False,
            "blur_mode": blur_mode,
            "embedding_count": int(row["embedding_count"] or 0),
            "avatar_path": str(row["avatar_path"]) if row["avatar_path"] else None,
            "blocked_count": int(row["blocked_count"] or 0),
            "created_at": str(row["created_at"]) if row["created_at"] else "",
        }

    # ------------------------------------------------------------------
    # Görsel Analiz Önbelleği (image_cache tablosu)
    # ------------------------------------------------------------------

    @staticmethod
    def compute_source_hash(source: str) -> str:
        """
        Görsel kaynağından (URL veya Base64 Data URI) sabit uzunlukta SHA-256
        özeti üretir. Çok uzun Base64 dizgilerini doğrudan DB anahtarı yapmaktan kaçınır.
        """
        return hashlib.sha256(source.encode("utf-8", errors="ignore")).hexdigest()

    @staticmethod
    def _parse_boxes_json(raw: Any) -> list[list[float]]:
        """SQLite boxes_json sütununu güvenli biçimde normalize kutu listesine çevirir."""
        if not raw:
            return []
        try:
            parsed = json.loads(str(raw))
        except (TypeError, ValueError):
            return []
        if not isinstance(parsed, list):
            return []

        boxes: list[list[float]] = []
        for item in parsed:
            if not isinstance(item, (list, tuple)) or len(item) < 4:
                continue
            try:
                coords = [round(float(item[i]), 4) for i in range(4)]
            except (TypeError, ValueError):
                continue
            boxes.append(coords)
        return boxes

    @staticmethod
    def _parse_profile_ids_json(raw: Any) -> list[str]:
        """SQLite profile_ids_json sütununu güvenli biçimde profile_id listesine çevirir."""
        if not raw:
            return []
        try:
            parsed = json.loads(str(raw))
        except (TypeError, ValueError):
            return []
        if not isinstance(parsed, list):
            return []

        ids: list[str] = []
        for item in parsed:
            if item is None:
                continue
            pid = str(item).strip()
            if pid and pid not in ids:
                ids.append(pid)
        return ids

    def get_cached_result(self, image_hash: str) -> Optional[dict[str, Any]]:
        """
        Tek bir görsel özeti için TTL süresi dolmamış önbellek sonucunu döndürür.

        Returns:
            Bulunursa {"is_match": bool, "max_score": float, "boxes": list[list[float]], "profile_ids": list[str]}, yoksa None.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                # Yalnızca son CACHE_TTL_DAYS (14 gün) içinde yazılmış kayıtları geçerli sayar.
                cursor = conn.execute(
                    """
                    SELECT is_match, max_score, boxes_json, profile_ids_json
                    FROM image_cache
                    WHERE image_hash = ?
                      AND created_at >= datetime('now', ?);
                    """,
                    (image_hash, f"-{CACHE_TTL_DAYS} days"),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return {
                    "is_match": bool(row["is_match"]),
                    "max_score": float(row["max_score"]),
                    "boxes": self._parse_boxes_json(row["boxes_json"]),
                    "profile_ids": self._parse_profile_ids_json(row["profile_ids_json"]),
                }
            except sqlite3.Error as exc:
                logger.error("Önbellek tekil okuma hatası: %s", exc)
                return None

    def get_cached_results_bulk(self, image_hashes: list[str]) -> dict[str, dict[str, Any]]:
        """
        Birden fazla görsel özetini tek bir SQL IN sorgusuyla toplu olarak okur.
        /analyze-batch ucunda her öğe için ayrı sorgu atma maliyetini ortadan kaldırır.
        """
        if not image_hashes:
            return {}

        # Tekrarlanan hash'leri tekilleştir ve SQLite parametre limitine karşı koru.
        unique_hashes = list(dict.fromkeys(image_hashes))
        placeholders = ",".join("?" for _ in unique_hashes)
        params: list[Any] = [*unique_hashes, f"-{CACHE_TTL_DAYS} days"]

        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    f"""
                    SELECT image_hash, is_match, max_score, boxes_json, profile_ids_json
                    FROM image_cache
                    WHERE image_hash IN ({placeholders})
                      AND created_at >= datetime('now', ?);
                    """,
                    params,
                )
                return {
                    str(row["image_hash"]): {
                        "is_match": bool(row["is_match"]),
                        "max_score": float(row["max_score"]),
                        "boxes": self._parse_boxes_json(row["boxes_json"]),
                        "profile_ids": self._parse_profile_ids_json(row["profile_ids_json"]),
                    }
                    for row in cursor.fetchall()
                }
            except sqlite3.Error as exc:
                logger.error("Önbellek toplu okuma hatası: %s", exc)
                return {}

    def set_cached_result(
        self,
        image_hash: str,
        is_match: bool,
        max_score: float,
        boxes: Optional[list[list[float]]] = None,
        profile_ids: Optional[list[str]] = None,
        expected_revision: Optional[int] = None,
    ) -> bool:
        """Tek bir görselin analiz sonucunu (ve eşleşen yüz kutularını) önbelleğe yazar."""
        return self.set_cached_results_bulk(
            [(image_hash, is_match, max_score, boxes or [], profile_ids or [])],
            expected_revision=expected_revision,
        )

    def set_cached_results_bulk(
        self,
        entries: list[tuple[Any, ...]],
        expected_revision: Optional[int] = None,
    ) -> bool:
        """
        Birden fazla görsel analiz sonucunu tek bir SQLite transaction içinde
        toplu olarak (executemany) kaydeder.

        Geriye uyumluluk için 3'lü (hash, match, score), 4'lü (hash, match, score, boxes)
        veya 5'li (hash, match, score, boxes, profile_ids) demetleri kabul eder.
        """
        if not entries:
            return True

        prepared: list[tuple[str, int, float, str, str]] = []
        for entry in entries:
            img_hash = entry[0]
            match = entry[1]
            score = entry[2]
            boxes = entry[3] if len(entry) > 3 and entry[3] is not None else []
            raw_profile_ids = entry[4] if len(entry) > 4 and entry[4] is not None else []
            clean_profile_ids: list[str] = []
            for pid in raw_profile_ids:
                if pid is None:
                    continue
                s = str(pid).strip()
                if s and s not in clean_profile_ids:
                    clean_profile_ids.append(s)
            boxes_json = json.dumps(boxes, separators=(",", ":"))
            profile_ids_json = json.dumps(clean_profile_ids, separators=(",", ":"))
            prepared.append(
                (str(img_hash), 1 if match else 0, round(float(score), 6), boxes_json, profile_ids_json)
            )

        with self._lock:
            if expected_revision is not None and self.get_state_revision() != int(expected_revision):
                logger.debug(
                    "Bayat önbellek yazımı iptal edildi (beklenen epoch=%s, güncel=%s).",
                    expected_revision,
                    self.get_state_revision(),
                )
                return False
            conn = self._ensure_connection()
            try:
                # Tek transaction (BEGIN/COMMIT) toplu yazımı yüzlerce kat hızlandırır.
                conn.executemany(
                    """
                    INSERT INTO image_cache (
                        image_hash, is_match, max_score, boxes_json, profile_ids_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(image_hash) DO UPDATE SET
                        is_match = excluded.is_match,
                        max_score = excluded.max_score,
                        boxes_json = excluded.boxes_json,
                        profile_ids_json = excluded.profile_ids_json,
                        created_at = CURRENT_TIMESTAMP;
                    """,
                    prepared,
                )
                conn.commit()
                self._enforce_cache_limit_locked(conn)
                return True
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Önbellek toplu yazma hatası: %s", exc)
                return False

    def clear_cache(self, bump_revision: bool = True) -> int:
        """
        Tüm image_cache tablosunu temizler (Eşik değişimi, yeniden eğitim veya
        kullanıcının 'Önbelleği Temizle' butonuna basması durumunda çağrılır).
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute("DELETE FROM image_cache;")
                if bump_revision:
                    self._bump_state_revision_locked(conn)
                conn.commit()
                deleted_rows = cursor.rowcount if cursor.rowcount >= 0 else 0
                logger.info("image_cache tablosu sıfırlandı (%d kayıt silindi).", deleted_rows)
                return deleted_rows
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Önbellek temizleme hatası: %s", exc)
                return 0

    def cleanup_expired_cache(self) -> int:
        """
        14 günlük TTL süresini doldurmuş ve MAX_CACHE_ROWS sınırını aşan eski
        kayıtları veritabanından temizler.
        """
        with self._lock:
            conn = self._ensure_connection()
            try:
                cursor = conn.execute(
                    """
                    DELETE FROM image_cache
                    WHERE created_at < datetime('now', ?);
                    """,
                    (f"-{CACHE_TTL_DAYS} days",),
                )
                expired_deleted = cursor.rowcount if cursor.rowcount >= 0 else 0
                conn.commit()
                overflow_deleted = self._enforce_cache_limit_locked(conn)
                total_deleted = expired_deleted + overflow_deleted
                if total_deleted > 0:
                    logger.info(
                        "Önbellek bakımı tamamlandı: %d süresi dolmuş, %d limit fazlası kayıt silindi.",
                        expired_deleted,
                        overflow_deleted,
                    )
                return total_deleted
            except sqlite3.Error as exc:
                conn.rollback()
                logger.error("Süresi dolmuş önbellek temizlenemedi: %s", exc)
                return 0

    def _enforce_cache_limit_locked(self, conn: sqlite3.Connection) -> int:
        """
        Önbellek satır sayısı MAX_CACHE_ROWS (50.000) sınırını aşarsa en eski
        kayıtları silerek veritabanı dosyasının şişmesini engeller.
        (Çağrılmadan önce self._lock alınmış olmalıdır.)
        """
        try:
            count_row = conn.execute("SELECT COUNT(*) AS cnt FROM image_cache;").fetchone()
            total_rows = int(count_row["cnt"]) if count_row else 0
            if total_rows <= MAX_CACHE_ROWS:
                return 0

            excess = total_rows - MAX_CACHE_ROWS
            cursor = conn.execute(
                """
                DELETE FROM image_cache
                WHERE image_hash IN (
                    SELECT image_hash FROM image_cache
                    ORDER BY created_at ASC
                    LIMIT ?
                );
                """,
                (excess,),
            )
            conn.commit()
            return cursor.rowcount if cursor.rowcount >= 0 else 0
        except sqlite3.Error as exc:
            conn.rollback()
            logger.error("Önbellek üst sınır temizliği başarısız: %s", exc)
            return 0

    def get_cache_count(self) -> int:
        """image_cache tablosundaki toplam kayıt sayısını döner."""
        with self._lock:
            conn = self._ensure_connection()
            try:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM image_cache;").fetchone()
                return int(row["cnt"]) if row else 0
            except sqlite3.Error as exc:
                logger.error("Önbellek satır sayısı okunamadı: %s", exc)
                return 0

    def close(self) -> None:
        """
        WAL kontrol noktasını (checkpoint) güvenli biçimde işleyip SQLite
        bağlantısını kapatır. Uygulama çıkışında zombi kilit kalmasını önler.
        """
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error:
                    pass
                try:
                    self._conn.close()
                except sqlite3.Error as exc:
                    logger.warning("SQLite bağlantısı kapatılırken uyarı: %s", exc)
                finally:
                    self._conn = None
                    self._closed = True
                    logger.info("SQLite veritabanı bağlantısı kapatıldı.")

    def __enter__(self) -> "DatabaseManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
