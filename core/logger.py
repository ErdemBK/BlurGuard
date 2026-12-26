"""
BlurGuard - Merkezi Loglama Yöneticisi (core/logger.py).

Bu modül, uygulama genelindeki tüm modüllerin hem konsola hem de boyutu sınırlı
dönen log dosyasına (RotatingFileHandler) güvenli biçimde kayıt düşmesini sağlar.
"""

import io
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from config import LOG_BACKUP_COUNT, LOG_FILE_PATH, LOG_MAX_BYTES


class LoggerManager:
    """
    Merkezi loglama yapılandırmasını yöneten sınıf.

    Tekrarlı çağrılarda aynı handler'ların üst üste eklenmesini engelleyen
    idempotent (tekrara dayanıklı) bir tasarıma sahiptir.
    """

    _initialized: bool = False
    _root_logger_name: str = "blurguard"

    @classmethod
    def setup(
        cls,
        log_file: Path = LOG_FILE_PATH,
        level: int = logging.INFO,
        max_bytes: int = LOG_MAX_BYTES,
        backup_count: int = LOG_BACKUP_COUNT,
    ) -> logging.Logger:
        """
        Uygulama kök logger nesnesini dosya ve konsol çıktılarına bağlar.

        Args:
            log_file: Logların yazılacağı dosya yolu (varsayılan: logs/app.log).
            level: Minimum log seviyesi (INFO, DEBUG, WARNING vb.).
            max_bytes: Dosya döndürme sınırı (varsayılan: 5 MB).
            backup_count: Saklanacak eski log dosyası sayısı (varsayılan: 3).

        Returns:
            Yapılandırılmış kök Logger nesnesi.
        """
        root_logger = logging.getLogger(cls._root_logger_name)
        root_logger.setLevel(level)
        # Logların Python'un küresel root logger'ına sızıp çift yazılmasını önler.
        root_logger.propagate = False

        if cls._initialized and root_logger.handlers:
            return root_logger

        # Önceki yarım kalmış handler'lar varsa temizleyip sıfırdan bağlıyoruz.
        root_logger.handlers.clear()

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # 1. Konsol Handler: Windows PowerShell/CMD altında Türkçe karakter
        # kodlama (cp1254/cp1252) hatası oluşmaması için güvenli akış seçilir.
        try:
            console_stream = cls._build_safe_stdout_stream()
            if console_stream is not None:
                console_handler = logging.StreamHandler(console_stream)
                console_handler.setLevel(level)
                console_handler.setFormatter(formatter)
                root_logger.addHandler(console_handler)
        except Exception as exc:
            # Konsol handler eklenemese bile standart hata akışına düşür.
            if sys.stderr is not None:
                sys.stderr.write(f"Konsol logger oluşturulamadı: {exc}\n")

        # 2. Dosya Handler: 5 MB sınırına ulaşınca eski dosyaları yedekler.
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                filename=str(log_file),
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except OSError as exc:
            # Disk dolu veya izin hatası varsa uygulama çökmez, konsoldan devam eder.
            root_logger.warning(
                "Log dosyası açılamadı (%s), yalnızca konsol loglaması aktif: %s",
                log_file,
                exc,
            )

        cls._initialized = True
        return root_logger

    @classmethod
    def get_logger(cls, module_name: str) -> logging.Logger:
        """
        Belirli bir alt modül için hiyerarşik logger örneği döndürür.

        Örneğin 'core.database' adı verildiğinde 'blurguard.core.database'
        adlı logger döner ve kök handler'ları otomatik devralır.
        """
        if not cls._initialized:
            cls.setup()

        clean_name = module_name.strip() if module_name else "app"
        if clean_name.startswith(cls._root_logger_name):
            return logging.getLogger(clean_name)
        return logging.getLogger(f"{cls._root_logger_name}.{clean_name}")

    @staticmethod
    def _build_safe_stdout_stream():
        """
        Windows terminalinde UTF-8 dışı karakterlerden kaynaklı UnicodeEncodeError
        hatalarını engellemek için akışı 'replace' moduyla sarmalar.
        """
        try:
            if hasattr(sys.stdout, "buffer") and sys.stdout.buffer is not None:
                encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
                return io.TextIOWrapper(
                    sys.stdout.buffer,
                    encoding=encoding,
                    errors="replace",
                    line_buffering=True,
                )
        except Exception:
            pass
        return sys.stdout


def setup_logging(
    log_file: Path = LOG_FILE_PATH,
    level: int = logging.INFO,
) -> logging.Logger:
    """Dış modüller için LoggerManager.setup kısayol fonksiyonu."""
    return LoggerManager.setup(log_file=log_file, level=level)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Dış modüller için LoggerManager.get_logger kısayol fonksiyonu."""
    return LoggerManager.get_logger(name or "app")
