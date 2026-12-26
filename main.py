"""
BlurGuard - Desktop Application Entry Point (main.py).

Configures persistent CUDA compute caching before any ONNX/NVIDIA DLLs load,
checks the local 127.0.0.1:8765 single-instance port lock, opens the PySide6
control window immediately (<1 s), and initializes FaceEngine + FastAPI/Uvicorn
on a background QThread with clean shutdown handling.
"""

import os
from pathlib import Path
import socket
import sys
import time
from typing import Optional

# PyInstaller --windowed/--noconsole modunda sys.stdout/sys.stderr None olabilir;
# üçüncü parti kütüphanelerin .write()/.isatty() çağrılarında çökmemesi için devnull'a bağla.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from config import API_HOST, API_PORT, CUDA_CACHE_DIR, ensure_directories

_STARTUP_T0: float = time.perf_counter()
_CUDA_CACHE_DIR: Path = CUDA_CACHE_DIR
try:
    _CUDA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

# Persist compiled CUDA/Blackwell (sm_120) kernels in an app-local 2 GB cache
# so other GPU applications do not evict BlurGuard's JIT cache.
os.environ.setdefault("CUDA_CACHE_DISABLE", "0")
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
os.environ.setdefault("CUDA_CACHE_PATH", str(_CUDA_CACHE_DIR))

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMessageBox

from core.database import DatabaseManager
from core.logger import setup_logging
from ui import ControlWindow, make_app_icon

DEFAULT_SINGLE_INSTANCE_KEY: str = "BlurGuard_SingleInstance_v1"
SINGLE_INSTANCE_ENV_VAR: str = "BLURGUARD_INSTANCE_KEY"


class SingleInstanceGuard(QObject):
    """
    PySide6 QLocalServer + QLocalSocket tabanlı tek-örnek (single-instance) koruyucu.

    İkinci bir örnek başlatıldığında mevcut örneğe `"SHOW"` sinyali gönderir;
    çökme sonrası kalan ölü soketleri `removeServer()` ile temizleyip kurtarır.
    """

    show_requested = Signal()

    def __init__(
        self,
        server_name: Optional[str] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        resolved = (server_name or os.environ.get(SINGLE_INSTANCE_ENV_VAR) or "").strip()
        self._server_name: str = resolved or DEFAULT_SINGLE_INSTANCE_KEY
        self._server: Optional[QLocalServer] = None

    @property
    def server_name(self) -> str:
        return self._server_name

    def try_notify_existing(self, message: str = "SHOW", timeout_ms: int = 500) -> bool:
        """Çalışan mevcut örneğe komut gönderir; bağlantı başarılıysa True döner."""
        sock = QLocalSocket(self)
        sock.connectToServer(self._server_name)
        if not sock.waitForConnected(timeout_ms):
            sock.abort()
            return False

        payload = (message.strip() + "\n").encode("utf-8")
        sock.write(payload)
        sock.flush()
        sock.waitForBytesWritten(timeout_ms)
        sock.disconnectFromServer()
        if sock.state() != QLocalSocket.LocalSocketState.UnconnectedState:
            sock.waitForDisconnected(200)
        return True

    def acquire(self) -> bool:
        """
        Tek-örnek kilidini almaya çalışır.

        Başka canlı bir örnek varsa ona `"SHOW"` gönderip False döner.
        Ölü soket kalmışsa `removeServer` ile temizleyip sunucuyu başlatır.
        """
        if self.try_notify_existing("SHOW"):
            return False

        server = QLocalServer(self)
        if not server.listen(self._server_name):
            # Çökme sonrası kalan ölü soketi temizleyip tekrar dinlemeyi dene
            QLocalServer.removeServer(self._server_name)
            if not server.listen(self._server_name):
                server.deleteLater()
                # Yarış durumu: başka bir örnek tam bu anda dinlemeye başlamış olabilir
                self.try_notify_existing("SHOW")
                return False

        server.newConnection.connect(self._on_new_connection)
        self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            conn = self._server.nextPendingConnection()
            if conn is None:
                continue
            if conn.bytesAvailable() == 0:
                conn.waitForReadyRead(200)
            raw = bytes(conn.readAll()).decode("utf-8", errors="ignore").strip().upper()
            conn.close()
            conn.deleteLater()
            if not raw or "SHOW" in raw:
                self.show_requested.emit()

    def close(self) -> None:
        """Dinleyen yerel sunucuyu ve soket dosyasını temiz biçimde kapatır."""
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            try:
                self._server.deleteLater()
            except Exception:
                pass
            self._server = None
            try:
                QLocalServer.removeServer(self._server_name)
            except Exception:
                pass


def is_port_in_use(host: str = API_HOST, port: int = API_PORT) -> bool:
    """
    Check whether the local TCP port is already bound by another instance.

    Uses SO_EXCLUSIVEADDRUSE bind probing on Windows to avoid the ~500 ms
    loopback connect_ex timeout on a free port.
    """
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        bind_targets = [(host, int(port))]
        if host != "0.0.0.0":
            bind_targets.append(("0.0.0.0", int(port)))
        for bind_host, bind_port in bind_targets:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as binder:
                    binder.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    binder.bind((bind_host, bind_port))
            except OSError:
                return True
        return False

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.15)
            if probe.connect_ex((host, int(port))) == 0:
                return True
    except OSError:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as binder:
            binder.bind((host, int(port)))
            return False
    except OSError:
        return True


def main(instance_key: Optional[str] = None) -> int:
    """Launch the BlurGuard desktop application and background AI/API loader."""
    ensure_directories()
    logger = setup_logging()
    logger.info("Starting BlurGuard...")

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("BlurGuard")
    app.setWindowIcon(make_app_icon())

    instance_guard = SingleInstanceGuard(server_name=instance_key)
    if not instance_guard.acquire():
        logger.info(
            "Another BlurGuard instance is already running (key=%s); sent SHOW and exiting.",
            instance_guard.server_name,
        )
        return 0

    if is_port_in_use(API_HOST, API_PORT):
        msg = (
            f"Yerel API portu ({API_HOST}:{API_PORT}) zaten kullanımda.\n"
            "Uygulama zaten çalışıyor olabilir veya başka bir program bu portu kullanıyor."
        )
        logger.error(msg)
        instance_guard.close()
        QMessageBox.critical(None, "Port Kullanımda", msg)
        return 1

    database = None
    window = None

    try:
        database = DatabaseManager()
        window = ControlWindow(
            database=database,
            face_engine=None,
            api_server=None,
            defer_startup=True,
            startup_t0=_STARTUP_T0,
        )
        instance_guard.show_requested.connect(window.bring_to_front)
        if window.is_tray_enabled:
            app.setQuitOnLastWindowClosed(False)
        app.aboutToQuit.connect(instance_guard.close)
        app.aboutToQuit.connect(window.shutdown_resources)
        window.show()
        app.processEvents()

        window_ms = (time.perf_counter() - _STARTUP_T0) * 1000.0
        logger.info("Window visible in %.1f ms.", window_ms)

        window.start_startup_loader(host=API_HOST, port=API_PORT)
        return app.exec()
    except Exception as exc:
        logger.exception("Critical error during startup: %s", exc)
        QMessageBox.critical(None, "Başlatma Hatası", f"Beklenmeyen hata: {exc}")
        return 1
    finally:
        instance_guard.close()
        if window is not None:
            window.shutdown_resources()
        elif database is not None:
            database.close()
        logger.info("BlurGuard shut down cleanly.")


if __name__ == "__main__":
    raise SystemExit(main())
