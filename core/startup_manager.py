"""
BlurGuard - Windows Başlangıç (Run) Kayıt Defteri Yöneticisi (core/startup_manager.py).

Yalnızca geçerli kullanıcı anahtarı (`HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Run`,
değer adı `"BlurGuard"`) üzerinden oturum açılışında otomatik başlatmayı yönetir.
Yönetici izni gerektirmez; Windows dışı platformlarda güvenli no-op davranır.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

from config import APP_NAME

STARTUP_REG_PATH: str = r"Software\Microsoft\Windows\CurrentVersion\Run"
STARTUP_VALUE_NAME: str = APP_NAME


def build_startup_command(
    frozen: Optional[bool] = None,
    executable: Optional[str | Path] = None,
    main_script: Optional[str | Path] = None,
) -> str:
    """
    Kayıt defterine yazılacak tırnaklı başlatma komutunu üretir.

    - Frozen (PyInstaller .exe) modunda: `"<BlurGuard.exe yolu>"`
    - Kaynak kod modunda: `"<pythonw/python yolu>" "<main.py yolu>"`
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    exe_path = Path(sys.executable if executable is None else executable).resolve()
    if is_frozen:
        return f'"{exe_path}"'

    launch_exe = exe_path
    if launch_exe.name.lower() == "python.exe":
        pythonw = launch_exe.with_name("pythonw.exe")
        if pythonw.is_file():
            launch_exe = pythonw

    if main_script is None:
        script_path = Path(__file__).resolve().parent.parent / "main.py"
    else:
        script_path = Path(main_script).resolve()
    return f'"{launch_exe}" "{script_path}"'


class WindowsStartupManager:
    """
    Windows `HKEY_CURRENT_USER\\...\\Run` anahtarı için güvenli, test edilebilir
    başlangıç yöneticisi. Varsayılan olarak kapalıdır ve kullanıcı açıkça
    etkinleştirmedikçe kayıt defterine dokunmaz.
    """

    def __init__(
        self,
        value_name: str = STARTUP_VALUE_NAME,
        reg_path: str = STARTUP_REG_PATH,
        platform: Optional[str] = None,
        winreg_module: Any = None,
    ) -> None:
        self._value_name = (value_name or STARTUP_VALUE_NAME).strip()
        self._reg_path = (reg_path or STARTUP_REG_PATH).strip()
        self._platform = sys.platform if platform is None else platform
        self._winreg = winreg_module

    @property
    def is_supported(self) -> bool:
        """Geçerli platformda Windows kayıt defteri desteğinin olup olmadığını döner."""
        if not self._platform.startswith("win"):
            return False
        return self._get_winreg() is not None

    def _get_winreg(self) -> Any:
        if self._winreg is not None:
            return self._winreg
        if not self._platform.startswith("win"):
            return None
        try:
            import winreg  # type: ignore

            return winreg
        except ImportError:
            return None

    def is_enabled(self) -> bool:
        """
        Kayıt defterinden mevcut başlangıç durumunu salt-okunur kontrol eder.
        Anahtar veya değer yoksa False döner; kayıt defterine yazmaz.
        """
        winreg = self._get_winreg()
        if winreg is None:
            return False
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                self._reg_path,
                0,
                winreg.KEY_READ,
            ) as key:
                value, _reg_type = winreg.QueryValueEx(key, self._value_name)
                return bool(str(value or "").strip())
        except FileNotFoundError:
            return False
        except OSError:
            return False

    def enable(self, command: Optional[str] = None) -> tuple[bool, str]:
        """Kullanıcı Run anahtarına BlurGuard başlangıç girdisini yazar."""
        winreg = self._get_winreg()
        if winreg is None:
            return False, "Windows startup registry is not supported on this platform."
        cmd = (command or build_startup_command()).strip()
        if not cmd:
            return False, "Empty startup command."
        try:
            with winreg.CreateKeyEx(
                winreg.HKEY_CURRENT_USER,
                self._reg_path,
                0,
                winreg.KEY_SET_VALUE,
            ) as key:
                winreg.SetValueEx(key, self._value_name, 0, winreg.REG_SZ, cmd)
            return True, ""
        except OSError as exc:
            return False, str(exc)

    def disable(self) -> tuple[bool, str]:
        """Kullanıcı Run anahtarındaki BlurGuard başlangıç girdisini kaldırır."""
        winreg = self._get_winreg()
        if winreg is None:
            return False, "Windows startup registry is not supported on this platform."
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                self._reg_path,
                0,
                winreg.KEY_SET_VALUE,
            ) as key:
                try:
                    winreg.DeleteValue(key, self._value_name)
                except FileNotFoundError:
                    return True, ""
            return True, ""
        except FileNotFoundError:
            return True, ""
        except OSError as exc:
            return False, str(exc)

    def set_enabled(self, enabled: bool, command: Optional[str] = None) -> tuple[bool, str]:
        """Başlangıç ayarını etkinleştirir veya devre dışı bırakır."""
        return self.enable(command=command) if enabled else self.disable()
