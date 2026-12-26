"""
BlurGuard v2.8 - Faz 17 Ticket 1 Paketleme Öncesi Altyapı Testleri.

Kapsam:
1. PyInstaller (sys.frozen) yol çözümlemesi (APP_DIR, RESOURCE_DIR, DATA_DIR, CUDA_CACHE_DIR, main._CUDA_CACHE_DIR).
2. QLocalServer / QLocalSocket tek-örnek (SingleInstanceGuard) koruması, SHOW sinyali ve ölü socket kurtarma.
3. WindowsStartupManager (komut biçimlendirmesi, izole winreg/HKCU aç-kapat, hata geri alma) + UI & i18n.

Çalıştırma:
    $env:QT_QPA_PLATFORM='offscreen'; $env:NO_ALBUMENTATIONS_UPDATE='1'; .\\.venv\\Scripts\\python.exe -u tests\\test_v28_packaging_prep.py
"""

import importlib
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtNetwork import QLocalServer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import main as app_main  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.startup_manager import (  # noqa: E402
    STARTUP_REG_PATH,
    STARTUP_VALUE_NAME,
    WindowsStartupManager,
    build_startup_command,
)
from ui.control_window import ControlWindow  # noqa: E402
from ui.i18n import TRANSLATIONS  # noqa: E402

TMP_ROOT = Path(tempfile.mkdtemp(prefix="blurguard_v28_test_"))
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))


class _FakeRegKey:
    def __init__(self, store: dict[str, dict[str, tuple[int, str]]], path: str) -> None:
        self._store = store
        self._path = path

    def __enter__(self) -> "_FakeRegKey":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> bool:
        return False


class _FakeWinReg:
    HKEY_CURRENT_USER = object()
    KEY_READ = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self, fail_on_write: bool = False) -> None:
        self.store: dict[str, dict[str, tuple[int, str]]] = {}
        self.fail_on_write = fail_on_write
        self.write_calls = 0

    def OpenKey(self, _root, sub_key: str, _reserved: int = 0, _access: int = 0) -> _FakeRegKey:
        if sub_key not in self.store:
            raise FileNotFoundError(sub_key)
        return _FakeRegKey(self.store, sub_key)

    def CreateKeyEx(self, _root, sub_key: str, _reserved: int = 0, _access: int = 0) -> _FakeRegKey:
        if self.fail_on_write:
            raise OSError("Simulated registry write denied")
        self.store.setdefault(sub_key, {})
        return _FakeRegKey(self.store, sub_key)

    def QueryValueEx(self, key: _FakeRegKey, value_name: str):
        bucket = self.store.get(key._path, {})
        if value_name not in bucket:
            raise FileNotFoundError(value_name)
        reg_type, val = bucket[value_name]
        return val, reg_type

    def SetValueEx(self, key: _FakeRegKey, value_name: str, _reserved: int, reg_type: int, value: str) -> None:
        if self.fail_on_write:
            raise OSError("Simulated registry write denied")
        self.write_calls += 1
        self.store.setdefault(key._path, {})[value_name] = (reg_type, value)

    def DeleteValue(self, key: _FakeRegKey, value_name: str) -> None:
        if self.fail_on_write:
            raise OSError("Simulated registry delete denied")
        bucket = self.store.get(key._path, {})
        if value_name not in bucket:
            raise FileNotFoundError(value_name)
        del bucket[value_name]


class _FakeApiServer:
    class _Collector:
        @staticmethod
        def get_collected_count(_pid: str) -> int:
            return 0

    auto_collector = _Collector()

    def stop(self, timeout: float = 5.0) -> None:
        pass


class _FakeFaceEngine:
    provider = "CPUExecutionProvider"
    is_loaded = True
    is_ready_for_blocking = True

    def reload_embeddings(self) -> None:
        pass


def test_frozen_path_resolution() -> None:
    src_app, src_res = config.resolve_app_paths(frozen=False, module_file=config.__file__)
    check("Kaynak modda APP_DIR proje köküdür", src_app == ROOT)
    check("Kaynak modda RESOURCE_DIR == APP_DIR", src_res == src_app)
    check("main._CUDA_CACHE_DIR config.CUDA_CACHE_DIR ile eşleşir", app_main._CUDA_CACHE_DIR == config.CUDA_CACHE_DIR)
    check(
        "CUDA_CACHE_PATH ortam değişkeni yazılabilir CUDA_CACHE_DIR'i gösterir",
        Path(os.environ.get("CUDA_CACHE_PATH", "")) == config.CUDA_CACHE_DIR,
    )

    fake_dist = TMP_ROOT / "dist_app"
    fake_meipass = TMP_ROOT / "temp_meipass"
    fake_dist.mkdir(parents=True, exist_ok=True)
    fake_meipass.mkdir(parents=True, exist_ok=True)
    fake_exe = fake_dist / "BlurGuard.exe"

    frz_app, frz_res = config.resolve_app_paths(
        frozen=True,
        executable=fake_exe,
        meipass=fake_meipass,
    )
    check("Frozen modda APP_DIR exe yanındaki klasördür", frz_app == fake_dist.resolve())
    check("Frozen modda RESOURCE_DIR _MEIPASS klasörüdür", frz_res == fake_meipass.resolve())

    # config modülünü simüle edilmiş sys.frozen=True ile yeniden yükleyip tüm yolları doğrula
    try:
        with patch.object(sys, "frozen", True, create=True), \
             patch.object(sys, "executable", str(fake_exe)), \
             patch.object(sys, "_MEIPASS", str(fake_meipass), create=True):
            reloaded = importlib.reload(config)
            check("Frozen reload: IS_FROZEN True", reloaded.IS_FROZEN is True)
            check("Frozen reload: APP_DIR exe klasörü", reloaded.APP_DIR == fake_dist.resolve())
            check("Frozen reload: DATA_DIR exe yanında", reloaded.DATA_DIR == fake_dist.resolve() / "data")
            check(
                "Frozen reload: CUDA_CACHE_DIR exe yanında",
                reloaded.CUDA_CACHE_DIR == fake_dist.resolve() / "data" / "cuda_cache",
            )
            check(
                "Frozen reload: DB_PATH exe yanında",
                reloaded.DB_PATH == fake_dist.resolve() / "data" / "blurguard.db",
            )
            check(
                "Frozen reload: LOGS_DIR exe yanında",
                reloaded.LOGS_DIR == fake_dist.resolve() / "logs",
            )
            check(
                "Frozen reload: EXTENSION_DIR _MEIPASS içinde",
                reloaded.EXTENSION_DIR == fake_meipass.resolve() / "extension",
            )
            reloaded.ensure_directories()
            check(
                "Frozen ensure_directories _MEIPASS içine yazmaz",
                not (fake_meipass / "extension").exists(),
            )
            check(
                "Frozen ensure_directories exe yanında data/cuda_cache oluşturur",
                (fake_dist / "data" / "cuda_cache").is_dir(),
            )
    finally:
        importlib.reload(config)


def test_single_instance_guard(app: QApplication) -> None:
    key = f"BlurGuard_Test_{uuid.uuid4().hex}"
    db_path = TMP_ROOT / "single_instance.db"
    db = DatabaseManager(db_path=db_path)

    guard1 = app_main.SingleInstanceGuard(server_name=key)
    guard2 = app_main.SingleInstanceGuard(server_name=key)
    window = ControlWindow(
        database=db,
        face_engine=_FakeFaceEngine(),
        api_server=_FakeApiServer(),
        enable_tray=False,
        startup_manager=WindowsStartupManager(winreg_module=_FakeWinReg()),
    )

    try:
        acquired1 = guard1.acquire()
        check("İlk örnek SingleInstanceGuard kilidini alır", acquired1 is True)

        guard1.show_requested.connect(window.bring_to_front)
        window.show()
        app.processEvents()
        window.hide()
        app.processEvents()
        check("Pencere gizlendiğinde isVisible() False", window.isVisible() is False)

        acquired2 = guard2.acquire()
        check("İkinci örnek kilit alamaz ve False döner", acquired2 is False)

        deadline = time.monotonic() + 1.5
        while not window.isVisible() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

        check("İkinci örnek SHOW sinyali gizli pencereyi geri yükler", window.isVisible() is True)
        check(
            "Pencere simge durumunda kalmaz",
            not bool(window.windowState() & Qt.WindowState.WindowMinimized),
        )

        # Ortam değişkeni ile özel anahtar desteği
        custom_env_key = f"BlurGuard_Env_{uuid.uuid4().hex}"
        with patch.dict(os.environ, {app_main.SINGLE_INSTANCE_ENV_VAR: custom_env_key}):
            env_guard = app_main.SingleInstanceGuard()
            check("Ortam değişkeni ile sunucu anahtarı özelleştirilebilir", env_guard.server_name == custom_env_key)
            env_guard.close()

        # Ölü socket kurtarma testi (ilk listen başarısız -> removeServer -> ikinci listen başarılı)
        stale_key = f"BlurGuard_Stale_{uuid.uuid4().hex}"
        stale_guard = app_main.SingleInstanceGuard(server_name=stale_key)
        original_listen = QLocalServer.listen
        listen_calls = {"count": 0}

        def flaky_listen(self_srv, name: str) -> bool:
            listen_calls["count"] += 1
            if listen_calls["count"] == 1:
                return False
            return original_listen(self_srv, name)

        with patch.object(QLocalServer, "listen", flaky_listen), \
             patch.object(QLocalServer, "removeServer", wraps=QLocalServer.removeServer) as spy_remove:
            stale_ok = stale_guard.acquire()
            check("Ölü socket kurtarmasında removeServer çağrılır", spy_remove.called)
            check("Ölü socket temizlendikten sonra acquire() True döner", stale_ok is True)
        stale_guard.close()

        # Temiz kapanış sonrası aynı anahtarla yeni örnek açılabilir
        guard1.close()
        guard3 = app_main.SingleInstanceGuard(server_name=key)
        check("Kapanış sonrası aynı anahtarla yeni örnek başlatılabilir", guard3.acquire() is True)
        guard3.close()
    finally:
        guard2.close()
        guard1.close()
        window.shutdown_resources()
        window.close()
        db.close()


def test_frozen_gpu_dll_discovery() -> None:
    from core.face_engine import FaceEngine

    fake_frozen = TMP_ROOT / "frozen_gpu_probe"
    fake_meipass = fake_frozen / "_internal"
    fake_cublas_bin = fake_meipass / "nvidia" / "cublas" / "bin"
    fake_cudnn_bin = fake_meipass / "nvidia" / "cudnn" / "bin"
    fake_cublas_bin.mkdir(parents=True, exist_ok=True)
    fake_cudnn_bin.mkdir(parents=True, exist_ok=True)
    (fake_cublas_bin / "cublas64_12.dll").write_bytes(b"")
    (fake_cudnn_bin / "cudnn64_9.dll").write_bytes(b"")

    with patch.object(sys, "frozen", True, create=True), \
         patch.object(sys, "executable", str(fake_frozen / "BlurGuard.exe")), \
         patch.object(sys, "_MEIPASS", str(fake_meipass), create=True):
        dirs = FaceEngine._collect_nvidia_dll_dirs()
        check(
            "Frozen modda _MEIPASS/nvidia/cublas/bin keşfedilir",
            fake_cublas_bin.resolve() in dirs,
        )
        check(
            "Frozen modda _MEIPASS/nvidia/cudnn/bin keşfedilir",
            fake_cudnn_bin.resolve() in dirs,
        )


def test_startup_manager_and_ui(app: QApplication) -> None:
    # 1. Komut biçimlendirmesi
    fake_exe = TMP_ROOT / "BlurGuard.exe"
    frozen_cmd = build_startup_command(frozen=True, executable=fake_exe)
    check("Frozen startup komutu tırnaklı exe yoludur", frozen_cmd == f'"{fake_exe.resolve()}"')

    fake_py_dir = TMP_ROOT / "venv_scripts"
    fake_py_dir.mkdir(parents=True, exist_ok=True)
    fake_python = fake_py_dir / "python.exe"
    fake_pythonw = fake_py_dir / "pythonw.exe"
    fake_python.write_bytes(b"")
    fake_pythonw.write_bytes(b"")
    fake_main = ROOT / "main.py"
    src_cmd = build_startup_command(frozen=False, executable=fake_python, main_script=fake_main)
    check(
        "Kaynak kod startup komutu pythonw.exe varsa tırnaklı pythonw + main.py üretir",
        src_cmd == f'"{fake_pythonw.resolve()}" "{fake_main.resolve()}"',
    )

    # 2. Mock winreg ile varsayılan kapalı / aç / kapat / no-op
    fake_reg = _FakeWinReg()
    mgr = WindowsStartupManager(winreg_module=fake_reg, platform="win32")
    check("Varsayılan durumda is_enabled() False", mgr.is_enabled() is False)
    check("Başlangıçta kayıt defterine yazma yapılmaz", fake_reg.write_calls == 0)

    ok_on, err_on = mgr.enable(command=frozen_cmd)
    check("enable() başarılı döner", ok_on and err_on == "")
    check("enable() sonrası is_enabled() True", mgr.is_enabled() is True)
    check(
        "Kayıt defteri değer adı BlurGuard ve komutu doğru",
        fake_reg.store[STARTUP_REG_PATH][STARTUP_VALUE_NAME][1] == frozen_cmd,
    )

    ok_off, err_off = mgr.disable()
    check("disable() başarılı döner", ok_off and err_off == "")
    check("disable() sonrası is_enabled() False", mgr.is_enabled() is False)

    non_win = WindowsStartupManager(platform="linux")
    check("Windows dışı platformda is_supported False", non_win.is_supported is False)
    check("Windows dışı platformda is_enabled False", non_win.is_enabled() is False)
    check("Windows dışı platformda enable() güvenli no-op (False)", non_win.enable()[0] is False)

    # 3. Gerçek winreg geçici HKCU test alt anahtarı (gerçek Run anahtarına dokunmaz)
    if sys.platform.startswith("win"):
        import winreg

        temp_subkey = rf"Software\BlurGuard_Test_{uuid.uuid4().hex}"
        real_mgr = WindowsStartupManager(reg_path=temp_subkey)
        try:
            check("Geçici HKCU anahtarında başlangıçta False", real_mgr.is_enabled() is False)
            r_ok, r_err = real_mgr.set_enabled(True, command=frozen_cmd)
            check("Geçici HKCU anahtarına yazma başarılı", r_ok and r_err == "")
            check("Geçici HKCU anahtarından okuma True", real_mgr.is_enabled() is True)
            d_ok, d_err = real_mgr.set_enabled(False)
            check("Geçici HKCU anahtarından silme başarılı", d_ok and d_err == "")
            check("Geçici HKCU silme sonrası False", real_mgr.is_enabled() is False)
        finally:
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, temp_subkey)
            except FileNotFoundError:
                pass

    # 4. ControlWindow UI + i18n senkronizasyon ve hata geri alma
    check(
        "i18n TR ve EN anahtarları birebir eşit",
        set(TRANSLATIONS["tr"].keys()) == set(TRANSLATIONS["en"].keys()),
    )
    check(
        "TR ve EN startup etiketleri doğru",
        TRANSLATIONS["tr"]["settings.start_with_windows"] == "Windows ile birlikte başlat"
        and TRANSLATIONS["en"]["settings.start_with_windows"] == "Start with Windows",
    )

    ui_db = DatabaseManager(db_path=TMP_ROOT / "ui_startup.db")
    ui_reg = _FakeWinReg()
    ui_mgr = WindowsStartupManager(winreg_module=ui_reg, platform="win32")
    cw = ControlWindow(
        database=ui_db,
        face_engine=_FakeFaceEngine(),
        api_server=_FakeApiServer(),
        enable_tray=False,
        startup_manager=ui_mgr,
    )
    try:
        chk = cw.startup_checkbox
        check("UI checkbox varsayılan olarak işaretsiz", chk.isChecked() is False)
        check("UI varsayılan dilde TR metin gösterir", chk.text() == "Windows ile birlikte başlat")

        chk.setChecked(True)
        app.processEvents()
        check("Checkbox açıldığında kayıt defteri güncellenir", ui_mgr.is_enabled() is True)

        cw.set_language("en", persist=False)
        check("EN diline geçildiğinde checkbox metni güncellenir", chk.text() == "Start with Windows")

        # Hata durumunda eski haline geri alma
        ui_reg.fail_on_write = True
        with patch.object(QMessageBox, "warning") as warn_mock:
            chk.setChecked(False)
            app.processEvents()
            check("Kayıt hatasında QMessageBox.warning gösterilir", warn_mock.called)
            check("Kayıt hatasında checkbox eski durumuna (True) geri alınır", chk.isChecked() is True)
    finally:
        cw.shutdown_resources()
        cw.close()
        ui_db.close()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        test_frozen_path_resolution()
        test_frozen_gpu_dll_discovery()
        test_single_instance_guard(app)
        test_startup_manager_and_ui(app)
    finally:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    for name, ok, detail in RESULTS:
        tag = "PASS" if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{tag}] {name}{suffix}")
    print(f"\nToplam: {passed}/{total} test geçti.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
