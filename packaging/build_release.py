"""
BlurGuard - Windows Taşınabilir Dağıtım (--onedir) Derleme ve Paketleme Betiği.

Kullanım:
    .\\.venv\\Scripts\\python.exe -u packaging\\build_release.py

Çıktılar:
    - dist/BlurGuard/BlurGuard.exe (+ _internal/ ve extension/)
    - dist/BlurGuard-v1.0.0-win64.zip (< 2 GB)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
RELEASE_VERSION = "1.0.0"
APP_NAME = "BlurGuard"
DIST_APP_DIR = DIST_DIR / APP_NAME
ARCHIVE_NAME = f"{APP_NAME}-v{RELEASE_VERSION}-win64.zip"
ARCHIVE_PATH = DIST_DIR / ARCHIVE_NAME
ICON_PATH = BUILD_DIR / "blurguard.ico"
MAX_ZIP_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB

# PySide6 içinden kesinlikle kullanılmayan ağır modüller
EXCLUDED_PYSIDE6_MODULES = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtDesigner",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
    "PySide6.QtDBus",
    "PySide6.QtHelp",
    "PySide6.QtHttpServer",
]

EXCLUDED_PYTHON_MODULES = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "fontTools",
    "sympy",
    "mpmath",
    "onnx",
    "skimage",
    "networkx",
    "insightface",
    "albumentations",
    "Cython",
    "pytest",
    "IPython",
    "nvidia.cusparse",
    "nvidia.cusolver",
    "nvidia.curand",
    "nvidia.nvjitlink",
]

HIDDEN_IMPORTS = [
    "core.api_server",
    "core.face_engine",
    "core.image_fetcher",
    "core.trainer",
    "core.web_image_finder",
    "core.startup_manager",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.off",
    "uvicorn.lifespan.on",
]

# ONNX Runtime CUDAExecutionProvider + cuDNN 9 için gerekli NVIDIA DLL listesi
REQUIRED_NVIDIA_DLLS: dict[str, list[str]] = {
    "cublas": ["cublas64_12.dll", "cublasLt64_12.dll"],
    "cuda_runtime": ["cudart64_12.dll"],
    "cufft": ["cufft64_11.dll"],
    "cuda_nvrtc": ["nvrtc64_120_0.dll", "nvrtc-builtins64_129.dll"],
    "cudnn": [
        "cudnn64_9.dll",
        "cudnn_adv64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn_engines_precompiled64_9.dll",
        "cudnn_engines_runtime_compiled64_9.dll",
        "cudnn_engines_tensor_ir64_9.dll",
        "cudnn_ext64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_heuristic64_9.dll",
        "cudnn_ops64_9.dll",
    ],
}

FORBIDDEN_TOP_LEVEL_NAMES = {
    "data",
    "logs",
    "tests",
    ".git",
    "Kurallar.txt",
    "Proje Mimarisi.txt",
}

FORBIDDEN_EXTENSIONS = {".db", ".db-wal", ".db-shm", ".onnx", ".npy", ".npz", ".log"}


def format_size(num_bytes: int) -> str:
    mb = num_bytes / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB ({mb:.1f} MB)"
    return f"{mb:.1f} MB"


def dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def generate_app_icon(out_ico: Path) -> Path:
    """ui.theme.make_app_icon() çizimini çoklu boyutlu .ico dosyasına dönüştürür."""
    out_ico.parent.mkdir(parents=True, exist_ok=True)
    script = """
import sys
from pathlib import Path
from PIL import Image
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
sys.path.insert(0, r"{root}")
from ui.theme import make_app_icon

app = QApplication.instance() or QApplication([])
icon = make_app_icon()
sizes = [16, 24, 32, 48, 64, 128, 256]
imgs = []
for sz in sizes:
    pm = icon.pixmap(sz, sz)
    qimg = pm.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    raw = bytes(qimg.bits())
    im = Image.frombytes("RGBA", (qimg.width(), qimg.height()), raw)
    if im.size != (sz, sz):
        im = im.resize((sz, sz), Image.Resampling.LANCZOS)
    imgs.append(im)
imgs[-1].save(r"{ico}", format="ICO", sizes=[(s, s) for s in sizes], append_images=imgs[:-1])
""".format(root=str(ROOT), ico=str(out_ico))

    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    subprocess.run([sys.executable, "-c", script], check=True, env=env, cwd=str(ROOT))
    if not out_ico.is_file():
        raise RuntimeError(f"İkon dosyası üretilemedi: {out_ico}")
    return out_ico


def clean_previous_outputs() -> None:
    if DIST_APP_DIR.exists():
        shutil.rmtree(DIST_APP_DIR)
    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()
    work_dir = BUILD_DIR / APP_NAME
    if work_dir.exists():
        shutil.rmtree(work_dir)


def run_pyinstaller(icon_path: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        APP_NAME,
        "--icon",
        str(icon_path),
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR),
        "--specpath",
        str(BUILD_DIR),
        "--collect-submodules",
        "ddgs",
    ]
    for mod in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", mod])
    for mod in EXCLUDED_PYSIDE6_MODULES + EXCLUDED_PYTHON_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "main.py"))

    print("PyInstaller çalıştırılıyor...")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def stage_gpu_dlls_and_prune(internal_dir: Path) -> None:
    """
    Yalnızca CUDAExecutionProvider + cuDNN 9 için gerekli NVIDIA DLL'lerini
    _internal/nvidia/<pkg>/bin altına kopyalar ve kullanılmayan ağır dosyaları siler.
    """
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    src_nvidia = site_packages / "nvidia"
    dst_nvidia = internal_dir / "nvidia"

    if not src_nvidia.is_dir():
        raise RuntimeError(f"NVIDIA DLL klasörü bulunamadı: {src_nvidia}")

    # PyInstaller tarafından kopyalanmış olabilecek fazla nvidia alt klasörlerini temizle
    if dst_nvidia.exists():
        shutil.rmtree(dst_nvidia)

    copied_dll_names: set[str] = set()
    for pkg, dll_names in REQUIRED_NVIDIA_DLLS.items():
        src_bin = src_nvidia / pkg / "bin"
        dst_bin = dst_nvidia / pkg / "bin"
        dst_bin.mkdir(parents=True, exist_ok=True)
        for dll_name in dll_names:
            src_file = src_bin / dll_name
            if not src_file.is_file():
                raise FileNotFoundError(f"Gerekli NVIDIA DLL eksik: {src_file}")
            shutil.copy2(src_file, dst_bin / dll_name)
            copied_dll_names.add(dll_name.lower())

    # _internal köküne veya alt dizinlere sızmış mükerrer/gereksiz CUDA/TensorRT DLL'lerini temizle
    unneeded_prefixes = (
        "cusparse",
        "cusolver",
        "curand",
        "nvjitlink",
        "nvblas",
        "cufftw",
        "onnxruntime_providers_tensorrt",
    )
    for file_path in list(internal_dir.rglob("*.dll")):
        rel_parts = file_path.relative_to(internal_dir).parts
        lower_name = file_path.name.lower()
        in_staged_nvidia = len(rel_parts) >= 2 and rel_parts[0].lower() == "nvidia"
        if not in_staged_nvidia and lower_name in copied_dll_names:
            file_path.unlink()
            continue
        if any(lower_name.startswith(pref) for pref in unneeded_prefixes) or lower_name.endswith(".alt.dll"):
            file_path.unlink()

    # PySide6 altındaki kullanılmayan büyük klasör/DLL kalıntılarını temizle
    pyside_dir = internal_dir / "PySide6"
    if pyside_dir.is_dir():
        for folder_name in ("translations", "qml", "resources", "metatypes"):
            target_folder = pyside_dir / folder_name
            if target_folder.is_dir():
                shutil.rmtree(target_folder)
        for pattern in (
            "opengl32sw.dll",
            "Qt6WebEngine*.dll",
            "Qt6Qml*.dll",
            "Qt6Quick*.dll",
            "Qt6Pdf*.dll",
            "Qt6Designer*.dll",
            "avcodec-*.dll",
            "avformat-*.dll",
            "avutil-*.dll",
            "swresample-*.dll",
            "swscale-*.dll",
        ):
            for hit in pyside_dir.glob(pattern):
                if hit.is_file():
                    hit.unlink()


def copy_extension() -> None:
    src_ext = ROOT / "extension"
    dst_ext = DIST_APP_DIR / "extension"
    if not src_ext.is_dir():
        raise FileNotFoundError(f"extension/ klasörü bulunamadı: {src_ext}")
    if dst_ext.exists():
        shutil.rmtree(dst_ext)
    shutil.copytree(src_ext, dst_ext)


def verify_clean_package() -> None:
    for name in FORBIDDEN_TOP_LEVEL_NAMES:
        forbidden_path = DIST_APP_DIR / name
        if forbidden_path.exists():
            raise RuntimeError(f"Dağıtım paketinde yasaklı öğe bulundu: {forbidden_path}")

    for item in DIST_APP_DIR.rglob("*"):
        if not item.is_file():
            continue
        if item.suffix.lower() in FORBIDDEN_EXTENSIONS:
            raise RuntimeError(f"Dağıtım paketinde yasaklı dosya uzantısı bulundu: {item}")
        if item.name in {"Kurallar.txt", "Proje Mimarisi.txt"}:
            raise RuntimeError(f"Dağıtım paketinde yasaklı dosya bulundu: {item}")


def create_release_zip() -> int:
    print(f"Zip arşivi oluşturuluyor: {ARCHIVE_PATH}")
    with zipfile.ZipFile(
        ARCHIVE_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as zf:
        for file_path in sorted(DIST_APP_DIR.rglob("*")):
            if file_path.is_file():
                arcname = Path(APP_NAME) / file_path.relative_to(DIST_APP_DIR)
                zf.write(file_path, arcname.as_posix())

    zip_bytes = ARCHIVE_PATH.stat().st_size
    if zip_bytes >= MAX_ZIP_BYTES:
        raise RuntimeError(
            f"Zip arşivi 2 GB sınırını aştı: {format_size(zip_bytes)}"
        )
    return zip_bytes


def main() -> int:
    clean_previous_outputs()
    ico = generate_app_icon(ICON_PATH)
    run_pyinstaller(ico)

    internal_dir = DIST_APP_DIR / "_internal"
    if not internal_dir.is_dir():
        raise RuntimeError(f"_internal klasörü oluşmadı: {internal_dir}")

    stage_gpu_dlls_and_prune(internal_dir)
    copy_extension()
    verify_clean_package()

    folder_bytes = dir_size_bytes(DIST_APP_DIR)
    zip_bytes = create_release_zip()

    print("\n=== Paketleme Özeti ===")
    print(f"Uygulama Klasörü : {DIST_APP_DIR} -> {format_size(folder_bytes)}")
    print(f"Dağıtım Arşivi   : {ARCHIVE_PATH} -> {format_size(zip_bytes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
