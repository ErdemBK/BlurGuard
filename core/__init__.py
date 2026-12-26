"""
BlurGuard Core Package.

Exports logging, SQLite database management, image fetching, direct-ONNX
face recognition, training, auto-collection, video tracking, and local API
server components with lazy loading for heavy AI/web dependencies.
"""

from typing import Any

from core.database import DatabaseManager
from core.logger import LoggerManager, get_logger, setup_logging

__all__ = [
    "LoggerManager",
    "setup_logging",
    "get_logger",
    "DatabaseManager",
    "ImageFetcher",
    "FaceEngine",
    "expand_and_clamp_boxes",
    "VideoFaceTracker",
    "VideoTrackerRegistry",
    "FaceTrainer",
    "TrainingResult",
    "ApiServerManager",
    "SafeAutoCollector",
    "AutoCollectPool",
    "CollectDecision",
]

_LAZY_IMPORTS: dict[str, str] = {
    "ApiServerManager": "core.api_server",
    "AutoCollectPool": "core.auto_collector",
    "CollectDecision": "core.auto_collector",
    "SafeAutoCollector": "core.auto_collector",
    "FaceEngine": "core.face_engine",
    "expand_and_clamp_boxes": "core.face_engine",
    "ImageFetcher": "core.image_fetcher",
    "VideoFaceTracker": "core.video_tracker",
    "VideoTrackerRegistry": "core.video_tracker",
    "FaceTrainer": "core.trainer",
    "TrainingResult": "core.trainer",
}


def __getattr__(name: str) -> Any:
    """Lazily import heavy submodules on first access and cache them in globals."""
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = __import__(module_name, fromlist=[name])
    value = getattr(module, name)
    globals()[name] = value
    return value
