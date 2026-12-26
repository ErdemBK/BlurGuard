"""
BlurGuard - Kullanıcı Arayüzü (ui) Paketi.

PySide6 tabanlı çoklu profilli masaüstü kontrol penceresini, kişiye özel
kaydırmalı anahtarı (ToggleSwitch), tema yöneticisini (theme), çok dilli
çeviri sistemini (i18n), yeni kişi ekleme penceresini ve arka plan eğitim /
medya kopyalama işçilerini dışa aktarır.
"""

from ui.control_window import (
    AddProfileDialog,
    ControlWindow,
    MediaImportWorker,
    ProfileCardWidget,
    StatusDotWidget,
    TrainingWorker,
    make_circular_avatar_pixmap,
)
from ui.i18n import I18nManager, format_percent, i18n, tr
from ui.theme import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    ThemePalette,
    apply_windows_titlebar_theme,
    build_stylesheet,
    get_palette,
    make_app_icon,
    make_theme_icon,
    make_tray_minimize_icon,
)
from ui.toggle_switch import ToggleSwitch

__all__ = [
    "ControlWindow",
    "AddProfileDialog",
    "ProfileCardWidget",
    "StatusDotWidget",
    "TrainingWorker",
    "MediaImportWorker",
    "ToggleSwitch",
    "make_circular_avatar_pixmap",
    "I18nManager",
    "i18n",
    "tr",
    "format_percent",
    "ThemePalette",
    "DARK_PALETTE",
    "LIGHT_PALETTE",
    "get_palette",
    "build_stylesheet",
    "make_app_icon",
    "make_theme_icon",
    "make_tray_minimize_icon",
    "apply_windows_titlebar_theme",
]
