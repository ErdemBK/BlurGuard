"""
BlurGuard - Tasarım Token Paletleri, QSS ve Windows 11 Başlık Çubuğu (ui/theme.py).

Bu modül; Linear / Raycast / Windows 11 Fluent 2 estetiğinde iki özenli tema
paleti (Nötr Mat Karbon Karanlık Mod ve Temiz Kağıt Aydınlık Mod), bu paletlerden
dinamik QSS stil sayfası üreten `build_stylesheet()` fonksiyonunu, vektörel
Ay/Güneş ikon çizicisini ve Windows 11 native pencere başlık çubuğunu tema ile
eşleştiren `apply_windows_titlebar_theme()` yardımcısını içerir.
"""

import ctypes
import math
import sys
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from config import DEFAULT_THEME, SUPPORTED_THEMES


@dataclass(frozen=True)
class ThemePalette:
    """Tek bir arayüz teması için tüm renk ve yüzey token'larını tutan değişmez yapı."""

    name: str
    bg: str
    surface: str
    elevated: str
    hover: str
    pressed: str
    border: str
    border_hover: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_subtle: str
    primary_btn_bg: str
    primary_btn_hover: str
    primary_btn_pressed: str
    primary_btn_text: str
    danger: str
    danger_hover_bg: str
    danger_hover_border: str
    warning: str
    switch_on: str
    switch_off: str
    switch_disabled: str
    switch_knob: str
    switch_knob_disabled: str
    switch_knob_border: str
    segmented_bg: str
    segmented_active_bg: str
    input_bg: str
    scrollbar: str
    scrollbar_hover: str


# Karanlık Mod: Nötr Mat Karbon (lacivert/mavi tonları ve saf #FFFFFF ana metin kullanılmaz)
DARK_PALETTE = ThemePalette(
    name="dark",
    bg="#111113",
    surface="#18181B",
    elevated="#222226",
    hover="#2B2B30",
    pressed="#1D1D21",
    border="#2A2A2F",
    border_hover="#3A3A42",
    text_primary="#EDEDEF",
    text_secondary="#8E8E93",
    text_muted="#5A5A62",
    accent="#10B981",
    accent_hover="#059669",
    accent_subtle="#132920",
    primary_btn_bg="#EDEDEF",
    primary_btn_hover="#D8D8DE",
    primary_btn_pressed="#C6C6CE",
    primary_btn_text="#111113",
    danger="#EF4444",
    danger_hover_bg="#281618",
    danger_hover_border="#5B2327",
    warning="#F59E0B",
    switch_on="#10B981",
    switch_off="#3A3A40",
    switch_disabled="#232327",
    switch_knob="#EDEDEF",
    switch_knob_disabled="#5A5A62",
    switch_knob_border="#2A2A2F",
    segmented_bg="#121215",
    segmented_active_bg="#26262B",
    input_bg="#131316",
    scrollbar="#2E2E34",
    scrollbar_hover="#43434C",
)

# Aydınlık Mod: Temiz Kağıt / Windows 11 Fluent 2
LIGHT_PALETTE = ThemePalette(
    name="light",
    bg="#F5F5F7",
    surface="#FFFFFF",
    elevated="#ECECEF",
    hover="#E4E4E7",
    pressed="#D8D8DD",
    border="#E2E2E6",
    border_hover="#CCCCD4",
    text_primary="#18181B",
    text_secondary="#636369",
    text_muted="#A1A1AA",
    accent="#059669",
    accent_hover="#047857",
    accent_subtle="#E6F5EF",
    primary_btn_bg="#18181B",
    primary_btn_hover="#2D2D32",
    primary_btn_pressed="#3F3F46",
    primary_btn_text="#FFFFFF",
    danger="#EF4444",
    danger_hover_bg="#FEF2F2",
    danger_hover_border="#FCA5A5",
    warning="#D97706",
    switch_on="#059669",
    switch_off="#D4D4D8",
    switch_disabled="#E6E6EA",
    switch_knob="#FFFFFF",
    switch_knob_disabled="#B4B4BC",
    switch_knob_border="#C8C8D0",
    segmented_bg="#ECECEF",
    segmented_active_bg="#FFFFFF",
    input_bg="#FFFFFF",
    scrollbar="#D0D0D8",
    scrollbar_hover="#B0B0BC",
)


def normalize_theme_name(theme_name: Optional[str]) -> str:
    """Tema adını doğrular; bilinmeyen değerler için varsayılan ('dark') döner."""
    normalized = (theme_name or "").strip().lower()
    return normalized if normalized in SUPPORTED_THEMES else DEFAULT_THEME


def get_palette(theme_name: Optional[str] = None) -> ThemePalette:
    """Verilen tema adına karşılık gelen ThemePalette nesnesini döndürür."""
    return LIGHT_PALETTE if normalize_theme_name(theme_name) == "light" else DARK_PALETTE


def build_stylesheet(theme_name: Optional[str] = None) -> str:
    """
    Aktif tema paletinden PySide6 için sade, tutarlı ve keskin tipografili QSS
    stil sayfası üretir.
    """
    p = get_palette(theme_name)
    pause_active_bg = "#F59E0B" if p.name == "dark" else "#D97706"
    pause_active_hover = "#FBBF24" if p.name == "dark" else "#B45309"
    pause_active_pressed = "#D97706" if p.name == "dark" else "#92400E"
    pause_active_text = "#111113" if p.name == "dark" else "#FFFFFF"
    return f"""
QMainWindow, QDialog, QWidget#centralWidget {{
    background-color: {p.bg};
    color: {p.text_primary};
    font-family: "Segoe UI Variable", "Segoe UI", sans-serif;
    font-size: 13px;
}}

QLabel {{
    color: {p.text_primary};
    background-color: transparent;
}}

QLabel#headerTitle {{
    font-size: 18px;
    font-weight: 600;
    color: {p.text_primary};
    letter-spacing: -0.2px;
}}

QLabel#sectionTitle {{
    font-size: 13px;
    font-weight: 600;
    color: {p.text_secondary};
}}

QLabel#profileName {{
    font-size: 13px;
    font-weight: 600;
    color: {p.text_primary};
}}

QLabel#profileMeta {{
    font-size: 11.5px;
    color: {p.text_secondary};
}}

QLabel#emptyTitle {{
    font-size: 13px;
    font-weight: 600;
    color: {p.text_primary};
}}

QLabel#emptySubtitle {{
    font-size: 11.5px;
    color: {p.text_secondary};
}}

QLabel.settingLabel {{
    font-size: 13px;
    font-weight: 500;
    color: {p.text_primary};
}}

QLabel.settingHint {{
    font-size: 11.5px;
    color: {p.text_secondary};
}}

QLabel#thresholdBadge {{
    background-color: {p.elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 5px;
    padding: 1px 7px;
    font-size: 11.5px;
    font-weight: 600;
}}

QLabel#statusMessage {{
    color: {p.text_secondary};
    font-size: 11.5px;
}}

QLabel#guideLabel {{
    color: {p.text_secondary};
    font-size: 11.5px;
}}

/* --- Başlık Çubuğu Durum Rozeti, Duraklat/Devam Et Butonu ve Kontroller --- */
QFrame#statusPill {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 15px;
    min-width: 124px;
    padding: 0px;
}}

QFrame#statusPill[paused="true"] {{
    border-color: {p.warning};
}}

QPushButton#pauseResumeBtn {{
    background-color: {p.elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 15px;
    padding: 0px 12px;
    font-size: 11.5px;
    font-weight: 600;
}}

QPushButton#pauseResumeBtn:hover {{
    background-color: {p.hover};
    border-color: {p.border_hover};
}}

QPushButton#pauseResumeBtn:pressed {{
    background-color: {p.pressed};
}}

QPushButton#pauseResumeBtn[paused="true"] {{
    background-color: {pause_active_bg};
    border-color: {pause_active_bg};
    color: {pause_active_text};
}}

QPushButton#pauseResumeBtn[paused="true"]:hover {{
    background-color: {pause_active_hover};
    border-color: {pause_active_hover};
}}

QPushButton#pauseResumeBtn[paused="true"]:pressed {{
    background-color: {pause_active_pressed};
    border-color: {pause_active_pressed};
}}

QPushButton#pauseResumeBtn:disabled {{
    background-color: {p.surface};
    border-color: {p.border};
    color: {p.text_muted};
}}

QMenu {{
    background-color: {p.surface};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 14px;
    border-radius: 5px;
}}

QMenu::item:selected {{
    background-color: {p.hover};
}}

QMenu::item:disabled {{
    color: {p.text_muted};
}}

QMenu::separator {{
    height: 1px;
    background: {p.border};
    margin: 4px 8px;
}}

QLabel#protectionOn {{
    color: {p.accent};
    font-size: 11.5px;
    font-weight: 600;
}}

QLabel#protectionPaused {{
    color: {p.warning};
    font-size: 11.5px;
    font-weight: 600;
}}

QLabel#protectionOff {{
    color: {p.text_secondary};
    font-size: 11.5px;
    font-weight: 500;
}}

QPushButton#iconPillBtn {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 7px;
    padding: 0px;
    min-width: 28px;
    max-width: 28px;
    min-height: 28px;
    max-height: 28px;
}}

QPushButton#iconPillBtn:hover {{
    background-color: {p.hover};
    border-color: {p.border_hover};
}}

QPushButton#iconPillBtn:pressed {{
    background-color: {p.pressed};
}}

QFrame#langPill {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 7px;
}}

QPushButton.langSegBtn {{
    background-color: transparent;
    color: {p.text_secondary};
    border: none;
    border-radius: 5px;
    padding: 3px 7px;
    font-size: 11px;
    font-weight: 600;
    min-height: 20px;
}}

QPushButton.langSegBtn:hover {{
    color: {p.text_primary};
    background-color: {p.hover};
}}

QPushButton.langSegBtn:checked {{
    background-color: {p.elevated};
    color: {p.text_primary};
}}

/* --- Kartlar ve Yüzeyler --- */
QFrame#profileCard, QFrame#settingsCard, QFrame#guideBox, QFrame#emptyStateCard, QFrame#savedPhotoTile, QFrame#skippedPhotoRow {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 10px;
}}

QFrame#savedPhotoTile {{
    background-color: {p.elevated};
    border-radius: 8px;
}}

QPushButton#photoDeleteBtn {{
    background-color: {p.surface};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 10px;
    padding: 0px;
    font-size: 12px;
    font-weight: 700;
}}

QPushButton#photoDeleteBtn:hover {{
    background-color: {p.danger_hover_bg};
    border-color: {p.danger};
    color: {p.danger};
}}

QFrame#profileCard:hover {{
    border-color: {p.border_hover};
}}

QFrame#profileCard[highlighted="true"] {{
    border: 1.5px solid {p.accent};
    background-color: {p.accent_subtle};
}}

QLineEdit#profileSearchInput {{
    background-color: {p.input_bg};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 7px;
    padding: 3px 8px;
    min-height: 28px;
    max-height: 28px;
    font-size: 12px;
}}

QLineEdit#profileSearchInput:focus {{
    border-color: {p.accent};
}}

QFrame#profileSearchPopup {{
    background-color: {p.surface};
    border: 1px solid {p.border_hover};
    border-radius: 8px;
}}

QListWidget#profileSearchList {{
    background-color: transparent;
    border: none;
    outline: none;
    padding: 4px;
}}

QListWidget#profileSearchList::item {{
    border-radius: 6px;
    padding: 2px;
}}

QListWidget#profileSearchList::item:hover,
QListWidget#profileSearchList::item:selected {{
    background-color: {p.hover};
}}

QLabel#searchRowName {{
    font-size: 12.5px;
    font-weight: 500;
    color: {p.text_primary};
}}

QLabel#searchEmptyLabel {{
    font-size: 11.5px;
    color: {p.text_secondary};
    padding: 6px 8px;
}}

QFrame#settingsDivider {{
    background-color: {p.border};
    border: none;
    min-height: 1px;
    max-height: 1px;
}}

QScrollArea#profilesScroll {{
    background-color: transparent;
    border: none;
}}

QWidget#profilesContainer {{
    background-color: transparent;
}}

/* İnce özel dikey kaydırma çubuğu */
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 2px 0px 2px 0px;
}}

QScrollBar::handle:vertical {{
    background: {p.scrollbar};
    min-height: 28px;
    border-radius: 3px;
}}

QScrollBar::handle:vertical:hover {{
    background: {p.scrollbar_hover};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
    background: none;
}}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
}}

/* --- Anahtar Etiketleri --- */
QLabel#switchStateOn {{
    color: {p.text_primary};
    font-size: 11.5px;
    font-weight: 500;
}}

QLabel#switchStateOff {{
    color: {p.text_secondary};
    font-size: 11.5px;
    font-weight: 500;
}}

QLabel#muteStateOn {{
    color: {p.accent};
    font-size: 11.5px;
    font-weight: 600;
}}

QLabel#muteStateOff {{
    color: {p.text_secondary};
    font-size: 11.5px;
    font-weight: 500;
}}

QLabel#muteStateDisabled {{
    color: {p.text_muted};
    font-size: 11.5px;
    font-weight: 500;
}}

/* --- Metin Girişleri --- */
QLineEdit {{
    background-color: {p.input_bg};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 13px;
}}

QLineEdit:focus {{
    border-color: {p.accent};
}}

/* --- Butonlar --- */
QPushButton {{
    background-color: {p.elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {p.hover};
    border-color: {p.border_hover};
}}

QPushButton:pressed {{
    background-color: {p.pressed};
}}

QPushButton:disabled {{
    background-color: {p.surface};
    color: {p.text_muted};
    border-color: {p.border};
}}

/* Yüksek kontrastlı nötr birincil aksiyon butonları */
QPushButton#addProfileBtn, QPushButton#primaryBtn {{
    background-color: {p.primary_btn_bg};
    border: 1px solid {p.primary_btn_bg};
    color: {p.primary_btn_text};
    border-radius: 7px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton#addProfileBtn:hover, QPushButton#primaryBtn:hover {{
    background-color: {p.primary_btn_hover};
    border-color: {p.primary_btn_hover};
}}

QPushButton#addProfileBtn:pressed, QPushButton#primaryBtn:pressed {{
    background-color: {p.primary_btn_pressed};
    border-color: {p.primary_btn_pressed};
}}

QPushButton#addProfileBtn:disabled, QPushButton#primaryBtn:disabled {{
    background-color: {p.elevated};
    border-color: {p.border};
    color: {p.text_muted};
}}

/* Kart içi ghost / outline aksiyon butonları */
QPushButton.cardGhostBtn {{
    background-color: transparent;
    border: 1px solid {p.border};
    color: {p.text_secondary};
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11.5px;
    font-weight: 500;
}}

QPushButton.cardGhostBtn:hover {{
    background-color: {p.hover};
    border-color: {p.border_hover};
    color: {p.text_primary};
}}

QPushButton.cardGhostBtn:pressed {{
    background-color: {p.pressed};
}}

QPushButton.cardGhostBtn:disabled {{
    color: {p.text_muted};
    border-color: {p.border};
}}

/* Tehlikeli aksiyon ("Sil"): normalde nötr, yalnızca hover'da yumuşak kırmızı */
QPushButton#dangerBtn {{
    background-color: transparent;
    border: 1px solid {p.border};
    color: {p.text_secondary};
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11.5px;
    font-weight: 500;
}}

QPushButton#dangerBtn:hover {{
    background-color: {p.danger_hover_bg};
    border-color: {p.danger_hover_border};
    color: {p.danger};
}}

QPushButton#dangerBtn:pressed {{
    background-color: {p.danger_hover_bg};
    border-color: {p.danger};
    color: {p.danger};
}}

QPushButton#dangerBtn:disabled {{
    color: {p.text_muted};
    border-color: {p.border};
}}

/* --- Modern Segmented Control (Bulanıklaştırma Modu) --- */
QFrame#segmentedControl {{
    background-color: {p.segmented_bg};
    border: 1px solid {p.border};
    border-radius: 8px;
}}

QPushButton.segmentBtn {{
    background-color: transparent;
    color: {p.text_secondary};
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 500;
}}

QPushButton.segmentBtn:hover {{
    color: {p.text_primary};
}}

QPushButton.segmentBtn:checked {{
    background-color: {p.segmented_active_bg};
    border: 1px solid {p.border};
    color: {p.text_primary};
    font-weight: 600;
}}

/* Kart içi kompakt Yüz / Tümü seçici hapı */
QFrame#cardBlurPill {{
    background-color: {p.segmented_bg};
    border: 1px solid {p.border};
    border-radius: 6px;
}}

QPushButton.cardSegBtn {{
    background-color: transparent;
    color: {p.text_secondary};
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
    min-height: 18px;
}}

QPushButton.cardSegBtn:hover:!disabled {{
    color: {p.text_primary};
}}

QPushButton.cardSegBtn:checked {{
    background-color: {p.segmented_active_bg};
    border: 1px solid {p.border};
    color: {p.text_primary};
    font-weight: 600;
}}

QPushButton.cardSegBtn:disabled {{
    color: {p.text_muted};
    background-color: transparent;
}}

QPushButton.cardSegBtn:checked:disabled {{
    background-color: {p.surface};
    border-color: {p.border};
    color: {p.text_muted};
}}

/* --- Önbelleği Temizle İkincil Tam Genişlikli Buton --- */
QPushButton#clearCacheBtn {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    color: {p.text_secondary};
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 500;
}}

QPushButton#clearCacheBtn:hover {{
    background-color: {p.hover};
    border-color: {p.border_hover};
    color: {p.text_primary};
}}

QPushButton#clearCacheBtn:pressed {{
    background-color: {p.pressed};
}}

/* --- İlerleme Çubuğu ve Kaydırıcı --- */
QProgressBar {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 6px;
    text-align: center;
    color: {p.text_primary};
    font-size: 11px;
    height: 14px;
}}

QProgressBar::chunk {{
    background-color: {p.accent};
    border-radius: 5px;
}}

QSlider::groove:horizontal {{
    border: none;
    height: 4px;
    background: {p.elevated};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background: {p.accent};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {p.text_primary};
    border: 1px solid {p.border_hover};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}

QSlider::handle:horizontal:hover {{
    background: {p.accent};
    border-color: {p.accent};
}}

/* --- Otomatik Fotoğraf Onay Penceresi (AutoFetchReviewDialog) --- */
QLabel#reviewCounterBadge {{
    background-color: {p.elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}}

QLabel#reviewCounterBadge[goalReached="true"] {{
    background-color: {p.accent_subtle};
    color: {p.accent};
    border-color: {p.accent};
}}

QFrame#reviewPreviewCard {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 12px;
}}

QLabel#reviewQuestionLabel {{
    color: {p.text_primary};
    font-size: 13.5px;
    font-weight: 600;
}}

QPushButton#reviewNoBtn {{
    background-color: {p.elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
}}

QPushButton#reviewNoBtn:hover {{
    background-color: {p.danger_hover_bg};
    border-color: {p.danger_hover_border};
    color: {p.danger};
}}

QPushButton#reviewNoBtn:pressed {{
    background-color: {p.danger_hover_bg};
    border-color: {p.danger};
    color: {p.danger};
}}

QPushButton#reviewNoBtn:disabled {{
    background-color: {p.surface};
    color: {p.text_muted};
    border-color: {p.border};
}}

QPushButton#reviewYesBtn {{
    background-color: {p.primary_btn_bg};
    color: {p.primary_btn_text};
    border: 1px solid {p.primary_btn_bg};
    border-radius: 8px;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
}}

QPushButton#reviewYesBtn:hover {{
    background-color: {p.primary_btn_hover};
    border-color: {p.primary_btn_hover};
}}

QPushButton#reviewYesBtn:pressed {{
    background-color: {p.primary_btn_pressed};
    border-color: {p.primary_btn_pressed};
}}

QPushButton#reviewYesBtn:disabled {{
    background-color: {p.elevated};
    color: {p.text_muted};
    border-color: {p.border};
}}

QPushButton#reviewEarlySaveBtn {{
    background-color: {p.elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 7px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton#reviewEarlySaveBtn:hover {{
    background-color: {p.hover};
    border-color: {p.border_hover};
}}

QPushButton#reviewEarlySaveBtn[recommended="true"] {{
    background-color: {p.accent};
    color: #FFFFFF;
    border-color: {p.accent};
}}

QPushButton#reviewEarlySaveBtn[recommended="true"]:hover {{
    background-color: {p.accent_hover};
    border-color: {p.accent_hover};
}}

QPushButton#reviewEarlySaveBtn:disabled {{
    background-color: {p.surface};
    color: {p.text_muted};
    border-color: {p.border};
}}

/* --- Başlangıç Ayarı Onay Kutusu --- */
QCheckBox#startupCheckbox {{
    color: {p.text_primary};
    font-size: 12.5px;
    font-weight: 500;
    spacing: 8px;
    background-color: transparent;
}}

QCheckBox#startupCheckbox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {p.border_hover};
    background-color: {p.input_bg};
}}

QCheckBox#startupCheckbox::indicator:hover {{
    border-color: {p.accent};
}}

QCheckBox#startupCheckbox::indicator:checked {{
    background-color: {p.accent};
    border-color: {p.accent};
}}

QCheckBox#startupCheckbox::indicator:disabled {{
    background-color: {p.surface};
    border-color: {p.border};
}}
"""


def make_theme_icon(current_theme: str, color_hex: str, size: int = 16) -> QIcon:
    """
    Aktif temaya göre geçiş ikonu çizer:
    - Karanlık moddayken aydınlık moda geçiş için zarif güneş ikonu
    - Aydınlık moddayken karanlık moda geçiş için hilal ay ikonu
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    color = QColor(color_hex)

    if normalize_theme_name(current_theme) == "dark":
        # Güneş: merkez daire + 8 kısa ışın
        cx = size / 2.0
        cy = size / 2.0
        pen = QPen(color, 1.4, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        r_core = size * 0.20
        painter.drawEllipse(QPointF(cx, cy), r_core, r_core)

        r_in = size * 0.33
        r_out = size * 0.44
        for step in range(8):
            angle = step * (math.pi / 4.0)
            p1 = QPointF(cx + r_in * math.cos(angle), cy + r_in * math.sin(angle))
            p2 = QPointF(cx + r_out * math.cos(angle), cy + r_out * math.sin(angle))
            painter.drawLine(p1, p2)
    else:
        # Hilal ay: iki dairenin farkı
        outer = QPainterPath()
        outer.addEllipse(QRectF(size * 0.16, size * 0.16, size * 0.68, size * 0.68))
        cut = QPainterPath()
        cut.addEllipse(QRectF(size * 0.36, size * 0.10, size * 0.60, size * 0.60))
        crescent = outer.subtracted(cut)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawPath(crescent)

    painter.end()
    return QIcon(pixmap)


def make_tray_minimize_icon(color_hex: str, size: int = 16) -> QIcon:
    """Üst başlıktaki 'Tepsiye küçült' butonu için pencere + sağ-alt tepsiye yönelen çapraz ok ikonu çizer."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    color = QColor(color_hex)
    pen = QPen(color, 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    # Küçük pencere çerçevesi
    frame_rect = QRectF(size * 0.12, size * 0.12, size * 0.76, size * 0.76)
    painter.drawRoundedRect(frame_rect, 2.0, 2.0)

    # Üst pencere başlık çizgisi
    y_title = size * 0.32
    painter.drawLine(QPointF(size * 0.12, y_title), QPointF(size * 0.88, y_title))

    # Sağ alt köşeye (tepsi noktasına) yönelen çapraz ok
    x_start, y_start = size * 0.32, size * 0.46
    x_tip, y_tip = size * 0.63, size * 0.69
    painter.drawLine(QPointF(x_start, y_start), QPointF(x_tip, y_tip))
    painter.drawLine(QPointF(size * 0.48, y_tip), QPointF(x_tip, y_tip))
    painter.drawLine(QPointF(x_tip, size * 0.55), QPointF(x_tip, y_tip))

    # Sağ alt köşede küçük sistem tepsisi noktası
    dot_r = max(1.1, size * 0.065)
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(size * 0.76, size * 0.76), dot_r, dot_r)

    painter.end()
    return QIcon(pixmap)


def make_pause_icon(color_hex: str, size: int = 12) -> QIcon:
    """Duraklat butonu için iki dikey çizgiden oluşan keskin vektörel ikon çizer."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color_hex))
    # Metin satırıyla optik dikey hizalama için çizimi ~1.5 px aşağı kaydır (taşmayı önle)
    painter.translate(0.0, min(1.5, size * 0.125))

    bar_w = size * 0.22
    bar_h = size * 0.64
    y_top = size * 0.14
    painter.drawRoundedRect(QRectF(size * 0.20, y_top, bar_w, bar_h), 0.9, 0.9)
    painter.drawRoundedRect(QRectF(size * 0.58, y_top, bar_w, bar_h), 0.9, 0.9)

    painter.end()
    return QIcon(pixmap)


def make_play_icon(color_hex: str, size: int = 12) -> QIcon:
    """Devam Et butonu için sağa dönük üçgenden oluşan keskin vektörel ikon çizer."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color_hex))
    # Metin satırıyla optik dikey hizalama için çizimi ~1.5 px aşağı kaydır (taşmayı önle)
    painter.translate(0.0, min(1.5, size * 0.125))

    triangle = QPainterPath()
    triangle.moveTo(size * 0.24, size * 0.14)
    triangle.lineTo(size * 0.84, size * 0.48)
    triangle.lineTo(size * 0.24, size * 0.82)
    triangle.closeSubpath()
    painter.drawPath(triangle)

    painter.end()
    return QIcon(pixmap)


def make_search_icon(color_hex: str, size: int = 14) -> QIcon:
    """Arama kutusu için ince büyüteç ikonu çizer."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color_hex), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    r = size * 0.27
    cx, cy = size * 0.42, size * 0.42
    painter.drawEllipse(QPointF(cx, cy), r, r)
    painter.drawLine(
        QPointF(cx + r * 0.72, cy + r * 0.72),
        QPointF(size * 0.84, size * 0.84),
    )

    painter.end()
    return QIcon(pixmap)


def make_clear_icon(color_hex: str, size: int = 12) -> QIcon:
    """Arama kutusundaki temizleme '×' ikonu için keskin vektörel çarpı çizer."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color_hex), 1.5, Qt.SolidLine, Qt.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    pad = size * 0.25
    far = size * 0.75
    painter.drawLine(QPointF(pad, pad), QPointF(far, far))
    painter.drawLine(QPointF(far, pad), QPointF(pad, far))

    painter.end()
    return QIcon(pixmap)


def make_app_icon() -> QIcon:
    """
    Pencere başlığı ve sistem tepsisi (QSystemTrayIcon) için çok boyutlu
    vektörel BlurGuard kalkan/daire simgesi üretir.
    """
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64):
        pixmap = QPixmap(sz, sz)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing, True)

        # Koyu nötr dairesel zemin + zümrüt kenarlık
        margin = max(1.0, sz * 0.06)
        rect = QRectF(margin, margin, sz - 2.0 * margin, sz - 2.0 * margin)
        painter.setPen(QPen(QColor("#10B981"), max(1.2, sz * 0.07)))
        painter.setBrush(QColor("#141417"))
        painter.drawEllipse(rect)

        # İç kalkan geometrisi
        shield = QPainterPath()
        cx = sz * 0.50
        top_y = sz * 0.24
        shoulder_y = sz * 0.34
        mid_y = sz * 0.54
        tip_y = sz * 0.78
        half_w = sz * 0.24
        shield.moveTo(cx, top_y)
        shield.lineTo(cx + half_w, shoulder_y)
        shield.lineTo(cx + half_w * 0.88, mid_y)
        shield.quadTo(cx + half_w * 0.55, sz * 0.70, cx, tip_y)
        shield.quadTo(cx - half_w * 0.55, sz * 0.70, cx - half_w * 0.88, mid_y)
        shield.lineTo(cx - half_w, shoulder_y)
        shield.closeSubpath()

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#10B981"))
        painter.drawPath(shield)

        # Kalkan içinde koyu odak noktası
        dot_r = max(1.5, sz * 0.085)
        painter.setBrush(QColor("#141417"))
        painter.drawEllipse(QPointF(cx, sz * 0.49), dot_r, dot_r)

        painter.end()
        icon.addPixmap(pixmap)
    return icon


def apply_windows_titlebar_theme(widget: QWidget, theme_name: Optional[str]) -> bool:
    """
    Windows 11 / 10 (build >= 18985) pencere başlık çubuğunu aktif koyu/açık
    tema ile eşleştirir (DwmSetWindowAttribute, DWMWA_USE_IMMERSIVE_DARK_MODE = 20).

    Platform Windows değilse veya offscreen/HWND hatası oluşursa sessizce yoksayar.
    """
    if sys.platform != "win32" or widget is None:
        return False

    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return False

        dwmapi = ctypes.windll.dwmapi
        dwmapi.DwmSetWindowAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long

        use_dark = ctypes.c_int(1 if normalize_theme_name(theme_name) == "dark" else 0)
        # 20: Windows 11 & Windows 10 20H1+; 19: eski Windows 10 Insider derlemeleri
        for attr in (20, 19):
            hr = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(use_dark),
                ctypes.c_uint(ctypes.sizeof(use_dark)),
            )
            if hr == 0:
                return True
        return False
    except Exception:
        return False
