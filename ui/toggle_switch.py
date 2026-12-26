"""
BlurGuard - Özel Çizimli Kaydırmalı Anahtar Bileşeni (ui/toggle_switch.py).

QCheckBox'ın kare onay kutusu yerine; sağa kaydırıldığında zümrüt yeşil
(Engelleniyor), sola kaydırıldığında nötr gri (Kapalı) görünen, QPainter ile
çizilen ve topuz hareketini QPropertyAnimation ile yumuşatan modern anahtar.
Hem karanlık (nötr karbon) hem aydınlık (temiz kağıt) tema paletlerini destekler.
"""

from typing import Optional

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
)
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QAbstractButton, QSizePolicy, QWidget

from ui.theme import DARK_PALETTE, get_palette, normalize_theme_name

# Varsayılan karanlık tema sabitleri (modül düzeyi dışa aktarım ve test uyumluluğu)
TRACK_ON_COLOR = QColor(DARK_PALETTE.switch_on)
TRACK_OFF_COLOR = QColor(DARK_PALETTE.switch_off)
TRACK_DISABLED_COLOR = QColor(DARK_PALETTE.switch_disabled)
KNOB_COLOR = QColor(DARK_PALETTE.switch_knob)
KNOB_DISABLED_COLOR = QColor(DARK_PALETTE.switch_knob_disabled)


class ToggleSwitch(QAbstractButton):
    """
    Tema uyumlu kaydırmalı açma/kapama anahtarı.

    - QAbstractButton tabanlı olduğu için checked/toggled/clicked sinyalleri,
      klavye (Space) ve erişilebilirlik davranışları Qt tarafından sağlanır.
    - 'knobPosition' (0.0 = sol/kapalı, 1.0 = sağ/açık) animasyonlu bir Qt
      özelliğidir; paintEvent bu değere göre ara renk ve topuz konumu çizer.
    """

    _default_theme: str = "dark"

    def __init__(
        self,
        checked: bool = False,
        parent: Optional[QWidget] = None,
        track_width: int = 40,
        track_height: int = 22,
        animation_ms: int = 140,
        theme_name: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        self._track_w = int(track_width)
        self._track_h = int(track_height)
        self._knob_pos: float = 1.0 if checked else 0.0

        # Tema paleti renkleri (apply_theme ile anında güncellenebilir)
        self._theme_name: str = normalize_theme_name(theme_name or self._default_theme)
        self._track_on_color = QColor(DARK_PALETTE.switch_on)
        self._track_off_color = QColor(DARK_PALETTE.switch_off)
        self._track_disabled_color = QColor(DARK_PALETTE.switch_disabled)
        self._knob_color = QColor(DARK_PALETTE.switch_knob)
        self._knob_disabled_color = QColor(DARK_PALETTE.switch_knob_disabled)
        self._knob_border_color = QColor(DARK_PALETTE.switch_knob_border)
        self._focus_ring_color = QColor(DARK_PALETTE.accent)
        self.apply_theme(self._theme_name)

        # Topuzun sol <-> sağ hareketini yumuşatan animasyon
        self._animation = QPropertyAnimation(self, b"knobPosition", self)
        self._animation.setDuration(int(animation_ms))
        self._animation.setEasingCurve(QEasingCurve.OutCubic)

        # İlk durumu animasyonsuz ayarla, ardından durum değişimlerini dinle
        super().setChecked(bool(checked))
        self.toggled.connect(self._animate_to_state)
        self.setAccessibleName("Engelleme anahtarı")

    # ------------------------------------------------------------------
    # Tema Yönetimi
    # ------------------------------------------------------------------

    @classmethod
    def set_default_theme(cls, theme_name: str) -> None:
        """Yeni oluşturulan ToggleSwitch örnekleri için varsayılan temayı ayarlar."""
        cls._default_theme = normalize_theme_name(theme_name)

    def apply_theme(self, theme_name: str) -> None:
        """Anahtarın ray, topuz ve odak renklerini verilen tema paletine göre günceller."""
        palette = get_palette(theme_name)
        self._theme_name = palette.name
        self._track_on_color = QColor(palette.switch_on)
        self._track_off_color = QColor(palette.switch_off)
        self._track_disabled_color = QColor(palette.switch_disabled)
        self._knob_color = QColor(palette.switch_knob)
        self._knob_disabled_color = QColor(palette.switch_knob_disabled)
        self._knob_border_color = QColor(palette.switch_knob_border)
        self._focus_ring_color = QColor(palette.accent)
        self.update()

    # ------------------------------------------------------------------
    # Animasyonlu Qt Özelliği
    # ------------------------------------------------------------------

    def _get_knob_position(self) -> float:
        return self._knob_pos

    def _set_knob_position(self, value: float) -> None:
        self._knob_pos = max(0.0, min(1.0, float(value)))
        self.update()

    knobPosition = Property(float, _get_knob_position, _set_knob_position)

    def _animate_to_state(self, checked: bool) -> None:
        """Durum değiştiğinde topuzu yeni konuma kaydırır."""
        self._animation.stop()
        self._animation.setStartValue(self._knob_pos)
        self._animation.setEndValue(1.0 if checked else 0.0)
        self._animation.start()

    def set_checked_silent(self, checked: bool) -> None:
        """
        toggled sinyali yaymadan ve animasyonsuz durumu ayarlar (ör. işlem
        reddedildiğinde anahtarı eski konumuna geri almak için).
        """
        was_blocked = self.blockSignals(True)
        try:
            self._animation.stop()
            super().setChecked(bool(checked))
            self._set_knob_position(1.0 if checked else 0.0)
        finally:
            self.blockSignals(was_blocked)

    # ------------------------------------------------------------------
    # Boyut ve Çizim
    # ------------------------------------------------------------------

    def sizeHint(self) -> QSize:
        return QSize(self._track_w + 4, self._track_h + 4)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @staticmethod
    def _blend(c1: QColor, c2: QColor, t: float) -> QColor:
        """İki renk arasında doğrusal geçiş (animasyon sırasında nötr gri -> zümrüt)."""
        t = max(0.0, min(1.0, t))
        return QColor(
            int(c1.red() + (c2.red() - c1.red()) * t),
            int(c1.green() + (c2.green() - c1.green()) * t),
            int(c1.blue() + (c2.blue() - c1.blue()) * t),
        )

    def current_track_color(self) -> QColor:
        """Şu anki konuma göre aktif temanın ray (track) rengini döndürür."""
        if not self.isEnabled():
            return self._track_disabled_color
        return self._blend(self._track_off_color, self._track_on_color, self._knob_pos)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt API adı)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        # Rayı widget içinde ortala
        x0 = (self.width() - self._track_w) / 2.0
        y0 = (self.height() - self._track_h) / 2.0
        track_rect = QRectF(x0, y0, self._track_w, self._track_h)
        radius = self._track_h / 2.0

        painter.setPen(Qt.NoPen)
        painter.setBrush(self.current_track_color())
        painter.drawRoundedRect(track_rect, radius, radius)

        # Klavye odağı varsa aktif temanın vurgu renginde ince odak halkası
        if self.hasFocus():
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(self._focus_ring_color, 1.2))
            painter.drawRoundedRect(track_rect.adjusted(-1, -1, 1, 1), radius + 1, radius + 1)

        # Topuz (daire): sol kenar -> sağ kenar arası konum
        margin = 2.5 if self._track_h <= 20 else 3.0
        knob_d = self._track_h - 2 * margin
        travel = self._track_w - 2 * margin - knob_d
        knob_x = x0 + margin + travel * self._knob_pos
        knob_center = QPointF(knob_x + knob_d / 2.0, y0 + self._track_h / 2.0)

        if self.isEnabled():
            painter.setPen(QPen(self._knob_border_color, 0.7))
            painter.setBrush(self._knob_color)
        else:
            painter.setPen(Qt.NoPen)
            painter.setBrush(self._knob_disabled_color)
        painter.drawEllipse(knob_center, knob_d / 2.0, knob_d / 2.0)
        painter.end()

    def hitButton(self, pos) -> bool:  # noqa: N802 (Qt API adı)
        """Widget'ın tamamı tıklanabilir alan kabul edilir."""
        return self.rect().contains(pos)
