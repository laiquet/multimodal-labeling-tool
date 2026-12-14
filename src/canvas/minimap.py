"""
Minimap overlay: the whole image in a corner of the canvas with the visible
part outlined. Click or drag in it to move the view. Shown only while the view
doesn't show the whole image (i.e. when zoomed in).
"""
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QPixmap
from PySide6.QtWidgets import QWidget

MAX_SIDE = 180
MARGIN = 10


class MiniMap(QWidget):
    def __init__(self, view):
        super().__init__(view.viewport())
        self._view = view
        self._pixmap = None
        self._enabled = True
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_NoMousePropagation)
        self.hide()
        view.horizontalScrollBar().valueChanged.connect(self.refresh)
        view.verticalScrollBar().valueChanged.connect(self.refresh)
        view.zoom_changed.connect(self.refresh)

    def set_enabled(self, enabled: bool):
        self._enabled = enabled
        self.refresh()

    def set_pixmap(self, pixmap):
        """Thumbnail source (the canvas image), or None."""
        if pixmap is None or pixmap.isNull():
            self._pixmap = None
        else:
            self._pixmap = pixmap.scaled(MAX_SIDE, MAX_SIDE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setFixedSize(self._pixmap.size())
        self.refresh()

    # -- geometry ---------------------------------------------------------
    def _scene_rect(self) -> QRectF:
        scene = self._view.scene()
        return scene.sceneRect() if scene else QRectF()

    def _visible_scene_rect(self) -> QRectF:
        vp = self._view.viewport().rect()
        return self._view.mapToScene(vp).boundingRect()

    def refresh(self, *_):
        scene_rect = self._scene_rect()
        show = (self._enabled and self._pixmap is not None and not scene_rect.isEmpty()
                and not self._visible_scene_rect().contains(scene_rect))
        if show:
            vp = self._view.viewport().rect()
            self.move(vp.right() - self.width() - MARGIN, vp.bottom() - self.height() - MARGIN)
            self.raise_()
            self.update()
        self.setVisible(show)

    def _to_scene(self, pos: QPointF) -> QPointF:
        r = self._scene_rect()
        return QPointF(r.left() + pos.x() / self.width() * r.width(),
                       r.top() + pos.y() / self.height() * r.height())

    # -- events -----------------------------------------------------------
    def paintEvent(self, event):
        if self._pixmap is None:
            return
        p = QPainter(self)
        p.setOpacity(0.9)
        p.drawPixmap(0, 0, self._pixmap)
        p.setOpacity(1.0)
        p.setPen(QPen(QColor(255, 255, 255, 160), 1))
        p.drawRect(0, 0, self.width() - 1, self.height() - 1)
        r = self._scene_rect()
        v = self._visible_scene_rect().intersected(r)
        sx, sy = self.width() / r.width(), self.height() / r.height()
        box = QRectF((v.left() - r.left()) * sx, (v.top() - r.top()) * sy, v.width() * sx, v.height() * sy)
        p.fillRect(box, QColor(255, 210, 0, 40))
        p.setPen(QPen(QColor(255, 210, 0), 2))
        p.drawRect(box)
        p.end()

    def mousePressEvent(self, event):
        self._view.centerOn(self._to_scene(event.position()))
        event.accept()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self._view.centerOn(self._to_scene(event.position()))
        event.accept()

    def thumbnail(self):
        return self._pixmap if isinstance(self._pixmap, QPixmap) else None
