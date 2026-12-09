from math import ceil, floor

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QFileDialog, QWidget


IMAGE_FILTER = "图片 (*.png *.jpg *.jpeg *.bmp *.webp)"


def open_image(parent, *, max_pixels=None):
    filename, _ = QFileDialog.getOpenFileName(parent, "选择图片", filter=IMAGE_FILTER)
    if filename:
        with Image.open(filename) as image:
            if max_pixels is not None and image.width * image.height > max_pixels:
                raise ValueError("图片像素过多，请裁剪后重新导入")
            return image.convert("RGB")
    return None


def to_qimage(image):
    image = image.convert("RGB")
    width, height = image.size
    return QImage(image.tobytes(), width, height, width * 3, QImage.Format.Format_RGB888).copy()


class ImageSelector(QWidget):
    selected = Signal(str, object)
    clicked = Signal(object)

    def __init__(self, placeholder="在模拟器截取当前画面，或导入一张本地图片。"):
        super().__init__()
        self.setMinimumSize(280, 280)
        self.setAccessibleName("图片预览及框选区")
        self.setToolTip("按住鼠标左键拖动，框选截图区域")
        self.placeholder = placeholder
        self.source = None
        self.image = QImage()
        self.start = None
        self.crop = self.roi = self.hit = None
        self.badge = None
        self.overlays = []
        self.mode = "crop"

    def set_image(self, image, *, crop=None):
        self.source = image
        self.image = to_qimage(image) if image else QImage()
        self.crop = crop
        self.roi = self.hit = self.start = None
        self.badge = None
        self.overlays = []
        self.update()

    def display(self):
        width, height = self.image.width(), self.image.height()
        if not width or not height:
            return QRectF()
        available = self.rect().adjusted(10, 10, -10, -10)
        scale = min(available.width() / width, available.height() / height)
        return QRectF((self.width() - width * scale) / 2, (self.height() - height * scale) / 2,
                      width * scale, height * scale)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#172435") if self.source else self.palette().alternateBase())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = self.display()
        if not self.source:
            painter.setPen(self.palette().text().color())
            painter.drawText(self.rect().adjusted(20, 20, -20, -20),
                             int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap), self.placeholder)
            return
        painter.drawImage(rect, self.image)
        for box, color in (*self.overlays, (self.roi, "#51CC8A"), (self.crop, "#6B9FFF"), (self.hit, "#FFD577")):
            if box:
                x, y, width, height = box
                sx, sy = rect.width() / self.image.width(), rect.height() / self.image.height()
                painter.setPen(QPen(QColor(color), 2))
                painter.drawRect(QRectF(rect.x() + x * sx, rect.y() + y * sy, width * sx, height * sy))
        if self.badge:
            x, y = self.badge
            point = QPointF(rect.x() + x * rect.width() / self.image.width(),
                            rect.y() + y * rect.height() / self.image.height())
            painter.setPen(QPen(QColor("#FFB45E"), 2))
            painter.drawEllipse(point, 6, 6)

    def image_point(self, pos):
        rect = self.display()
        return QPointF(min(self.image.width(), max(0, (pos.x() - rect.x()) * self.image.width() / rect.width())),
                       min(self.image.height(), max(0, (pos.y() - rect.y()) * self.image.height() / rect.height())))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.display().contains(event.position()):
            if self.mode == "badge":
                point = self.image_point(event.position())
                self.selected.emit("badge", (round(point.x()), round(point.y())))
                return
            self.start = self.image_point(event.position())
            self.hit = None

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.draw_selection(event.position())

    def mouseReleaseEvent(self, event):
        if self.start is not None and event.button() == Qt.MouseButton.LeftButton:
            origin = self.start
            box = self.draw_selection(event.position())
            self.start = None
            if box:
                self.selected.emit(self.mode, box)
            else:
                point = self.image_point(event.position())
                if abs(point.x() - origin.x()) < 5 and abs(point.y() - origin.y()) < 5:
                    self.clicked.emit((round(point.x()), round(point.y())))

    def draw_selection(self, position):
        point = self.image_point(position)
        left, right = sorted((self.start.x(), point.x()))
        top, bottom = sorted((self.start.y(), point.y()))
        box = (floor(left), floor(top), ceil(right) - floor(left), ceil(bottom) - floor(top))
        if box[2] < 3 or box[3] < 3:
            return None
        setattr(self, self.mode, box)
        self.update()
        return box

    def cropped(self, *, full=False):
        if self.source and self.crop:
            x, y, width, height = self.crop
            return self.source.crop((x, y, x + width, y + height))
        return self.source if full else None


class PicturePreview(ImageSelector):
    def mousePressEvent(self, event):
        event.ignore()
