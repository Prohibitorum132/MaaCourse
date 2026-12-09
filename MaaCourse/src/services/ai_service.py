from io import BytesIO
from PIL import Image, ImageDraw

from maacourse.ai import analyze_image
from maacourse.device import CourseError


def analyze(settings, picture):
    preview = picture.convert("RGB")
    preview.thumbnail((1920, 1920))
    buffer = BytesIO()
    preview.save(buffer, "PNG")
    return analyze_image(settings, buffer.getvalue())


def test_connection(settings):
    sample = Image.new("RGB", (300, 120), "white")
    ImageDraw.Draw(sample).text((24, 45), "Practice: What is 2 + 2?", fill="black")
    result = analyze(settings, sample)
    if not result.answer:
        raise CourseError("AI 接口已连接，但未读出内置测试题。请确认模型支持截图解析。")
    return result
