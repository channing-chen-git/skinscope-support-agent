"""
SkinScope 智能客服系统 - 图像处理器

处理用户上传的图片，提取描述信息
"""

import base64
import io
from pathlib import Path
from typing import Optional, Dict
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from config import config

# 延迟导入
PIL_Image = None


def _lazy_import():
    global PIL_Image
    if PIL_Image is None:
        from PIL import Image
        PIL_Image = Image


class ImageProcessor:
    """
    图像处理器

    支持：
    - 图片加载和预处理
    - 图片描述生成（通过 Vision 模型）
    - 图片编码（base64）
    """

    def __init__(self):
        self.enabled = config.vision.enabled
        self.max_size = (1024, 1024)  # 最大图片尺寸
        self._vision_available = None  # 缓存视觉模型可用性

    def load_and_encode(self, image_path: str) -> Optional[str]:
        """
        加载图片并编码为 base64

        Args:
            image_path: 图片路径

        Returns:
            str: base64 编码的图片，失败返回 None
        """
        try:
            _lazy_import()

            img = PIL_Image.open(image_path)

            # 调整大小
            img.thumbnail(self.max_size, PIL_Image.Resampling.LANCZOS)

            # 转换为 RGB
            if img.mode != "RGB":
                img = img.convert("RGB")

            # 编码为 base64
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

            return img_str

        except Exception as e:
            logger.error(f"图片加载失败: {e}")
            return None

    def encode_from_bytes(self, image_bytes: bytes) -> Optional[str]:
        """
        从字节数据编码图片

        Args:
            image_bytes: 图片字节数据

        Returns:
            str: base64 编码的图片
        """
        try:
            _lazy_import()

            img = PIL_Image.open(io.BytesIO(image_bytes))
            img.thumbnail(self.max_size, PIL_Image.Resampling.LANCZOS)

            if img.mode != "RGB":
                img = img.convert("RGB")

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")

        except Exception as e:
            logger.error(f"图片编码失败: {e}")
            return None

    def get_image_description(self, image_base64: str) -> str:
        """
        获取图片描述（通过 Vision 模型）

        Args:
            image_base64: base64 编码的图片

        Returns:
            str: 图片描述
        """
        if not self.enabled:
            return ""

        # 检查视觉模型是否可用
        if self._vision_available is False:
            return ""

        try:
            from openai import OpenAI

            # 获取模型名称
            model_name = config.vision.get_model_name(config.llm.model_name)
            api_base = config.vision.api_base or config.llm.api_base

            client = OpenAI(
                api_key=config.llm.api_key,
                base_url=api_base,
            )

            logger.debug(f"调用视觉模型: {model_name}")

            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "请用中文描述这张图片的内容，特别是与产品、皮肤、化妆品、设备相关的细节。简洁描述，不超过100字。"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=200,
            )

            description = response.choices[0].message.content
            self._vision_available = True
            logger.info(f"图片描述生成成功: {description[:50]}...")
            return description

        except Exception as e:
            error_msg = str(e)
            if "missing data required for image input" in error_msg:
                logger.warning("当前模型不支持视觉，图片描述功能不可用")
                self._vision_available = False
                return ""
            else:
                logger.warning(f"图片描述生成失败: {e}")
                return "（图片分析功能暂时不可用）"

    def process_image(self, image_path: str = None, image_bytes: bytes = None) -> Dict:
        """
        处理图片的完整流程

        Returns:
            Dict: {
                "base64": str,
                "description": str,
                "success": bool
            }
        """
        # 编码图片
        if image_path:
            base64_str = self.load_and_encode(image_path)
        elif image_bytes:
            base64_str = self.encode_from_bytes(image_bytes)
        else:
            return {"base64": "", "description": "", "success": False}

        if not base64_str:
            return {"base64": "", "description": "", "success": False}

        # 获取描述
        description = self.get_image_description(base64_str)

        return {
            "base64": base64_str,
            "description": description,
            "success": True,
        }

    def is_vision_available(self) -> bool:
        """
        检查视觉模型是否可用

        Returns:
            bool: 视觉模型是否支持图片输入
        """
        if self._vision_available is not None:
            return self._vision_available

        if not self.enabled:
            return False

        try:
            # 创建一个简单的测试图片
            _lazy_import()
            img = PIL_Image.new('RGB', (10, 10), color='red')
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG')
            test_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

            # 尝试调用视觉 API
            from openai import OpenAI

            model_name = config.vision.get_model_name(config.llm.model_name)
            api_base = config.vision.api_base or config.llm.api_base

            client = OpenAI(
                api_key=config.llm.api_key,
                base_url=api_base,
            )

            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "test"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{test_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=10,
            )

            self._vision_available = True
            return True

        except Exception as e:
            if "missing data required for image input" in str(e):
                logger.warning("当前模型不支持视觉输入")
            else:
                logger.warning(f"视觉模型检测失败: {e}")
            self._vision_available = False
            return False
