"""
SkinScope 智能客服系统 - 语音识别模块

使用 SenseVoice ONNX 模型进行语音转文字
支持企业微信 AMR 音频格式
"""

import os
import json
import subprocess
import tempfile
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
try:
    from loguru import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

# 延迟导入
onnxruntime = None


def _lazy_import():
    global onnxruntime
    if onnxruntime is None:
        import onnxruntime


# ============ 特征提取 ============

def _load_cmvn(cmvn_file: str) -> Tuple[np.ndarray, np.ndarray]:
    """加载 CMVN (Cepstral Mean and Variance Normalization) 参数"""
    means = []
    vars_ = []
    with open(cmvn_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('<AddShift>'):
                # 下一行是 shift 参数
                pass
            elif line.startswith('<LearnRateCoef>'):
                # 解析 shift 值
                parts = line.split('[')
                if len(parts) > 1:
                    values = parts[1].rstrip(']').strip().split()
                    means = np.array([float(v) for v in values], dtype=np.float32)
            elif line.startswith('<Rescale>'):
                pass
            elif line.startswith('[') and not line.startswith('[ 0 ]'):
                # scale 参数
                values = line.strip('[] ').split()
                if all(c.replace('.', '').replace('-', '').isdigit() or c == '' for c in values):
                    vars_ = np.array([float(v) for v in values if v], dtype=np.float32)

    if len(means) == 0:
        raise ValueError(f"Failed to parse CMVN file: {cmvn_file}")

    # 如果没有 scale，默认为 1
    if len(vars_) == 0:
        vars_ = np.ones_like(means)

    return means, vars_


def _extract_fbank(wav_data: np.ndarray, sample_rate: int = 16000,
                   n_mels: int = 80, frame_length: int = 25,
                   frame_shift: int = 10) -> np.ndarray:
    """提取 Fbank 特征（简化版）"""
    # 计算帧参数
    frame_size = int(sample_rate * frame_length / 1000)  # 400
    frame_step = int(sample_rate * frame_shift / 1000)    # 160
    n_fft = 512  # FFT 点数

    # 预加重
    preemph = 0.97
    wav_data = np.append(wav_data[0], wav_data[1:] - preemph * wav_data[:-1])

    # 分帧
    n_frames = max(1, (len(wav_data) - frame_size) // frame_step + 1)
    frames = np.zeros((n_frames, frame_size))
    for i in range(n_frames):
        start = i * frame_step
        end = start + frame_size
        if end <= len(wav_data):
            frames[i] = wav_data[start:end]
        else:
            frames[i, :len(wav_data) - start] = wav_data[start:]

    # 加汉明窗
    hamming = np.hamming(frame_size)
    frames *= hamming

    # FFT
    fft_result = np.fft.rfft(frames, n=n_fft)
    power_spectrum = np.abs(fft_result) ** 2

    # Mel 滤波器组
    low_freq_mel = 0
    high_freq_mel = 2595 * np.log10(1 + (sample_rate / 2) / 700)
    mel_points = np.linspace(low_freq_mel, high_freq_mel, n_mels + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_frames, n_mels))
    for m in range(n_mels):
        left = bin_points[m]
        center = bin_points[m + 1]
        right = bin_points[m + 2]

        for k in range(left, center):
            if k < power_spectrum.shape[1]:
                fbank[:, m] += (k - left) / max(center - left, 1) * power_spectrum[:, k]
        for k in range(center, right):
            if k < power_spectrum.shape[1]:
                fbank[:, m] += (right - k) / max(right - center, 1) * power_spectrum[:, k]

    # 对数能量
    fbank = np.log(np.maximum(fbank, 1e-10))

    return fbank


def _apply_lfr(features: np.ndarray, lfr_m: int = 7, lfr_n: int = 6) -> np.ndarray:
    """应用 LFR (Low Frame Rate) 下采样"""
    n_frames, n_mels = features.shape
    n_lfr = (n_frames - 1) // lfr_n + 1

    lfr_features = np.zeros((n_lfr, n_mels * lfr_m))
    for i in range(n_lfr):
        start = i * lfr_n
        end = min(start + lfr_m, n_frames)
        lfr_features[i, :n_mels * (end - start)] = features[start:end].flatten()

    return lfr_features


def _apply_cmvn(features: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """应用 CMVN"""
    # 扩展维度以匹配
    if len(means) == features.shape[1]:
        features = features + means
        features = features * vars_
    return features


def _audio_to_wav(audio_path: str, sample_rate: int = 16000) -> Optional[np.ndarray]:
    """使用 ffmpeg 将音频转换为 WAV 格式并读取"""
    try:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name

        # 使用 ffmpeg 转换
        cmd = [
            'ffmpeg', '-y', '-i', audio_path,
            '-ar', str(sample_rate),
            '-ac', '1',
            '-f', 'wav',
            tmp_path
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        if result.returncode != 0:
            logger.error(f"ffmpeg 转换失败: {result.stderr.decode()}")
            return None

        # 读取 WAV 数据
        import wave
        with wave.open(tmp_path, 'rb') as wf:
            n_frames = wf.getnframes()
            sample_width = wf.getsampwidth()
            raw_data = wf.readframes(n_frames)

        # 转换为 float32
        if sample_width == 2:
            audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            audio = np.frombuffer(raw_data, dtype=np.int8).astype(np.float32) / 128.0

        # 清理临时文件
        os.unlink(tmp_path)

        return audio

    except Exception as e:
        logger.error(f"音频转换失败: {e}")
        return None


# ============ 语音识别器 ============

class VoiceProcessor:
    """SenseVoice ONNX 语音识别器"""

    def __init__(self, model_dir: str = None):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                     '..', 'SenseVoiceSmall-onnx')
            model_dir = os.path.abspath(model_dir)

        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / 'model_quant.onnx'
        self.tokens_path = self.model_dir / 'tokens.json'
        self.cmvn_path = self.model_dir / 'am.mvn'
        self.config_path = self.model_dir / 'config.yaml'

        self._session = None
        self._tokens = None
        self._cmvn_means = None
        self._cmvn_vars = None

        # 模型配置
        self.sample_rate = 16000
        self.n_mels = 80
        self.lfr_m = 7
        self.lfr_n = 6

        self._init_model()

    def _init_model(self):
        """初始化 ONNX 模型"""
        try:
            _lazy_import()

            if not self.model_path.exists():
                logger.warning(f"SenseVoice 模型不存在: {self.model_path}")
                return

            # 加载模型
            self._session = onnxruntime.InferenceSession(
                str(self.model_path),
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )

            # 加载 tokens
            with open(self.tokens_path, 'r', encoding='utf-8') as f:
                self._tokens = json.load(f)

            # 加载 CMVN
            self._cmvn_means, self._cmvn_vars = _load_cmvn(str(self.cmvn_path))

            logger.info(f"SenseVoice ONNX 模型加载成功")
            logger.info(f"  模型: {self.model_path}")
            logger.info(f"  Token 数: {len(self._tokens)}")
            logger.info(f"  CMVN 维度: {len(self._cmvn_means)}")

        except Exception as e:
            logger.error(f"SenseVoice 模型加载失败: {e}")
            self._session = None

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    def transcribe(self, audio_path: str, language: str = "zh") -> Optional[str]:
        """
        识别音频文件

        Args:
            audio_path: 音频文件路径（支持 AMR、WAV、MP3 等）
            language: 语言代码 (zh/en/ja/ko/yue 等)

        Returns:
            识别的文本，失败返回 None
        """
        if not self.is_ready:
            logger.warning("SenseVoice 模型未就绪")
            return None

        try:
            # 1. 转换为 WAV
            audio = _audio_to_wav(audio_path, self.sample_rate)
            if audio is None:
                return None

            # 2. 提取 Fbank 特征
            features = _extract_fbank(audio, self.sample_rate, self.n_mels)

            # 3. 应用 LFR 下采样
            features = _apply_lfr(features, self.lfr_m, self.lfr_n)

            # 4. 应用 CMVN
            features = _apply_cmvn(features, self._cmvn_means, self._cmvn_vars)

            # 5. 准备输入
            features = features.astype(np.float32)
            features = np.expand_dims(features, axis=0)  # batch 维度

            # 获取输入名称
            input_name = self._session.get_inputs()[0].name

            # 6. ONNX 推理
            outputs = self._session.run(None, {input_name: features})

            # 7. 解码输出
            logits = outputs[0]  # [batch, time, vocab]
            text = self._decode_logits(logits, language)

            return text

        except Exception as e:
            logger.error(f"语音识别失败: {e}")
            return None

    def _decode_logits(self, logits: np.ndarray, language: str = "zh") -> str:
        """解码模型输出 logits 为文本"""
        # CTC 解码：取 argmax
        if len(logits.shape) == 3:
            logits = logits[0]  # 去掉 batch 维度

        token_ids = np.argmax(logits, axis=-1)

        # CTC 去重
        decoded = []
        prev_id = -1
        for tid in token_ids:
            tid = int(tid)
            if tid != prev_id and tid != 0:  # 0 是 blank
                if tid < len(self._tokens):
                    token = self._tokens[tid]
                    # 跳过特殊 token
                    if not token.startswith('<') and token != '</s>':
                        decoded.append(token)
            prev_id = tid

        text = ''.join(decoded)

        # 清理文本
        # 移除语言标签残留
        for tag in ['<|zh|>', '<|en|>', '<|ja|>', '<|ko|>', '<|yue|>',
                     '<|zh/en|>', '<|en/zh|>', '<|minnan|>', '<|wuyu|>',
                     '<|dialect|>']:
            text = text.replace(tag, '')

        return text.strip()

    def transcribe_audio_data(self, audio_data: bytes, format: str = "amr") -> Optional[str]:
        """
        识别音频数据（用于企业微信等直接接收的音频）

        Args:
            audio_data: 音频二进制数据
            format: 音频格式 (amr/wav/mp3)

        Returns:
            识别的文本
        """
        try:
            with tempfile.NamedTemporaryFile(suffix=f'.{format}', delete=False) as tmp:
                tmp.write(audio_data)
                tmp_path = tmp.name

            text = self.transcribe(tmp_path)

            # 清理
            os.unlink(tmp_path)

            return text

        except Exception as e:
            logger.error(f"音频数据识别失败: {e}")
            return None


# 全局实例
_voice_processor = None


def get_voice_processor() -> VoiceProcessor:
    """获取全局语音处理器实例"""
    global _voice_processor
    if _voice_processor is None:
        _voice_processor = VoiceProcessor()
    return _voice_processor
