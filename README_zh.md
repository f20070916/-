# Realtime JP→ZH 翻译（桌面端）

本项目旨在搭建一个面向桌面端的实时日语（JP）到中文（ZH）翻译工具。项目采用分层的管线式架构：音频采集 → 语音活动检测（VAD）→ 语音识别（ASR）→ 机器翻译（MT）→ UI 实时呈现。

当前代码库处于脚手架阶段：完成了依赖、目录结构与配置加载器，核心算法与 UI 将在后续迭代中补充。

## 功能概览（规划）
- 音频采集（sounddevice/soundcard）
- 语音活动检测（webrtcvad）
- 语音识别（faster-whisper，底层依赖 ctranslate2）
- 机器翻译（基于 ctranslate2 的模型，如 Helsinki-NLP/opus-mt-ja-zh）
- 桌面 UI（PySide6）

## 系统要求
- Python 3.10+
- Windows 10/11、macOS 或 Linux
- 可选：支持 CUDA 的 NVIDIA GPU（用于加速 ASR/MT）

## 安装
```bash
# 1) 克隆仓库后，创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate

# 2) 安装运行依赖
pip install -U pip
pip install -r requirements.txt

# 3) 如需开发/贡献，可安装开发依赖
pip install -r requirements-dev.txt
```

提示：如果你计划使用 GPU 加速，请确保已正确安装 CUDA 及对应的驱动，并安装与之兼容的 ctranslate2 预编译包或从源码编译。

## 目录结构
```
app/
  audio/       # 音频输入/输出模块（占位）
  vad/         # 语音活动检测（占位）
  asr/         # 语音识别（占位）
  mt/          # 机器翻译（占位）
  ui/          # 桌面界面（占位）
  pipeline/    # 端到端流水线（占位）
  utils/
    config.py  # 配置加载器（已实现）
config/
  settings.sample.json  # 示例配置
build/       # 构建/打包产物目录（占位）
```

## 配置与缓存位置
项目提供了 `app/utils/config.py`，用于：
- 自动检测运行环境（CPU/GPU）
- 管理本地缓存与模型路径
- 加载用户配置（JSON）并与默认值合并

默认路径：
- Windows 配置文件：`%LOCALAPPDATA%/RealtimeJPZH/settings.json`
- Windows 缓存与模型：`%LOCALAPPDATA%/RealtimeJPZH/cache/`、`%LOCALAPPDATA%/RealtimeJPZH/cache/models/`
- macOS 配置：`~/Library/Application Support/RealtimeJPZH/settings.json`
- macOS 缓存与模型：`~/Library/Caches/RealtimeJPZH/`、`~/Library/Caches/RealtimeJPZH/models/`
- Linux 配置：`~/.config/realtime-jp-zh/settings.json`
- Linux 缓存与模型：`~/.cache/RealtimeJPZH/`、`~/.cache/RealtimeJPZH/models/`

首次运行若未找到用户配置，日志会提示示例配置所在位置：`config/settings.sample.json`。你可以复制该文件到上述用户配置路径并按需修改。

## 示例配置（节选）
参考 `config/settings.sample.json`：
```json
{
  "asr": {
    "provider": "faster-whisper",
    "model": "auto",
    "device": "auto",
    "beam_size": 5,
    "language": "ja"
  },
  "mt": {
    "provider": "ctranslate2",
    "model": "auto",
    "device": "auto"
  },
  "vad": {
    "provider": "webrtcvad",
    "aggressiveness": 2
  },
  "audio": {
    "input_device": "default",
    "output_device": "default",
    "sample_rate": 16000,
    "block_size": 2048
  },
  "ui": {
    "theme": "auto",
    "language": "zh"
  },
  "paths": {
    "cache_dir": "auto",
    "models_dir": "auto",
    "logs_dir": "auto"
  }
}
```
说明：
- `device` 设置为 `auto` 时，程序会尝试检测 GPU；如可用则使用 `cuda`，否则回退到 `cpu`。
- ASR 模型默认：GPU 下偏向 `medium`，CPU 下偏向 `small`（以降低延迟）。
- MT 模型默认：`Helsinki-NLP/opus-mt-ja-zh`。

## 运行与后续计划
当前尚未提供完整的可执行入口与 UI，后续计划：
- 衔接音频采集、VAD、ASR、MT 的实时处理管线
- 提供 PySide6 桌面端界面
- 增加日志与模型下载/缓存管理工具

## 许可证
本项目采用 MIT 协议，详见仓库中的 `LICENSE` 文件。
