<div align="center">

# 🌊 FlexAligner

### Robust Speech-Text Alignment from Signal to Symbol

[![Laboratory](https://img.shields.io/badge/Laboratory-USTC_Phonetics-red.svg)](http://phonetics.ustc.edu.cn/)
[![PyPI](https://img.shields.io/pypi/v/flexaligner.svg)](https://pypi.org/project/flexaligner/)
[![Python](https://img.shields.io/badge/Python-3.10--3.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/USTCPhonetics/FlexAligner/actions/workflows/ci.yml/badge.svg)](https://github.com/USTCPhonetics/FlexAligner/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Model](https://img.shields.io/badge/Model-Wav2Vec2.0-orange.svg)](https://huggingface.co/USTCPhonetics/FlexAligner)

**A Neural-Based Forced Alignment Framework for "Wild" Real-World Data**<br>
**面向真实非受控数据的深度学习强鲁棒性对齐工具**

[**Introduction**](#-introduction) | [**项目简介**](#-简介) | [**Quick Start**](#-quick-start--快速开始) | [**Technical Details**](#-工作原理--technical-details) | [**Citation**](#-引用--citation)

</div>

---

## 📖 Introduction

**FlexAligner** is a wav2vec 2.0-based forced-alignment framework for speech and
transcripts that do not match perfectly. Real-world recordings often contain
background noise, laughter, hesitations, untranscribed events, or local
transcription omissions. Conventional aligners may force these regions into
nearby words and produce misleading boundaries.

FlexAligner first locates reliable transcript regions and then estimates word
and phone boundaries within them. The result is a Praat TextGrid; unmatched
time is represented explicitly as `NULL` rather than hidden inside neighboring
labels.

The `0.6.0a1` alpha aligns **English and Mandarin on CPU or NVIDIA CUDA**, for
single recordings or local corpora, and writes word- and phone-level Praat
TextGrids. Web services, automatic language detection, and calibrated confidence
scores are not part of the current alpha.

## 🌏 简介

**FlexAligner** 是一个基于 wav2vec 2.0 的语音—文本强制对齐框架，面向真实语料中
并不完美一致的音频与转写。背景噪音、笑声、停顿、未转写声音事件或局部漏记，
都可能使传统对齐器把不匹配时段强行挤入相邻词或音素。

FlexAligner 先定位可靠的文本对应区域，再在其中估计词和音素边界。
输出为 Praat TextGrid，未匹配时段使用明确的 `NULL` 区间表示，
而不是被隐藏在相邻标签中。

`0.6.0a1` alpha 支持在 **CPU 或 NVIDIA CUDA 上对齐英语和普通话单条录音或本地语料库**，
输出词级和音素级 Praat TextGrid。Web 服务、自动语言识别和经校准的置信度
不属于当前 alpha 范围。

### 🌟 Key Features / 核心优势

- **🛡️ Tolerance to Mismatch / 局部不一致容错：** CTC anchors isolate reliable
  regions without forcing every acoustic event into the transcript. CTC 锚点先隔离可靠
  区域，不强迫每个声学事件都匹配文本。
- **🎯 Word and Phone Boundaries / 词与音素边界：** Continuous `words` and
  `phones` tiers cover the complete timeline, including leading, internal, and
  trailing `NULL` intervals. 两个 tier 连续覆盖完整时间轴。
- **🌍 English and Mandarin / 英语与普通话：** Language-specific models,
  text processing, and local pronunciation support. 提供与语言匹配的模型、
  文本处理和本地发音支持。
- **🔒 Local and Reproducible / 本地与可复现：** Download models once and
  reuse them locally, including for offline alignment. 模型下载一次后可在本地
  重复使用，也可用于离线对齐。

---

## 🚀 Quick Start / 快速开始

### 1. Install / 安装

Use a Python 3.10–3.12 virtual environment. Install the appropriate PyTorch
2.3.1 build first, then FlexAligner with its language and audio extras.

请使用 Python 3.10–3.12 虚拟环境。先选择对应的 PyTorch 2.3.1，
再安装 FlexAligner 及语言、音频依赖。

```bash
python -m venv .venv
# Linux/macOS / Linux 或 macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# NVIDIA CUDA 12.1 wheels (Linux/Windows) / NVIDIA GPU 环境
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# OR CPU-only (Linux/Windows) / 或仅 CPU 环境，二选一
# python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
# macOS (CPU) / macOS 使用 CPU
# python -m pip install torch==2.3.1

python -m pip install "flexaligner[inference,en,zh,audio]==0.6.0a1"
```

The CUDA build requires a compatible NVIDIA driver; macOS uses CPU (not MPS).
These commands follow the [official PyTorch 2.3.1 installation options](https://pytorch.org/get-started/previous-versions/#v231).
CUDA 版本需要兼容的 NVIDIA 驱动；macOS 使用 CPU，不启用 MPS。
Torch 2.3.1 与 Transformers 4.41.2 保持固定版本。

### 2. Prepare the input / 准备输入

Prepare audio and a UTF-8 transcript. Validated English and Mandarin bundles include
reference dictionaries. To override pronunciations, pass a UTF-8 file with
`--lexicon`. Use one `WORD PHONE1 PHONE2 ...` entry per line and phones from
the selected Aligner vocabulary. Manually supplied model directories require a lexicon.

准备音频和 UTF-8 转写文本。校验通过的英语、普通话模型包均含参考词典。
如需指定读音，用 `--lexicon` 提供 UTF-8 词典，每行格式为 `WORD PHONE1 PHONE2 ...`，
音素需与 Aligner 词表兼容。手动指定两个模型目录时必须另外提供词典。

By default, audio must be an uncompressed 16 kHz mono PCM16 WAV. The recommended
installation also provides explicit conversion for other audio formats.

默认音频必须是未压缩的 16 kHz 单声道 PCM16 WAV；推荐安装同时提供其他音频格式的
显式转换能力。

### 3. Get a model / 获取模型

List supported languages offline. The quick check examines the manifest, file names
and sizes. Add `--verify` to check SHA-256, or `--json` for machine-readable output.
Fetch only the languages you need. The interactive CLI asks before downloading.

可离线查看两种语言的安装状态。默认检查清单、文件名和大小，`--verify` 完整校验
SHA-256，`--json` 输出机器可读结果。按需下载，交互模式会先征求同意。

```bash
flexaligner models list
flexaligner models fetch --language en
flexaligner models fetch --language zh
flexaligner models list --verify --json
```

The default source is `hf-mirror.com`. Use `--model-source official` for Hugging Face.
To inspect another cache, pass the same `--model-cache-dir` to list, fetch and align.
A new model revision may need a download even if you have an older snapshot.

默认从镜像下载，可用 `--model-source official` 切换到 HF 官网。自定义缓存时，
查询、下载、对齐都要传入相同的 `--model-cache-dir`。升级模型版本后可能需要重新下载。

```bash
flexaligner models fetch --language en --model-source official
flexaligner models fetch --language en --repair
```

With a trusted manifest, `--repair` fetches only missing or damaged language files,
then verifies the entire bundle. Add `--yes` for unattended repair. **Using `--yes`
without `--repair` can force a full download after validation failure.** If the
manifest is invalid or unknown files are present, inspect the cache or use a new directory.

清单可信时，`--repair` 仅获取缺失或损坏的文件，随后完整校验该语言包。非交互修复
使用 `--repair --yes`。**单独使用 `--yes` 时，校验失败可能触发整包重下。**
清单异常或有额外文件时，请检查缓存或指定新目录。

### 4. Align / 执行对齐

```bash
# English / 英语
flexaligner align \
  --language en \
  --audio recording.wav \
  --text-file transcript.txt \
  --output recording.TextGrid
```

For Mandarin, use the same interface with `--language zh`. The cached model
bundle supplies the reference dictionary, so `--lexicon` is needed only for
custom pronunciations:

普通话使用相同接口，将语言切换为 `--language zh`。缓存的模型 bundle
会提供参考词典；只有需要自定义发音时才需要 `--lexicon`：

```bash
flexaligner align \
  --language zh \
  --audio mandarin.wav \
  --text-file mandarin.txt \
  --output mandarin.TextGrid
```

---

## 💻 Usage / 使用说明

### Pronunciation fallback / 发音兜底

In both languages, user entries replace all reference pronunciations for the same
word. Other words use [CMUdict](https://github.com/cmusphinx/cmudict/tree/74790861f652b15e4ac49015a90074ad62a27690)
or the AISHELL-1 lexicon. Local G2P handles remaining unknown words and reports
warnings. Use `--pronunciation-mode lexicon` to reject unknown words.
English results can change for words previously handled by G2P. Pin software and
models when reproducing earlier experiments.

两种语言都优先使用用户词典，同词的全部候选读音由用户条目替换。其余词依次查
英语 CMUdict 或普通话 AISHELL-1 参考词典，再由本地 G2P 处理未登录词并提示。
使用 `--pronunciation-mode lexicon` 可禁用 G2P。旧版英语中曾由 G2P 生成读音的词
可能改变对齐结果，复现实验请固定软件和模型版本。

### Device and corpus alignment / 设备与语料库对齐

The default `--device auto` selects `cuda:0` when CUDA is available, otherwise
CPU. Use `--device cpu` for reproducible CPU runs, or select a GPU explicitly
with `--device cuda:1`; an unavailable explicit device is an error.

默认 `--device auto` 在 CUDA 可用时使用 `cuda:0`，否则使用 CPU。
需要固定 CPU 时使用 `--device cpu`；可用 `--device cuda:1` 明确指定 GPU，
指定设备不存在时会报错。

```bash
flexaligner align --language en --device cuda:0 \
  --audio recording.wav --text-file transcript.txt \
  --output recording.TextGrid

flexaligner batch corpus/ aligned/ --language en
flexaligner batch corpus/ aligned/ --language zh --device cpu --skip-existing
# Pair WAV with UTF-8 .lab instead of .txt / 使用同名 .lab 转写
flexaligner batch corpus/ aligned/ --language zh --text-extension lab
```

Batch alignment recursively pairs each WAV with its same-stem `.txt` (or `.lab`)
and mirrors relative paths into the output directory. Inputs and outputs must be
separate, non-nested directories; symlinks are not followed. Existing outputs are
conflicts unless `--skip-existing` is explicit; skipping does not validate old
outputs or resume interrupted work. Item reports and a summary are saved under
`aligned/_flexaligner_runs/<run-id>/`.

批处理递归配对 WAV 与同目录、同名的 `.txt`（或 `.lab`），按相对路径镜像输出。
输入输出目录必须分离且不能互相包含，不跟随符号链接。已有输出默认记为冲突；
只有显式 `--skip-existing` 才跳过，跳过不代表校验旧产物或恢复中断任务。
逐项报告和汇总保存在 `aligned/_flexaligner_runs/<run-id>/`。

Files are processed sequentially on one selected device. If a recording exceeds
available GPU memory, it is reported as failed without silently retrying on CPU.

文件在所选设备上逐项处理。若录音超出可用显存，会记录该项失败，不会静默转到 CPU 重试。

### Audio conversion / 音频转换

```bash
flexaligner audio convert input.flac canonical.wav
flexaligner align ... --audio-policy auto-resample   # WAV input only / 仅 WAV
flexaligner align ... --audio-policy multi-format    # PyAV decoding / PyAV 解码
```

Audio conversion is explicit; the default policy never converts silently.
音频转换必须显式启用，默认策略不会静默转码或重采样。

### Python API

The Python API accepts explicit local model directories and can be integrated
into reproducible research pipelines. Python API 接受明确的本地模型目录，可集成到可复现的
研究流程中。

```python
from pathlib import Path

from flexaligner import (
    AlignmentOptions,
    AlignmentRequest,
    Device,
    FlexAligner,
    LocalModelBundle,
    TextGridOutput,
)

models = LocalModelBundle(
    chunker_dir=Path("/local/models/en/chunker"),
    aligner_dir=Path("/local/models/en/aligner"),
)

with FlexAligner(
    models=models,
    lexicon_path=Path("english.dict"),
    options=AlignmentOptions(device=Device.AUTO),
) as aligner:
    result = aligner.align(
        AlignmentRequest(
            audio_path=Path("recording.wav"),
            transcript=Path("transcript.txt").read_text(encoding="utf-8"),
            output=TextGridOutput(path=Path("recording.TextGrid")),
            utterance_id="recording",
        )
    )

print(result.output_path)
```

For a batch, call `aligner.align_batch(requests)` with an iterable of
`AlignmentRequest` objects. It returns a `BatchReport`; each item has
`status`, `result`, and `error`. Pass `skip_existing=True` only when intentionally
retaining existing outputs. Explicit GPU selection in Python uses
`AlignmentOptions(device=Device.CUDA, device_index=1)`.

批量 API 为 `aligner.align_batch(requests)`，输入 `AlignmentRequest` 的可迭代对象，
返回 `BatchReport`；每项包含 `status`、`result` 和 `error`。
只有确定保留已有输出时才传入 `skip_existing=True`。
Python 指定 GPU 使用 `AlignmentOptions(device=Device.CUDA, device_index=1)`。

---

## 🏗️ 工作原理 / Technical Details

```mermaid
graph TD
    Input[Audio + Transcript + Lexicon] --> B[CTC Transcript Matching]
    B -->|Reliable transcript regions| C[Pronunciation-guided Alignment]
    C --> D[Words + Phones + NULL TextGrid]
```

1. **Macro-Segmentation / 宏观切分：** CTC finds reliable transcript anchors while
   tolerating untranscribed acoustic events. CTC 在容忍未转写声学事件的同时寻找
   可靠文本锚点。
2. **Micro-Alignment / 微观对齐：** A constrained pronunciation graph and two-pass
   Viterbi decoder estimate word and phone boundaries inside each chunk. 受约束发音图和
   两遍 Viterbi 解码在每个片段内估计词与音素边界。

---

## 🗓️ Roadmap / 路线图

- [x] **Core Alignment Engine:** CTC chunking + local pronunciation-graph alignment
- [x] **English and Mandarin:** CPU/CUDA single-file CLI and Python API
- [x] **Continuous TextGrid:** complete `words`/`phones` timeline with `NULL`
- [x] **Model Retrieval:** local caching for English and Mandarin models
- [x] **Local OOV G2P:** lexicon-first English and Mandarin pronunciation fallback
- [x] **Audio Frontend:** explicit multi-format decoding, resampling, and conversion
- [x] **Offline Model Inventory and Selective Repair:** `models list` and `models fetch --repair`
- [x] **GPU and Corpus/Batch Processing:** available since `0.5.0a1`
- [ ] **Web Service and Confidence Calibration**

## 👨‍💻 Authors & Affiliation / 作者与机构

```text
Yiming Wang (王一鸣) - University of Science and Technology of China (USTC)
Jiahong Yuan (袁家宏) - University of Science and Technology of China (USTC)
```

## 📜 引用 / Citation

If you use FlexAligner in your research, please cite our SLT 2026 paper.<br>
如果您在研究中使用 FlexAligner，请引用我们的 SLT 2026 论文。

[SLT 2026 program / 会议日程 · Paper #117](https://attend.ieee.org/slt-2026/program/#p117)

```bibtex
@inproceedings{flexaligner2026,
  author    = {Wang, Yiming and Yuan, Jiahong},
  title     = {{FlexAligner}: Forced Alignment for Speech with Incomplete Transcriptions},
  booktitle = {2026 IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
  address   = {Palermo, Italy},
  publisher = {IEEE}
}
```

## ©️ Copyright & License / 版权与许可证

Copyright (c) 2026 USTCPhonetics

FlexAligner is released under the [MIT License](LICENSE). The optional
`flexaligner-g2p-en` distribution contains a checkpoint derived from
`g2p-en==2.1.0`, redistributed under Apache-2.0 with its license and attribution
notice.

FlexAligner 依 [MIT License](LICENSE) 发布。可选的 `flexaligner-g2p-en` 发行包包含源自
`g2p-en==2.1.0` 的 checkpoint，依 Apache-2.0 再分发，并随包提供许可证和归属声明。

<div align="center"><sub>Built by USTCPhonetics.</sub></div>
