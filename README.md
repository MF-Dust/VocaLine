# VocaLine · 声线（离线英语听力讲评与本地 ASR）

离线英语听力讲评前端（Material Design 3）与本地 CPU 语音转写（SenseVoice Small INT8 / sherpa-onnx）的统一项目。无需 Node/npm、无需构建、不访问 CDN、不依赖外网服务。

---

## 目录结构

```
.
├── web/                        # 静态前端（HTTP 服务根目录）
│   ├── index.html              # 页面骨架与精简后的 import map
│   ├── styles.css              # MD3 主题令牌与双栏布局
│   ├── app.js                  # 交互逻辑（精听、挖空、查词、音频/题目导入、本地 ASR 控制）
│   ├── icons/sprite.svg        # 精简后的 Lucide 矢量图标 sprite（仅保留在用图标）
│   ├── vendor/                 # 本地 ESM 依赖（仅保留实际 import 闭包）
│   ├── audio/                  # 听力音频文件
│   └── data/
│       ├── lesson.js           # 课程数据（window.LESSON_DATA）
│       ├── questions.example.txt / .json  # 题目导入格式示例
│       └── transcript/         # ASR 生成的 SRT 字幕源
├── asr/                        # 本地 SenseVoice Small INT8 语音转写模块
│   ├── transcribe.py           # CLI 转写脚本与核心库（VAD / 固定分段）
│   ├── worker.py               # 供前端调用的可暂停/取消子进程 worker
│   ├── download_model.py       # 跨平台下载 SenseVoice Small INT8 模型与可选 Silero VAD
│   └── models/                 # ONNX 模型目录（model.int8.onnx + tokens.txt，按需下载不入库）
├── tools/
│   ├── serve.py                # 支持 HTTP Range 的静态服务 + 本地 ASR 任务 API
│   ├── build_lesson.py         # 将 SRT / JSONL 转成 web/data/lesson.js
│   └── vendor.py               # 更新并自动裁剪离线 Material Web 与 Lucide 资源
├── tests/
│   └── test_regressions.py     # 无模型回归测试（ASR 逻辑、HTTP Range、前端资源完整性）
├── requirements.txt            # Python 依赖（sherpa-onnx, soundfile, numpy）
├── start.cmd / stop.cmd        # Windows 启停脚本（start.cmd --mock-asr 可进无模型模拟模式）
└── README.md
```

---

## 快速开始

### 1. 启动听力讲评页面

- **Windows**：双击 `start.cmd` 自动启动本地服务并打开浏览器；双击 `stop.cmd` 停止服务。
  - 无 ASR 模型的交互测试：`start.cmd --mock-asr`
- **Linux / macOS / 命令行**：
  ```sh
  python3 tools/serve.py 8765
  # 无模型测试模式：
  python3 tools/serve.py 8765 --mock-asr
  ```
  浏览器打开 <http://127.0.0.1:8765/>。

> 不能直接以 `file://` 打开 `web/index.html`（ES module + import map 会被浏览器拦截），也不要用 `python -m http.server`（缺少 HTTP Range 支持，长音频无法正确拖动和单句定位）。

### 2. 配置本地 ASR 环境（按需）

仅在需要离线语音转写时安装：

```sh
python3 -m venv .venv
# Windows: .\.venv\Scripts\pip install -r requirements.txt
# Linux:   ./.venv/bin/pip install -r requirements.txt
```

下载 SenseVoice Small INT8 ONNX 模型（约 228 MB）到 `asr/models/`：

```sh
python3 asr/download_model.py                  # 默认从 ModelScope 下载
python3 asr/download_model.py --source mirror  # 或走 hf-mirror 镜像
python3 asr/download_model.py --source hf      # 或直接从 Hugging Face 下载
```

模型文件为 `asr/models/model.int8.onnx` 与 `asr/models/tokens.txt`（附带可选的 `silero_vad.onnx`）。

---

## 核心功能

### 听力讲评前端

| 功能 | 操作 |
| --- | --- |
| 分段与播放 | 顶部 Tab / `PgUp` / `PgDn` 切段；`空格` 播放/暂停；0.5×–2× 倍速；支持音频时间窗口 |
| 单句精听 | 点击原文句子从该句开头播放，句末自动暂停 |
| 挖空与语音标注 | 点击 `•••` 逐空揭示，`A` 全出，`H` 重置；支持连读/同化/失爆/弱读标注 |
| 查词与定位 | 双击单词 / 划选短语查本地词典与原文出现位置；题目右上角按钮定位答案句 |
| 导入音频 | 浏览器本地 Web Audio 解码与静音自动分段，支持直接在界面启动本地 ASR 转录（暂停/继续/取消/应用） |
| 导入题目 | 支持粘贴或导入 TXT / JSON（示例见 `web/data/questions.example.*`），题号自动映射段落 |

### 命令行转写与生成课程数据

```sh
# 1) 使用 SenseVoice Small INT8 转写音频并生成 SRT（默认 2 线程、开启标点/ITN、30 秒分段、自动识别语言）
python3 asr/transcribe.py "听力.mp3" --srt --txt --output-dir web/data/transcript

# 常用选项：指定语言 --language en（zh/en/yue/ja/ko/auto，含中文报幕建议保持默认自动），关闭标点与数字规范化 --no-itn

# 2) 从 SRT / JSONL 生成 web/data/lesson.js（自动剔除考试说明、按题号分组、去重两遍录音并生成挖空）
python3 tools/build_lesson.py --audio "听力.mp3"
```

---

## 维护与测试

```sh
# 运行回归测试（无需 ONNX 模型，仅需 numpy）
python3 -m unittest discover -s tests -v

# 如需更新离线前端依赖并自动裁剪未用文件
python3 tools/vendor.py
```

---

## 许可

- 前端图标：Lucide（MIT）；界面组件：Material Web Components / Lit（Apache-2.0 / BSD-3-Clause）
- 本地 ASR：SenseVoice（FunAudioLLM / Apache-2.0）与 sherpa-onnx（Apache-2.0）
