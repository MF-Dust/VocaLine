#!/usr/bin/env python3
"""Qwen3-ASR 本地语音转写（sherpa-onnx / ONNX Runtime，CPU 即可）。

示例:
    python transcribe.py 录音.wav
    python transcribe.py 录音.mp3 --language Chinese --hotwords "OpenCode,通义千问"
    python transcribe.py 某个文件夹 --srt --txt
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

ROOT = Path(__file__).resolve().parent
VAD_WINDOW_SIZE = 512
AUDIO_EXTS = {
    ".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac",
    ".wma", ".aiff", ".aif", ".mp4", ".webm", ".mkv",
}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def build_recognizer(args: argparse.Namespace) -> sherpa_onnx.OfflineRecognizer:
    model_dir = Path(args.model_dir)
    tokenizer_dir = Path(args.tokenizer)
    required = {
        "conv_frontend.onnx": model_dir / "conv_frontend.onnx",
        "encoder.int8.onnx": model_dir / "encoder.int8.onnx",
        "decoder.int8.onnx": model_dir / "decoder.int8.onnx",
        "tokenizer/vocab.json": tokenizer_dir / "vocab.json",
        "tokenizer/merges.txt": tokenizer_dir / "merges.txt",
    }
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        log("缺少模型文件:")
        for p in missing:
            log(f"  - {p}")
        log("请先运行 asr/download_model.ps1 下载模型。")
        sys.exit(2)

    log("正在加载 Qwen3-ASR 模型…")
    t0 = time.time()
    recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(required["conv_frontend.onnx"]),
        encoder=str(required["encoder.int8.onnx"]),
        decoder=str(required["decoder.int8.onnx"]),
        tokenizer=str(tokenizer_dir),
        num_threads=args.threads,
        hotwords=args.hotwords,
        max_total_len=args.max_total_len,
        max_new_tokens=args.max_new_tokens,
        provider=args.provider,
        debug=args.debug,
    )
    log(f"模型加载完成，用时 {time.time() - t0:.1f}s")
    return recognizer


def build_vad(path: Path, threads: int, args: argparse.Namespace):
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(path)
    config.silero_vad.threshold = args.vad_threshold
    config.silero_vad.min_silence_duration = 0.5
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = args.vad_max_speech
    config.silero_vad.window_size = VAD_WINDOW_SIZE
    config.sample_rate = 16000
    config.num_threads = threads
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)


# --------------------------------------------------------------------------- #
# 音频
# --------------------------------------------------------------------------- #
def _read_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"无法解码 {path.name}。请安装 ffmpeg 并加入 PATH，或先转换成 wav/mp3/flac。"
        )
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(wav),
        ]
        subprocess.run(cmd, check=True)
        audio, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
    return audio, sample_rate


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    try:
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        audio, sample_rate = _read_with_ffmpeg(path)

    audio = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"{path.name} 中没有音频数据")
    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:  # 有些文件是整数幅度，做个归一化
        audio /= peak
    return audio, sample_rate


def resample_linear(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return audio
    duration = audio.shape[0] / src
    n = max(1, int(round(duration * dst)))
    x_old = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
    x_new = np.linspace(0.0, duration, num=n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def split_with_vad(vad, audio: np.ndarray, sample_rate: int):
    """返回 [(start_s, end_s, samples_16k), ...]。"""
    audio16 = resample_linear(audio, sample_rate, 16000)
    window = VAD_WINDOW_SIZE
    vad.reset()
    segments = []

    def drain():
        while not vad.empty():
            seg = vad.front
            start_sample = max(0, int(seg.start))
            end_sample = min(start_sample + len(seg.samples), len(audio16))
            if end_sample > start_sample:
                samples = audio16[start_sample:end_sample]
                segments.append((start_sample / 16000.0, end_sample / 16000.0, samples))
            vad.pop()

    # 及时取出分段，避免长录音的待处理队列持续增长。
    for i in range(0, audio16.shape[0], window):
        chunk = audio16[i:i + window]
        if chunk.shape[0] < window:
            chunk = np.pad(chunk, (0, window - chunk.shape[0]))
        vad.accept_waveform(chunk)
        drain()
    vad.flush()
    drain()
    return segments


def prepare_segments(vad, audio: np.ndarray, sample_rate: int, args):
    """CLI 和网页共用分段策略；非 VAD 分段保持原采样率。"""
    duration = len(audio) / sample_rate
    enabled = not args.no_vad and args.vad != "never"
    requested = enabled and (args.vad == "always" or duration >= args.vad_min_duration)
    if requested and vad is not None:
        return split_with_vad(vad, audio, sample_rate), True
    if requested:
        # shortcut: 无 VAD 时固定切段可能切开单词；安装 VAD 模型后按语音停顿切段。
        step = max(1, int(args.vad_max_speech * sample_rate))
        return [
            (i / sample_rate, min(i + step, len(audio)) / sample_rate, audio[i:i + step])
            for i in range(0, len(audio), step)
        ], False
    return [(0.0, duration, audio)], False


# --------------------------------------------------------------------------- #
# 转写
# --------------------------------------------------------------------------- #
def decode(recognizer, audio: np.ndarray, sample_rate: int, language: str) -> dict:
    stream = recognizer.create_stream()
    if language:
        stream.set_option("language", language)
    stream.accept_waveform(sample_rate, audio)
    recognizer.decode_stream(stream)
    result = stream.result
    return {
        "text": result.text.strip(),
        "lang": getattr(result, "lang", ""),
    }


def transcribe_file(recognizer, vad, path: Path, args) -> dict:
    audio, sample_rate = load_audio(path)
    duration = audio.shape[0] / sample_rate
    t0 = time.time()

    pieces, use_vad = prepare_segments(vad, audio, sample_rate, args)
    segments = []
    for start, end, samples in pieces:
        r = decode(recognizer, samples, 16000 if use_vad else sample_rate, args.language)
        if r["text"]:
            segments.append({"start": start, "end": end, **r})
    text = "\n".join(s["text"] for s in segments)
    lang = next((s["lang"] for s in segments if s["lang"]), "")

    elapsed = time.time() - t0
    return {
        "file": str(path),
        "duration": round(duration, 3),
        "elapsed": round(elapsed, 3),
        "rtf": round(elapsed / duration, 3) if duration else 0.0,
        "language": lang,
        "text": text,
        "segments": segments,
        "vad": use_vad,
    }


def fmt_ts(seconds: float, sep: str = ".") -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def write_srt(result: dict, out: Path) -> None:
    lines = []
    for i, seg in enumerate(result["segments"], 1):
        lines.append(str(i))
        lines.append(f"{fmt_ts(seg['start'], ',')} --> {fmt_ts(seg['end'], ',')}")
        lines.append(seg["text"])
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def collect_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(
                sorted(
                    q for q in p.rglob("*")
                    if q.is_file() and q.suffix.lower() in AUDIO_EXTS
                )
            )
        elif p.is_file():
            files.append(p)
        else:
            log(f"[跳过] 找不到: {p}")
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen3-ASR 本地语音转写（sherpa-onnx，CPU）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("inputs", nargs="+", help="音频文件或目录（目录会递归查找）")
    parser.add_argument("--model-dir", default=str(ROOT / "models"), help="ONNX 模型目录")
    parser.add_argument("--tokenizer", default=str(ROOT / "tokenizer"), help="tokenizer 目录")
    parser.add_argument("--threads", type=int, default=min(2, os.cpu_count() or 2),
                        help="CPU 线程数；长音频 2 线程通常最快，短音频可用 4")
    parser.add_argument("--language", default="", help="强制语言，如 Chinese / English；默认自动识别")
    parser.add_argument("--hotwords", default="", help="热词，英文逗号分隔，如: OpenCode,通义千问")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="每段最多生成 token 数")
    parser.add_argument("--max-total-len", type=int, default=768,
                        help="KV cache 最大长度；30 秒英文段建议 >= 768，避免长句被截断")
    parser.add_argument("--provider", default="cpu", choices=["cpu", "cuda"], help="执行后端")
    parser.add_argument("--debug", action="store_true", help="打印模型加载调试信息")

    parser.add_argument("--vad", choices=["auto", "always", "never"], default="auto",
                        help="auto: 长音频自动分段；always: 总是分段；never: 不分段")
    parser.add_argument("--vad-model", default=str(ROOT / "models" / "silero_vad.onnx"))
    parser.add_argument("--vad-min-duration", type=float, default=30.0,
                        help="音频超过该秒数才使用 VAD（--vad auto 时）")
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--vad-max-speech", type=float, default=30.0,
                        help="VAD 单段最长秒数；英语长句多，30 秒比 20 秒更完整")
    parser.add_argument("--no-vad", action="store_true", help="等价于 --vad never")

    parser.add_argument("--json", action="store_true", help="输出 JSON（每行一个文件）")
    parser.add_argument("--txt", action="store_true", help="在音频旁生成同名 .txt")
    parser.add_argument("--srt", action="store_true", help="在音频旁生成同名 .srt 字幕")
    parser.add_argument("--output-dir", default="", help="配合 --txt/--srt，指定输出目录")
    args = parser.parse_args(argv)
    for name in ("threads", "max_new_tokens", "max_total_len", "vad_min_duration", "vad_max_speech"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须是有限正数")
    if not 0 < args.vad_threshold < 1:
        parser.error("--vad-threshold 必须在 0 和 1 之间")
    if args.max_new_tokens > args.max_total_len:
        parser.error("--max-new-tokens 不能大于 --max-total-len")
    return args


def main() -> None:
    args = parse_args()
    files = collect_inputs(args.inputs)
    if not files:
        log("没有找到可处理的音频文件。")
        sys.exit(1)

    recognizer = build_recognizer(args)

    vad = None
    if args.vad != "never" and not args.no_vad:
        vad_path = Path(args.vad_model)
        if vad_path.is_file():
            vad = build_vad(vad_path, args.threads, args)
        else:
            log(f"[提示] 未找到 VAD 模型 {vad_path}，长音频将按 {args.vad_max_speech:g} 秒固定分段。")

    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    for idx, path in enumerate(files, 1):
        if not args.json:
            log(f"[{idx}/{len(files)}] {path}")
        try:
            result = transcribe_file(recognizer, vad, path, args)
        except Exception as exc:  # noqa: BLE001
            log(f"  失败: {exc}")
            failed = True
            continue

        if args.json:
            print(json.dumps(result, ensure_ascii=False))
        else:
            print(result["text"])

        if args.txt or args.srt:
            base = (out_dir or path.parent) / path.stem
            base.parent.mkdir(parents=True, exist_ok=True)
            if args.txt:
                Path(f"{base}.txt").write_text(result["text"] + "\n", encoding="utf-8")
            if args.srt:
                write_srt(result, Path(f"{base}.srt"))

        if not args.json:
            log(
                f"  时长 {result['duration']:.1f}s，耗时 {result['elapsed']:.1f}s，"
                f"RTF {result['rtf']:.2f}，语言 {result['language'] or 'auto'}"
                + ("，已用 VAD 分段" if result["vad"] else "")
            )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
