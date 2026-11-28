#!/usr/bin/env python3
"""Download SenseVoice Small INT8 ONNX model files (and optional Silero VAD).

Usage:
    python asr/download_model.py                     # default: ModelScope
    python asr/download_model.py --source mirror     # hf-mirror.com
    python asr/download_model.py --source hf         # huggingface.co
    python asr/download_model.py --repo owner/name   # custom repo for selected source
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
MODELS = ROOT / "models"

DEFAULT_REPOS = {
    "modelscope": "fengge2024/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
    "mirror": "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09",
    "hf": "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09",
}
VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
VAD_SHA256 = "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"


def base_url(source: str, repo: str | None = None) -> str:
    repo = repo or DEFAULT_REPOS[source]
    if source == "modelscope":
        return f"https://www.modelscope.cn/models/{repo}/resolve/master"
    if source == "mirror":
        return f"https://hf-mirror.com/{repo}/resolve/main"
    if source == "hf":
        return f"https://huggingface.co/{repo}/resolve/main"
    raise ValueError(f"unknown source: {source}")


def download(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "vocaline-downloader"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 // total
                print(f"\r  {dest.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct}%)", end="", flush=True)
    print()
    tmp.replace(dest)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SenseVoice Small INT8 ONNX model")
    parser.add_argument("--source", choices=("modelscope", "mirror", "hf"), default="modelscope",
                        help="modelscope (default), mirror (hf-mirror.com), or hf (huggingface.co)")
    parser.add_argument("--repo", default="", help="override repo id (namespace/name)")
    parser.add_argument("--skip-vad", action="store_true", help="skip optional silero_vad.onnx")
    args = parser.parse_args()

    base = base_url(args.source, args.repo or None)
    for name in ("model.int8.onnx", "tokens.txt"):
        dest = MODELS / name
        if dest.is_file():
            print(f"skip  {dest.relative_to(ROOT.parent)}")
            continue
        print(f"fetch {name} ({args.source})")
        download(f"{base}/{name}", dest)

    vad_dest = MODELS / "silero_vad.onnx"
    if not args.skip_vad and not vad_dest.is_file():
        print("fetch silero_vad.onnx (optional)")
        try:
            download(VAD_URL, vad_dest)
            if sha256(vad_dest) != VAD_SHA256:
                print("warning: silero_vad.onnx hash mismatch, removing", file=sys.stderr)
                vad_dest.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            print(f"warning: silero_vad.onnx download failed ({exc}), ignored", file=sys.stderr)
            vad_dest.unlink(missing_ok=True)

    print("\nDone. Model files:")
    for p in sorted(MODELS.iterdir()):
        if p.name != ".gitkeep":
            print(f"  {p.name}  ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
