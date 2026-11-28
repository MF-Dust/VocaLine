"""Local transcription worker used by tools/serve.py.

Runs Qwen3-ASR segment by segment so the UI can pause (between segments)
or cancel (process termination) a job. It never plays audio.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ASR_DIR = Path(__file__).resolve().parent
if str(ASR_DIR) not in sys.path:
    sys.path.insert(0, str(ASR_DIR))

import transcribe as asr  # noqa: E402

JOB = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
AUDIO = JOB / "input.mp3"
CONTROL = JOB / "control.json"
STATUS = JOB / "status.json"
RESULT = JOB / "result.json"


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: dict | None = None) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(default or {})


def status(**values) -> dict:
    current = read_json(STATUS, {"state": "running", "progress": 0.0,
                                 "segments": 0, "total": 0, "text": "", "message": ""})
    current.update(values)
    write_json(STATUS, current)
    return current


def wait_while_paused() -> bool:
    """Return True when cancelled, False when allowed to continue."""
    while True:
        control = read_json(CONTROL)
        if control.get("cancel"):
            return True
        if not control.get("pause"):
            if read_json(STATUS).get("state") == "paused":
                status(state="running", message="转录中")
            return False
        if read_json(STATUS).get("state") != "paused":
            status(state="paused", message="已暂停")
        time.sleep(0.25)


def main() -> None:
    status(state="running", message="正在加载音频", progress=0.0)
    args = asr.parse_args([str(AUDIO)])
    audio, sample_rate = asr.load_audio(AUDIO)
    duration = audio.shape[0] / sample_rate

    vad = None
    if (not args.no_vad and args.vad != "never"
            and (args.vad == "always" or duration >= args.vad_min_duration)
            and Path(args.vad_model).is_file()):
        vad = asr.build_vad(Path(args.vad_model), args.threads, args)
    pieces, use_vad = asr.prepare_segments(vad, audio, sample_rate, args)
    if wait_while_paused():
        status(state="cancelled", message="已取消")
        return

    status(total=len(pieces), message="正在加载模型")
    recognizer = asr.build_recognizer(args)

    segments: list[dict] = []
    text_lines: list[str] = []
    for index, (start, end, samples) in enumerate(pieces):
        if wait_while_paused():
            status(state="cancelled", message="已取消")
            return
        result = asr.decode(recognizer, samples, 16000 if use_vad else sample_rate, args.language)
        if result["text"]:
            segments.append({"start": round(start, 3), "end": round(end, 3), **result})
            text_lines.append(result["text"])
        status(
            state="running",
            progress=round((index + 1) / max(1, len(pieces)), 4),
            segments=len(segments),
            text="\n".join(text_lines),
            message=f"转录中 {index + 1}/{len(pieces)}",
        )

    write_json(RESULT, {
        "file": AUDIO.name,
        "duration": round(duration, 3),
        "language": next((s["lang"] for s in segments if s.get("lang")), ""),
        "text": "\n".join(text_lines),
        "segments": segments,
        "vad": use_vad,
    })
    status(state="done", progress=1.0, message="转录完成")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        status(state="error", message=f"转录失败：{exc}")
        raise
