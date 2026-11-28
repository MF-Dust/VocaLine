"""Turn ASR SRT/JSONL into web/data/lesson.js (with real audio + timestamps).

This is a post-processing helper for `asr/transcribe.py --srt` / `--json`.
It does NOT run ASR; it only reads the finished result.

Run after transcription:
    python tools/build_lesson.py

Options:
    --audio PATH   source audio; defaults to the file path recorded by ASR
    --no-copy      do not copy the audio into web/audio/
    --json         also write web/data/lesson.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
from difflib import SequenceMatcher

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
DATA = WEB_DIR / "data"
AUDIO = WEB_DIR / "audio"
RESULT = DATA / "asr_result.jsonl"

SENT_SPLIT = re.compile(r"(?<=[.!?。！？])\s+(?=[A-Z\u4e00-\u9fff])")
UNSAFE_NAME = re.compile(r'[<>:"/\\|?*#%]')

# Function words are poor cloze items; content words make better blanks.
BLANK_STOP = set((
    "about after again against almost already also always another because been before being below between "
    "could every first from have here into just like might more most much must never next only other over "
    "really right same should since some still sure than that their them then there these they this those "
    "through under until very well were what when where which while with would your ours yours their there "
    "am are was were is be been being do does did done have has had having will shall can may might must "
    "i me my we us our you your he him his she her it its they them their a an the and or but if so as at "
    "by for in of on to up out off no not yes one two three ten now today here there over again once "
    "said says say went go going come came get got make made take took know knew think thought want wanted "
    "hello okay well yes yeah oh hey good great nice glad sorry thanks thank please"
).split())
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")


def parse_srt_time(value: str) -> float:
    h, m, rest = value.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def read_srt(path: pathlib.Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    segments = []
    for block in re.split(r"\r?\n\r?\n", text.strip()):
        lines = [line for line in block.splitlines() if line.strip()]
        if len(lines) < 2 or "-->" not in lines[1]:
            continue
        left, right = lines[1].split("-->", 1)
        body = " ".join(line.strip() for line in lines[2:])
        if not body:
            continue
        segments.append({
            "start": round(parse_srt_time(left.strip()), 3),
            "end": round(parse_srt_time(right.strip()), 3),
            "text": body,
        })
    if not segments:
        raise SystemExit(f"No cues found in {path}")
    return {
        "file": str(path),
        "duration": segments[-1]["end"],
        "segments": segments,
        "text": "\n".join(s["text"] for s in segments),
    }


def read_result(path: pathlib.Path) -> dict:
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    srt_dir = DATA / "transcript"
    srts = sorted(srt_dir.glob("*.srt")) if srt_dir.exists() else []
    if srts:
        print(f"using SRT instead: {srts[0].name}")
        return read_srt(srts[0])
    raise SystemExit(f"No usable ASR result found in {path} or {srt_dir}")


def split_sentences(text: str, start: float, end: float) -> list[dict]:
    text = " ".join(text.split())
    if not text:
        return []
    parts = [p.strip() for p in SENT_SPLIT.split(text) if p.strip()]
    if len(parts) <= 1:
        return [{"text": text, "start": round(start, 3), "end": round(end, 3)}]

    weights = [max(1, len(p)) for p in parts]
    total = sum(weights)
    span = max(0.0, end - start)
    out = []
    cursor = start
    for i, (part, weight) in enumerate(zip(parts, weights)):
        seg_end = end if i == len(parts) - 1 else cursor + span * weight / total
        out.append({
            "text": part,
            "start": round(cursor, 3),
            "end": round(seg_end, 3),
        })
        cursor = seg_end
    return out


CUE_RE = re.compile(r"回答第")
CN_NUM_RE = re.compile(r"[一二三四五六七八九十]+")
CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def cn_to_int(value: str) -> int:
    if value == "十":
        return 10
    if "十" in value:
        left, _, right = value.partition("十")
        return (CN_DIGITS.get(left, 1) if left else 1) * 10 + (CN_DIGITS.get(right, 0) if right else 0)
    return CN_DIGITS.get(value, 0)


def question_label(cue_text: str) -> tuple[str, str]:
    nums = [cn_to_int(x) for x in CN_NUM_RE.findall(cue_text)]
    nums = [n for n in nums if n > 0]
    if not nums:
        return "Listening", "听力原文"
    first, last = nums[0], nums[-1]
    if last > first:
        return f"Q{first}–{last}", f"第 {first}–{last} 题"
    return f"Q{first}", f"第 {first} 题"


def dedupe_recording(segments: list[dict]) -> list[dict]:
    """Each recording is played twice; keep only the first copy's text."""
    if len(segments) < 2:
        return segments

    def norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.lower())

    best_index, best_score = 0, 0.0
    for i in range(1, len(segments)):
        first = norm("".join(seg.get("text", "") for seg in segments[:i]))
        second = norm("".join(seg.get("text", "") for seg in segments[i:]))
        if not first or not second:
            continue
        score = SequenceMatcher(None, first, second).ratio()
        if score > best_score:
            best_score, best_index = score, i
    if best_index and best_score >= 0.62:
        return segments[:best_index]
    return segments


def auto_blanks(text: str) -> list[str]:
    """Pick a few content words per sentence as cloze items."""
    words = WORD_RE.findall(text)
    if not words:
        return []
    candidates = []
    seen = set()
    for word in words:
        key = word.lower().replace("’", "'").strip("'-")
        if len(key) < 4 or key in BLANK_STOP or key in seen:
            continue
        seen.add(key)
        candidates.append(word)
    if not candidates:
        return []
    limit = 2 if len(words) >= 9 else 1
    return sorted(candidates, key=lambda w: -len(w.replace("'", "")))[:limit]


def build_question_groups(segments: list[dict]) -> list[dict]:
    """Only text after a '回答第X小题' cue is real listening material.

    Everything before the first cue (exam instructions, trial sound) and
    Chinese prompts between the cue and the recording are not questions.
    """
    cues = [i for i, seg in enumerate(segments) if CUE_RE.search(seg.get("text", ""))]
    groups = []
    for gi, index in enumerate(cues):
        stop = cues[gi + 1] if gi + 1 < len(cues) else len(segments)
        kept = []
        for seg in segments[index + 1:stop]:
            text = " ".join(seg.get("text", "").split())
            if not text or re.search(r"[\u4e00-\u9fff]", text):
                continue
            kept.append({**seg, "text": text})
        if kept:
            title, cn_title = question_label(segments[index].get("text", ""))
            groups.append({"title": title, "cnTitle": cn_title, "segments": kept})
    return groups


def load_existing_dict(path: pathlib.Path) -> dict:
    if not path.is_file():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        body = raw.split("window.LESSON_DATA = ", 1)[1].strip().rstrip(";")
        data = json.loads(body)
        return data.get("dict") if isinstance(data.get("dict"), dict) else {}
    except (IndexError, ValueError, OSError):
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default="", help="source audio path (default: from ASR result)")
    parser.add_argument("--no-copy", action="store_true")
    parser.add_argument("--json", action="store_true", help="also write web/data/lesson.json")
    args = parser.parse_args()

    result = read_result(RESULT)
    segments = result.get("segments") or []
    if not segments:
        raise SystemExit("ASR result contains no segments")

    # Title / audio name come from the actual audio, never hardcoded.
    audio_arg = args.audio or str(result.get("file") or "")
    source_audio = pathlib.Path(audio_arg)
    stem = UNSAFE_NAME.sub("_", source_audio.stem) or "listening"
    target_audio = AUDIO / f"{stem}{source_audio.suffix.lower() or '.mp3'}"
    audio_ref = f"audio/{target_audio.name}"
    lesson_title = source_audio.stem or "听力材料"

    if not args.no_copy and source_audio.exists():
        AUDIO.mkdir(parents=True, exist_ok=True)
        if not target_audio.exists():
            print(f"copying audio -> {target_audio.relative_to(ROOT)}")
            shutil.copy2(source_audio, target_audio)

    groups = build_question_groups(segments)
    if not groups:
        raise SystemExit("No question cues found in the ASR result")

    sections = []
    for gi, group in enumerate(groups, 1):
        all_segments = group["segments"]
        unique_segments = dedupe_recording(all_segments)
        sentences = []
        for seg in unique_segments:
            sentences.extend(split_sentences(
                seg.get("text", ""), float(seg.get("start", 0)), float(seg.get("end", 0))
            ))
        if not sentences:
            continue
        for si, sent in enumerate(sentences, 1):
            sent.update({
                "id": f"s{gi}_{si}",
                "speaker": "",
                "blanks": auto_blanks(sent["text"]),
                "links": [],
                "weak": [],
            })
        # Keep the audio window over both plays of the recording (as in the
        # real exam), while the displayed transcript shows only one copy.
        sec_start = round(min(s["start"] for s in all_segments), 3)
        sec_end = round(max(s["end"] for s in all_segments), 3)
        sections.append({
            "id": gi,
            "title": group["title"],
            "cnTitle": group["cnTitle"],
            "audio": audio_ref,
            "start": sec_start,
            "end": sec_end,
            "duration": round(sec_end - sec_start, 3),
            "sentences": sentences,
        })
        print(f"{group['title']}: {len(sentences)} sentences, {sec_end - sec_start:.1f}s")

    lesson_js = DATA / "lesson.js"
    total_duration = max((sec["end"] for sec in sections), default=0)
    lesson = {
        "meta": {
            "title": lesson_title,
            "subtitle": f"实际转录 · {len(sections)} 题 · {int(total_duration // 60)} 分钟",
            "showTranscript": True,
        },
        "sections": sections,
        "questions": [],
        "dict": load_existing_dict(lesson_js),
    }

    payload = json.dumps(lesson, ensure_ascii=False, indent=2)
    lesson_js.write_text(
        "/* Generated by tools/build_lesson.py — from actual transcription. */\n"
        "window.LESSON_DATA = " + payload + ";\n",
        encoding="utf-8",
    )
    if args.json:
        (DATA / "lesson.json").write_text(payload + "\n", encoding="utf-8")
    total = sum(len(s["sentences"]) for s in sections)
    print(f"web/data/lesson.js: {len(sections)} sections, {total} sentences, {len(payload):,} chars")


if __name__ == "__main__":
    main()
