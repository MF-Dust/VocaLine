"""Local static server with HTTP Range support and a tiny ASR job API.

Python's built-in http.server does not implement Range requests, which
prevents <audio> from seeking into a long mp3. This subclass adds
single-range support and exposes ASR job control endpoints used by the UI.

Run:
    python tools/serve.py [port] [--mock-asr]

--mock-asr simulates transcription progress and never runs the real model;
use it for UI testing. The default mode runs the real local SenseVoice worker.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
JOBS_DIR = WEB_DIR / "data" / "asr_jobs"
WORKER = ROOT / "asr" / "worker.py"
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
JOB_ID_RE = re.compile(r"^[0-9a-f]{1,32}$")
MOCK_ASR = "--mock-asr" in sys.argv
PROCESSES: dict[str, subprocess.Popen] = {}
LOCK = threading.Lock()

STATUS_INIT = {
    "state": "queued", "progress": 0.0, "segments": 0,
    "total": 0, "text": "", "message": "已排队",
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: dict | None = None) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(default or {})


def job_paths(job_id: str) -> dict[str, Path] | None:
    if not JOB_ID_RE.fullmatch(job_id):
        return None
    base = JOBS_DIR / job_id
    return {
        "dir": base,
        "audio": base / "input.mp3",
        "control": base / "control.json",
        "status": base / "status.json",
        "result": base / "result.json",
    }


def mock_worker(job_id: str, paths: dict[str, Path]) -> None:
    status = dict(STATUS_INIT, state="running", total=12, message="模拟转录中")
    write_json(paths["status"], status)
    text = ""
    for i in range(1, status["total"] + 1):
        control = read_json(paths["control"])
        if control.get("cancel"):
            status.update(state="cancelled", message="已取消")
            write_json(paths["status"], status)
            return
        while read_json(paths["control"]).get("pause"):
            if read_json(paths["control"]).get("cancel"):
                status.update(state="cancelled", message="已取消")
                write_json(paths["status"], status)
                return
            if status["state"] != "paused":
                status.update(state="paused", message="已暂停")
                write_json(paths["status"], status)
            time.sleep(0.2)
        if status["state"] == "paused":
            status.update(state="running", message="模拟转录中")
        text += f"[mock] segment {i}: this is a simulated transcript line.\n"
        status.update(progress=i / status["total"], segments=i, text=text)
        write_json(paths["status"], status)
        time.sleep(0.35)
    status.update(state="done", progress=1.0, message="转录完成")
    write_json(paths["status"], status)
    write_json(paths["result"], {
        "file": paths["audio"].name,
        "duration": 120.0,
        "segments": [
            {"start": round(i * 5.0, 3), "end": round(i * 5.0 + 4.5, 3),
             "text": f"Mock transcript sentence number {i}.", "lang": ""}
            for i in range(1, 13)
        ],
    })


def start_real_worker(job_id: str, paths: dict[str, Path]) -> None:
    venv = ROOT / ".venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        python = Path(sys.executable)
    if not WORKER.exists():
        status = dict(STATUS_INIT, state="error", message="未找到本地 ASR 环境")
        write_json(paths["status"], status)
        return
    log = paths["dir"] / "worker.log"
    with log.open("wb") as log_file:
        process = subprocess.Popen(
            [str(python), str(WORKER), str(paths["dir"])],
            stdout=log_file, stderr=subprocess.STDOUT, cwd=str(ROOT),
        )
    with LOCK:
        PROCESSES[job_id] = process
    threading.Thread(target=wait_worker, args=(job_id, paths, process), daemon=True).start()


def wait_worker(job_id: str, paths: dict[str, Path], process: subprocess.Popen) -> None:
    code = process.wait()
    with LOCK:
        PROCESSES.pop(job_id, None)
    status = read_json(paths["status"], dict(STATUS_INIT))
    if paths["result"].exists():
        status.update(state="done", progress=1.0, message="转录完成")
    elif status.get("state") not in ("cancelled", "error"):
        status.update(state="error", message=f"转录进程退出（{code}）")
    write_json(paths["status"], status)


class RangeHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def send_head(self):
        self._range_remaining = None
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return super().send_head()

        header = self.headers.get("Range")
        match = RANGE_RE.fullmatch(header.strip()) if header else None
        if not match:
            return super().send_head()

        size = os.path.getsize(path)
        left, right = match.groups()
        if not left and not right:
            return super().send_head()
        if left:
            start = int(left)
            end = int(right) if right else size - 1
        else:
            start = max(0, size - int(right))
            end = size - 1
        if start >= size or end < start:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None

        end = min(end, size - 1)
        source = open(path, "rb")
        source.seek(start)
        self._range_remaining = end - start + 1

        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self._range_remaining))
        self.end_headers()
        return source

    def copyfile(self, source, outputfile):
        remaining = self._range_remaining
        if remaining is None:
            return super().copyfile(source, outputfile)
        while remaining:
            chunk = source.read(min(64 * 1024, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)

    # ---------- small JSON API ----------
    def json_reply(self, value: dict, code: int = 200) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/asr/status":
            job_id = (query.get("job") or [""])[0]
            paths = job_paths(job_id)
            if not paths or not paths["status"].exists():
                self.json_reply({"error": "unknown job"}, 404)
                return
            self.json_reply(read_json(paths["status"], dict(STATUS_INIT)))
            return
        if parsed.path == "/api/asr/result":
            job_id = (query.get("job") or [""])[0]
            paths = job_paths(job_id)
            if not paths or not paths["result"].exists():
                self.json_reply({"error": "result not ready"}, 404)
                return
            self.json_reply(read_json(paths["result"]))
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/asr/start":
            job_id = uuid.uuid4().hex[:12]
            paths = job_paths(job_id)
            paths["dir"].mkdir(parents=True, exist_ok=True)
            length = int(self.headers.get("Content-Length") or 0)
            paths["audio"].write_bytes(self.rfile.read(length))
            write_json(paths["control"], {"pause": False, "cancel": False})
            write_json(paths["status"], dict(STATUS_INIT))
            if MOCK_ASR:
                threading.Thread(target=mock_worker, args=(job_id, paths), daemon=True).start()
            else:
                start_real_worker(job_id, paths)
            self.json_reply({"job": job_id, "mock": MOCK_ASR})
            return

        if parsed.path == "/api/asr/control":
            job_id = (query.get("job") or [""])[0]
            action = (query.get("action") or [""])[0]
            paths = job_paths(job_id)
            if not paths or not paths["control"].exists():
                self.json_reply({"error": "unknown job"}, 404)
                return
            control = read_json(paths["control"])
            status = read_json(paths["status"], dict(STATUS_INIT))
            if action == "pause":
                control["pause"] = True
                status.update(state="paused", message="已暂停")
            elif action == "resume":
                control["pause"] = False
                status.update(state="running", message="转录中")
            elif action == "cancel":
                control["cancel"] = True
                status.update(state="cancelled", message="已取消")
                with LOCK:
                    process = PROCESSES.get(job_id)
                if process and process.poll() is None:
                    process.terminate()
            else:
                self.json_reply({"error": "unknown action"}, 400)
                return
            write_json(paths["control"], control)
            write_json(paths["status"], status)
            self.json_reply({"ok": True, "action": action})
            return

        self.json_reply({"error": "not found"}, 404)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    port = int(args[0]) if args else 8765
    handler = partial(RangeHandler, directory=str(WEB_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    mode = "MOCK ASR (no model)" if MOCK_ASR else "real ASR"
    print(f"Serving {WEB_DIR} at http://127.0.0.1:{port}/ (Range + ASR API, {mode})")
    server.serve_forever()


if __name__ == "__main__":
    main()
