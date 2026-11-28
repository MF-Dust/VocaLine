"""Run: python -m unittest discover -s tests -v

Model-free regression tests. Only numpy is required; ONNX and soundfile are
stubbed at import time, not used to claim recognition accuracy.
"""
import contextlib
import importlib.util
import io
import json
import re
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with patch.dict(sys.modules, {"sherpa_onnx": types.ModuleType("sherpa_onnx"),
                              "soundfile": types.ModuleType("soundfile")}):
    asr = load_module("transcribe", "asr/transcribe.py")
with patch.dict(sys.modules, {"transcribe": asr}), patch.object(sys, "argv", ["worker", "."]):
    worker = load_module("asr_worker", "asr/worker.py")
server = load_module("serve", "tools/serve.py")
vendor = load_module("vendor", "tools/vendor.py")
downloader = load_module("download_model", "asr/download_model.py")


class TranscriptionTests(unittest.TestCase):
    def args(self, *options):
        return asr.parse_args(["test.wav", *options])

    def test_programmatic_args_and_defaults(self):
        args = self.args()
        self.assertEqual(args.inputs, ["test.wav"])
        self.assertEqual(args.language, "")  # Preserve Chinese exam cues.
        self.assertTrue(args.use_itn)
        self.assertLessEqual(args.threads, 2)

    def test_invalid_parameters(self):
        for options in [("--threads", "0"), ("--vad-max-speech", "nan"),
                        ("--vad-min-duration", "-1"), ("--vad-threshold", "1"),
                        ("--language", "fr")]:
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.args(*options)

    def test_build_sense_voice_recognizer_and_lang_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "model.int8.onnx").write_bytes(b"stub")
            (model_dir / "tokens.txt").write_text("<blk> 0\n", encoding="utf-8")
            fake_factory = types.SimpleNamespace(from_sense_voice=lambda **kw: kw)
            with patch.object(asr.sherpa_onnx, "OfflineRecognizer", fake_factory, create=True), \
                 contextlib.redirect_stderr(io.StringIO()):
                cfg = asr.build_recognizer(self.args("--model-dir", str(model_dir), "--language", "auto", "--no-itn"))
        self.assertEqual(cfg["model"], str(model_dir / "model.int8.onnx"))
        self.assertEqual(cfg["tokens"], str(model_dir / "tokens.txt"))
        self.assertEqual(cfg["language"], "")
        self.assertFalse(cfg["use_itn"])

        class FakeStream:
            result = types.SimpleNamespace(text="  Hello world.  ", lang="<|en|>")
            def accept_waveform(self, sr, samples):
                self.sr = sr

        class FakeRec:
            def create_stream(self):
                return FakeStream()
            def decode_stream(self, stream):
                pass

        out = asr.decode(FakeRec(), np.zeros(160, dtype=np.float32), 16000)
        self.assertEqual(out, {"text": "Hello world.", "lang": "en"})

    def test_download_sources_include_modelscope(self):
        self.assertIn("modelscope.cn/models/", downloader.base_url("modelscope"))
        self.assertIn("hf-mirror.com/", downloader.base_url("mirror"))
        self.assertIn("huggingface.co/", downloader.base_url("hf"))

    def test_missing_vad_bounds_segments_without_losing_samples(self):
        rate = 44100
        audio = np.arange(rate * 65, dtype=np.float32)
        pieces, used = asr.prepare_segments(None, audio, rate, self.args())
        self.assertFalse(used)
        self.assertEqual([(s, e) for s, e, _ in pieces], [(0, 30), (30, 60), (60, 65)])
        np.testing.assert_array_equal(np.concatenate([p[2] for p in pieces]), audio)

    def test_explicit_no_vad_is_respected(self):
        audio = np.zeros(16000 * 40, dtype=np.float32)
        for options in [("--vad", "never"), ("--no-vad",)]:
            pieces, used = asr.prepare_segments(object(), audio, 16000, self.args(*options))
            self.assertFalse(used)
            self.assertEqual(len(pieces), 1)

    def test_cli_decode_uses_actual_sample_rate(self):
        audio = np.zeros(48000 * 35, dtype=np.float32)
        with patch.object(asr, "load_audio", return_value=(audio, 48000)), \
             patch.object(asr, "decode", return_value={"text": "Hello.", "lang": "en"}) as decode:
            result = asr.transcribe_file(object(), None, Path("test.wav"), self.args())
        self.assertEqual([call.args[2] for call in decode.call_args_list], [48000, 48000])
        self.assertEqual(result["segments"][-1]["end"], 35)

    def test_vad_drains_incrementally_and_clamps_padded_tail(self):
        class FakeVad:
            config = types.SimpleNamespace(silero_vad=types.SimpleNamespace(window_size=512))

            def reset(self):
                self.queue = []
                self.offset = 0

            def accept_waveform(self, chunk):
                # Fail if the previous window hasn't been consumed yet.
                assert not self.queue
                self.queue.append(types.SimpleNamespace(start=self.offset, samples=chunk))
                self.offset += len(chunk)

            def empty(self):
                return not self.queue

            @property
            def front(self):
                return self.queue[0]

            def pop(self):
                self.queue.pop(0)

            def flush(self):
                pass

        audio = np.ones(1000, dtype=np.float32)
        pieces = asr.split_with_vad(FakeVad(), audio, 16000)
        self.assertEqual(pieces[-1][1], 1000 / 16000)
        np.testing.assert_array_equal(np.concatenate([p[2] for p in pieces]), audio)

    def test_vad_silence_does_not_trigger_full_audio_decode(self):
        audio = np.zeros(16000, dtype=np.float32)
        with patch.object(asr, "load_audio", return_value=(audio, 16000)), \
             patch.object(asr, "split_with_vad", return_value=[]), \
             patch.object(asr, "decode") as decode:
            result = asr.transcribe_file(object(), object(), Path("test.wav"), self.args("--vad", "always"))
        decode.assert_not_called()
        self.assertEqual(result["segments"], [])

    def test_batch_failure_has_nonzero_exit_code(self):
        args = self.args("--vad", "never")
        with patch.object(asr, "parse_args", return_value=args), \
             patch.object(asr, "collect_inputs", return_value=[Path("test.wav")]), \
             patch.object(asr, "build_recognizer", return_value=object()), \
             patch.object(asr, "transcribe_file", side_effect=RuntimeError("bad audio")), \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                asr.main()
        self.assertEqual(error.exception.code, 1)

    def test_worker_handles_non_16k_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            audio = np.zeros(44100, dtype=np.float32)
            with patch.multiple(worker, JOB=job, AUDIO=job / "input.mp3",
                                CONTROL=job / "control.json", STATUS=job / "status.json",
                                RESULT=job / "result.json"), \
                 patch.object(asr, "load_audio", return_value=(audio, 44100)), \
                 patch.object(asr, "build_recognizer", return_value=object()), \
                 patch.object(asr, "decode", return_value={"text": "Hello.", "lang": "en"}) as decode:
                worker.main()
            self.assertEqual(decode.call_args.args[2], 44100)
            self.assertEqual(json.loads((job / "status.json").read_text())["state"], "done")
            self.assertEqual(json.loads((job / "result.json").read_text())["duration"], 1)

    def test_worker_resumes_running_status(self):
        with patch.object(worker, "read_json", side_effect=[{"pause": False}, {"state": "paused"}]), \
             patch.object(worker, "status") as status:
            self.assertFalse(worker.wait_while_paused())
        status.assert_called_once_with(state="running", message="转录中")


class RangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = bytes(range(256)) * 1024
        (Path(cls.tmp.name) / "audio.mp3").write_bytes(cls.data)

        class QuietHandler(server.RangeHandler):
            def log_message(self, *args):
                pass

        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=cls.tmp.name))
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.http.server_port}/audio.mp3"

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()
        cls.tmp.cleanup()

    def test_ranges_and_full_download(self):
        cases = [(None, self.data, 200), ("bytes=100-200000", self.data[100:200001], 206),
                 ("bytes=-10", self.data[-10:], 206), ("bytes=200000-", self.data[200000:], 206)]
        for header, expected, code in cases:
            with self.subTest(header=header):
                request = Request(self.url, headers={"Range": header} if header else {})
                with urlopen(request, timeout=5) as response:
                    self.assertEqual(response.status, code)
                    self.assertEqual(int(response.headers["Content-Length"]), len(expected))
                    self.assertEqual(response.read(), expected)

    def test_invalid_ranges(self):
        for header in ["bytes=20-10", "bytes=-0", "bytes=999999-"]:
            with self.subTest(header=header), self.assertRaises(HTTPError) as error:
                urlopen(Request(self.url, headers={"Range": header}), timeout=5)
            self.assertEqual(error.exception.code, 416)
            error.exception.close()

    def test_head_with_range(self):
        with urlopen(Request(self.url, headers={"Range": "bytes=-10"}, method="HEAD"), timeout=5) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), b"")
            self.assertEqual(response.headers["Content-Length"], "10")

    def test_job_paths_rejects_traversal(self):
        self.assertIsNone(server.job_paths(""))
        self.assertIsNone(server.job_paths("../secret"))
        self.assertIsNotNone(server.job_paths("0123456789ab"))


class WebAssetIntegrityTests(unittest.TestCase):
    def test_vendor_esm_closure_complete(self):
        used = vendor.trace_vendor_closure(ROOT / "web")
        self.assertGreater(len(used), 50)
        for path in used:
            self.assertTrue(path.is_file(), f"Missing vendored ESM file: {path}")

    def test_sprite_contains_all_used_icons(self):
        web = ROOT / "web"
        html = (web / "index.html").read_text(encoding="utf-8")
        app = (web / "app.js").read_text(encoding="utf-8")
        sprite = (web / "icons" / "sprite.svg").read_text(encoding="utf-8")
        defined = set(re.findall(r'id="(i-[^"]+)"', sprite))
        used = set(re.findall(r'sprite\.svg#(i-[a-z0-9-]+)', html + "\n" + app))
        used |= {"i-play", "i-pause", "i-mute", "i-volume", "i-sun", "i-moon"}
        self.assertEqual(used - defined, set())

    def test_lesson_data_and_audio_exist(self):
        web = ROOT / "web"
        raw = (web / "data" / "lesson.js").read_text(encoding="utf-8")
        data = json.loads(raw.split("window.LESSON_DATA = ", 1)[1].strip().rstrip(";"))
        self.assertIsInstance(data.get("sections"), list)
        self.assertIsInstance(data.get("questions"), list)
        self.assertIsInstance(data.get("dict"), dict)
        for sec in data["sections"]:
            audio_ref = sec.get("audio") or (f"audio/{sec['audio_file']}" if sec.get("audio_file") else "")
            if audio_ref:
                self.assertTrue((web / audio_ref).is_file(), f"Missing audio: {audio_ref}")


if __name__ == "__main__":
    unittest.main()
