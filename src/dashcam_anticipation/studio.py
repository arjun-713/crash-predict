"""Bounded, single-job local MP4 inference for the review player."""

import json
import secrets
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import av
import joblib

from .alerts import episodes
from .video import video_duration

MAX_BYTES = 512 * 1024**2
MAX_SECONDS = 600


def copy_upload(stream, output, length):
    if not 12 <= length <= MAX_BYTES:
        raise ValueError("Choose an MP4 up to 512 MB.")
    first = stream.read(12)
    if len(first) != 12 or first[4:8] != b"ftyp":
        raise ValueError("Expected an MP4 file.")
    output.write(first)
    left = length - 12
    while left:
        chunk = stream.read(min(left, 1024**2))
        if not chunk:
            raise ValueError("The upload ended early.")
        output.write(chunk)
        left -= len(chunk)


class Studio:
    def __init__(self, root, device):
        self.root = root
        self.device = device
        self.busy = threading.Lock()
        self.current = (None, {})
        self.encoder = None

    def samples(self):
        report = self.root / "alerts" / "report.json"
        if not report.exists():
            return {"rows": []}
        return json.loads(report.read_text())

    def submit(self, stream, length):
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("Another video is being analyzed. Try again after it finishes.")
        temp = None
        try:
            temp = tempfile.TemporaryDirectory(prefix="dashcam-")
            path = Path(temp.name) / "recording.mp4"
            with path.open("wb") as out:
                copy_upload(stream, out, length)
            token = secrets.token_hex(16)
            self.current = (token, {"status": "loading"})
            threading.Thread(target=self.analyze, args=(token, temp, path), daemon=True).start()
            return token
        except Exception:
            if temp:
                temp.cleanup()
            self.busy.release()
            raise

    def analyze(self, token, temp, path):
        def progress(done, total):
            self.current = (token, {"status": "running", "done": done, "total": total})

        try:
            with av.open(
                str(path), format="mov", options={"protocol_whitelist": "file"}
            ) as container:
                if not container.streams.video:
                    raise ValueError("The MP4 has no video stream.")
                stream = container.streams.video[0]
                if stream.width * stream.height > 4096 * 2160:
                    raise ValueError("Choose a video up to 4K.")
            duration = video_duration(path)
            if not 1.5 < duration <= MAX_SECONDS:
                raise ValueError("Choose a video longer than 1.5 seconds and up to 10 minutes.")
            model = self.root / "dino-dev" / "development-dino_ensemble.joblib"
            checkpoint = self.root / "dinov2_vits14_pretrain.pth"
            if not model.is_file() or not checkpoint.is_file():
                raise ValueError("Missing local DINOv2 model. Follow the replay setup in README.")
            from .dino import load_encoder, replay_dino
            from .neural import select_device

            if self.encoder is None:
                self.encoder = load_encoder(checkpoint, select_device(self.device))
            bundle = joblib.load(model)
            start = time.perf_counter()
            points = replay_dino(
                SimpleNamespace(video=path, device=self.device),
                bundle,
                encoder=self.encoder,
                progress=progress,
            )
            result = {
                "status": "complete",
                "duration": duration,
                "event": None,
                "outcome": "unlabeled",
                "threshold": bundle["threshold"],
                "processing_s": time.perf_counter() - start,
                "alerts": episodes(points, bundle["threshold"]),
                "points": points,
            }
            strict = self.samples().get("strict")
            if strict:
                cut = strict["refit"]
                result["strict"] = {"threshold": cut, "alerts": episodes(points, cut)}
        except (ValueError, av.FFmpegError) as exc:
            result = {
                "status": "error",
                "error": str(exc)
                if not isinstance(exc, av.FFmpegError)
                else "Cannot decode this MP4. Try H.264.",
            }
        except Exception:  # noqa: BLE001 - keep background job failures visible to the browser
            import traceback

            traceback.print_exc()
            result = {
                "status": "error",
                "error": "Inference failed. Check the dashboard terminal and neural dependencies.",
            }
        finally:
            temp.cleanup()
        self.current = (token, result)
        self.busy.release()
