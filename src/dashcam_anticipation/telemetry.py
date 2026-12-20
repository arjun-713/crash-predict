"""Optional append-only telemetry for a local training dashboard."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class RunEvents:
    def __init__(self, path: Path | None, stage: str):
        self.path = path
        self.stage = stage
        self.run_id = uuid4().hex
        self.started = time.monotonic()

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def emit(self, kind: str, message: str, **fields) -> None:
        if self.path is None:
            return
        event = {
            "run_id": self.run_id,
            "stage": self.stage,
            "kind": kind,
            "message": message,
            "timestamp": datetime.now(UTC).isoformat(),
            "elapsed_s": round(time.monotonic() - self.started, 2),
            **fields,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(event, allow_nan=False) + "\n")


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    with path.open(encoding="utf-8") as log:
        for line in log:
            # A polling reader can see the last record before it is fully written.
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            events.append(event)
    return events
