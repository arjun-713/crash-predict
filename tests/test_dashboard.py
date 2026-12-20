import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from dashcam_anticipation.dashboard import event_page, request_handler
from dashcam_anticipation.evaluation import write_review


def test_tail_handles_partial_writes_and_log_rotation(tmp_path):
    feed = tmp_path / "training.jsonl"
    assert event_page(feed, "")["events"] == []
    feed.write_bytes(b'{"kind":"start"}\n{"kind":"bat')
    first = event_page(feed, "")
    assert first["events"] == [{"kind": "start"}]
    assert not event_page(feed, first["cursor"])["events"]
    with feed.open("ab") as log:
        log.write(b'ch"}\n')
    update = event_page(feed, first["cursor"])
    assert update["events"] == [{"kind": "batch"}] and not update["reset"]
    feed.write_text('{"kind":"new"}\n')
    assert event_page(feed, update["cursor"])["reset"]


def test_review_rejects_reserved_or_partial_sources(tmp_path):
    split = {"a": 0, "b": 1, "test": 2}, 2
    keys = [(f, name, h, 4, f) for name, f in (("a", 0), ("b", 1)) for h in (500, 1000, 1500)]
    path = tmp_path / "review.json"
    for wrong in (keys[:-1], [*keys, (2, "test", 1500, 4, 1)]):
        with pytest.raises(ValueError, match="development folds"):
            write_review(path, split, wrong, {}, [])
    write_review(path, split, keys, {"demo": dict.fromkeys(keys, 0.7)}, [{"mode": "demo"}])
    assert json.loads(path.read_bytes())["models"][0]["scores"] == [0.7] * 6


def test_video_ranges_require_review_membership(tmp_path):
    videos = tmp_path / "train"
    videos.mkdir()
    for name in ["00001", "hidden"]:
        (videos / f"{name}.mp4").write_bytes(b"0123456789")
    (tmp_path / "review.json").write_text('{"rows":[["00001"]]}')
    handler = request_handler(tmp_path / "training.jsonl", tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            client = HTTPConnection(*server.server_address, timeout=3)
            for path, request, status, expected in (
                ("00001", "bytes=2-4", 206, b"234"),
                ("00001", "bytes=-2", 206, b"89"),
                ("00001", "bytes=6-", 206, b"6789"),
                ("00001", "bytes=10-", 416, b""),
                ("hidden", "bytes=0-", 404, None),
                ("../hidden", "bytes=0-", 404, None),
            ):
                client.request("GET", f"/video/{path}.mp4", headers={"Range": request})
                response = client.getresponse()
                assert response.status == status
                payload = response.read()
                if expected is not None:
                    assert payload == expected
            client.close()
        finally:
            server.shutdown()
            worker.join()
