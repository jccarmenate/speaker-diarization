"""The development server answers what docs/api/openapi.yaml says."""

import json
import threading
from http.client import HTTPConnection

import pytest

from src.api.dev_server import PREFIX, make_server


@pytest.fixture
def call(run_folder):
    server = make_server(run_folder.parent)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request(method, PREFIX + path, body, headers or {})
        response = connection.getresponse()
        data = response.read()
        connection.close()
        is_json = response.headers["Content-Type"].startswith("application/json")
        return response.status, json.loads(data) if is_json else data

    yield request
    server.shutdown()
    server.server_close()


def test_every_read_follows_the_contract(call, check):
    check(call("GET", "/system")[1], "System")
    status, recordings = call("GET", "/recordings")
    assert status == 200 and [r["id"] for r in recordings] == ["meeting"]
    check(recordings[0], "Recording")
    assert call("GET", "/recordings/meeting") == (200, recordings[0])
    check(call("GET", "/recordings/meeting/result")[1], "Result")


def test_renaming_keeps_the_label_and_can_be_undone(call, check):
    path = "/recordings/meeting/speakers/SPEAKER_00"
    status, speaker = call("PATCH", path, json.dumps({"name": "Ana"}))
    assert status == 200 and speaker["name"] == "Ana" and speaker["label"] == "SPEAKER_00"
    check(speaker, "Speaker")
    assert call("GET", "/recordings/meeting/result")[1]["speakers"][0]["name"] == "Ana"
    assert call("PATCH", path, json.dumps({"name": None}))[1]["name"] is None
    assert call("PATCH", path, json.dumps({"name": ""}))[0] == 422
    assert call("PATCH", path, "not json")[0] == 422


def test_audio_can_be_read_in_parts(call, run_folder):
    audio = (run_folder / "audio.wav").read_bytes()
    path = "/recordings/meeting/audio"
    assert call("GET", path) == (200, audio)
    assert call("GET", path, headers={"Range": "bytes=100-199"}) == (206, audio[100:200])
    assert call("GET", path, headers={"Range": "bytes=100-"}) == (206, audio[100:])


@pytest.mark.parametrize(
    "path",
    [
        "/nope",
        "/recordings/nope",
        "/recordings/nope/audio",
        "/recordings/..",
        "/recordings/meeting/files/..%2Fsecret.txt",
        "/recordings/meeting/files/nope.json",
    ],
)
def test_unknown_paths_are_404(call, check, run_folder, path):
    (run_folder.parent / "secret.txt").write_text("secret")
    status, body = call("GET", path)
    assert status == 404
    check(body, "Error")


def test_it_is_read_only(call, check, run_folder):
    for method, path in (("POST", "/recordings"), ("DELETE", "/recordings/meeting")):
        status, body = call(method, path)
        assert status == 501
        check(body, "Error")
    assert run_folder.exists()
