"""Development server for the UI: shows finished runs of the pipeline through the API contract.

    python -m src.api.dev_server --runs outputs/runs

``--runs`` is a folder whose subfolders were written by ``python -m src.pipeline`` (#20). It is
read-only: it does not analyse or delete anything, and speaker names last until it stops. Only the
standard library, only for this computer (127.0.0.1); it is not the server for production.
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from src.api.result import build_recording, build_result
from src.core.config import load_config

PREFIX = "/api/v1"
READ_ONLY = "Este servidor de desarrollo solo muestra análisis ya hechos: no puede {}."
#: What the upload form offers. ffmpeg reads all of these
EXTENSIONS = [".wav", ".mp3", ".m4a", ".ogg", ".flac", ".mp4", ".mkv", ".webm"]
MAX_UPLOAD_BYTES = 1_000_000_000
#: Words aligned worse than this are shown as doubtful. Starting value, not measured
LOW_CONFIDENCE = 0.2


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class Runs:
    """The run folders and the names given to their speakers."""

    def __init__(self, root: Path):
        self.root = root
        self.names: dict[tuple[str, str], str | None] = {}

    def folders(self) -> dict[str, Path]:
        """Found again on every request, so a new run shows up without restarting."""
        return {f.parent.name: f.parent for f in sorted(self.root.glob("*/run.json"))}

    def folder(self, recording_id: str) -> Path:
        try:
            return self.folders()[recording_id]
        except KeyError:
            raise ApiError(404, "Esta grabación no existe o se ha eliminado.") from None

    def system(self) -> dict[str, Any]:
        folders = self.folders().values()
        return {
            "languages": sorted(load_config()["asr"]["ctc_model"]),
            "extensions": EXTENSIONS,
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "low_confidence": LOW_CONFIDENCE,
            "features": {
                "attributes": any((f / "attributes.json").exists() for f in folders),
                "identity": any((f / "identity_map.json").exists() for f in folders),
            },
        }

    def recordings(self) -> list[dict[str, Any]]:
        found = [build_recording(folder, name) for name, folder in self.folders().items()]
        return sorted(found, key=lambda r: r["created_at"], reverse=True)

    def result(self, recording_id: str) -> dict[str, Any]:
        result = build_result(self.folder(recording_id), recording_id)
        for speaker in result["speakers"]:
            speaker["name"] = self.names.get((recording_id, speaker["label"]))
        return result

    def rename(self, recording_id: str, label: str, name: Any) -> dict[str, Any]:
        if name is not None and not (isinstance(name, str) and 1 <= len(name) <= 80):
            raise ApiError(422, "El nombre debe tener entre 1 y 80 caracteres.")
        for speaker in self.result(recording_id)["speakers"]:
            if speaker["label"] == label:
                self.names[recording_id, label] = name
                return speaker | {"name": name}
        raise ApiError(404, "Ese hablante no está en la grabación.")

    def file(self, recording_id: str, name: str) -> Path:
        # looked up in the folder, never joined to it: "../x" is just a name that is not there
        for path in self.folder(recording_id).iterdir():
            if path.is_file() and path.name == name:
                return path
        raise ApiError(404, "Ese archivo no existe.")


class Handler(BaseHTTPRequestHandler):
    runs: Runs
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        match self.route():
            case ["system"]:
                self.reply(self.runs.system)
            case ["recordings"]:
                self.reply(self.runs.recordings)
            case ["recordings", rid]:
                self.reply(lambda: build_recording(self.runs.folder(rid), rid))
            case ["recordings", rid, "result"]:
                self.reply(lambda: self.runs.result(rid))
            case ["recordings", rid, "audio"]:
                self.send_file(rid, "audio.wav", "audio/wav")
            case ["recordings", rid, "files", name]:
                self.send_file(rid, name, "application/octet-stream")
            case _:
                self.send_json(404, {"detail": "No encontrado."})

    def do_PATCH(self) -> None:
        match self.route():
            case ["recordings", rid, "speakers", label]:
                self.reply(lambda: self.runs.rename(rid, label, self.body().get("name")))
            case _:
                self.send_json(404, {"detail": "No encontrado."})

    def do_POST(self) -> None:
        self.close_connection = True  # the body is not read
        self.send_json(501, {"detail": READ_ONLY.format("analizar grabaciones nuevas")})

    def do_DELETE(self) -> None:
        self.send_json(501, {"detail": READ_ONLY.format("eliminar grabaciones")})

    def route(self) -> list[str]:
        path = urlsplit(self.path).path
        return [unquote(p) for p in path.removeprefix(PREFIX + "/").split("/")]

    def body(self) -> dict[str, Any]:
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            data = None
        if not isinstance(data, dict) or "name" not in data:
            raise ApiError(422, "La petición no es válida.")
        return data

    def reply(self, answer) -> None:
        try:
            self.send_json(200, answer())
        except ApiError as error:
            self.send_json(error.status, {"detail": error.detail})

    def send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, recording_id: str, name: str, content_type: str) -> None:
        """The file, or the part asked for in ``Range``: players need it to seek."""
        try:
            data = self.runs.file(recording_id, name).read_bytes()
        except ApiError as error:
            return self.send_json(error.status, {"detail": error.detail})
        start, end = 0, len(data) - 1
        asked = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if asked and int(asked[1]) <= end:
            start, end = int(asked[1]), min(int(asked[2] or end), end)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        try:
            self.wfile.write(data[start : end + 1])
        except ConnectionError:
            pass  # the player stopped listening: it does so on every seek

    def log_message(self, *args) -> None:
        pass


def make_server(root: Path, port: int = 0) -> ThreadingHTTPServer:
    handler = type("RunsHandler", (Handler,), {"runs": Runs(root)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    server = make_server(args.runs, args.port)
    found = len(server.RequestHandlerClass.runs.folders())
    print(f"{found} runs in {args.runs.resolve()}\nhttp://127.0.0.1:{args.port}{PREFIX}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
