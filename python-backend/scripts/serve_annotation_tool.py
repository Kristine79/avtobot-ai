"""Local-only HTML annotation tool server for the 40-photo final holdout.

No external APIs, no model predictions, binds to 127.0.0.1 only. Serves the
static UI, the original photos from the manifest, and endpoints to load/save
manual annotation progress and export benchmark JSON.

Run:
  python scripts/serve_annotation_tool.py
Open http://127.0.0.1:8768/

Default port is 8768 (change with --port; binds to 127.0.0.1 only).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
TOOL_DIR = ROOT / "eval_results_multimodal" / "annotation_tool"
DEFAULT_MANIFEST = (
    ROOT / "eval_results_multimodal" / "annotations" / "final_holdout_manifest.json"
)
DEFAULT_STATE = (
    ROOT
    / "eval_results_multimodal"
    / "annotations"
    / "final_holdout_annotations_TEMPLATE.json"
)
EXPORT_PATH = (
    ROOT
    / "eval_results_multimodal"
    / "annotations"
    / "final_holdout_annotations.json"
)

LOCK = threading.Lock()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sanitize_manifest(manifest: dict) -> dict:
    # Deliberately exclude any dataset labels/model outputs from the annotation UI.
    images = []
    for item in manifest.get("images") or []:
        images.append(
            {
                "image_id": item["image_id"],
                "image_path": item["image_path"],
            }
        )
    return {
        "_meta": {
            "version": (manifest.get("_meta") or {}).get("version"),
            "count_images": len(images),
        },
        "images": images,
    }


class AnnotationHandler(BaseHTTPRequestHandler):
    server_version = "AvtoBotP071Annotation/1.0"

    def log_message(self, fmt: str, *args) -> None:
        # Quiet, local-only logs; never include request bodies.
        if self.path.startswith("/api/"):
            return
        super().log_message(fmt, *args)

    @property
    def manifest(self) -> dict:
        return self.server.manifest_data  # type: ignore[attr-defined]

    @property
    def state_path(self) -> Path:
        return self.server.state_path  # type: ignore[attr-defined]

    @property
    def export_path(self) -> Path | None:
        return getattr(self.server, "export_path", None)  # type: ignore[attr-defined]

    def _send_json(self, payload: dict, status: int = 200, extra_headers: dict | None = None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'",
        )

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0 or length > 5_000_000:
            raise ValueError("invalid_body_length")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self._serve_static("index.html")
        if path == "/style.css":
            return self._serve_static("style.css")
        if path == "/app.js":
            return self._serve_static("app.js")
        if path == "/api/manifest":
            return self._send_json(sanitize_manifest(self.manifest))
        if path == "/api/state":
            with LOCK:
                try:
                    state = load_json(self.state_path)
                except Exception:
                    template = load_json(DEFAULT_STATE)
                    state = template
            return self._send_json(state)
        if path == "/api/export":
            with LOCK:
                state = load_json(self.state_path)
            return self._send_json(
                state,
                extra_headers={
                    "Content-Disposition": 'attachment; filename="final_holdout_annotations.json"'
                },
            )
        if path.startswith("/api/image/"):
            image_id = path[len("/api/image/") :]
            return self._serve_image(image_id)
        return self._send_json({"error": "not_found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/save":
            return self._send_json({"error": "not_found"}, status=404)
        try:
            payload = self._read_json_body()
        except Exception as exc:
            return self._send_json({"error": f"bad_json:{type(exc).__name__}"}, status=400)
        if not isinstance(payload, dict) or not isinstance(payload.get("images"), dict):
            return self._send_json({"error": "state_must_have_images_object"}, status=400)
        manifest_ids = {x["image_id"] for x in self.manifest.get("images") or []}
        if set(payload["images"]) != manifest_ids:
            return self._send_json(
                {"error": "state_image_ids_do_not_match_manifest"}, status=400
            )
        meta = dict(payload.get("_meta") or {})
        meta["updated_utc"] = datetime.now(timezone.utc).isoformat()
        meta.setdefault("version", "p07.final_holdout.template.v1")
        payload["_meta"] = meta
        with LOCK:
            atomic_write_json(self.state_path, payload)
            if meta.get("status") == "manually_verified":
                is_fake = bool(meta.get("fake_test")) or meta.get("artifact_kind") == "fake_test"
                export_path = self.export_path
                if export_path is not None and not is_fake:
                    atomic_write_json(export_path, payload)
        return self._send_json({"ok": True, "saved_utc": meta["updated_utc"]})

    def _serve_static(self, filename: str) -> None:
        file_path = TOOL_DIR / filename
        if not file_path.is_file():
            return self._send_json({"error": "static_file_missing"}, status=404)
        ctype = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in {"application/javascript"}:
            ctype += "; charset=utf-8"
        return self._send_bytes(file_path.read_bytes(), ctype)

    def _serve_image(self, image_id: str) -> None:
        image_rel = None
        for item in self.manifest.get("images") or []:
            if item["image_id"] == image_id:
                image_rel = item["image_path"]
                break
        if not image_rel:
            return self._send_json({"error": "image_not_in_manifest"}, status=404)
        file_path = (ROOT / image_rel).resolve()
        try:
            file_path.relative_to(ROOT.resolve())
        except ValueError:
            return self._send_json({"error": "invalid_path"}, status=400)
        if not file_path.is_file():
            return self._send_json({"error": "image_file_missing"}, status=404)
        ctype = mimetypes.guess_type(str(file_path))[0] or "image/jpeg"
        return self._send_bytes(file_path.read_bytes(), ctype)


class AnnotationServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address,
        handler,
        manifest_data: dict,
        state_path: Path,
        export_path: Path | None = None,
    ):
        super().__init__(address, handler)
        self.manifest_data = manifest_data
        self.state_path = state_path
        self.export_path = export_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local final-holdout annotation tool")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--state-file", default=str(DEFAULT_STATE))
    parser.add_argument("--export-file", default=str(EXPORT_PATH))
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        print("Refusing non-local host; this tool is local-only.", flush=True)
        return 2
    manifest_path = Path(args.manifest)
    state_path = Path(args.state_file)
    export_path = Path(args.export_file) if args.export_file else None
    manifest = load_json(manifest_path)
    if not state_path.is_file():
        print(f"State file not found: {state_path}", flush=True)
        return 3
    state = load_json(state_path)
    if set(state.get("images") or {}) != {x["image_id"] for x in manifest.get("images") or []}:
        print("State file image ids do not match manifest.", flush=True)
        return 4
    server = AnnotationServer(
        (args.host, args.port), AnnotationHandler, manifest, state_path, export_path
    )
    print(f"Annotation tool: http://{args.host}:{args.port}/", flush=True)
    print(f"State file: {state_path}", flush=True)
    print(f"Export file: {export_path}", flush=True)
    print("Local only; no external API; model predictions are not shown.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
