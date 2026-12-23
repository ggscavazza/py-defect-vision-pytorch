"""HTTP API and static PWA server for py-defect-vision-pytorch (stdlib only)."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from defect_pipeline import CLASSES, classify_patch_features


WEB_DIR = (Path(__file__).parent / "web").resolve()
MAX_BODY_BYTES = 16_384
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".svg": "image/svg+xml",
}


def _parse_unit_float(payload: dict[str, Any], field: str, default: float | None = None) -> float:
    raw = payload.get(field, default)
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"Field '{field}' must be a number in [0.0, 1.0]")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field '{field}' must be a valid float") from exc
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"Field '{field}' must be within [0.0, 1.0]")
    return value


class DefectVisionHandler(BaseHTTPRequestHandler):
    """Serves inspection REST endpoints and the installable PWA shell."""

    server_version = "DefectVisionAPI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(encoded)

    def _serve_static(self, rel_path: str) -> None:
        target_name = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
        candidate = (WEB_DIR / target_name).resolve()
        try:
            candidate.relative_to(WEB_DIR)
        except ValueError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        if not candidate.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        data = candidate.read_bytes()
        content_type = MIME_TYPES.get(candidate.suffix, "application/octet-stream")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/v1/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "py-defect-vision-pytorch",
                    "classes": list(CLASSES),
                    "mode": "fallback-cpu",
                },
            )
            return
        self._serve_static(parsed.path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/v1/inspect":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            return

        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body size out of bounds"})
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON payload"})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object"})
            return

        try:
            edge_density = _parse_unit_float(payload, "edge_density")
            contrast = _parse_unit_float(payload, "contrast")
            dark_spot_ratio = _parse_unit_float(payload, "dark_spot_ratio")
            threshold = _parse_unit_float(payload, "threshold", default=0.45)
        except ValueError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
            return

        result = classify_patch_features(
            edge_density=edge_density,
            contrast=contrast,
            dark_spot_ratio=dark_spot_ratio,
            threshold=threshold,
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "label": result.label,
                "confidence": result.confidence,
                "probabilities": result.probabilities,
                "is_defective": result.is_defective,
                "threshold": threshold,
            },
        )


def create_server(host: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), DefectVisionHandler)


if __name__ == "__main__":  # pragma: no cover
    server = create_server()
    print("Defect Vision Studio listening on http://localhost:8080")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
