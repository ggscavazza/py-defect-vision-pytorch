"""Integration tests for the Defect Vision HTTP API and PWA static server."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from server import create_server


class TestDefectVisionServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def test_health_endpoint(self) -> None:
        with urllib.request.urlopen(self._url("/api/v1/health")) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["classes"], ["ok", "scratch", "dent", "crack"])

    def test_inspect_classifies_crack(self) -> None:
        payload = json.dumps({
            "edge_density": 0.75,
            "contrast": 0.35,
            "dark_spot_ratio": 0.85,
            "threshold": 0.45,
        }).encode("utf-8")
        req = urllib.request.Request(
            self._url("/api/v1/inspect"),
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(data["label"], "crack")
        self.assertTrue(data["is_defective"])

    def test_inspect_rejects_out_of_range_feature(self) -> None:
        payload = json.dumps({
            "edge_density": 1.5,
            "contrast": 0.2,
            "dark_spot_ratio": 0.1,
        }).encode("utf-8")
        req = urllib.request.Request(
            self._url("/api/v1/inspect"),
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 422)

    def test_serves_pwa_shell_and_blocks_path_traversal(self) -> None:
        with urllib.request.urlopen(self._url("/")) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Defect Vision Studio", html)

        with urllib.request.urlopen(self._url("/manifest.webmanifest")) as resp:
            self.assertEqual(resp.status, 200)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self._url("/../server.py"))
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
