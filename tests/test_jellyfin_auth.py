#!/usr/bin/env python3
"""Jellyfin API authentication behavior for the local fallback gate."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

from test_local_fallback_processing_state import DbStub, MinifluxStub, load_local_fallback


class SessionsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.authorization_header = self.headers.get("Authorization")
        self.server.legacy_token_header = self.headers.get("X-Emby-Token")
        body = json.dumps([
            {"NowPlayingItem": {"Name": "Test"}, "PlayState": {"PositionTicks": 1}}
        ]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


class JellyfinAuthenticationTests(unittest.TestCase):
    def test_sessions_uses_mediabrowser_authorization_scheme(self):
        server = HTTPServer(("127.0.0.1", 0), SessionsHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)

        module = load_local_fallback({"deleted": [], "processed": []}, MinifluxStub(), DbStub())
        manager = module.LocalFallbackManager.__new__(module.LocalFallbackManager)
        manager.settings = SimpleNamespace(
            jellyfin_url=f"http://127.0.0.1:{server.server_port}",
            jellyfin_api_key="test-token",
        )

        status = manager._get_jellyfin_status()

        self.assertTrue(status.ok)
        self.assertEqual(status.active_sessions, 1)
        self.assertEqual(
            server.authorization_header,
            'MediaBrowser Token="test-token", Client="rrsssd", Device="deduper", DeviceId="rrsssd", Version="1.0"',
        )
        self.assertIsNone(server.legacy_token_header)


if __name__ == "__main__":
    unittest.main()
