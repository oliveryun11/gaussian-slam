"""Loopback-only browser viewer for the latest Gaussian map."""

from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
from threading import Lock, Thread

import numpy as np


WEB_ROOT = Path(__file__).with_name("web")
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8")}


class LiveScene:
    def __init__(self, total_frames, max_points=80000):
        self.total_frames = total_frames
        self.max_points = max_points
        self.lock = Lock()
        self.captured = 0
        self.processed = 0
        self.finished = False
        self.payload = struct.pack("<I", 0)

    def update_capture(self, count):
        with self.lock:
            self.captured = count

    def publish(self, params, _data, frame):
        means = params["means3D"].detach()
        colors = params["rgb_colors"].detach()
        stride = max(1, (len(means) + self.max_points - 1) // self.max_points)
        positions = means[::stride].cpu().numpy().astype("<f4", copy=False)
        rgb = colors[::stride].clamp(0, 1).mul(255).byte().cpu().numpy()
        valid = np.isfinite(positions).all(axis=1)
        positions, rgb = positions[valid], rgb[valid]
        payload = struct.pack("<I", len(positions)) + positions.tobytes() + rgb.tobytes()
        with self.lock:
            self.payload = payload
            self.processed = frame + 1

    def complete(self):
        with self.lock:
            self.finished = True

    def status(self):
        with self.lock:
            return dict(captured=self.captured, processed=self.processed,
                        total=self.total_frames, finished=self.finished)

    def snapshot(self):
        with self.lock:
            return self.payload, self.processed


class ViewerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, scene, **kwargs):
        self.scene = scene
        super().__init__(*args, **kwargs)

    def log_message(self, *_args):
        pass

    def send_body(self, body, content_type, etag=None):
        if etag and self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache" if etag else "no-store")
        if etag:
            self.send_header("ETag", etag)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path in STATIC:
                name, mime = STATIC[self.path]
                self.send_body((WEB_ROOT / name).read_bytes(), mime)
            elif self.path == "/status":
                self.send_body(json.dumps(self.scene.status()).encode(), "application/json")
            elif self.path == "/points":
                payload, version = self.scene.snapshot()
                self.send_body(payload, "application/octet-stream", f'"frame-{version}"')
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass


@contextmanager
def serve_live_scene(scene, port):
    handler = partial(ViewerHandler, scene=scene)
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        thread = Thread(target=server.serve_forever, name="slam-web-viewer", daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()
