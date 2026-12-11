"""Relay Record3D USB frames from Windows to the local SplaTAM receiver."""

import argparse
import socket
import struct
from pathlib import Path
from queue import Queue
from threading import Event, Thread
import time
from types import SimpleNamespace

import numpy as np


PORT = 8765
# RGB width/height, depth width/height, intrinsics, and a column-major pose.
HEADER = struct.Struct("!4I20fd")
CAPTURE_REQUEST = struct.Struct("!4sIf")
PROTOCOL = b"R3D1"
MAX_SIDE = 4096


def receive_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ConnectionError("Record3D relay disconnected mid-frame")
    return data


def camera_matrix(pose):
    q = np.array([pose.qx, pose.qy, pose.qz, pose.qw], dtype=np.float64)
    translation = np.array([pose.tx, pose.ty, pose.tz], dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8 or not np.isfinite(translation).all():
        raise ValueError("Record3D returned an invalid camera pose")
    x, y, z, w = q / norm
    return (
        (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w), translation[0]),
        (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w), translation[1]),
        (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y), translation[2]),
        (0, 0, 0, 1),
    )


def send_frame(connection, stream):
    rgb = np.ascontiguousarray(stream.get_rgb_frame(), dtype=np.uint8)
    depth = np.ascontiguousarray(stream.get_depth_frame(), dtype="<f4")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.ndim != 2:
        raise ValueError("Record3D returned an unexpected RGB or depth format")
    height, width = rgb.shape[:2]
    dh, dw = depth.shape
    if not all(0 < side <= MAX_SIDE for side in (width, height, dw, dh)):
        raise ValueError("Record3D returned invalid image dimensions")
    if not np.any(np.isfinite(depth) & (depth > 0)):
        return False
    k = stream.get_intrinsic_mat()
    # Record3D reports ARKit's camera-to-world quaternion and translation.
    pose = np.asarray(camera_matrix(stream.get_camera_pose()), dtype=np.float32)
    connection.sendall(HEADER.pack(width, height, dw, dh, k.fx, k.fy, k.tx, k.ty, *pose.T.ravel(), time.monotonic()))
    connection.sendall(rgb)
    connection.sendall(depth)
    return True


def read_frame_header(header):
    w, h, dw, dh, fx, fy, cx, cy, *metadata = HEADER.unpack(header)
    if not all(0 < side <= MAX_SIDE for side in (w, h, dw, dh)):
        raise ValueError("Invalid dimensions in Record3D frame")
    if not np.isfinite([fx, fy, cx, cy, *metadata]).all() or min(fx, fy) <= 0:
        raise ValueError("Invalid camera calibration or pose in Record3D frame")
    return w, h, dw, dh, fx, fy, cx, cy, metadata


class Record3DReader:
    """Receive frames in the background and hand them to SLAM in capture order."""

    def __init__(self, connection, frames, fps, spool, on_capture=None):
        self.connection = connection
        self.frames = frames
        self.spool = Path(spool)
        self.on_capture = on_capture
        self.ready = Queue()
        self.cancelled = Event()
        self.connection.sendall(CAPTURE_REQUEST.pack(PROTOCOL, frames, fps))
        self.worker = Thread(target=self.receive_frames, name="record3d-capture", daemon=True)
        self.worker.start()

    def receive_frames(self):
        first_timestamp = None
        try:
            with self.connection.makefile("rb") as stream:
                for index in range(self.frames):
                    header = receive_exact(stream, HEADER.size)
                    w, h, dw, dh, *_, metadata = read_frame_header(header)
                    frame = self.spool / f"{index:06d}.rgbd"
                    with frame.open("wb") as output:
                        output.write(header)
                        output.write(receive_exact(stream, w * h * 3 + dw * dh * 4))
                    if self.on_capture is not None:
                        self.on_capture(index + 1)
                    self.ready.put(frame)
                    timestamp = metadata[-1]
                    if first_timestamp is None:
                        first_timestamp = timestamp
                    if index + 1 == self.frames:
                        print(f"USB capture complete: {self.frames} frames in "
                              f"{timestamp - first_timestamp:.2f} s. SLAM is processing the queue.",
                              flush=True)
        except (OSError, ValueError) as error:
            if not self.cancelled.is_set():
                self.ready.put(error)

    def close(self):
        self.cancelled.set()
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.worker.join()

    def read_next(self):
        item = self.ready.get()
        if isinstance(item, Exception):
            raise item
        with item.open("rb") as stream:
            w, h, dw, dh, fx, fy, cx, cy, metadata = read_frame_header(receive_exact(stream, HEADER.size))
            rgb = np.frombuffer(receive_exact(stream, w * h * 3), dtype=np.uint8)
            depth = np.frombuffer(receive_exact(stream, dw * dh * 4), dtype="<f4").copy()
        item.unlink()
        depth[~np.isfinite(depth) | (depth < 0)] = 0
        return SimpleNamespace(
            width=w, height=h, depth_width=dw, depth_height=dh, has_depth=True,
            fl_x=fx, fl_y=fy, cx=cx, cy=cy, transform_matrix=metadata[:-1],
            capture_time=metadata[-1], image=rgb, depth_image=depth.view(np.uint8),
        )


def main():
    from record3d import Record3DStream

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--device", type=int, default=0, help="Record3D device index")
    args = parser.parse_args()
    devices = Record3DStream.get_connected_devices()
    if not 0 <= args.device < len(devices):
        parser.error(f"No Record3D device at index {args.device}; {len(devices)} detected")

    with socket.create_connection(("127.0.0.1", args.port), timeout=10) as connection:
        with connection.makefile("rb") as control:
            protocol, frames, fps = CAPTURE_REQUEST.unpack(receive_exact(control, CAPTURE_REQUEST.size))
        if protocol != PROTOCOL or frames < 2 or not 0 < fps <= 60:
            raise ValueError("Invalid Record3D capture request")
        connection.settimeout(15)
        frame_ready = Event()
        stopped = Event()
        def on_stop():
            stopped.set()
            frame_ready.set()

        deadline = time.monotonic() + 30
        print("Opening Record3D USB. Keep the app open in USB Streaming mode.", flush=True)
        while True:
            stopped.clear()
            stream = Record3DStream()
            stream.on_new_frame = frame_ready.set
            stream.on_stream_stopped = on_stop
            if stream.connect(devices[args.device]):
                break
            if time.monotonic() >= deadline:
                raise ConnectionError("Could not open the Record3D USB stream")
            time.sleep(1)
        print(f"Record3D USB connected. Start recording to capture {frames} frames at up to {fps:g} FPS.",
              flush=True)
        sent = 0
        while sent < frames:
            frame_ready.clear()
            if stopped.is_set() or not frame_ready.wait(90) or stopped.is_set():
                raise ConnectionError("Record3D stopped before the requested RGB-D capture finished")
            started = time.monotonic()
            if send_frame(connection, stream):
                sent += 1
                if sent == frames:
                    break
            stopped.wait(max(0, 1 / fps - (time.monotonic() - started)))
        print(f"Record3D sent {sent} RGB-D frames.", flush=True)


if __name__ == "__main__":
    main()
