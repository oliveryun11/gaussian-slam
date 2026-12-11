"""Capture a phone LiDAR scan and run the pixel-based SplaTAM demo."""

import argparse
from datetime import datetime
from ipaddress import IPv4Address
import os
from pathlib import Path
from pprint import pformat
from runpy import run_path
from shutil import which
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from xml.etree import ElementTree

from cyclonedds.core import DDSException
import cv2
import torch

# iphone_demo adds the repository root before importing project modules.
from iphone_demo import dataset_capture_loop, dds_config, run_capture, seed_everything
from iphone_live_preview import write_latest
from record3d_relay import PORT, Record3DReader
from diff_gaussian_rasterization import GaussianRasterizer
from utils.recon_helpers import setup_camera
from utils.slam_helpers import transform_to_frame, transformed_params2rendervar
from viz_scripts.final_recon import visualize
from viz_scripts.live_web import LiveScene, serve_live_scene


def demo_config(output, frames):
    source = Path(__file__).resolve().parents[1] / "configs/iphone/online_demo.py"
    config = run_path(str(source))["config"]
    config.update(workdir=str(output), num_frames=frames, overwrite=False)
    config["data"]["num_frames"] = frames
    config["tracking"].update(rasterizer="pixel", pixel_sample_ratio=0.1, fuse_pose=True)
    config["mapping"].update(rasterizer="pixel", pixel_sample_ratio=0.25)
    return config


def receiver_config(interface, peer=None):
    if interface is None and peer is None:
        return dds_config
    root = ElementTree.fromstring(dds_config)
    ns = "https://cdds.io/config"
    domain = root.find(f"{{{ns}}}Domain")
    if interface is not None:
        general = ElementTree.SubElement(domain, f"{{{ns}}}General")
        interfaces = ElementTree.SubElement(general, f"{{{ns}}}Interfaces")
        ElementTree.SubElement(interfaces, f"{{{ns}}}NetworkInterface", {"name": interface})
    if peer is not None:
        discovery = ElementTree.SubElement(domain, f"{{{ns}}}Discovery")
        ElementTree.SubElement(discovery, f"{{{ns}}}ParticipantIndex").text = "auto"
        peers = ElementTree.SubElement(discovery, f"{{{ns}}}Peers")
        ElementTree.SubElement(peers, f"{{{ns}}}Peer", {"Address": str(peer)})
    ElementTree.register_namespace("", ns)
    return ElementTree.tostring(root, encoding="unicode")


def launch_record3d_relay(port, windows_python):
    python = windows_python or which("python.exe")
    if python is None:
        raise FileNotFoundError("Windows Python is unavailable. Pass --windows-python with its WSL path.")
    package_path = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command",
         'Join-Path $env:TEMP "gaussian-slam-record3d"'], text=True
    ).strip()
    relay = Path(__file__).with_name("record3d_relay.py").resolve()
    windows_relay = subprocess.check_output(["wslpath", "-w", str(relay)], text=True).strip()
    env = os.environ.copy()
    shared = [entry for entry in env.get("WSLENV", "").split(":")
              if entry and entry.split("/")[0] != "PYTHONPATH"]
    env.update(PYTHONPATH=package_path, WSLENV=":".join([*shared, "PYTHONPATH/w"]))
    return subprocess.Popen([python, "-u", windows_relay, "--port", str(port)], env=env)


def preview_renderer(directory, process):
    camera = None

    @torch.no_grad()
    def publish(params, data, frame):
        nonlocal camera
        if process is not None and process.poll() is not None:
            return
        if camera is None:
            _, h, w = data["im"].shape
            scale = min(1.0, 480 / max(h, w))
            pw, ph = max(1, round(w * scale)), max(1, round(h * scale))
            intrinsics = data["intrinsics"].cpu().numpy().copy()
            intrinsics[0] *= pw / w
            intrinsics[1] *= ph / h
            camera = setup_camera(pw, ph, intrinsics, data["w2c"].cpu().numpy())
        gaussians = transform_to_frame(params, frame, gaussians_grad=False, camera_grad=False)
        rgb, _, _ = GaussianRasterizer(camera)(**transformed_params2rendervar(params, gaussians))
        pixels = (rgb.clamp(0, 1) * 255).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        if ok:
            write_latest(directory / "latest.jpg", jpeg.tobytes())
            write_latest(directory / "processed", str(frame + 1).encode())

    return publish


def capture_record3d(config, port, fps, windows_python=None, manual_relay=False, live_preview=False,
                     web_scene=None):
    config["capture_native_aspect"] = True
    seed_everything(seed=config["seed"])
    with socket.create_server(("127.0.0.1", port)) as listener:
        print(f"Waiting for the Windows Record3D relay on 127.0.0.1:{port}.", flush=True)
        relay = None if manual_relay else launch_record3d_relay(port, windows_python)
        try:
            if relay is None:
                connection, _ = listener.accept()
            else:
                listener.settimeout(0.5)
                deadline = time.monotonic() + 20
                while True:
                    try:
                        connection, _ = listener.accept()
                        break
                    except TimeoutError:
                        if relay.poll() is not None:
                            raise ConnectionError(f"Windows Record3D relay exited ({relay.returncode}); see its output above.")
                        if time.monotonic() >= deadline:
                            raise ConnectionError("Windows Record3D relay did not connect to WSL loopback.")
            with connection, TemporaryDirectory(prefix="record3d-frames-") as spool:
                connection.settimeout(110)
                preview = None
                reader = None
                try:
                    processed = web_scene.publish if web_scene is not None else None
                    captured = web_scene.update_capture if web_scene is not None else None
                    if live_preview:
                        directory = Path(spool)
                        viewer = Path(__file__).with_name("iphone_live_preview.py")
                        preview = subprocess.Popen([sys.executable, str(viewer), spool,
                                                    str(config["num_frames"])])
                        processed = preview_renderer(directory, preview)

                        def captured(count):
                            write_latest(directory / "captured", str(count).encode())

                    reader = Record3DReader(connection, config["num_frames"], fps, spool, on_capture=captured)
                    dataset_capture_loop(reader, Path(config["workdir"]), False,
                                         config["num_frames"], config["depth_scale"], config,
                                         on_processed_frame=processed)
                finally:
                    if reader is not None:
                        reader.close()
                    if preview is not None and preview.poll() is None:
                        preview.terminate()
                        try:
                            preview.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            preview.kill()
                            preview.wait()
        finally:
            if relay is not None:
                try:
                    relay.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    relay.kill()
                    relay.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, help="Capture length in frames (USB default: 30; DDS: 10)")
    parser.add_argument("--output", type=Path, help="New capture directory")
    parser.add_argument("--interface", help="DDS network interface that reaches the phone")
    parser.add_argument("--peer", type=IPv4Address, help="Phone IPv4 address for direct DDS discovery")
    parser.add_argument("--record3d", action="store_true", help="Start the local Windows Record3D USB relay")
    parser.add_argument("--capture-fps", type=float, default=10, help="Target USB capture rate (default: 10)")
    parser.add_argument("--port", type=int, default=PORT, help="Loopback port for the Record3D relay")
    parser.add_argument("--windows-python", help="WSL path to Windows Python for the Record3D relay")
    parser.add_argument("--manual-relay", action="store_true", help="Wait for a separately started Record3D relay")
    parser.add_argument("--no-live-preview", action="store_true", help="Skip the live RGB reconstruction window")
    parser.add_argument("--no-viewer", action="store_true", help="Save the capture without opening either viewer")
    parser.add_argument("--web-viewer", action="store_true", help="Use a navigable local browser map")
    parser.add_argument("--web-port", type=int, default=8769, help="Loopback HTTP port for the browser map")
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 30 if args.record3d else 10
    if not 0 < args.capture_fps <= 60:
        parser.error("--capture-fps must be in (0, 60]")
    if args.frames < 2 or args.frames > 0xffffffff:
        parser.error("--frames must fit in a uint32 and be at least 2")
    if args.web_viewer and (not args.record3d or args.no_viewer):
        parser.error("--web-viewer requires --record3d and cannot be combined with --no-viewer")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output or Path("experiments/iPhone_Captures") / f"pixel_demo_{stamp}"
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output = output.resolve()
    config = demo_config(output, args.frames)
    print("Pixel demo: 10% tracking + fused pose, 25% mapping")
    if args.web_viewer:
        scene = LiveScene(args.frames)
        try:
            with serve_live_scene(scene, args.web_port) as url:
                print(f"Browser viewer: {url}", flush=True)
                capture_record3d(config, args.port, args.capture_fps, args.windows_python,
                                 args.manual_relay, web_scene=scene)
                save_viewer_config(output, config)
                scene.complete()
                print("Reconstruction saved. Press Ctrl+C to close the browser viewer.", flush=True)
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            pass
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"Browser demo failed: {error}\n")
        return
    try:
        if args.record3d:
            capture_record3d(config, args.port, args.capture_fps, args.windows_python, args.manual_relay,
                             live_preview=not (args.no_viewer or args.no_live_preview))
        else:
            print(f"Send {args.frames} RGB-D frames from NeRFCapture.")
            run_capture(config, receiver_config(args.interface, args.peer))
    except DDSException as error:
        parser.exit(1, f"DDS receiver failed: {error}\n"
                    "Check the LAN interface and the receive-buffer limit; "
                    "see the iPhone pixel demo instructions in README.md.\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    result_dir = save_viewer_config(output, config)
    if not args.no_viewer:
        visualize(str(result_dir / "params.npz"), config["viz"])


def save_viewer_config(output, config):
    result_dir = output / config["run_name"]
    (result_dir / "config.py").write_text("config = " + pformat(config) + "\n")
    return result_dir


if __name__ == "__main__":
    main()
