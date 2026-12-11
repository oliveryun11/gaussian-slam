"""Show the most recent reconstructed view and USB capture progress."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def write_latest(path, data):
    """Publish a complete update while the viewer may be reading the previous one."""
    pending = path.with_suffix(".tmp")
    pending.write_bytes(data)
    pending.replace(path)


def read_count(directory, name):
    try:
        return int((directory / name).read_text())
    except FileNotFoundError:
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("total", type=int)
    args = parser.parse_args()
    directory = args.directory
    image_path = directory / "latest.jpg"
    title = "SplaTAM USB live reconstruction"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 640, 540)
    image = np.full((480, 640, 3), 24, dtype=np.uint8)
    last_update = 0
    try:
        while directory.exists():
            try:
                stamp = image_path.stat().st_mtime_ns
                if stamp != last_update:
                    update = cv2.imread(str(image_path))
                    if update is not None:
                        image, last_update = update, stamp
            except FileNotFoundError:
                pass
            captured = read_count(directory, "captured")
            processed = read_count(directory, "processed")
            width = max(image.shape[1], 485)
            canvas = np.full((image.shape[0] + 58, width, 3), 24, dtype=np.uint8)
            left = (width - image.shape[1]) // 2
            canvas[58:, left:left + image.shape[1]] = image
            cv2.putText(canvas, f"Captured {captured}/{args.total}   Processed {processed}/{args.total}",
                        (12, 34), cv2.FONT_HERSHEY_SIMPLEX, .62, (235, 235, 235), 1, cv2.LINE_AA)
            if processed == 0:
                cv2.putText(canvas, "Waiting for the first reconstruction...", (12, 98),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.imshow(title, canvas)
            if cv2.waitKey(50) in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
