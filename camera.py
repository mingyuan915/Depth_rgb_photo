"""Windows USB camera preview. Run with --check for a short capture and depth test."""

import argparse
import ctypes
import time
from pathlib import Path

import cv2
import numpy as np

from depth_pro_2 import create_model_and_transforms
from depth_pro_2.cli import color_scale, colorize, inverse_metric_depth, write_npz


def calibration(size):
    path = Path("out/calibration.npz")
    if not path.exists():
        return None, None
    with np.load(path) as data:
        if tuple(data["size"]) != size:
            print("Camera resolution changed. Ignoring calibration.")
            return None, None
        k = data["matrix"]
        maps = cv2.initUndistortRectifyMap(k, data["distortion"], None, k, size, cv2.CV_16SC2)
        print("Using calibrated fx:", k[0, 0])
        return float(k[0, 0]), maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    model, transform = create_model_and_transforms("depthpro2-s", device="cuda")
    title = "Depth Pro 2 | RGB + depth | S / Space: save | Q / Esc: quit"
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    try:
        count = 0
        scale = None
        saved_until = 0
        if not args.check:
            cv2.namedWindow(title)
            # Keep IME composition from consuming shortcuts in this window and its child.
            hwnd = ctypes.windll.user32.FindWindowW(None, title)
            if hwnd:
                ctypes.windll.imm32.ImmAssociateContextEx(hwnd, None, 1)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Cannot read USB camera 0. Close other camera apps and retry.")
            count += 1
            if count <= 10:  # Allow auto-exposure to settle.
                continue
            if count == 11:
                focal, maps = calibration(frame.shape[1::-1])
                stream = model.stream(mode="unbuffered", window=4, f_px=focal)
            if maps is not None:
                frame = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            prediction, = stream.step(transform(rgb))
            inverse = inverse_metric_depth(prediction)
            if scale is None:
                scale = color_scale(inverse)
            depth_bgr = cv2.cvtColor(colorize(inverse, scale), cv2.COLOR_RGB2BGR)
            if args.check:
                if count < 18:
                    continue
                assert frame.std() > 0 and inverse.shape == frame.shape[:2]
                assert np.isfinite(inverse).all() and inverse.min() >= 0 and np.ptp(inverse) > 0
                print("8 predictions:", inverse.shape, prediction["depth"].device)
            else:
                preview = np.hstack((frame, depth_bgr))
                if time.monotonic() < saved_until:
                    cv2.rectangle(preview, (0, 0), (340, 40), (0, 0, 0), -1)
                    cv2.putText(preview, "Saved: camera-depth.png + .npz", (8, 27),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                cv2.imshow(title, preview)
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key not in (ord("s"), ord("S"), 32):
                    continue
            Path("out").mkdir(exist_ok=True)
            if not cv2.imwrite("out/camera-depth.png", depth_bgr):
                raise OSError("Cannot write depth image")
            write_npz(Path("out/camera-depth.npz"), prediction)
            saved_until = time.monotonic() + 2
            print("Saved out/camera-depth.png and out/camera-depth.npz")
            if args.check:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
