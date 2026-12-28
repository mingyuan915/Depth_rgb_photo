"""Calibrate the default USB camera with a flat 10 by 7 checkerboard."""

import time
from pathlib import Path

import cv2
import numpy as np

PATTERN = (9, 6)
GRID = np.zeros((54, 3), np.float32)
GRID[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
TITLE = "Calibration | Q: cancel"


def tilt(p):
    a, b, c, e = p[[0, 8, 45, 53]]
    norm = np.linalg.norm
    return np.array([norm(a-c) / norm(b-e), norm(a-b) / norm(c-e)]) - 1


def solve(views, size):
    train = [p for i, p in enumerate(views) if i % 5 != 4]
    flags = cv2.CALIB_FIX_K3
    rms, k, d, _, _ = cv2.calibrateCamera([GRID] * len(train), train, size, None, None, flags=flags)
    errors = []
    for corners in views[4::5]:
        ok, r, t = cv2.solvePnP(GRID, corners, k, d)
        if not ok:
            raise ValueError("Cannot estimate validation pose")
        projected, _ = cv2.projectPoints(GRID, r, t, k, d)
        errors.append(float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - corners) ** 2, 1)))))
    print("Training RMS (px):", rms, "Held-out RMS (px):", errors, flush=True)
    print("Camera matrix:", k, "Distortion:", d, flush=True)
    w, h = size
    if not (rms < 0.8 and max(errors) < 1.2 and 0.9 < k[0, 0] / k[1, 1] < 1.1
            and abs(k[0, 2] - w/2) < w/5 and abs(k[1, 2] - h/2) < h/5):
        raise ValueError("Calibration rejected. Use sharper views and varied tilts.")
    return k, d


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    views = []
    last = 0
    previous = None
    start = time.monotonic()
    try:
        while len(views) < 15:
            if time.monotonic() - max(start, last) > 300:
                print("Timed out. No parameters saved.")
                return
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Cannot read camera 0. Close other camera apps.")
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
            hint = "Show full board with white border"
            if found:
                p = corners.reshape(-1, 2)
                if tuple(p[0]) > tuple(p[-1]):
                    p = p[::-1].copy()
                a, b, c, e = p[[0, 8, 45, 53]]
                length = np.linalg.norm
                stable = previous is not None and length(p - previous, axis=1).mean() < 3
                angles = tilt(p)
                different = all(
                    length(p - old, axis=1).mean() > w * 0.048
                    or length(angles - tilt(old)) > 0.10 for old in views
                )
                if min(length(a-b), length(c-e)) < w * 0.24:
                    hint = "Move closer"
                elif not different:
                    hint = "Move board or change tilt"
                elif 5 <= len(views) < 10 and abs(angles[0]) < 0.08:
                    hint = "Tilt left or right more"
                elif len(views) >= 10 and abs(angles[1]) < 0.06:
                    hint = "Tilt up or down more"
                elif not stable or time.monotonic() - last < 1.2:
                    hint = "Hold still"
                else:
                    views.append(p.copy())
                    last = time.monotonic()
                    print("Captured", len(views), "center", p.mean(0), flush=True)
                    hint = "OK! Move to next pose"
                cv2.drawChessboardCorners(frame, PATTERN, corners, True)
                previous = p
            else:
                previous = None
            cv2.rectangle(frame, (0, 0), (w, 55), (0, 0, 0), -1)
            guide = ("Center and corners", "Tilt left / right", "Tilt up / down")[min(len(views)//5, 2)]
            for y, text in [(21, f"{len(views)}/15   {guide}"), (46, hint)]:
                cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.imshow(TITLE, frame)
            if cv2.waitKey(1) & 255 in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        camera.release()
        cv2.destroyAllWindows()
    k, d = solve(views, (w, h))
    Path("out").mkdir(exist_ok=True)
    np.savez("out/calibration.npz", matrix=k, distortion=d, size=(w, h))
    print("Saved out/calibration.npz")


if __name__ == "__main__":
    main()
