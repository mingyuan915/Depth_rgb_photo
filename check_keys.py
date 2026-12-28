"""Exercise Windows preview shortcuts on the USB camera without replacing user captures."""

import ctypes
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import camera

out = Path("out/key-check")
out.mkdir(parents=True, exist_ok=True)
wait = cv2.waitKey
write = cv2.imwrite
save = camera.write_npz
user32 = ctypes.windll.user32
events = iter("sS Q")
saves = []


def send_key(_delay):
    key = next(events)
    window = user32.GetActiveWindow()
    assert window and not ctypes.windll.imm32.ImmGetContext(window)
    assert user32.PostMessageW(window, 0x102, ord(key), 1)  # WM_CHAR
    return wait(100)


def record(path, prediction):
    save(out / path.name, prediction)
    saves.append(path)


with patch.object(cv2, "waitKey", send_key), patch.object(camera, "write_npz", record), \
     patch.object(cv2, "imwrite", lambda path, image: write(str(out / Path(path).name), image)):
    camera.main()

assert len(saves) == 3
with np.load(out / "camera-depth.npz") as data:
    assert data["depth"].shape == cv2.imread(str(out / "camera-depth.png")).shape[:2]
print("s, S, Space saved and Q exited. Test files in", out)
