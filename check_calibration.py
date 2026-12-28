"""Synthetic calibration and camera integration check, without camera access."""

from unittest.mock import patch

import cv2
import numpy as np

from calibrate import GRID, PATTERN, solve
from camera import calibration

board = cv2.imread("assets/checkerboard.png", cv2.IMREAD_GRAYSCALE)
assert cv2.findChessboardCornersSB(cv2.resize(board, (540, 396)), PATTERN)[0]
k = np.array([[640., 0, 320], [0, 640, 240], [0, 0, 1]])
d = np.array([-0.09, 0.03, 0.001, 0.002, 0.])
views = []
for i in range(15):
    rotation = np.array([(i % 5 - 2) * 0.18, (i // 5 - 1) * 0.35, 0.03])
    translation = np.array([i % 4 - 5., i % 3 - 3., 14. + i % 4])
    views.append(cv2.projectPoints(GRID, rotation, translation, k, d)[0].reshape(-1, 2))
matrix, distortion = solve(views, (640, 480))
assert np.allclose(matrix, k, atol=0.01)
assert np.allclose(distortion.ravel(), d, atol=0.001)
with patch("camera.Path.exists", return_value=True), patch("camera.np.load") as load:
    load.return_value.__enter__.return_value = dict(matrix=matrix, distortion=distortion, size=(640, 480))
    fx, maps = calibration((640, 480))
    assert abs(fx - 640) < 0.01 and maps[0].shape[:2] == (480, 640)
    assert calibration((1280, 720)) == (None, None)
