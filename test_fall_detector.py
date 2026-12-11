import importlib.util
import sys
from collections import deque
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest


def _load_fall_detector():
    # Mock mediapipe (and cv2 if missing) so tests run without webcam/GPU/Python 3.11
    if "mediapipe" not in sys.modules:
        mp_mock = ModuleType("mediapipe")
        mp_mock.solutions = MagicMock()  # type: ignore[attr-defined]
        sys.modules["mediapipe"] = mp_mock

    if "cv2" not in sys.modules:
        cv2_mock = ModuleType("cv2")
        cv2_mock.FONT_HERSHEY_SIMPLEX = 0  # type: ignore[attr-defined]
        cv2_mock.line = MagicMock()  # type: ignore[attr-defined]
        cv2_mock.putText = MagicMock()  # type: ignore[attr-defined]
        cv2_mock.rectangle = MagicMock()  # type: ignore[attr-defined]
        sys.modules["cv2"] = cv2_mock

    path = Path(__file__).parent / "fall-detector.py"
    spec = importlib.util.spec_from_file_location("fall_detector", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fd = _load_fall_detector()


@pytest.fixture(autouse=True)
def reset_globals():
    fd.alarm = False # type: ignore[assignment]
    fd.hip_history = deque(maxlen=15) # type: ignore[assignment]


def test_calculate_low_visibility_and_calibrating():
    alarm, status = fd.calculate(0.5, 0.2, 0.5, 0.5, 0.8, 0.9, 0.3, 0.9)
    assert status == "Cant See Full Body"
    assert alarm is False

    fd.hip_history.extend([0.5] * 5)
    alarm, status = fd.calculate(0.5, 0.2, 0.5, 0.5, 0.8, 0.9, 0.9, 0.9)
    assert status == "CALIBRATING..."


def test_calculate_postures_and_fall():
    fd.hip_history.extend([0.5] * 15)

    # Standing: ratio >= 0.55
    alarm, status = fd.calculate(0.5, 0.2, 0.5, 0.5, 0.8, 0.9, 0.9, 0.9)
    assert (alarm, status) == (False, "STANDING")

    # Sitting: ratio < 0.55
    alarm, status = fd.calculate(0.5, 0.2, 0.5, 0.5, 0.55, 0.9, 0.9, 0.9)
    assert (alarm, status) == (False, "SITTING")

    # Lying down: horizontal_spine > vertical_spine
    alarm, status = fd.calculate(0.2, 0.5, 0.7, 0.52, 0.55, 0.9, 0.9, 0.9)
    assert status == "LYING DOWN"

    # Possible Fall: hip_y - hip_history[0] > 0.35
    fd.hip_history.clear()
    fd.hip_history.extend([0.1] * 15)
    alarm, status = fd.calculate(0.5, 0.2, 0.5, 0.6, 0.9, 0.9, 0.9, 0.9)
    assert (alarm, status) == (True, "Possible Fall")


def test_draw_dashboard_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = fd.draw_dashboard(frame, "STANDING", False)
    assert out.shape == (480, 640 + 380, 3)
    assert out.dtype == np.uint8
