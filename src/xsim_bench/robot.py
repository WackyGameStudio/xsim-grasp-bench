"""Robot definition used by the bench: Franka Emika Panda from MuJoCo Menagerie (see assets/.../SOURCE.md)."""

from __future__ import annotations

import numpy as np

from .paths import ASSETS_DIR

PANDA_DIR = ASSETS_DIR / "franka_emika_panda"
PANDA_MJCF = PANDA_DIR / "panda.xml"
PANDA_SCENE = PANDA_DIR / "scene.xml"

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")

# Tool centre point: 103.4 mm from the flange (hand body origin) along the hand z axis. This is the
# Franka Hand convention and matches the finger pad centres in panda.xml (0.0584 + 0.0445 m).
TCP_BODY = "hand"
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])

# Menagerie keyframe "home" (arm 7 + fingers 2).
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 0.04, 0.04])
