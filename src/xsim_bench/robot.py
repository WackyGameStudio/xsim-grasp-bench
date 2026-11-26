"""Robot definition used by the bench: Franka Emika Panda from MuJoCo Menagerie (see assets/.../SOURCE.md)."""

from __future__ import annotations

import numpy as np

from .paths import ASSETS_DIR

PANDA_DIR = ASSETS_DIR / "franka_emika_panda"
PANDA_MJCF = PANDA_DIR / "panda.xml"
PANDA_SCENE = PANDA_DIR / "scene.xml"

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")

# Tool centre point: 103.4 mm from the flange (hand body origin) along the hand z axis (Franka Hand convention).
# In panda.xml the fingertip pad boxes are centred about 0.5 mm closer to the flange (0.0584 + 0.0445 = 0.1029 m).
# The grasp targets put the TCP at the cube centre, so the pads close 0.5 mm above it; this is fixed for all
# simulators and recorded here because the centring criterion (success_radius) is sensitive to it.
TCP_BODY = "hand"
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])

# Menagerie keyframe "home" (arm 7 + fingers 2).
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 0.04, 0.04])
