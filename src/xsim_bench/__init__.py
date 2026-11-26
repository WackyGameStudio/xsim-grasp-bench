"""Cross-simulator grasp verification bench (MuJoCo vs Isaac Sim).

The core (kinematics, control, metrics) depends on numpy only so it can run inside any simulator's Python.
Simulator-specific code lives in modules that import the simulator lazily.
"""

__version__ = "0.1.0"
