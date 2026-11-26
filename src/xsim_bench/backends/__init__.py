"""Simulator backends. Each imports its simulator lazily so the core stays numpy-only."""

from .base import Backend, SimState


def make_backend(name: str, spec, **kwargs) -> Backend:
    if name == "mujoco":
        from .mujoco_backend import MujocoBackend

        return MujocoBackend(spec, **kwargs)
    if name == "isaac":
        from .isaac_backend import IsaacBackend

        return IsaacBackend(spec, **kwargs)
    raise ValueError(f"unknown backend {name!r}")


__all__ = ["Backend", "SimState", "make_backend"]
