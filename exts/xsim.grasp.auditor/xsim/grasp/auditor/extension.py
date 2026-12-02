"""Omniverse Kit Extension UI for auditing and fixing MJCF->USD articulation physics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .logic import apply_stage_fixups, audit_stage, ensure_xsim_bench_on_path

ensure_xsim_bench_on_path()
from xsim_bench.kinematics.mjcf import load_mjcf  # noqa: E402
from xsim_bench.robot import PANDA_MJCF  # noqa: E402

try:
    import omni.ext  # type: ignore
    import omni.ui as ui  # type: ignore
    import omni.usd  # type: ignore

    _HAS_OMNI = True
except ImportError:  # pragma: no cover - exercised outside Kit runtime
    _HAS_OMNI = False

    class _FallbackExt:
        pass

    class omni:  # type: ignore
        class ext:
            IExt = _FallbackExt


class XsimGraspAuditorExtension(omni.ext.IExt):
    """Kit window allowing users to audit the current USD stage against MJCF and apply fixups."""

    WINDOW_TITLE = "XSim USD Physics Auditor"

    def __init__(self) -> None:
        self._window: Any = None
        self._mjcf_model: Any = None
        self._root_model: Any = None
        self._status_label: Any = None
        self._details_label: Any = None

    def on_startup(self, _ext_id: str) -> None:
        if not _HAS_OMNI:
            return
        self._window = ui.Window(self.WINDOW_TITLE, width=480, height=340)
        with self._window.frame:
            with ui.VStack(spacing=8, height=0):
                ui.Label("MJCF -> USD Physics Auditor & Fixup", height=22)
                with ui.HStack(height=24, spacing=6):
                    ui.Label("MJCF Path:", width=90)
                    self._mjcf_model = ui.SimpleStringModel(str(PANDA_MJCF))
                    ui.StringField(model=self._mjcf_model)
                with ui.HStack(height=24, spacing=6):
                    ui.Label("USD Root:", width=90)
                    self._root_model = ui.SimpleStringModel("/World/panda")
                    ui.StringField(model=self._root_model)
                with ui.HStack(height=28, spacing=8):
                    ui.Button("Audit Stage", clicked_fn=self._on_audit)
                    ui.Button("Apply MJCF Fixups", clicked_fn=self._on_apply)
                self._status_label = ui.Label("Ready.", height=22)
                self._details_label = ui.Label("", word_wrap=True)

    def on_shutdown(self) -> None:
        if self._window is not None:
            self._window.destroy()
            self._window = None

    def _current_stage(self):
        return omni.usd.get_context().get_stage()

    def _on_audit(self) -> None:
        stage = self._current_stage()
        if stage is None:
            self._status_label.text = "No open USD stage."
            return
        mjcf = Path(self._mjcf_model.as_string)
        root = self._root_model.as_string
        report = audit_stage(stage, root, load_mjcf(mjcf))
        self._status_label.text = f"Audit: {report.matches} match, {report.mismatches} mismatch"
        bad = [r for r in report.rows if r.status != "match"]
        self._details_label.text = "\n".join(
            f"{r.joint}.{r.field}: expected={r.expected}, actual={r.actual} ({r.status})"
            for r in bad[:10]
        ) or "All audited drive/armature attributes match MJCF."

    def _on_apply(self) -> None:
        stage = self._current_stage()
        if stage is None:
            self._status_label.text = "No open USD stage."
            return
        mjcf = Path(self._mjcf_model.as_string)
        root = self._root_model.as_string
        result = apply_stage_fixups(stage, root, mjcf)
        before = result["before"]
        after = result["after"]
        self._status_label.text = (
            f"Applied fixups to {result['changes_count']} joints: "
            f"mismatches {before['mismatches']} -> {after['mismatches']}"
        )
        self._details_label.text = "Stage updated from MJCF source values."
