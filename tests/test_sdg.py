from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from xsim_bench.perception.sdg import export_sdg_dataset  # noqa: E402


def test_sdg_exporter_writes_valid_schema_and_depth_png(tmp_path) -> None:
    summary = export_sdg_dataset("mujoco", tmp_path, n=3, seed=5, shape="cube")
    assert summary["schema"] == "xsim-sdg/v1"
    assert summary["frames"] == 3
    assert summary["valid_masks"] == 3
    assert summary["valid_estimates"] == 3

    frames_path = tmp_path / "frames.jsonl"
    assert frames_path.is_file()
    lines = [json.loads(line) for line in frames_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    for row in lines:
        assert (tmp_path / row["rgb"]).is_file()
        assert (tmp_path / row["depth_u16_mm"]).is_file()
        assert (tmp_path / row["seg_mask"]).is_file()
        assert len(row["bbox_2d_xyxy"]) == 4
        assert len(row["bbox_3d_world"]) == 8
        depth_u16 = np.asarray(Image.open(tmp_path / row["depth_u16_mm"]))
        assert depth_u16.dtype == np.uint16
        assert depth_u16.max() > 100  # > 10 cm in mm
