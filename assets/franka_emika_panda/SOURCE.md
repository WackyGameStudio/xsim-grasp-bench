# Source

Unmodified subset of the Franka Emika Panda model from MuJoCo Menagerie.

| Item | Value |
| :--- | :--- |
| Upstream | https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda |
| Commit | `eea4c7431b63da8278b0ff31638e0b0e941cec0e` (2026-11-23) |
| License | Apache License 2.0 (`LICENSE` in this directory) |
| Derived from (upstream README) | franka_ros `franka_description` URDF |
| Copied | `panda.xml`, `scene.xml`, `assets/` (67 mesh files), `LICENSE`, `README.md`, `CHANGELOG.md` |
| Not copied | `hand.xml`, `panda_nohand.xml`, `mjx_*.xml`, `panda.png` |

SHA-256 (identical to the upstream git blobs, LF line endings):

```
c047a49f3c770ff2393e2a74f7e0fbd9d99080a305407254f8ff53ac053cde3b  panda.xml
d3933265c01e4301f192163364b2389013c283a9b1645ab158da8a5d837789a7  scene.xml
a6cba85bc92e0cff7a450b1d873c0eaa2e9fc96bf472df0247a26bec77bf3ff9  LICENSE
```

All 72 copied files were byte-compared with `git show <commit>:franka_emika_panda/<file>` (Windows `core.autocrlf` would otherwise rewrite the text and OBJ files). `.gitattributes` keeps them LF on checkout. No file here is edited. Simulator-specific corrections (for example after USD conversion) live in project code, not in these files.
