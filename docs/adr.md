# Architecture Decision Records (Cross-Sim Grasp Bench)

## ADR-001: Open-Loop External Controller & Single MJCF Source of Truth
- **Context:** Feedback controllers absorb simulator dynamics differences, and separate robot asset files introduce silent model drift.
- **Decision:** Keep the DLS IK + minimum-jerk grasp planner outside both simulators as a pure NumPy precomputed joint-target table, and derive all PhysX fixups programmatically from the pinned Menagerie `panda.xml` rather than hardcoding gains.
- **Consequences:** Any divergence in X1/X2 comes strictly from physics/contact modeling or asset conversion, and A1 proves 90/90 parameter parity before comparing grasps.

## ADR-002: Per-Episode PhysX Scene Rebuild for Determinism
- **Context:** Initial Isaac Sim R1 runs showed episode trajectories depending on prior episodes due to persistent PhysX contact/warm-start caches.
- **Decision:** Stop/play the simulation timeline and rebuild the PhysX scene per episode.
- **Consequences:** Achieved bit-exact same-machine trajectory hashes (`d1163cbb...`) on Isaac Sim across repeated runs.

## ADR-003: Cross-OS CI Tolerance Gate vs Same-OS SIMD Pinning
- **Context:** Multi-machine GitHub Actions R1 runs differed bitwise despite identical replayed joint plans.
- **Decision:** Isolate OpenBLAS `DYNAMIC_ARCH` (`OPENBLAS_CORETYPE=Haswell`) and NumPy AVX-512 dispatch (`NPY_DISABLE_CPU_FEATURES`), proving within-OS bitwise reproduction across distinct EPYC CPUs while enforcing outcome parity + `1e-6` metric tolerance across Linux/Windows MuJoCo builds.
- **Consequences:** Catches real regressions automatically on every push without false failures from platform math libraries.

## ADR-004: Packaging A1 Audit/Fixups as a Reusable Omniverse Kit Extension (`xsim.grasp.auditor`)
- **Context:** The 57.3× rad/deg drive gain error and missing armature/tendon drives affect any MJCF-imported USD articulation, not just headless benchmark runs.
- **Decision:** Expose the MJCF-vs-USD stage auditor and fixup layer as a standalone Kit Extension (`exts/xsim.grasp.auditor`) implementing `omni.ext.IExt` + `omni.ui.Window`, tested both with pure-Python unit tests and live headless Isaac Sim 6.2 verification (`audit_ext`).
- **Consequences:** Engineers opening converted USD scenes in Isaac Sim / Kit can audit and fix drive mismatches interactively or in CI pipelines.

## ADR-005: Standard ROS 2 Jazzy `FollowJointTrajectory` & URDF Parity Boundary
- **Context:** Robot manipulation stacks typically interface through `robot_state_publisher`, URDF, `/joint_states`, and `control_msgs/action/FollowJointTrajectory`.
- **Decision:** Author a clean kinematic URDF (`urdf/panda.urdf`) tested to match MJCF FK within `1e-6 m` across random configurations (`test_urdf_fk_parity.py`) and wrap `MujocoBackend` behind a `FollowJointTrajectory` Action Server (`panda_sim_node.py`).
- **Consequences:** Enables standard ROS 2 planning/control clients (`grasp_client_node.py`) and `ros2 bag` inspection without modifying the core sim-to-sim benchmark loop.
