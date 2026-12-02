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

## ADR-006: Shared Optical Camera Model & Top-Face Depth Pose Estimation (`V1`–`V2`)
- **Context:** Angled overhead RGB-D cameras bias a naive 3D point-cloud centroid toward the front side face by ~10 mm, and USD cameras default to a 1.0 m near clipping plane that clips tabletop manipulation objects at ~0.77 m.
- **Decision:** Define a single NumPy `CameraSpec` (`K`, `T_world_opt`, MuJoCo OpenGL `xyaxes`, USD `focalLength` + `0.05 m` near clip) and filter unprojected object points to the top face (`z >= z_top - 8 mm`) before 2D oriented bounding-box fitting (`perception/estimator.py`).
- **Consequences:** MuJoCo and Isaac Sim depth unprojection agree within `0.147 mm` (p50) without oracle poses, enabling clean Vision-in-the-Loop grasping (`>= 96%` MuJoCo, `100%` Isaac Sim) and reproducible depth-noise / Hand-Eye calibration sensitivity sweeps.

## ADR-007: Capsule-AABB BiRRT Obstacle Avoidance & Contact-Aware Closed-Loop Control (`M1`)
- **Context:** Open-loop straight joint-space interpolation collides 100% against a `0.16 m` central barrier during low-lift transit, while open-loop grasping on the X2 friction-mass boundary provides no slip/contact-force observability.
- **Decision:** Add conservative Panda link capsules (`planning/collision.py`), a seeded 7-DoF BiRRT + shortcut smoother (`planning/rrt.py`) over `PickPlaceSpec` (`cube`, `cylinder`, `box`), and a real-time contact-force/finger-gap controller (`control/closed_loop.py`) using `SimState.finger_contact_force`.
- **Consequences:** Eliminates barrier collisions (`100% -> 0%`) across all three object geometries while quantifying the physical gripper force boundary (`~2.85 N` max contact in Menagerie Panda).

## ADR-008: C++20 ROS 2 Kinematics/Controller Parity & MoveIt 2 Configuration (`C1`)
- **Context:** Production manipulation controllers require low-jitter C++ real-time execution, collision-aware URDF/SRDF descriptions, and standard ROS 2 perception topics (`/camera/camera_info`, `/camera/points`, `/detected_object_pose`).
- **Decision:** Implement zero-external-dependency C++20 Panda FK, 6x7 geometric Jacobian, and null-space DLS IK in `ros2/xsim_grasp_cpp` verified against Python golden vectors (`< 1e-12 m` in `gtest`), add a 200 Hz `TrajectoryControllerNode`, pin MuJoCo's GLX context to a dedicated single worker thread in `panda_sim_node`, and ship MoveIt 2 configs (`config/moveit/`).
- **Consequences:** Achieves `13.7 us` median IK latency (`50.7 kHz`, `773x` over NumPy) and full vision-to-C++-to-`FollowJointTrajectory` E2E execution in ROS 2 Jazzy.

## ADR-009: Unified USD Stage QA (`xsim.grasp.auditor` v2) & `xsim-sdg/v1` Dataset Schema
- **Context:** Asset correctness in simulation pipelines spans articulation drives, camera intrinsics/clipping ranges, and collision/physics material bindings, alongside reproducible synthetic RGB-D dataset generation.
- **Decision:** Extend `xsim.grasp.auditor` to audit `UsdGeom.Camera` and `UsdPhysics.CollisionAPI` + `MaterialAPI` bindings, and standardize RGB + 16-bit mm Depth + Segmentation + 2D/3D BBox export under `xsim-sdg/v1`.
- **Consequences:** Catches both articulation unit bugs (29 -> 0 mismatches) and USD camera near-clip defects automatically before synthetic data export or policy evaluation.
