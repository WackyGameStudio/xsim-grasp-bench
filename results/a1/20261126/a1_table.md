| group | item | expected (MJCF) | USD as imported | PhysX before fix | PhysX after fix | verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| mass (kg) | all 11 | | | | | match |
| principal inertia (rel. err) | all 11 | | | | | match |
| COM offset (m) | all 11 | | | | | match |
| joint limits (rad / m) | all 9 | | | | | match |
| drive stiffness (N*m/rad) | joint1 | 4500 | 4500 | 2.578e+05 | 4500 | fixed |
| drive stiffness (N*m/rad) | joint2 | 4500 | 4500 | 2.578e+05 | 4500 | fixed |
| drive stiffness (N*m/rad) | joint3 | 3500 | 3500 | 2.005e+05 | 3500 | fixed |
| drive stiffness (N*m/rad) | joint4 | 3500 | 3500 | 2.005e+05 | 3500 | fixed |
| drive stiffness (N*m/rad) | joint5 | 2000 | 2000 | 1.146e+05 | 2000 | fixed |
| drive stiffness (N*m/rad) | joint6 | 2000 | 2000 | 1.146e+05 | 2000 | fixed |
| drive stiffness (N*m/rad) | joint7 | 2000 | 2000 | 1.146e+05 | 2000 | fixed |
| drive damping (N*m*s/rad) | joint1 | 451 | 450 | 2.578e+04 | 451 | fixed |
| drive damping (N*m*s/rad) | joint2 | 451 | 450 | 2.578e+04 | 451 | fixed |
| drive damping (N*m*s/rad) | joint3 | 351 | 350 | 2.005e+04 | 351 | fixed |
| drive damping (N*m*s/rad) | joint4 | 351 | 350 | 2.005e+04 | 351 | fixed |
| drive damping (N*m*s/rad) | joint5 | 201 | 200 | 1.146e+04 | 201 | fixed |
| drive damping (N*m*s/rad) | joint6 | 201 | 200 | 1.146e+04 | 201 | fixed |
| drive damping (N*m*s/rad) | joint7 | 201 | 200 | 1.146e+04 | 201 | fixed |
| drive force limit | joint1 | 87 | 87 | 87 | 87 | match |
| drive force limit | joint2 | 87 | 87 | 87 | 87 | match |
| drive force limit | joint3 | 87 | 87 | 87 | 87 | match |
| drive force limit | joint4 | 87 | 87 | 87 | 87 | match |
| drive force limit | joint5 | 12 | 12 | 12 | 12 | match |
| drive force limit | joint6 | 12 | 12 | 12 | 12 | match |
| drive force limit | joint7 | 12 | 12 | 12 | 12 | match |
| drive force limit | finger_joint1 | 50 | inf | 3.403e+38 | 50 | fixed |
| drive force limit | finger_joint2 | 50 | inf | 3.403e+38 | 50 | fixed |
| armature | joint1 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | joint2 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | joint3 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | joint4 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | joint5 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | joint6 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | joint7 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | finger_joint1 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| armature | finger_joint2 | 0.1 | physx —, newton 0.1 | 0 | 0.1 | fixed |
| passive joint damping (folded into drive) | joint1 | 1 | newton 0.01745 | 2.533e+04 | 1 | fixed |
| passive joint damping (folded into drive) | joint2 | 1 | newton 0.01745 | 2.533e+04 | 1 | fixed |
| passive joint damping (folded into drive) | joint3 | 1 | newton 0.01745 | 1.97e+04 | 1 | fixed |
| passive joint damping (folded into drive) | joint4 | 1 | newton 0.01745 | 1.97e+04 | 1 | fixed |
| passive joint damping (folded into drive) | joint5 | 1 | newton 0.01745 | 1.126e+04 | 1 | fixed |
| passive joint damping (folded into drive) | joint6 | 1 | newton 0.01745 | 1.126e+04 | 1 | fixed |
| passive joint damping (folded into drive) | joint7 | 1 | newton 0.01745 | 1.126e+04 | 1 | fixed |
| passive joint damping (folded into drive) | finger_joint1 | 1 | newton 1 | -5 | 1 | fixed |
| passive joint damping (folded into drive) | finger_joint2 | 1 | newton 1 | -5 | 1 | fixed |
| drive stiffness (N/m) | finger_joint1 | 50 | 0 | 0 | 50 | fixed |
| drive stiffness (N/m) | finger_joint2 | 50 | 0 | 0 | 50 | fixed |
| drive damping (N*s/m) | finger_joint1 | 6 | 0 | 0 | 6 | fixed |
| drive damping (N*s/m) | finger_joint2 | 6 | 0 | 0 | 6 | fixed |
| finger coupling | equality finger_joint1 = finger_joint2 | coupled | NewtonMimicAPI on 1 joint(s) | finger_joint1 0.0005381, finger_joint2 0.0005381, coupled True | finger_joint1 7.861e-07, finger_joint2 7.856e-07, coupled True | match |
| dynamics vs MuJoCo | hold home 1 s, max arm error (mrad) | 6.582 | — | 0.619 | 6.802 | fixed |
| dynamics vs MuJoCo | joint4 +0.3 rad step, max arm error after 1 s (mrad) | 6.119 | — | 0.6368 | 6.339 | fixed |
