# Architecture

## Live data flow

```text
aligned RGB-D + CameraInfo + fixed-frame TF
  -> YOLO instance segmentation
  -> foreground exclusion and known 600x600x199 mm stone fit
  -> robust fixed-frame temporal stone estimator
  -> per-instance Depth extraction
  -> known 218.5x210x292 mm cuboid hypotheses
  -> fixed-frame piecewise-static block estimator and ID association
  -> remaining/fallen/ambiguous relation
  -> image + strict JSON + conservative TARGET
```

Camera optical coordinates follow ROS image convention: `x` right, `y` down,
`z` forward. The stone frame origin is the top centre of the 600 mm square
stone, with local `z` upward. Fixed state is stored as `T_fixed_stone` and
`T_fixed_block`; output poses are reprojected into the current camera and stone
frames at each image timestamp.

TARGET is permitted only for a current accepted, quality-qualified block anchor
while both stone and block estimators satisfy their current lock, uncertainty,
innovation and stability gates. Predicted, occluded, moving, reacquiring and
ambiguous results remain display-only.

## Optional simulator contract

`torobo_sim_teleop.launch.py` does not copy simulator packages. It loads the
`torobo_gazebo` underlay and expects:

```text
/rear_camera/color/image_raw
/rear_camera/depth/image_rect_raw
/rear_camera/color/camera_info
/clock
TF: odom -> rear_d435i_optical_frame
```

The portable live launch does not depend on `torobo_gazebo` and can be built on
the real robot independently.
