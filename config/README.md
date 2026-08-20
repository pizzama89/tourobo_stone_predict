# Local parameter profiles

Copy the installed source default before tuning:

```bash
cp ../src/torobo_block_perception/config/default.yaml my_robot.yaml
```

Profiles in this folder may be committed when they contain only non-secret
robot calibration and perception thresholds. Do not store credentials,
recordings, serial numbers that should remain private, or model weights here.
