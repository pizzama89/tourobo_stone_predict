"""Run perception with the separately maintained torobo_sim workspace."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():
    perception_share = Path(
        get_package_share_directory("torobo_block_perception")
    )
    gazebo_share = Path(get_package_share_directory("torobo_gazebo"))
    camera = LaunchConfiguration("camera")
    model_path = LaunchConfiguration("model_path")
    params_file = LaunchConfiguration("params_file")
    open_view = LaunchConfiguration("open_view")
    teleop_launch = gazebo_share / "launch" / (
        "robocon_field_safe_teleop.launch.py"
    )
    perception_launch = perception_share / "launch" / (
        "block_state_live.launch.py"
    )
    field_world = gazebo_share / "worlds" / "robocon_field.sdf"

    return LaunchDescription([
        DeclareLaunchArgument(
            "model_path",
            default_value=str(
                perception_share
                / "models"
                / "yolo26s_blocks_seg_cpu_416.torchscript.pt"
            ),
        ),
        DeclareLaunchArgument(
            "params_file",
            default_value=str(
                perception_share / "config" / "default.yaml"
            ),
            description="Algorithm parameter YAML",
        ),
        DeclareLaunchArgument("spawn_x", default_value="8.7"),
        DeclareLaunchArgument("spawn_y", default_value="2.5"),
        DeclareLaunchArgument(
            "camera", default_value="rear", choices=["rear", "front"]
        ),
        DeclareLaunchArgument(
            "spawn_yaw",
            default_value=PythonExpression([
                "'3.14159265359' if '", camera,
                "' == 'rear' else '0.0'",
            ]),
        ),
        DeclareLaunchArgument("open_view", default_value="true"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(teleop_launch)),
            launch_arguments={
                "spawn_x": LaunchConfiguration("spawn_x"),
                "spawn_y": LaunchConfiguration("spawn_y"),
                "spawn_yaw": LaunchConfiguration("spawn_yaw"),
                "d435i_reference_model": "true",
            }.items(),
        ),
        TimerAction(
            period=2.0,
            actions=[ExecuteProcess(
                cmd=[
                    "ign", "topic",
                    "-t", "/gazebo/starting_world",
                    "-m", "ignition.msgs.StringMsg",
                    "-p", f'data: "{field_world}"',
                ],
                name="select_robocon_world",
                output="screen",
            )],
        ),
        TimerAction(
            period=3.0,
            actions=[IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(perception_launch)),
                launch_arguments={
                    "model_path": model_path,
                    "params_file": params_file,
                    "rgb_topic": ["/", camera, "_camera/color/image_raw"],
                    "depth_topic": [
                        "/", camera, "_camera/depth/image_rect_raw"
                    ],
                    "camera_info_topic": [
                        "/", camera, "_camera/color/camera_info"
                    ],
                    "fixed_frame": "odom",
                    "use_sim_time": "true",
                    "open_view": open_view,
                }.items(),
            )],
        ),
    ])
