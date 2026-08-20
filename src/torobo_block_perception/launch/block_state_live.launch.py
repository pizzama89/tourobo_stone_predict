"""Run the portable RGB-D stone and castle-block perception node."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _validate_model(context):
    model_path = Path(LaunchConfiguration("model_path").perform(context))
    if not model_path.is_file():
        raise RuntimeError(
            f"TorchScript model not found: {model_path}. "
            "Run scripts/import_model.sh before launching."
        )
    return []


def generate_launch_description():
    share = Path(get_package_share_directory("torobo_block_perception"))
    default_model = share / "models" / (
        "yolo26s_blocks_seg_cpu_416.torchscript.pt"
    )
    default_params = share / "config" / "default.yaml"

    model_path = LaunchConfiguration("model_path")
    params_file = LaunchConfiguration("params_file")
    rgb_topic = LaunchConfiguration("rgb_topic")
    depth_topic = LaunchConfiguration("depth_topic")
    camera_info_topic = LaunchConfiguration("camera_info_topic")
    fixed_frame = LaunchConfiguration("fixed_frame")
    use_sim_time = LaunchConfiguration("use_sim_time")
    open_view = LaunchConfiguration("open_view")

    perception = Node(
        package="torobo_block_perception",
        executable="block_state_live",
        name="block_state_live",
        output="screen",
        parameters=[
            params_file,
            {
                "model_path": model_path,
                "rgb_topic": rgb_topic,
                "depth_topic": depth_topic,
                "camera_info_topic": camera_info_topic,
                "stone_fixed_frame": fixed_frame,
                "use_sim_time": use_sim_time,
            },
        ],
        respawn=True,
        respawn_delay=2.0,
        additional_env={
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "1",
        },
    )

    viewer = TimerAction(
        period=2.0,
        actions=[Node(
            package="rqt_image_view",
            executable="rqt_image_view",
            arguments=["/block_state/live_image"],
            name="block_state_image_view",
            output="screen",
            additional_env={"GTK_PATH": "", "SNAP": ""},
            condition=IfCondition(open_view),
        )],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "model_path", default_value=str(default_model),
            description="416px segmentation TorchScript model",
        ),
        DeclareLaunchArgument(
            "params_file", default_value=str(default_params),
            description="Algorithm parameter YAML; copy it before tuning",
        ),
        DeclareLaunchArgument(
            "rgb_topic", default_value="/camera/camera/color/image_raw"
        ),
        DeclareLaunchArgument(
            "depth_topic",
            default_value=(
                "/camera/camera/aligned_depth_to_color/image_raw"
            ),
        ),
        DeclareLaunchArgument(
            "camera_info_topic",
            default_value="/camera/camera/color/camera_info",
        ),
        DeclareLaunchArgument("fixed_frame", default_value="odom"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("open_view", default_value="true"),
        OpaqueFunction(function=_validate_model),
        perception,
        viewer,
    ])
