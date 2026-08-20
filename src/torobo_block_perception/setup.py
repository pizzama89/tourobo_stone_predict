from glob import glob
import os

from setuptools import find_packages, setup


package_name = "torobo_block_perception"


def data_files(pattern):
    return [path for path in glob(pattern) if os.path.isfile(path)]


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            data_files("launch/*.launch.py"),
        ),
        (
            os.path.join("share", package_name, "config"),
            data_files("config/*.yaml"),
        ),
        (
            os.path.join("share", package_name, "models"),
            data_files("models/*"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="RoboPro27",
    maintainer_email="todo@example.com",
    description=(
        "Known-shape RGB-D localization and temporal tracking for Torobo "
        "castle blocks."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "block_state_live = torobo_block_perception.live_node:main",
            "stone_frame_localizer = "
            "torobo_block_perception.stone_frame_localizer:main",
        ],
    },
)
