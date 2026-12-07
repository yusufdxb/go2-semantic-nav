from glob import glob

from setuptools import find_packages, setup

package_name = "go2_autolab"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Yusuf Guenena",
    maintainer_email="253617803+yusufdxb@users.noreply.github.com",
    description="Autonomous lab runner motion path over the MOSAIC GO2 safety layer.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "primitive_server = go2_autolab.primitive_server:main",
        ],
    },
)
