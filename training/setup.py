from setuptools import find_packages, setup

setup(
    name="motion-skills-training",
    version="0.1.0",
    packages=find_packages(),
    package_data={"model": ["skills/*.json"]},
    install_requires=[
        "viam-training-kit @ git+https://github.com/viam-devrel/viam-training-kit",
        "movement-primitives>=0.9",
        "pytransform3d>=3.6",
    ],
)
