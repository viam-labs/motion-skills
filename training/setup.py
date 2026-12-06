from setuptools import find_packages, setup

setup(
    name="motion-skills-training",
    version="0.1.0",
    packages=find_packages(),
    package_data={"model": ["skills/*.json"]},
    install_requires=[
        # an archive URL, not git+: the training containers have no git
        "viam-training-kit @ https://github.com/viam-devrel/viam-training-kit/archive/2b8f710357351b9bbe9166f305f3334012ef1242.tar.gz",
        "movement-primitives>=0.9",
        "pytransform3d>=3.6",
    ],
)
