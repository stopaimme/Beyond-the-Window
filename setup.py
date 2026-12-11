# Modified/integrated for Beyond-the-Window.

from setuptools import find_packages, setup

setup(
    name="beyond-the-window",
    version="0.1.0",
    description="State memory for long-horizon streaming and interactive video generation",
    packages=find_packages(),
    python_requires=">=3.10",
    license_files=["LICENSE"],
)
