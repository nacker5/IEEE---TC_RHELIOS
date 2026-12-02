#!/usr/bin/env python3
"""
Setup configuration for the RHELIOS hydrological optimization package.
"""

from setuptools import setup, find_packages

setup(
    name="rhelios",
    version="1.0.0",
    author="Research Team",
    author_email="anonymous@anonymous.com",
    description="Attack-Resilient Online Hydrological Optimization Framework",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/nacker5/IEEE-Transactions-on-Cybernetics_RHELIOS/",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Hydrology",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.6.0",
        "matplotlib>=3.3.0"
    ],
)
