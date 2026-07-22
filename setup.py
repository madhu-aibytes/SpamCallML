"""
Setup script for Spam Call ML package
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="spam-call-ml",
    version="1.0.0",
    author="AI Developer",
    description="Machine learning project to detect and classify spam calls",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/madhu-aibytes/SpamCallML",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
    install_requires=[
        "pandas>=2.0.3",
        "numpy>=1.24.3",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.2",
        "seaborn>=0.12.2",
        "joblib>=1.0.0",
    ],
    extras_require={
        "dev": [
            "jupyter>=1.0.0",
            "pytest>=7.0.0",
        ],
    },
)
