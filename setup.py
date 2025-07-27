"""
Setup script for Enhanced DTA Project
"""

from setuptools import setup, find_packages
import os

# Read README for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="enhanced-dta-prediction",
    version="1.0.0",
    author="Enhanced Team",
    author_email="prathamcoder1@gmail.com",
    description="Enhanced Drug-Target Affinity Prediction with 8GB VRAM Optimization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/enhanced-dta/enhanced-dta-prediction",
    project_urls={
        "Bug Tracker": "https://github.com/enhanced-dta/enhanced-dta-prediction/issues",
        "Documentation": "https://github.com/enhanced-dta/",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.7.0",
            "flake8>=6.0.0",
            "isort>=5.12.0",
            "mypy>=1.5.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
            "myst-parser>=2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "enhanced-dta-download=scripts.download_data:main",
            "enhanced-dta-train=scripts.train_ensemble:main",
            "enhanced-dta-predict=scripts.run_inference:main",
            "enhanced-dta-evaluate=scripts.evaluate_models:main",
        ],
    },
    include_package_data=True,
    package_data={
        "enhanced_dta": [
            "config/*.yaml",
            "config/*.json",
        ],
    },
    zip_safe=False,
)
