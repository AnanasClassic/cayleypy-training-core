from pathlib import Path

from setuptools import setup


ROOT = Path(__file__).resolve().parent

setup(
    name="unified-permutation-training",
    version="0.1.0",
    description="Config-driven sparse-Q training for permutation puzzles",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Vlad Kuznetsov",
    license="Apache-2.0",
    python_requires=">=3.10",
    install_requires=["torch>=2.1"],
    packages=["unified_training"],
    package_dir={"unified_training": "."},
    package_data={
        "unified_training": [
            "configs/*.json", "assets/*/*.json", "LICENSE", "NOTICE", "PROVENANCE.md"
        ]
    },
    include_package_data=True,
    entry_points={"console_scripts": ["unified-train=unified_training.cli:main"]},
)
