from setuptools import setup, find_packages

setup(
    name="banditsched",
    version="0.1.0",
    description="Contextual Bandits for Data Scheduling in Reasoning RL",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1",
        "transformers>=4.40",
        "numpy>=1.24",
        "scipy>=1.10",
        "scikit-learn>=1.3",
        "pyyaml>=6.0",
        "tqdm",
    ],
    extras_require={
        "train": ["vllm>=0.4", "deepspeed>=0.14", "accelerate>=0.30"],
        "dev": ["pytest", "black", "ruff"],
    },
)