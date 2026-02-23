from setuptools import find_packages, setup


setup(
    name="x-harvest-b2",
    version="0.1.0",
    description="Harvest X profile and post metadata via proxy and upload to Backblaze B2.",
    packages=find_packages(include=["x_harvest", "x_harvest.*", "training", "training.*"]),
    install_requires=[
        "boto3>=1.34.0",
        "python-dotenv>=1.0.0",
        "requests>=2.32.0",
    ],
    extras_require={
        "train": [
            "numpy>=1.26.0",
            "torch>=2.2.0",
            "transformers>=4.45.0",
            "sentence-transformers>=3.0.0",
            "Pillow>=10.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "x-harvest=x_harvest.cli:main",
            "x-harvest-train=x_harvest.train_cli:main",
        ]
    },
)
