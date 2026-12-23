import subprocess
import sys


def instalar_dependencias():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "timm==1.0.12",
            "huggingface_hub>=0.26,<1.0",
            "safetensors>=0.4,<1.0",
            "matplotlib",
            "pandas",
            "tqdm",
        ],
        check=True,
    )


if __name__ == "__main__":
    instalar_dependencias()