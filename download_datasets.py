from __future__ import annotations

import os
import subprocess

DATASETS = {
    "RAVDESS": "uwrfkaggler/ravdess-emotional-speech-audio",
    "CREMA-D": "ejlok1/cremad",
    "TESS": "ejlok1/toronto-emotional-speech-set-tess",
    "SAVEE": "ejlok1/surrey-audio-visual-expressed-emotion-savee",
}

OUT_DIR = "datasets"


def run(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, dataset in DATASETS.items():
        target = os.path.join(OUT_DIR, name)
        os.makedirs(target, exist_ok=True)
        run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                dataset,
                "-p",
                target,
                "--unzip",
            ]
        )


if __name__ == "__main__":
    main()
