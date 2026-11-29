"""One-time download of the two pinned local assistants."""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    for folder, repo, revision in (
        (
            "owlv2",
            "google/owlv2-base-patch16-ensemble",
            "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        ),
        (
            "sam2",
            "facebook/sam2.1-hiera-tiny",
            "de431c4043854a71d8101e17995dfe596bf101a5",
        ),
    ):
        snapshot_download(
            repo,
            revision=revision,
            local_dir=root / folder,
            allow_patterns=[
                "*.json",
                "*.txt",
                "model.safetensors",
                "LICENSE*",
                "README.md",
            ],
        )


if __name__ == "__main__":
    main()
