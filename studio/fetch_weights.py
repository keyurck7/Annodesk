"""Download the pinned local assistant snapshots and reuse them on restart."""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

# Include the exact revision in the ready stamp. Changing a revision invalidates it.
ASSISTANTS = (
    (
        "owlv2",
        "google/owlv2-base-patch16-ensemble",
        "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
        ("config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"),
    ),
    (
        "sam2",
        "facebook/sam2.1-hiera-tiny",
        "de431c4043854a71d8101e17995dfe596bf101a5",
        "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
        ("config.json", "preprocessor_config.json", "processor_config.json"),
    ),
)


def prepare_assistants(root: Path) -> None:
    for folder, repo, revision, expected_hash, required in ASSISTANTS:
        directory = root / folder
        weights = directory / "model.safetensors"
        marker = directory / f".annodesk-{revision}"
        if not marker.is_file() or not weights.is_file() or any(
            not (directory / filename).is_file() for filename in required
        ):
            print(f"Preparing local {repo} ({revision}).", flush=True)
            snapshot_download(
                repo,
                revision=revision,
                local_dir=directory,
                allow_patterns=["*.json", "*.txt", "model.safetensors", "LICENSE*", "README.md"],
            )
        with weights.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(
                f"{weights} failed checksum verification. Remove the damaged file and restart."
            )
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise ValueError(f"Incomplete model files for {repo}: {', '.join(missing)}")
        marker.touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare_assistants(parser.parse_args().root)


if __name__ == "__main__":
    main()
