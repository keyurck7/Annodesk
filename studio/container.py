"""Prepare pinned model files in the Compose volume, then start the service."""

import hashlib
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

from .fetch_weights import prepare_assistants

CHECKPOINT_SHA256 = "c81f7538a7e4e7e8578b108c6c0238d4eeec335ac26f38c386b1603d5aa98d32"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_checkpoint(root: Path, seed: Path) -> None:
    checkpoint = root / "annodesk" / "best.pt"
    if checkpoint.is_file() and sha256(checkpoint) == CHECKPOINT_SHA256:
        return

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    supplied = seed / "annodesk" / "best.pt"
    if not supplied.is_file():
        raise FileNotFoundError(
            "The Annodesk checkpoint is missing. Use the supplied submission ZIP "
            "or extract Annodesk_Epoch56.zip into the repository root so that "
            "models/annodesk/best.pt exists."
        )

    with supplied.open("rb") as source, NamedTemporaryFile(
        dir=checkpoint.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            shutil.copyfileobj(source, stream)
            stream.close()
            if sha256(temporary) != CHECKPOINT_SHA256:
                raise ValueError("Annodesk checkpoint SHA-256 differs from the release.")
            temporary.replace(checkpoint)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    root = Path(os.environ["ANNODESK_MODELS"])
    seed = Path(os.getenv("ANNODESK_SEED_MODELS", "/seed"))
    try:
        prepare_checkpoint(root, seed)
        prepare_assistants(root)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Annodesk model setup failed: {error}") from error

    command = sys.argv[1:]
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
