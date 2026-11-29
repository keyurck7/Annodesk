"""Bootstrap the local workbench. Run with Python 3.11 or 3.12."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
EXPECTED = "c81f7538a7e4e7e8578b108c6c0238d4eeec335ac26f38c386b1603d5aa98d32"


def main():
    os.chdir(ROOT)
    models = Path(os.getenv("ANNODESK_MODELS", ROOT / "models")).resolve()
    checkpoint = models / "annodesk/best.pt"
    if not checkpoint.is_file():
        raise SystemExit(
            f"Place the Annodesk release checkpoint at {checkpoint}. See README.md."
        )
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != EXPECTED:
        raise SystemExit(
            "Release checkpoint checksum differs. See README for custom checkpoint setup."
        )
    env = ROOT / ".annodesk-env"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.create(env, with_pip=True)
    lock = hashlib.sha256(
        (ROOT / "studio/requirements.txt").read_bytes()
        + (ROOT / "requirements.txt").read_bytes()
    ).hexdigest()
    marker = env / "annodesk-requirements"
    if not marker.exists() or marker.read_text() != lock:
        subprocess.check_call(
            [python, "-m", "pip", "install", "-r", "studio/requirements.txt"]
        )
        marker.write_text(lock)
    ready = models / ".annodesk-assistants-v1"
    if not ready.exists() or any(
        not (models / name / "model.safetensors").is_file()
        for name in ("owlv2", "sam2")
    ):
        subprocess.check_call([python, "-m", "studio.fetch_weights", str(models)])
        ready.touch()
    os.environ["ANNODESK_MODELS"] = str(models)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    print("Open http://127.0.0.1:8000 in your browser.", flush=True)
    subprocess.run(
        [
            python,
            "-m",
            "uvicorn",
            "studio.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
