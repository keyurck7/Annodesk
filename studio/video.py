"""Bounded browser frame input and proof that a saved draft is a model result."""

import base64
import hashlib
import hmac
import io
import json
import secrets

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

_MAX_FRAME = 4 * 1024 * 1024
_SECRET = secrets.token_bytes(32)


def read_frame(file: UploadFile):
    raw = file.file.read(_MAX_FRAME + 1)
    if len(raw) > _MAX_FRAME:
        raise HTTPException(413, "Video frame exceeds the 4 MiB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ("JPEG", "PNG"):
                raise HTTPException(422, "Send a JPEG or PNG video frame.")
            if max(image.size) > 1600:
                raise HTTPException(413, "Video frame exceeds the 1600 pixel edge limit.")
            return image.convert("RGB"), hashlib.sha256(raw).hexdigest()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "The video frame could not be read.") from error


def focus_prompts(text: str) -> list[str]:
    prompts = {}
    for phrase in text.split(","):
        cleaned = " ".join(phrase.split())
        if cleaned:
            if len(cleaned) > 80:
                raise HTTPException(422, "Keep each focus phrase to 80 characters.")
            prompts.setdefault(cleaned.casefold(), cleaned)
    if len(prompts) > 6:
        raise HTTPException(422, "Use up to six comma-separated focus phrases.")
    return list(prompts.values())


def issue_ticket(payload: dict) -> str:
    encoded = base64.urlsafe_b64encode(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    ).decode("ascii")
    return encoded + "." + hmac.new(_SECRET, encoded.encode(), "sha256").hexdigest()


def verify_ticket(ticket: str, digest: str) -> dict:
    encoded, _, tag = ticket.partition(".")
    expected = hmac.new(_SECRET, encoded.encode(), "sha256").hexdigest()
    if not tag.isascii() or not hmac.compare_digest(tag, expected):
        raise HTTPException(422, "These suggestions expired. Play the clip again to refresh them.")
    payload = json.loads(base64.urlsafe_b64decode(encoded))
    if payload["digest"] != digest:
        raise HTTPException(422, "These suggestions do not belong to this frame.")
    return payload
