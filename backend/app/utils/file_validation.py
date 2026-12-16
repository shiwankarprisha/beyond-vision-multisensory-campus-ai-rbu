"""Safe file validation, filename sanitization, and upload size enforcement."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.core.config import MAX_UPLOAD_BYTES

RE_SAFE_CHARS = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe characters to prevent path traversal."""
    base = Path(filename or "upload").name
    cleaned = RE_SAFE_CHARS.sub("_", base).strip("._")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return cleaned


async def save_validated_upload(
    upload: UploadFile,
    dest_dir: Path,
    allowed_extensions: set[str],
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[Path, int]:
    """Validate extension & size and save upload safely to dest_dir."""
    safe_name = sanitize_filename(upload.filename or "")
    ext = Path(safe_name).suffix.lower()
    if ext not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed_str}",
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (dest_dir / safe_name).resolve()
    if dest_dir.resolve() not in dest_path.parents:
        raise HTTPException(status_code=400, detail="Invalid destination path.")

    total = 0
    chunks: list[bytes] = []
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size limit of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    dest_path.write_bytes(b"".join(chunks))
    return dest_path, total
