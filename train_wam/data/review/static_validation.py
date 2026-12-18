"""Static integrity checks for a rendered dataset review.

This validates frozen HTML references and image bytes.  It does not claim that
a browser laid out the page correctly or that a person accepted the imagery.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path

from PIL import Image
from awam.contracts.common import file_sha256 as _sha


class _References(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.hrefs: list[str] = []
        self.images: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(str(values["id"]))
        if tag == "a" and values.get("href"):
            self.hrefs.append(str(values["href"]))
        if tag == "img" and values.get("src"):
            self.images.append(str(values["src"]))


def validate(root: Path) -> dict:
    root = Path(root).resolve()
    index = root / "index.html"
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    parser = _References()
    parser.feed(index.read_text())
    failures = []
    for href in parser.hrefs:
        if href.startswith("#"):
            if href[1:] not in parser.ids:
                failures.append({"code": "MISSING_ANCHOR", "reference": href})
        else:
            failures.append({"code": "NON_LOCAL_LINK", "reference": href})
    checked_images = 0
    for reference in parser.images:
        path = (root / reference).resolve()
        if root not in path.parents or not path.is_file():
            failures.append({"code": "MISSING_OR_ESCAPING_IMAGE", "reference": reference})
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            checked_images += 1
        except Exception as error:
            failures.append({"code": "INVALID_IMAGE", "reference": reference,
                             "error": f"{type(error).__name__}: {error}"})
    for asset in manifest.get("assets", []):
        path = (root / asset["path"]).resolve()
        if root not in path.parents or not path.is_file():
            failures.append({"code": "MANIFEST_ASSET_MISSING", "reference": asset["path"]})
        elif _sha(path) != asset["sha256"]:
            failures.append({"code": "MANIFEST_ASSET_HASH_MISMATCH", "reference": asset["path"]})
    return {
        "schema": "primitivewam-review-static-validation/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not failures else "FAIL",
        "review": str(root),
        "html_sha256": _sha(index),
        "manifest_sha256": _sha(manifest_path),
        "ids": len(parser.ids),
        "hrefs": len(parser.hrefs),
        "images_referenced": len(parser.images),
        "images_verified": checked_images,
        "manifest_assets": len(manifest.get("assets", [])),
        "failures": failures,
        "claim_boundary": "Static reference/hash/image-byte integrity only; no browser layout or human semantic acceptance claim.",
    }
