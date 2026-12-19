import hashlib
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / "sources.json").read_bytes())


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(dataset: str, root: Path) -> None:
    """Fetch only the pinned, allowlisted text files. Never follow media URLs."""
    spec = SOURCES[dataset]
    url = f"https://raw.githubusercontent.com/{spec['repository']}/{spec['revision']}"
    with httpx.Client(timeout=45, transport=httpx.HTTPTransport(retries=2)) as client:
        for name, expected in spec["sha256"].items():
            path = root / name
            if path.exists() and digest(path.read_bytes()) == expected:
                continue
            try:
                data = client.get(f"{url}/{name}").raise_for_status().content
            except httpx.HTTPError:
                # Missing lectures are reported individually by the adapter.
                if name.startswith("data/transcripts/") and not path.exists():
                    continue
                raise
            if digest(data) != expected:
                raise OSError(f"checksum mismatch: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


class Source:
    def __init__(self, dataset: str, root: Path, *, local: bool):
        self.root = root
        self.spec = SOURCES[dataset]
        self.hashes: dict[str, str] = {}
        self.local = local

    def read(self, name: str):
        data = (self.root / name).read_bytes()
        checksum = digest(data)
        if not self.local and self.spec["sha256"].get(name) != checksum:
            raise OSError(f"checksum mismatch: {name}")
        self.hashes[name] = checksum
        return json.loads(data)

    def rows(self, name: str) -> list:
        rows = self.read(name)
        if not isinstance(rows, list):
            raise ValueError(f"expected a JSON array in {name}")
        return rows

    def provenance(self) -> dict:
        return {
            "repository": self.spec["repository"],
            "revision": "local" if self.local else self.spec["revision"],
            "upstream_license": self.spec["license"],
            "sha256": self.hashes,
        }
