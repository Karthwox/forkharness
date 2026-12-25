"""Content-addressed store for workspace snapshots.

A snapshot is a manifest {relative path: sha256}; file bytes live once in blobs/<sha256>.
The manifest itself is stored as a blob, and its sha256 is the snapshot id the trace records.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import shutil
from pathlib import Path


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class BlobStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, data: bytes) -> str:
        h = _sha(data)
        p = self.root / h
        if not p.exists():
            # one temp file per thread: parallel runs often store the same content at the same moment
            tmp = p.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
            tmp.write_bytes(data)
            try:
                tmp.replace(p)
            except PermissionError:       # Windows: another thread is replacing or reading the same blob
                if not p.exists():
                    raise
                tmp.unlink(missing_ok=True)
        return h

    def get(self, h: str) -> bytes:
        for wait in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            try:
                return (self.root / h).read_bytes()
            except PermissionError:       # Windows: another thread is just replacing this blob with the same bytes
                time.sleep(wait)
        return (self.root / h).read_bytes()

    # -- workspace snapshots ---------------------------------------------------
    def snapshot(self, folder: Path) -> str:
        """Store every file under folder; return the manifest id."""
        folder = Path(folder)
        man = {}
        if folder.exists():
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    man[p.relative_to(folder).as_posix()] = self.put(p.read_bytes())
        return self.put(json.dumps(man, sort_keys=True, separators=(",", ":")).encode())

    def manifest(self, manifest_id: str) -> dict[str, str]:
        return json.loads(self.get(manifest_id))

    def materialize(self, manifest_id: str, folder: Path) -> bool:
        """Recreate a snapshot in an empty folder. Returns True if the result hashes back to the manifest."""
        folder = Path(folder)
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        man = self.manifest(manifest_id)
        for rel, h in man.items():
            p = folder / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.get(h))
        got = {p.relative_to(folder).as_posix(): _sha(p.read_bytes())
               for p in sorted(folder.rglob("*")) if p.is_file()}
        return got == man
