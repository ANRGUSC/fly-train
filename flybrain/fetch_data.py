"""Fetch or verify the pinned graph and visual inputs for the Trial 6 pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from flybrain.trial6_data import DEFAULT_DATA, ROOT


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def matches(path: Path, record: dict) -> bool:
    return (path.is_file() and path.stat().st_size == record["bytes"]
            and sha256(path) == record["sha256"])


def extract_archive(path: Path, record: dict, data: Path) -> None:
    if not matches(path, record):
        raise ValueError(f"Unexpected archive checksum or size for {path}")
    with ZipFile(path) as archive:
        members = record["members"]
        if len(archive.namelist()) != len(members) or set(archive.namelist()) != set(members):
            raise ValueError(f"Archive members differ from the manifest in {path}")
        for name, entry in members.items():
            destination = (data / name).resolve()
            if not destination.is_relative_to(data.resolve()):
                raise ValueError(f"Unsafe archive member: {name}")
            if matches(destination, entry):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            size = 0
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
                pending = Path(temp.name)
                try:
                    with archive.open(name) as stream:
                        for block in iter(lambda: stream.read(2 ** 20), b""):
                            size += len(block)
                            if size > entry["bytes"]:
                                raise ValueError(f"Archive member exceeds expected size: {name}")
                            h.update(block)
                            temp.write(block)
                    if size != entry["bytes"] or h.hexdigest() != entry["sha256"]:
                        raise ValueError(f"Archive member checksum mismatch: {name}")
                    temp.close()
                    pending.replace(destination)
                finally:
                    pending.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--archives", type=Path, help="Use existing release archives instead of downloading")
    parser.add_argument("--split", choices=("training", "development", "locked", "all"), default="all")
    parser.add_argument("--verify", action="store_true", help="Check files already on disk")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/assets.json").read_text())
    base = f'https://github.com/{manifest["repository"]}/releases/download/{manifest["release"]}'
    args.data.mkdir(parents=True, exist_ok=True)
    for name, record in manifest["assets"].items():
        if args.split != "all" and name not in ("flywire-v783.zip", f"trial6-{args.split}.zip"):
            continue
        if all(matches(args.data / member, entry) for member, entry in record["members"].items()):
            print(f"Verified {name}", flush=True)
            continue
        if args.verify:
            raise SystemExit(f"Missing or mismatched data for {name}")
        if args.archives:
            extract_archive(args.archives / name, record, args.data)
        else:
            print(f"Downloading {name}", flush=True)
            with tempfile.TemporaryDirectory(dir=args.data) as scratch:
                path = Path(scratch) / name
                with urlopen(f"{base}/{name}", timeout=120) as stream, path.open("wb") as output:
                    size = 0
                    for block in iter(lambda: stream.read(2 ** 20), b""):
                        size += len(block)
                        if size > record["bytes"]:
                            raise ValueError(f"Download exceeds expected size for {name}")
                        output.write(block)
                extract_archive(path, record, args.data)
        print(f"Installed and verified {name}", flush=True)


if __name__ == "__main__":
    main()
