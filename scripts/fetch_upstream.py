"""Fetch the TimeXer and TimeFilter modules used by the baseline adapters."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("upstream_sources.json")


def fetch(model, source):
    base = f"https://raw.githubusercontent.com/{source['repository']}/{source['commit']}"
    folder = ROOT / "baselines" / model / "upstream"
    for relative_path, checksum in source["files"].items():
        path = folder / relative_path
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        with urlopen(f"{base}/{relative_path}", timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {model}/{relative_path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
    print(f"{model} {source['commit']} ready")


def main():
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", choices=list(sources))
    args = parser.parse_args()
    for model in args.models or sources:
        fetch(model, sources[model])


if __name__ == "__main__":
    main()
