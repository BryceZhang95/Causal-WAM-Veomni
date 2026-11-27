"""Read a native Cosmos3 source YAML or a version-pinned published manifest."""

import hashlib
from pathlib import Path

import yaml


def load_source_config(path):
    """Resolve a published manifest relative to its reference file, verifying its exact bytes."""
    path = Path(path)
    config = yaml.safe_load(path.read_bytes())
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a source configuration mapping")
    if "published_manifest" not in config:
        return config
    ref = config["published_manifest"]
    if set(config) != {"published_manifest"} or not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
        raise ValueError(f"{path}: a published_manifest reference requires only path and sha256")
    manifest = path.parent / ref["path"]
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != ref["sha256"]:
        raise ValueError(f"{manifest}: published source manifest SHA-256 mismatch")
    sources = yaml.safe_load(content)
    if not isinstance(sources, dict) or "published_manifest" in sources or not sources.get("sources"):
        raise ValueError(f"{manifest}: expected a native YAML with sources")
    return sources
