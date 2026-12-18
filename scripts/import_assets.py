#!/usr/bin/env python3
"""Validate and locally import user-supplied robot and locomotion assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def safe_path(root, relative):
    root = Path(root).expanduser().resolve()
    relative = Path(relative)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Asset paths must be relative and remain inside their root")
    path = root/relative
    if path.is_symlink():
        raise ValueError("Asset paths must not be symbolic links")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Asset path resolves outside its root")
    return path


def matches(path, item):
    path = Path(path)
    return (path.is_file() and path.stat().st_size == item["bytes"] and
            hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"])


def validate_group(source_root, destination_root, entries):
    plan = []
    seen = set()
    for item in entries:
        name = item["file"]
        if name in seen or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"]):
            raise ValueError("Invalid or duplicate asset manifest entry")
        seen.add(name)
        if type(item["bytes"]) is not int or item["bytes"] <= 0:
            raise ValueError("Asset byte counts must be positive integers")
        source = safe_path(source_root, name)
        target = safe_path(destination_root, name)
        if not matches(source, item):
            raise ValueError("Missing or mismatched source asset: "+name)
        if target.exists() and not matches(target, item):
            raise ValueError("Existing destination differs; preserved unchanged: "+name)
        plan.append((source, target, item))
    return plan


def copy_validated(plan):
    copied = 0
    for source, target, item in plan:
        if matches(target, item):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".asset-", dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(source, temporary)
            if not matches(temporary, item):
                raise ValueError("Asset changed during import: "+item["file"])
            try:
                os.link(temporary, target)
                copied += 1
            except FileExistsError:
                if not matches(target, item):
                    raise ValueError("Existing destination differs; preserved unchanged: "+item["file"])
        finally:
            temporary.unlink(missing_ok=True)
    return copied


def import_group(source_root, destination_root, entries, *, check_only=False):
    plan = validate_group(source_root, destination_root, entries)
    return {"verified": len(plan), "copied": 0 if check_only else copy_validated(plan)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots-root", type=Path, help="Authorized source containing d1/, d1h/, d1h_front/, d1h_rear/")
    parser.add_argument("--policies-root", type=Path, help="Authorized source containing d1/ and d1h/ networks")
    parser.add_argument("--check-only", action="store_true", help="Validate all supplied groups without copying")
    args = parser.parse_args(argv)
    if not args.robots_root and not args.policies_root:
        parser.error("Supply --robots-root and/or --policies-root")
    groups = []
    if args.robots_root:
        destination = ROOT/"source/ddt_lab/data/robots"
        entries = json.loads((destination/"MANIFEST.json").read_text())["files"]
        groups.append(("robots", args.robots_root, destination, entries))
    if args.policies_root:
        destination = ROOT/"assets/policies"
        entries = json.loads((destination/"manifest.json").read_text())["policies"]
        groups.append(("policies", args.policies_root, destination, entries))
    try:
        # Validate every requested group before copying any supplied asset.
        plans = [(name, validate_group(source, destination, entries))
                 for name, source, destination, entries in groups]
        result = {name: {"verified": len(plan), "copied": 0 if args.check_only else copy_validated(plan)}
                  for name, plan in plans}
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, str(exc)+"\n")
    print(json.dumps({"status": "VERIFIED" if args.check_only else "IMPORTED", "groups": result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
