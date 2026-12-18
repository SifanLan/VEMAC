#!/usr/bin/env python3
"""Check the source package and optional simulation dependencies without network calls."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", action="store_true", help="Also require simulator packages and detector")
    args = parser.parse_args(argv)
    checks = []
    def check(name, ok):
        checks.append({"check": name, "ok": bool(ok)})
    check("python_3.10_or_later", sys.version_info >= (3, 10))
    for name in ("data/mission_trials.json", "data/paired_exploration.csv", "configs/capability_catalogue.json"):
        check(name, (ROOT/name).is_file())
    manifest = ROOT/"provenance/file_manifest.json"
    if manifest.is_file():
        for item in json.loads(manifest.read_text())["files"]:
            path = ROOT/item["path"]
            check("sha256:"+item["path"], path.is_file() and
                  hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"])
    if args.simulation:
        from import_assets import matches
        for relative, manifest_name, field, variable in (
                ("assets/policies", "manifest.json", "policies", "VEMAC_POLICY_ROOT"),
                ("source/ddt_lab/data/robots", "MANIFEST.json", "files", "VEMAC_ROBOT_ROOT")):
            directory = Path(os.environ.get(variable, ROOT/relative)).expanduser()
            for item in json.loads((ROOT/relative/manifest_name).read_text())[field]:
                check("asset:"+relative+"/"+item["file"], matches(directory/item["file"], item))
        check("simulation_python_3.11", sys.version_info[:2] == (3, 11))
        for name in ("isaacsim", "isaaclab", "torch", "onnxruntime", "transformers", "httpx", "PIL"):
            check("package:"+name, importlib.util.find_spec(name) is not None)
        check("local_semantic_detector", (ROOT/"assets/models/grounding-dino-tiny/model.safetensors").is_file())
    failed = [item["check"] for item in checks if not item["ok"]]
    print(json.dumps({"status": "PASS" if not failed else "MISSING_REQUIREMENTS",
                      "checks": len(checks), "failed": failed}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
