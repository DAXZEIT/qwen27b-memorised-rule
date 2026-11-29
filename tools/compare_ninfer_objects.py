#!/usr/bin/env python3
"""Compare two NInfer v3 artifacts object by object (directory entry + payload SHA256).

Usage: compare_ninfer_objects.py OLD.ninfer NEW.ninfer [--json OUT.json]

Reports, for every object id: present in both, same descriptor (shape/format/layout/
encoding/bytes), same payload bytes. Offsets are not compared (they move when an object
before them changes size). Exit 0 always; the verdict is in the report.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/dax/AI/ninfer-xl-compare/ninfer-all")
from tools.artifact.reader import Artifact  # noqa: E402


def descriptor(obj):
    d = obj.to_json()
    d.pop("offset", None)
    return d


def digest(art, obj_id):
    h = hashlib.sha256()
    for chunk in art.iter_object(obj_id):
        h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--json")
    a = p.parse_args()
    with Artifact(a.old) as old, Artifact(a.new) as new:
        ids_old, ids_new = set(old.by_id), set(new.by_id)
        only_old, only_new = sorted(ids_old - ids_new), sorted(ids_new - ids_old)
        same, desc_diff, bytes_diff = 0, [], []
        resources = {}
        for oid in sorted(ids_old & ids_new):
            do, dn = descriptor(old.by_id[oid]), descriptor(new.by_id[oid])
            ho, hn = digest(old, oid), digest(new, oid)
            if do["kind"] == "resource":
                resources[oid] = {"old_sha256": ho, "new_sha256": hn,
                                  "old_bytes": do["bytes"], "new_bytes": dn["bytes"]}
            if do != dn:
                desc_diff.append({"id": oid, "old": do, "new": dn})
            elif ho != hn:
                bytes_diff.append(oid)
            else:
                same += 1
        report = {
            "old": a.old, "new": a.new,
            "old_artifact_id": old.artifact_id.hex(), "new_artifact_id": new.artifact_id.hex(),
            "objects_old": len(ids_old), "objects_new": len(ids_new),
            "identical": same, "only_old": only_old, "only_new": only_new,
            "descriptor_diff": [d["id"] for d in desc_diff], "payload_diff": bytes_diff,
            "resources": resources,
        }
    out = json.dumps(report, indent=1)
    if a.json:
        Path(a.json).write_text(out + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "resources"}, indent=1))
    print("resources:", json.dumps(resources, indent=1))


if __name__ == "__main__":
    main()
