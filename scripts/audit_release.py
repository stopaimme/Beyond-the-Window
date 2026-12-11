"""Scan a release tree and every local Git object without printing secret values.

Use --policy with a private JSON file containing a forbidden_literals list to
check organization-specific identifiers without putting them in public source.
This is a release hygiene check, not an authorization or license approval.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path


PATTERNS = {
    "credential-token": re.compile(
        rb"(?:wandb_v[0-9]+_|gh[pousr]_|hf_)[A-Za-z0-9_-]{20,}"
        rb"|AKIA[0-9A-Z]{16}"
    ),
    "private-key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "inline-credential": re.compile(
        rb"(?im)^\s*[\"']?(?:wandb_key|api_key|access_token|secret_key|password)"
        rb"[\"']?\s*[:=]\s*[\"'][^\"'\r\n]{16,}[\"']\s*[,;]?(?:\s*#.*)?$"
    ),
}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist"}
ASSET_SUFFIXES = {".pt", ".pth", ".safetensors", ".pdf", ".pptx", ".mp4", ".zip"}


def scan_bytes(data, label, forbidden=()):
    findings = []
    for rule, pattern in PATTERNS.items():
        for match in pattern.finditer(data):
            findings.append({"location": label, "line": data[:match.start()].count(b"\n") + 1,
                             "rule": rule})
    lowered = data.lower()
    for index, literal in enumerate(forbidden):
        if literal.encode().lower() in lowered:
            findings.append({"location": label, "rule": "private-policy", "entry": index})
    return findings


def scan_tree(root, forbidden=()):
    findings, count, size = [], 0, 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.is_symlink():
            findings.append({"location": str(rel), "rule": "symlink"})
            continue
        if not path.is_file():
            continue
        count += 1
        data = path.read_bytes()
        size += len(data)
        findings.extend(scan_bytes(data, str(rel), forbidden))
        findings.extend(scan_bytes(str(rel).encode(), "filename", forbidden))
        # The bundled project page intentionally distributes demonstration videos.
        project_video = (
            rel.parts[:3] == ("project_page", "static", "videos")
            and path.suffix.lower() == ".mp4"
        )
        if len(data) > 5 * 1024 * 1024 or (
            path.suffix.lower() in ASSET_SUFFIXES and not project_video
        ):
            findings.append({"location": str(rel), "rule": "unexpected-release-asset"})
        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            findings.append({"location": str(rel), "rule": "environment-file"})
    return findings, count, size


def scan_git(root, forbidden=()):
    """Include unreachable objects: deleting a branch is not secret removal."""
    listing = subprocess.check_output(
        ["git", "-C", str(root), "cat-file", "--batch-all-objects",
         "--batch-check=%(objectname) %(objecttype)"], text=True
    )
    findings, count = [], 0
    for line in listing.splitlines():
        oid, kind = line.split()
        if kind not in {"blob", "commit", "tag", "tree"}:
            continue
        data = subprocess.check_output(["git", "-C", str(root), "cat-file", kind, oid])
        findings.extend(scan_bytes(data, "git-object:" + oid, forbidden))
        count += 1
    return findings, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--git", action="store_true", help="Also scan every local Git object")
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text()) if args.policy else {}
    forbidden = policy.get("forbidden_literals", [])
    findings, count, size = scan_tree(args.root, forbidden)
    objects = 0
    if args.git:
        git_findings, objects = scan_git(args.root, forbidden)
        findings.extend(git_findings)
    print(json.dumps({"files": count, "bytes": size, "git_objects": objects,
                      "passed": not findings, "findings": findings}, indent=2))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
