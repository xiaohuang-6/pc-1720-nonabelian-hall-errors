#!/usr/bin/env python3
"""Build/verify SHA-256 manifest, check PYC_COUNT=0 and LEAK_HITS=0,
and validate Markdown math balance & hygiene.

Refuses python3 -O / PYTHONOPTIMIZE with exit code 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

FORBIDDEN_EXTS = {".pdf", ".tex", ".pyc", ".pyo"}
LEAK_PATTERNS = [
    re.compile(r"/pscratch/"),
    re.compile(r"/global/homes/"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"answer_keys/"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_tracked_files(root: Path) -> list[Path]:
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        if parts[0] == ".git" or parts[0] == "__pycache__":
            continue
        if rel.as_posix() in {"manifest.json", "cpp/crosscheck", ".gitignore"}:
            continue
        if p.suffix in {".pyc", ".pyo"}:
            continue
        files.append(p)
    return files


def check_hygiene(root: Path, strict_docs: bool = True) -> tuple[int, int, list[str]]:
    pyc_count = 0
    leak_hits = 0
    bad_files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if ".git" in p.relative_to(root).parts:
            continue
        if p.suffix in {".pyc", ".pyo"}:
            pyc_count += 1
        if p.suffix in {".pdf", ".tex"}:
            leak_hits += 1
            bad_files.append(f"forbidden_ext:{p.relative_to(root)}")
        if p.suffix in {".md", ".py", ".cpp", ".sh", ".json", ".jsonl"}:
            rel = p.relative_to(root).as_posix()
            if rel == "scripts/validate_and_manifest.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in LEAK_PATTERNS:
                if pat.search(txt):
                    leak_hits += 1
                    bad_files.append(f"leak:{rel}:{pat.pattern}")
    if strict_docs:
        for jf in sorted((root / "data").glob("*.json")):
            jt = jf.read_text(encoding="utf-8")
            if re.search(r'"\s*(?:nan|NaN|inf|-inf|Infinity|-Infinity)\s*"', jt):
                bad_files.append(f"nan_or_inf_in_json:{jf.name}")
        for md_name in ["README.md", "proof.md", "log.md"]:
            mp = root / md_name
            if not mp.exists():
                continue
            txt = mp.read_text(encoding="utf-8")
            # Strip fenced code blocks and inline backticks before checking $ balance
            stripped = re.sub(r"```.*?```", "", txt, flags=re.S)
            stripped = re.sub(r"`[^`\n]+`", "", stripped)
            dd_count = stripped.count("$$")
            if dd_count % 2 != 0:
                bad_files.append(f"unbalanced_$$:{md_name}:{dd_count}")
            no_dd = stripped.replace("$$", "")
            no_esc = no_dd.replace(r"\$", "")
            s_count = no_esc.count("$")
            if s_count % 2 != 0:
                bad_files.append(f"unbalanced_$:{md_name}:{s_count}")
            if "> ```math" in txt:
                bad_files.append(f"blockquote_math:{md_name}")
    return pyc_count, leak_hits, bad_files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    manifest_path = root / "manifest.json"

    if args.write:
        entries = {}
        for p in collect_tracked_files(root):
            rel = p.relative_to(root).as_posix()
            entries[rel] = {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
        manifest = {
            "schema": "pc-manifest/1",
            "problem": "PC-1720",
            "file_count": len(entries),
            "files": entries,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"MANIFEST_WRITTEN files={len(entries)}")
        return

    if not manifest_path.exists():
        print("MANIFEST_MISSING", file=sys.stderr)
        sys.exit(1)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map = manifest["files"]
    mismatches = []
    for rel, meta in sorted(files_map.items()):
        p = root / rel
        if not p.exists():
            mismatches.append(f"missing:{rel}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != meta["sha256"]:
            mismatches.append(f"sha_mismatch:{rel}")
        if p.stat().st_size != meta["bytes"]:
            mismatches.append(f"size_mismatch:{rel}")

    if args.verify_only:
        if mismatches:
            print(f"MANIFEST_FAIL mismatches={mismatches}", file=sys.stderr)
            sys.exit(1)
        print(f"MANIFEST_OK files={len(files_map)}")
        return

    pyc_count, leak_hits, bad = check_hygiene(root, strict_docs=True)
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    if mismatches or pyc_count != 0 or leak_hits != 0 or bad:
        print(f"VALIDATION_FAIL mismatches={mismatches} bad={bad}", file=sys.stderr)
        sys.exit(1)
    print(f"MANIFEST_OK files={len(files_map)}")


if __name__ == "__main__":
    main()
