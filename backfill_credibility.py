"""Explicit offline backfill for web JSON only. Defaults to dry-run; no API calls."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

from credibility import assess_credibility, parse_publication_date

EVIDENCE_DIR = Path(__file__).resolve().parent / "data" / "web_evidence"


def backfill_web_evidence(directory=EVIDENCE_DIR, *, dry_run=True, as_of=None):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(f"Evidence directory does not exist: {directory}")
    if as_of is not None and parse_publication_date(as_of) is None:
        raise ValueError("Invalid as_of date")
    report = {"dry_run": dry_run, "changed": [], "unchanged": [], "errors": []}
    for path in sorted(directory.glob("*.json")):
        temporary = None
        try:
            if path.is_symlink() or not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                raise ValueError("Expected a regular source-ID JSON file")
            original = path.read_bytes()
            source = json.loads(original)
            if not isinstance(source, dict) or source.get("source_id") != path.stem or not isinstance(source.get("body_text"), str):
                raise ValueError("Invalid saved web evidence")
            # Freeze the previous assessment date by default, even across days.
            # --as-of explicitly requests a refreshed recency calculation.
            previous = source.get("credibility_breakdown")
            previous = previous if isinstance(previous, dict) else {}
            assessment_date = as_of or parse_publication_date(previous.get("assessed_on"))
            updates = assess_credibility(source.get("url"), source.get("published_date"),
                source.get("author") or source.get("byline"), as_of=assessment_date)
            if all(source.get(key) == value for key, value in updates.items()):
                report["unchanged"].append(path.name)
                continue
            if not dry_run:
                backup = path.with_suffix(".json.bak")
                if backup.is_symlink() or (backup.exists() and not backup.is_file()):
                    raise ValueError("Backup path must be a regular file")
                if not backup.exists():
                    with backup.open("xb") as file:
                        file.write(original)
                # Never alter source IDs, body text, dates, authors or other metadata.
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as file:
                    temporary = Path(file.name)
                    json.dump({**source, **updates}, file, indent=2, ensure_ascii=False)
                    file.flush()
                    os.fsync(file.fileno())
                if path.read_bytes() != original:
                    raise ValueError("Evidence changed during backfill; refusing overwrite")
                os.replace(temporary, path)
            report["changed"].append(path.name)
        except (OSError, ValueError, TypeError) as error:
            report["errors"].append({"file": path.name, "error": str(error)})
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=EVIDENCE_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Write scores, retaining original .json.bak files")
    mode.add_argument("--dry-run", action="store_true", help="Preview only (default)")
    parser.add_argument("--as-of", help="ISO assessment date; never used as publication date")
    args = parser.parse_args()
    result = backfill_web_evidence(args.directory, dry_run=not args.apply, as_of=args.as_of)
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["errors"] else 0)
