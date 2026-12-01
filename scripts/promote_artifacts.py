"""
Rollback-safe promotion of a validated staging artifact set into ./artifacts.

Steps (all directory moves are same-volume renames, i.e. atomic per directory):
  1. Refuse to run unless <staging>/validation_report.json says "passed": true.
  2. Move every current artifacts/<subdir> into artifacts/<archive-name>/<subdir>.
  3. Move every staging/<subdir> into artifacts/<subdir>.
  4. On ANY failure, reverse all completed moves (old artifacts restored exactly).
  5. Write artifacts/PROMOTION_LOG.json describing what happened.

Rollback after a successful promotion is the same procedure in reverse
(see PROMOTION_LOG.json for the exact moves).

Usage:
  python scripts/promote_artifacts.py artifacts_staging/run_2026-12-01 _archive_pre_phase3_2026-11-24
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
SUBDIRS = ["models", "preprocessors", "metrics", "predictions", "explainability", "plots", "reports"]


def main(staging: Path, archive_name: str) -> int:
    report_path = staging / "validation_report.json"
    if not report_path.exists() or not json.loads(report_path.read_text()).get("passed"):
        print(f"REFUSED: {report_path} missing or validation did not pass.")
        return 2
    archive = ARTIFACTS / archive_name
    if archive.exists():
        print(f"REFUSED: archive {archive} already exists.")
        return 2

    done: list[tuple[Path, Path]] = []
    try:
        archive.mkdir(parents=True)
        for sub in SUBDIRS:
            src = ARTIFACTS / sub
            if src.exists():
                dst = archive / sub
                os.rename(src, dst)
                done.append((src, dst))
        for item in sorted(staging.iterdir()):
            dst = ARTIFACTS / ("run_info" if item.is_file() else item.name)
            if item.is_file():
                dst.mkdir(exist_ok=True)
                dst = dst / item.name
            os.rename(item, dst)
            done.append((item, dst))
        # explainability / plots are regenerated in later phases; keep empty directories in place
        for sub in ("explainability", "plots", "reports"):
            (ARTIFACTS / sub).mkdir(exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        print(f"PROMOTION FAILED ({exc}); rolling back {len(done)} moves...")
        for src, dst in reversed(done):
            os.rename(dst, src)
        if archive.exists() and not any(archive.iterdir()):
            archive.rmdir()
        print("Rollback complete; artifacts restored to their previous state.")
        return 1

    log = {
        "promoted_at": datetime.now().isoformat(timespec="seconds"),
        "staging_source": str(staging),
        "archive": str(archive.relative_to(ROOT)),
        "moves": [[str(s.relative_to(ROOT)), str(d.relative_to(ROOT))] for s, d in done],
        "rollback": "Reverse each move (dst -> src) in reverse order.",
    }
    (ARTIFACTS / "PROMOTION_LOG.json").write_text(json.dumps(log, indent=2))
    print(f"PROMOTED {len(done)} items. Old artifacts archived at {archive}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve(), sys.argv[2]))
