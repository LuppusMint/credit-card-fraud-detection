"""Build verified metrics CSVs, RFC-8259 JSON payloads, and 300-DPI portfolio figures."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.reporting.figures import generate_all_figures
from src.reporting.site_export import export_all_portfolio_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ops-root",
        type=Path,
        default=Path(os.environ.get("FRAUD_OPS_ROOT", "artifacts")),
        help="Directory containing `ulb/` and `s6e11/` experiment artifacts.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root where reports/ and site/data/ outputs are written.",
    )
    args = parser.parse_args()

    ops_root = args.ops_root.resolve()
    repo_root = args.repo_root.resolve()
    summary = export_all_portfolio_artifacts(ops_root, repo_root)
    curves = json.loads((repo_root / "site" / "data" / "curves.json").read_text(encoding="utf-8"))
    figs = generate_all_figures(summary, curves, repo_root / "reports" / "figures")
    print(f"Exported verified metrics and generated {len(figs)} figures:")
    for f in figs:
        print(f"  - {f.relative_to(repo_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
