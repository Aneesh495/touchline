"""Create an exact reproducible archive of the standalone math study."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "LICENSE",
    "docs/research/point-polynomial-study.md",
    "src/touchline/analysis/point_certificate.py",
    "src/touchline/analysis/point_cli.py",
    "src/touchline/analysis/point_polynomial.py",
    "tests/test_point_certificate.py",
    "tests/test_point_cli.py",
    "tests/test_point_polynomial.py",
    "scripts/package_point_study.py",
)


def build(root: Path, output: Path) -> None:
    with ZipFile(output, "w", compression=ZIP_STORED) as archive:
        for name in sorted(FILES):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (root / name).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(ROOT, parser.parse_args().output)
