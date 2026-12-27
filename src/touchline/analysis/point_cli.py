"""Offline CLI for the synthetic point-vector polynomial study."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from touchline.analysis.point_certificate import (
    PointCertificate,
    certify_points,
    verify_points,
)
from touchline.analysis.point_polynomial import MAX_WORK, Factor, rank_spectrum

MAX_BYTES = 32 * 1024 * 1024


def canonical(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read_document(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("document exceeds byte limit")
    value = json.loads(raw)
    if type(value) is not dict or canonical(value) != raw:
        raise ValueError("expected canonical JSON object")
    return value


def _instance(value: dict) -> tuple[int, tuple[Factor, ...], tuple[int, int, int]]:
    if type(value["factors"]) is not list or type(value["points"]) is not list:
        raise ValueError("invalid instance arrays")
    factors = []
    for row in value["factors"]:
        if (type(row) is not dict or set(row) != {"left", "right", "weights"}
                or type(row["weights"]) is not list):
            raise ValueError("invalid formal factor")
        factors.append(Factor(row["left"], row["right"], tuple(row["weights"])))
    return value["labels"], tuple(factors), tuple(value["points"])


def _certificate(value: dict) -> PointCertificate:
    if set(value) != {"schema", "labels", "factors", "points", "transitions", "stages"}:
        raise ValueError("invalid certificate keys")
    if value["schema"] != "point-chain-v1":
        raise ValueError("unknown certificate schema")
    labels, factors, points = _instance(value)
    if type(value["stages"]) is not list:
        raise ValueError("invalid stage array")
    stages = []
    for stage in value["stages"]:
        if type(stage) is not list:
            raise ValueError("invalid stage")
        rows = []
        for row in stage:
            if type(row) is not list or len(row) != 2 or type(row[0]) is not list:
                raise ValueError("invalid coefficient row")
            rows.append((tuple(row[0]), row[1]))
        stages.append(tuple(rows))
    return PointCertificate(labels, factors, points, value["transitions"], tuple(stages))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("proof", "verify"))
    parser.add_argument("document", type=Path)
    parser.add_argument("--budget", type=int, default=MAX_WORK)
    parser.add_argument("--total", type=int)
    args = parser.parse_args(argv)
    try:
        value = read_document(args.document)
        if args.command == "proof":
            if args.total is not None or set(value) != {"labels", "factors", "points"}:
                raise ValueError("expected formal instance only")
            labels, factors, points = _instance(value)
            cert = certify_points(labels, factors, points, args.budget)
            if cert is None:
                print("unknown: work bound exhausted", file=sys.stderr)
                return 2
            result = {"schema": "point-chain-v1", **asdict(cert)}
        else:
            cert = _certificate(value)
            verified = verify_points(cert, args.budget)
            result = {"status": "verified", "transitions": verified.transitions,
                      "coefficients": len(verified.coefficients),
                      **asdict(rank_spectrum(cert.labels, verified, args.total))}
        encoded = canonical(result)
        if len(encoded) > MAX_BYTES:
            raise ValueError("result exceeds byte limit")
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError) as error:
        print(f"invalid: {error}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
