"""Subprocess acceptance for exact documents and repeatable source archives."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from touchline.analysis.point_cli import canonical

ROOT = Path(__file__).resolve().parents[1]


def run_cli(root, *args):
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    return subprocess.run(
        [sys.executable, "-m", "touchline.analysis.point_cli", *map(str, args)],
        cwd=root, env=env, capture_output=True, check=False,
    )


class PointCliTests(unittest.TestCase):
    def test_hard_chain_and_tampered_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.json"
            factors = [{"left": a, "right": b, "weights": [1, 1, 1]}
                       for a, b in combinations(range(5), 2)]
            path.write_bytes(canonical({"labels": 5, "factors": factors, "points": [3, 1, 0]}))
            proof = run_cli(ROOT, "proof", path)
            self.assertEqual(proof.returncode, 0, proof.stderr)
            self.assertEqual(proof.stdout, run_cli(ROOT, "proof", path).stdout)
            exhausted = run_cli(ROOT, "proof", path, "--budget", "52556")
            self.assertEqual(exhausted.returncode, 2)
            self.assertEqual(exhausted.stdout, b"")
            path.write_bytes(proof.stdout)
            replay = run_cli(ROOT, "verify", path)
            self.assertEqual(replay.returncode, 0, replay.stderr)
            result = json.loads(replay.stdout)
            self.assertEqual((result["mass"], result["coefficients"], result["transitions"]),
                             (59049, 21978, 52557))
            conditioned = run_cli(ROOT, "verify", path, "--total", "20")
            self.assertEqual(json.loads(conditioned.stdout)["mass"], 1)
            corrupt = json.loads(proof.stdout)
            corrupt["stages"][-1][0][1] += 1
            path.write_bytes(canonical(corrupt))
            failed = run_cli(ROOT, "verify", path)
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(failed.stdout, b"")
            path.write_bytes(b'{"labels":2,"labels":3,"factors":[],"points":[3,1,0]}\n')
            self.assertEqual(run_cli(ROOT, "proof", path).returncode, 1)

    def test_relocated_package_byte_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archives = [folder / "one.zip", folder / "two.zip"]
            for archive in archives:
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/package_point_study.py"), str(archive)],
                    capture_output=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(archives[0].read_bytes(), archives[1].read_bytes())
            isolated = folder / "isolated"
            with ZipFile(archives[0]) as archive:
                self.assertEqual(len(archive.namelist()), 9)
                archive.extractall(isolated)
            path = folder / "empty.json"
            path.write_bytes(canonical({"labels": 2, "factors": [], "points": [3, 1, 0]}))
            result = run_cli(isolated, "proof", path, "--budget", "0")
            self.assertEqual(result.returncode, 0, result.stderr)
            path.write_bytes(result.stdout)
            verified = run_cli(isolated, "verify", path)
            self.assertEqual(verified.returncode, 0, verified.stderr)
            self.assertEqual(json.loads(verified.stdout)["mass"], 1)
            # The extracted package includes all independent native controls.
            env = dict(os.environ, PYTHONPATH=str(isolated / "src"))
            result = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests",
                 "-p", "test_point_polynomial.py"],
                cwd=isolated, env=env, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"Ran 6 tests", result.stderr)
