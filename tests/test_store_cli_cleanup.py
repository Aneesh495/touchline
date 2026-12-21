"""Exercise the store command without a real Parquet dependency."""
import io
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from touchline.cli import main


class StoreCliCleanup(unittest.TestCase):
    def test_store_releases_database_after_success_and_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                query = Mock()
                query.total_shots.return_value = 12
                query.goal_rate_by_distance_band.return_value = [(2, 0.25, 12)]
                if fail:
                    query.goal_rate_by_distance_band.side_effect = RuntimeError("fixture failure")
                fake = types.ModuleType("touchline.store.duck")
                fake.DuckQuery = Mock(return_value=query)
                log = io.StringIO()
                with (
                    patch.dict(sys.modules, {"touchline.store.duck": fake}),
                    patch.object(Path, "exists", return_value=True),
                    patch.object(Path, "rglob", return_value=[Path("shots.parquet")]),
                    redirect_stdout(log),
                ):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                            main(["store"])
                    else:
                        self.assertEqual(main(["store"]), 0)
                        self.assertIn("10- 15m: rate=0.250 n=12", log.getvalue())
                query.close.assert_called_once_with()
