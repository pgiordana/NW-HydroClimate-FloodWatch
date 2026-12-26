import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import repair_history as history


class HistoryTests(unittest.TestCase):
    def test_boundaries(self):
        for d in [date(2027, 1, 1), date(2026, 8, 31), date(2026, 9, 1)]:
            self.assertEqual(history.needed_dates(d), [])
        self.assertEqual(history.needed_dates(date(2026, 9, 2)), [date(2026, 9, 1)])
        self.assertEqual(history.needed_dates(date(2026, 12, 26)),
                         [date(2026, 12, n) for n in range(12, 26)])

    def rows(self, day):
        return pd.DataFrame({
            "issue_date": pd.Timestamp(day), "receptor_id": list(map(str, range(20))),
            "run_id": day.strftime("%Y%m%dT00Z"),
            **{name: float(day.day) for name in history.ROLLING_SOURCES},
        })

    def test_reject_bad_days(self):
        day = date(2026, 12, 25)
        source = self.rows(day)
        ids = set(source.receptor_id)
        self.assertTrue(history.complete(source, day, ids))
        for name, value in [("receptor_id", "1"), ("run_id", "20261224T00Z"),
                            ("issue_date", pd.Timestamp("2026-12-24")),
                            (history.ROLLING_SOURCES[0], float("nan"))]:
            bad = source.copy()
            bad.loc[0, name] = value
            self.assertFalse(history.complete(bad, day, ids))

    def test_repair_gaps_then_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = date(2026, 12, 26)
            dates = history.needed_dates(day)
            path = root / history.CACHE_DIRNAME / history.CACHE_FILENAME
            path.parent.mkdir()
            registry = root / "nw_hydroclimate_core_release_v1_0/metadata/receptor_static_model_scope_registry_v1_1.csv"
            registry.parent.mkdir(parents=True)
            registry.write_text(
                "receptor_id,supervised_model_scope\nLIG_ENTELLA,STATIC_RECEPTOR_ONLY\n"
                + "".join(f"{i},IN_PRIMARY_SUPERVISED_MODEL\n" for i in range(20))
            )
            self.assertNotIn("LIG_ENTELLA", history.target_ids(root))
            cache = pd.concat([self.rows(d) for d in dates + [day] if d.day not in range(20, 25)])
            cache.to_parquet(path, index=False)
            with patch("builtins.print"), patch.object(history, "rebuild", side_effect=lambda r, d, ids: self.rows(d)) as mock:
                history.repair(root, day)
                history.repair(root, day)
                self.assertEqual(sorted(c.args[1].day for c in mock.call_args_list), list(range(20, 25)))
            merged = history.read_cache(path)
            self.assertEqual(len(merged), 300)
            self.assertEqual(merged.groupby("issue_date").size().tolist(), [20] * 15)
            self.assertEqual(merged.iloc[-1].run_id, "20261226T00Z")


if __name__ == "__main__":
    unittest.main()
