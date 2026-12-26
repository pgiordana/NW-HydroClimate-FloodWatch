"""Rebuild missing IFS/CMEMS days used by the frozen September–December model."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backfill_previous_day import CACHE_DIRNAME, CACHE_FILENAME, CORE_MONTHS, EXPECTED_RECEPTORS

# Longest previous-only window in update_nw_operational_antecedent_cache_current_v1_0.
LOOKBACK = 14
ROLLING_SOURCES = [
    "era5__precip_sum_mm", "era5__precip_max_1h_mm",
    "era5__ivt_mag_mean_kg_m1_s1", "era5__ivt_mag_max_kg_m1_s1",
]


def needed_dates(today: date) -> list[date]:
    if today.month not in CORE_MONTHS:
        return []
    days = min(LOOKBACK, (today - date(today.year, 9, 1)).days)
    return [today - timedelta(days=i) for i in range(days, 0, -1)]


def read_cache(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["issue_date"] = pd.to_datetime(frame["issue_date"], errors="raise").dt.normalize()
    return frame


def complete(rows: pd.DataFrame, day: date, ids: set[str]) -> bool:
    return (
        len(rows) == EXPECTED_RECEPTORS
        and set(rows.receptor_id) == ids
        and rows.issue_date.eq(pd.Timestamp(day)).all()
        and rows.run_id.fillna("").eq(day.strftime("%Y%m%dT00Z")).all()
        and np.isfinite(rows[ROLLING_SOURCES].to_numpy(dtype=float)).all()
    )


def rebuild(root: Path, day: date, ids: set[str]) -> pd.DataFrame:
    # Each component locates its latest snapshot by directory name. Isolate
    # historical runs so no two days can ever select each other's inputs.
    with tempfile.TemporaryDirectory(prefix=f"nw-{day}-") as tmp:
        isolated = Path(tmp) / root.name
        shutil.copytree(root, isolated, ignore=shutil.ignore_patterns(
            CACHE_DIRNAME, "nw_operational_raw_cache", "nw_operational_feature_snapshot",
            "nw_floodwatch_output", "__pycache__",
        ))
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("backfill_previous_day.py").resolve()),
             "--runtime-root", str(isolated), "--target-date", day.isoformat()],
            cwd=isolated, check=True,
        )
        rows = read_cache(isolated / CACHE_DIRNAME / CACHE_FILENAME)
        if not complete(rows, day, ids):
            raise ValueError(f"{day}: invalid cycle, receptors or rolling inputs")
        return rows


def target_ids(root: Path) -> set[str]:
    # The map also contains a static-only polygon. Use the signed-off model scope.
    registry = root / "nw_hydroclimate_core_release_v1_0/metadata/receptor_static_model_scope_registry_v1_1.csv"
    scope = pd.read_csv(registry)
    ids = set(scope.loc[scope.supervised_model_scope.eq("IN_PRIMARY_SUPERVISED_MODEL"), "receptor_id"])
    if len(ids) != EXPECTED_RECEPTORS or scope.receptor_id.duplicated().any():
        raise ValueError("Invalid reference receptor set")
    return ids


def repair(root: Path, today: date) -> None:
    days = needed_dates(today)
    if not days:
        print("No prior days needed within this season.")
        return
    ids = target_ids(root)
    path = root / CACHE_DIRNAME / CACHE_FILENAME
    cache = read_cache(path) if path.exists() else pd.DataFrame()
    gaps = [d for d in days if cache.empty or
            not complete(cache.loc[cache.issue_date.eq(pd.Timestamp(d))], d, ids)]
    print(f"History {days[0]}..{days[-1]} | repair: {[d.isoformat() for d in gaps]}", flush=True)
    if not gaps:
        return
    recovered = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(rebuild, root, d, ids): d for d in gaps}
        for future in as_completed(futures):
            day = futures[future]
            try:
                rows = future.result()
                if not cache.empty and set(rows.columns) != set(cache.columns):
                    raise ValueError("Cache schema mismatch")
                recovered[day] = rows
                print(f"HISTORY PASS | {day} | 20/20 | exact 00Z", flush=True)
            except (subprocess.CalledProcessError, ValueError, OSError) as exc:
                # A missing archive must not prevent today's data collection.
                # Preserve the gap for the frozen gate, which forbids inference.
                print(f"::warning::History unavailable for {day}: {exc}", flush=True)
    if not recovered:
        return
    parts = []
    if not cache.empty:
        parts.append(cache.loc[~cache.issue_date.isin(pd.to_datetime(list(recovered)))])
    parts.extend(recovered.values())
    merged = pd.concat(parts, ignore_index=True).sort_values(["issue_date", "receptor_id"])
    if merged.duplicated(["issue_date", "receptor_id"]).any():
        raise ValueError("Duplicate receptor-day in rebuilt cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".pending")
    merged.to_parquet(staging, index=False)
    check = read_cache(staging)
    for d in recovered:
        if not complete(check.loc[check.issue_date.eq(pd.Timestamp(d))], d, ids):
            raise ValueError(f"Failed to persist {d}")
    staging.replace(path)
    print(f"HISTORY SAVED | days={len(recovered)}/{len(gaps)} | rows={len(merged)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    args = parser.parse_args()
    repair(args.runtime_root.resolve(), datetime.now(timezone.utc).date())
