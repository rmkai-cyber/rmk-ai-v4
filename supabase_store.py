"""RMK AI Supabase persistence helpers.

Required environment variables:
  SUPABASE_URL
  SUPABASE_SERVICE_ROLE_KEY

The service-role key must only be used in GitHub Actions/server-side secrets.
Never expose it in browser code or commit it to Git.
"""
from __future__ import annotations

import os
from typing import Iterable
import pandas as pd
from supabase import create_client

COLS = ["draw_date", "lottery_name", "draw_number", "prize_tier", "number"]
CONFLICT = "draw_date,lottery_name,draw_number,prize_tier,number"


def _client():
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY environment variable."
        )
    return create_client(url, key)


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLS if c not in frame.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {', '.join(missing)}")
    out = frame[COLS].copy().fillna("")
    out["draw_date"] = out["draw_date"].map(lambda x: pd.to_datetime(x, errors="raise").strftime("%Y-%m-%d"))
    for c in ["lottery_name", "draw_number", "prize_tier"]:
        out[c] = out[c].astype(str).str.strip()
    out["number"] = (
        out["number"].astype(str).str.strip()
        .str.replace(r"\.0$", "", regex=True).str.zfill(4)
    )
    if not out["number"].str.fullmatch(r"\d{4}").all():
        raise ValueError("Every number must be exactly four digits.")
    if (out[["lottery_name", "draw_number", "prize_tier"]].eq("").any(axis=1)).any():
        raise ValueError("Lottery name, draw number and prize tier cannot be empty.")
    return out.drop_duplicates(subset=COLS).reset_index(drop=True)


def upsert_frame(frame: pd.DataFrame, batch_size: int = 500) -> int:
    """Idempotently upsert rows; returns the number submitted."""
    clean = normalize_frame(frame)
    if clean.empty:
        return 0
    client = _client()
    records = clean.to_dict(orient="records")
    for start in range(0, len(records), batch_size):
        client.table("lottery_results").upsert(
            records[start:start + batch_size],
            on_conflict=CONFLICT,
            returning="minimal",
        ).execute()
    return len(records)


def sync_csv(path: str) -> int:
    """Upload a complete CSV snapshot without deleting existing Supabase rows."""
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    return upsert_frame(frame)


def fetch_all() -> pd.DataFrame:
    """Fetch all rows in pages; requires an authorized server-side client."""
    client = _client()
    rows = []
    page_size = 1000
    start = 0
    while True:
        response = (
            client.table("lottery_results")
            .select(",".join(COLS))
            .order("draw_date")
            .range(start, start + page_size - 1)
            .execute()
        )
        batch = response.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size
    return normalize_frame(pd.DataFrame(rows, columns=COLS)) if rows else pd.DataFrame(columns=COLS)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="CSV snapshot to sync")
    args = parser.parse_args()
    count = sync_csv(args.csv_path)
    print(f"Supabase sync complete: {count} unique CSV rows submitted (upsert; no deletes).")
