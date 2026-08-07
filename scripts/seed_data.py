"""
Seed the local market-data database.

A fresh clone has no candles, so every backtest fails with "No historical
data found". This script is the fix, and it is what ``make demo`` runs.

Two modes:

``--offline`` (default in CI)
    Loads the compressed CSV fixtures committed under ``scripts/fixtures/``.
    Instant, hermetic, deterministic — the same bytes produce the same
    backtest numbers on every machine, which is what makes CI meaningful.

``--live`` (default interactively)
    Fetches real candles from Coinbase's public market-data API. No API
    key and no account required: these are public endpoints. Falls back to
    the offline fixtures if the network is unavailable.

Usage::

    python -m scripts.seed_data                       # live, sensible defaults
    python -m scripts.seed_data --offline             # fixtures only
    python -m scripts.seed_data --symbols BTC-USD ETH-USD --granularities ONE_HOUR
    python -m scripts.seed_data --days 365 --refresh-fixtures
"""

from __future__ import annotations

import argparse
import gzip
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from core.config.constants import GRANULARITY_TO_SECONDS

logger = logging.getLogger("seed_data")

FIXTURE_DIR = Path(__file__).parent / "fixtures"
COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/{product}/candles"

# Coinbase returns at most 300 candles per request.
_MAX_CANDLES_PER_REQUEST = 300
_REQUEST_TIMEOUT = 20
_RATE_LIMIT_SLEEP = 0.34          # ~3 requests/second, within the public limit

DEFAULT_SYMBOLS = ["BTC-USD", "ETH-USD"]
DEFAULT_GRANULARITIES = ["ONE_HOUR", "SIX_HOUR", "ONE_DAY"]
DEFAULT_DAYS = 365

_OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def fetch_candles(symbol: str, granularity: str, days: int) -> pd.DataFrame:
    """Fetch *days* of candles for *symbol* from Coinbase's public API.

    Returns a DataFrame indexed by UTC timestamp with OHLCV columns,
    or an empty DataFrame if the granularity is unsupported upstream.
    """
    seconds = GRANULARITY_TO_SECONDS.get(granularity)
    if seconds is None:
        logger.warning("Unknown granularity %s — skipping", granularity)
        return pd.DataFrame()

    # Coinbase only serves these bucket sizes.
    if seconds not in (60, 300, 900, 3600, 21600, 86400):
        logger.warning(
            "%s (%ss) is not a Coinbase bucket size — derive it by resampling instead",
            granularity, seconds,
        )
        return pd.DataFrame()

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    span = timedelta(seconds=seconds * _MAX_CANDLES_PER_REQUEST)

    frames, window_start = [], start
    while window_start < end:
        window_end = min(window_start + span, end)
        try:
            response = requests.get(
                COINBASE_CANDLES_URL.format(product=symbol),
                params={
                    "granularity": seconds,
                    "start": window_start.isoformat(),
                    "end": window_end.isoformat(),
                },
                timeout=_REQUEST_TIMEOUT,
                headers={"User-Agent": "crypto-quant-platform/seed"},
            )
            response.raise_for_status()
            rows = response.json()
        except requests.RequestException as exc:
            raise ConnectionError(f"Coinbase request failed: {exc}") from exc

        if rows:
            # API returns [time, low, high, open, close, volume]
            chunk = pd.DataFrame(
                rows, columns=["time", "low", "high", "open", "close", "volume"]
            )
            frames.append(chunk)

        window_start = window_end
        time.sleep(_RATE_LIMIT_SLEEP)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = (
        df.drop_duplicates(subset="time")
          .set_index("time")
          .sort_index()[_OHLCV_COLUMNS]
          .astype(float)
    )
    df.index = df.index.tz_localize(None)   # storage layer expects naive UTC
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _fixture_path(symbol: str, granularity: str) -> Path:
    return FIXTURE_DIR / f"{symbol.replace('-', '_')}_{granularity.lower()}.csv.gz"


def save_fixture(df: pd.DataFrame, symbol: str, granularity: str) -> Path:
    """Write *df* to a gzipped CSV fixture.

    Text rather than a binary .db so the file diffs, compresses, and can be
    reviewed — important for a repository intended to be read by buyers.
    """
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    path = _fixture_path(symbol, granularity)
    with gzip.open(path, "wt", newline="") as fh:
        df.to_csv(fh, float_format="%.8g")
    logger.info("Wrote fixture %s (%d rows, %.0f KB)",
                path.name, len(df), path.stat().st_size / 1024)
    return path


def load_fixture(symbol: str, granularity: str) -> pd.DataFrame:
    """Load a committed fixture, or return an empty DataFrame if absent."""
    path = _fixture_path(symbol, granularity)
    if not path.exists():
        return pd.DataFrame()
    with gzip.open(path, "rt") as fh:
        df = pd.read_csv(fh, index_col=0, parse_dates=True)
    df.index.name = "date"
    return df[_OHLCV_COLUMNS].astype(float)


def available_fixtures() -> list[tuple[str, str]]:
    """Return ``(symbol, granularity)`` for every committed fixture."""
    if not FIXTURE_DIR.exists():
        return []
    found = []
    for path in sorted(FIXTURE_DIR.glob("*.csv.gz")):
        stem = path.name[: -len(".csv.gz")]
        base, _, gran = stem.partition("_usd_")
        if gran:
            found.append((f"{base.upper()}-USD", gran.upper()))
    return found


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def seed(symbols: list[str], granularities: list[str], days: int,
         offline: bool = False, refresh_fixtures: bool = False) -> dict:
    """Populate the database. Returns ``{(symbol, granularity): row_count}``."""
    import core.db_manipulation as database_interaction

    written: dict = {}
    for granularity in granularities:
        for symbol in symbols:
            df = pd.DataFrame()

            if not offline:
                try:
                    logger.info("Fetching %s %s (%d days) from Coinbase…",
                                symbol, granularity, days)
                    df = fetch_candles(symbol, granularity, days)
                except ConnectionError as exc:
                    logger.warning("%s — falling back to the committed fixture", exc)

            if df.empty:
                df = load_fixture(symbol, granularity)
                if df.empty:
                    logger.warning("No data for %s %s (no fixture either) — skipping",
                                   symbol, granularity)
                    continue
                logger.info("Loaded fixture for %s %s (%d rows)",
                            symbol, granularity, len(df))
            elif refresh_fixtures:
                save_fixture(df, symbol, granularity)

            database_interaction.export_historical_to_db({symbol: df}, granularity)
            written[(symbol, granularity)] = len(df)

    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed the local market-data database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--granularities", nargs="+", default=DEFAULT_GRANULARITIES)
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--offline", action="store_true",
                        help="Use committed fixtures only; never touch the network.")
    parser.add_argument("--refresh-fixtures", action="store_true",
                        help="Rewrite the committed fixtures from freshly fetched data.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    written = seed(
        symbols=args.symbols,
        granularities=args.granularities,
        days=args.days,
        offline=args.offline,
        refresh_fixtures=args.refresh_fixtures,
    )

    if not written:
        logger.error(
            "Nothing was seeded. Re-run with --offline to use the committed "
            "fixtures, or check your network connection."
        )
        return 1

    total = sum(written.values())
    print(f"\nSeeded {total:,} candles across {len(written)} series:")
    for (symbol, granularity), count in sorted(written.items()):
        print(f"  {symbol:10} {granularity:16} {count:>7,} candles")
    print("\nReady. Try:  curl -s localhost:5000/api/health | jq .data.checks.market_data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
