"""Usage metrics, bronze -> silver -> gold, in DuckDB with optional Azure Blob backing.

Only metadata is stored (language, lengths, latency...), never message text. Session ids
are random uuids per browser tab.

bronze: raw json events. With Azure: one append blob per day, replayed into duckdb at startup.
silver: typed table. gold: aggregates for the admin panel.
"""
import json
import logging
import queue
import threading
import time
from datetime import date, datetime, timedelta, timezone

import duckdb
import streamlit as st

from config import APP_TIMEZONE, AZURE_CONTAINER, AZURE_STORAGE_CONNECTION_STRING, BASE_DIR

APP_VERSION = "3.1"
log = logging.getLogger(__name__)

SILVER_SELECT = """
    SELECT
        json_extract_string(raw_json, '$.session_id'),
        json_extract_string(raw_json, '$.role'),
        json_extract_string(raw_json, '$.language'),
        json_extract_string(raw_json, '$.reply_mode'),
        json_extract_string(raw_json, '$.input_type'),
        CAST(json_extract(raw_json, '$.chars') AS INTEGER),
        CAST(json_extract(raw_json, '$.latency_ms') AS INTEGER),
        ingestion_time
"""


def _utc_naive(ts: datetime) -> datetime:
    """New events carry +00:00. Old ones are naive: written with the server clock, which
    is utc on streamlit cloud (a few early local runs used IST). Treated as utc."""
    return ts.astimezone(timezone.utc).replace(tzinfo=None) if ts.tzinfo else ts


def _blob_day(name: str) -> date | None:
    # bronze/events-YYYY-MM-DD.jsonl
    try:
        return date.fromisoformat(name.removesuffix(".jsonl")[-10:])
    except ValueError:
        return None


class AzureBronze:
    """bronze/events-YYYY-MM-DD.jsonl append blobs."""

    def __init__(self, connection_string: str, container: str):
        from azure.storage.blob import BlobServiceClient, ExponentialRetry

        # no network calls in here. the sdk defaults (20s connect timeout, 15s+ retry backoff)
        # hung for ~40-60s on a flaky connection, hence the tighter settings
        self._container = BlobServiceClient.from_connection_string(
            connection_string,
            connection_timeout=5,
            read_timeout=15,
            retry_policy=ExponentialRetry(initial_backoff=1, increment_base=2, retry_total=2),
        ).get_container_client(container)
        self._init_writer()

    def _init_writer(self):
        # writes are queued and sent from a background thread so chat never waits on azure
        self.last_error = None
        self._queue: queue.Queue = queue.Queue(maxsize=10_000)
        threading.Thread(target=self._writer_loop, name="kz-metrics-writer", daemon=True).start()

    def append(self, line: str, ts: datetime):
        try:
            self._queue.put_nowait((line, ts))
        except queue.Full:
            self.last_error = "QueueFull (Azure unreachable for a long time?)"

    def flush(self, timeout: float = 30.0) -> bool:
        """Block until the queue drains (tests, and before the dashboard reads)."""
        deadline = time.time() + timeout
        while self._queue.unfinished_tasks and time.time() < deadline:
            time.sleep(0.05)
        return not self._queue.unfinished_tasks

    def _writer_loop(self):
        while True:
            line, ts = self._queue.get()
            try:
                self._append_now(line, ts)
                self.last_error = None
            except Exception as exc:  # metrics shouldn't take the app down
                self.last_error = type(exc).__name__
                log.warning("Could not write metric to Azure: %s", type(exc).__name__)
            finally:
                self._queue.task_done()

    def _ensure_container(self):
        from azure.core.exceptions import HttpResponseError, ResourceExistsError

        try:
            self._container.create_container()
        except ResourceExistsError:
            pass
        except HttpResponseError:
            # container-scoped SAS can't create containers, fine as long as it exists
            log.info("Could not create the metrics container; assuming it exists")

    def _append_now(self, line: str, ts: datetime):
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

        blob = self._container.get_blob_client(f"bronze/events-{ts:%Y-%m-%d}.jsonl")
        data = (line + "\n").encode("utf-8")
        try:
            blob.append_block(data)
        except ResourceNotFoundError:  # first write of the day, or no container yet
            for attempt in range(2):
                try:
                    # IfMissing -> "If-None-Match: *", so we never clobber a blob another writer
                    # just created. don't pass etag="*" too: the sdk leaves it in kwargs and
                    # requests raises a TypeError.
                    blob.create_append_blob(match_condition=MatchConditions.IfMissing)
                    break
                except ResourceExistsError:
                    break
                except ResourceNotFoundError:  # container missing
                    if attempt:
                        raise
                    self._ensure_container()
            blob.append_block(data)

    def read_all(self, since: date | None = None) -> list[str]:
        lines = []
        for item in self._container.list_blobs(name_starts_with="bronze/"):
            # blobs are split by utc day: an IST day starts on the previous utc day, hence the -1
            if since and _blob_day(item.name) and _blob_day(item.name) < since - timedelta(days=1):
                continue  # whole day is older than asked for, don't download it
            text = self._container.download_blob(item.name).readall().decode("utf-8")
            lines.extend(ln for ln in text.splitlines() if ln.strip())
        return lines


class DataLakehouse:
    def __init__(self, db_path, bronze: AzureBronze | None = None, background_history: bool = True):
        self.bronze = bronze
        self.setup_error = None
        self.history_loaded = bronze is None
        self._history_note = ""
        # with azure, duckdb is in-memory and rebuilt from the blobs
        self._con = duckdb.connect(":memory:" if bronze else str(db_path))
        self._lock = threading.Lock()  # connection is shared across sessions/threads
        self._init_tables()
        if bronze:
            # events logged after this are already in duckdb, history load skips them
            self._history_cutoff = datetime.now(timezone.utc).replace(tzinfo=None)
            if background_history:  # nothing needs old stats to serve a request
                threading.Thread(target=self._hydrate_from_bronze, name="kz-metrics-history", daemon=True).start()
            else:
                self._hydrate_from_bronze()

    @property
    def last_azure_error(self) -> str | None:
        return self.setup_error or (self.bronze.last_error if self.bronze else None)

    @property
    def storage(self) -> str:
        if not self.bronze:
            return "local DuckDB file"
        if not self.history_loaded:
            return "Azure Blob Storage (loading earlier stats…)"
        return "Azure Blob Storage" + self._history_note

    def _init_tables(self):
        with self._lock:
            # pre-3.0 tables, these stored message text
            self._con.execute("DROP TABLE IF EXISTS bronze_logs")
            self._con.execute("DROP TABLE IF EXISTS silver_conversations")
            self._con.execute("""
                CREATE TABLE IF NOT EXISTS bronze_events (
                    ingestion_time TIMESTAMP,
                    raw_json JSON
                )
            """)
            self._con.execute("""
                CREATE TABLE IF NOT EXISTS silver_events (
                    session_id VARCHAR,
                    role VARCHAR,
                    language VARCHAR,
                    reply_mode VARCHAR,
                    input_type VARCHAR,
                    chars INTEGER,
                    latency_ms INTEGER,
                    timestamp TIMESTAMP
                )
            """)

    def _hydrate_from_bronze(self):
        try:
            lines = self.bronze.read_all()
        except Exception as exc:
            log.warning("Could not read metrics from Azure (%s); starting empty", type(exc).__name__)
            self._history_note = f" (couldn't load earlier stats: {type(exc).__name__})"
            self.history_loaded = True
            return
        rows = []
        for line in lines:
            try:
                ts = _utc_naive(datetime.fromisoformat(json.loads(line)["ts"]))
            except (ValueError, KeyError, TypeError):
                continue  # skip bad lines
            if ts < self._history_cutoff:
                rows.append((ts, line))
        if rows:
            with self._lock:
                self._con.execute("CREATE TEMP TABLE history (ingestion_time TIMESTAMP, raw_json JSON)")
                self._con.executemany("INSERT INTO history VALUES (?, CAST(? AS JSON))", rows)
                self._con.execute("INSERT INTO bronze_events SELECT * FROM history")
                self._con.execute(f"INSERT INTO silver_events {SILVER_SELECT} FROM history")
                self._con.execute("DROP TABLE history")
        self.history_loaded = True

    def log_event(self, session_id, role, language, reply_mode, input_type, chars, latency_ms=None):
        """Log one event. Metadata only, no message text."""
        ts = datetime.now(timezone.utc)
        payload = json.dumps({
            "ts": ts.isoformat(),  # +00:00 included, see _utc_naive
            "session_id": session_id,
            "role": role,
            "language": language,
            "reply_mode": reply_mode,
            "input_type": input_type,
            "chars": chars,
            "latency_ms": latency_ms,
            "app_version": APP_VERSION,
        })

        if self.bronze:
            self.bronze.append(payload, ts)  # queued

        params = {"ts": ts.replace(tzinfo=None), "payload": payload}  # duckdb column is naive utc
        with self._lock:
            self._con.execute("BEGIN TRANSACTION")
            try:
                self._con.execute("INSERT INTO bronze_events VALUES ($ts, CAST($payload AS JSON))", params)
                self._con.execute(
                    f"INSERT INTO silver_events {SILVER_SELECT} FROM (SELECT $ts AS ingestion_time, CAST($payload AS JSON) AS raw_json)",
                    params,
                )
                self._con.execute("COMMIT")
            except Exception:
                self._con.execute("ROLLBACK")
                raise

    def fetch_events(self, since: date | None = None):
        """Fresh copy of the events for the admin dashboard, ts in APP_TIMEZONE (naive).

        since is a date in APP_TIMEZONE.

        With azure this goes to the blobs, not duckdb, so it also picks up events
        written by other app instances (e.g. local runs) since this one started.
        """
        import pandas as pd

        cols = ["ts", "session_id", "role", "language", "reply_mode", "input_type", "chars", "latency_ms"]
        if self.bronze:
            self.bronze.flush(timeout=3)  # get our own queued events in first
            rows = []
            for line in self.bronze.read_all(since):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            df = pd.DataFrame(rows).reindex(columns=cols)
        else:
            with self._lock:
                df = self._con.execute(
                    "SELECT timestamp AS ts, * EXCLUDE (timestamp) FROM silver_events"
                ).df().reindex(columns=cols)
        if df.empty:
            return df
        utc = df["ts"].map(lambda v: _utc_naive(v if isinstance(v, datetime) else datetime.fromisoformat(v)))
        df["ts"] = pd.to_datetime(utc).dt.tz_localize("UTC").dt.tz_convert(APP_TIMEZONE).dt.tz_localize(None)
        df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")
        df["chars"] = pd.to_numeric(df["chars"], errors="coerce")
        if since:
            df = df[df["ts"].dt.date >= since]
        return df.sort_values("ts").reset_index(drop=True)

    def get_gold_metrics(self):
        with self._lock:
            return self._con.execute("""
                SELECT
                    language,
                    COUNT(*) FILTER (WHERE role = 'user') AS user_msgs,
                    COUNT(DISTINCT session_id) AS sessions,
                    COUNT(*) FILTER (WHERE role = 'user' AND reply_mode = 'english') AS english_mode_msgs,
                    COUNT(*) FILTER (WHERE role = 'user' AND input_type = 'voice') AS voice_msgs,
                    CAST(ROUND(AVG(latency_ms) FILTER (WHERE role = 'assistant')) AS INTEGER) AS avg_reply_ms
                FROM silver_events
                GROUP BY language
                ORDER BY user_msgs DESC
            """).df()


@st.cache_resource(show_spinner=False)
def get_lakehouse() -> DataLakehouse:
    """No network calls here; history loads in the background."""
    bronze = None
    if AZURE_STORAGE_CONNECTION_STRING:
        try:
            bronze = AzureBronze(AZURE_STORAGE_CONNECTION_STRING, AZURE_CONTAINER)
        except Exception as exc:  # e.g. malformed connection string
            log.warning("Azure Blob Storage unavailable (%s); using local metrics only", type(exc).__name__)
            lakehouse = DataLakehouse(BASE_DIR / "lingo_lakehouse.db")
            lakehouse.setup_error = f"{type(exc).__name__} (check AZURE_STORAGE_CONNECTION_STRING)"
            return lakehouse
    return DataLakehouse(BASE_DIR / "lingo_lakehouse.db", bronze)
