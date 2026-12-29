# SPDX-License-Identifier: MIT
"""SQLite connection, schema, and chunked-payload row helpers for table cache."""

from __future__ import annotations

import json
import sqlite3
import sys
import zlib

from volumential.tables.cache._payload import (
    _deserialize_scalar,
    _is_payload_manifest,
    _serialize_scalar,
)
from volumential.tables.cache._types import (
    _PAYLOAD_MANIFEST_MAGIC,
    _SLOT_WHERE,
    PAYLOAD_CHUNK_BYTES,
    TABLE_CACHE_SCHEMA_VERSION,
    logger,
)


def _current_payload_chunk_bytes() -> int:
    pkg = sys.modules.get("volumential.tables.cache")
    if pkg is not None:
        return int(getattr(pkg, "PAYLOAD_CHUNK_BYTES", PAYLOAD_CHUNK_BYTES))
    return int(PAYLOAD_CHUNK_BYTES)


class _TableCacheSQLiteMixin:
    """SQLite schema, connection, metadata, and chunked row I/O mixin."""

    def _configure_connection(self, conn):
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA cache_size = -200000")
            if not self._read_only:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.DatabaseError:
            logger.warning("Failed to apply SQLite tuning pragmas")

    def _create_tables(self):
        slot_cols = (
            "dim INTEGER NOT NULL, kernel_type TEXT NOT NULL, "
            "q_order INTEGER NOT NULL, source_box_level INTEGER NOT NULL"
        )
        slot_fk = (
            "FOREIGN KEY (dim, kernel_type, q_order, source_box_level) "
            "REFERENCES nearfield_cache "
            "(dim, kernel_type, q_order, source_box_level) ON DELETE CASCADE"
        )
        for ddl in (
            f"CREATE TABLE IF NOT EXISTS nearfield_cache ({slot_cols}, "
            "n_q_points INTEGER NOT NULL, quad_order INTEGER NOT NULL, "
            "n_pairs INTEGER NOT NULL, source_box_extent REAL NOT NULL, "
            "source_box_level_stored INTEGER NOT NULL, "
            "case_encoding_base INTEGER, case_encoding_shift INTEGER, "
            "build_method TEXT, kernel_type_cached TEXT, payload BLOB, "
            "PRIMARY KEY (dim, kernel_type, q_order, source_box_level))",
            f"CREATE TABLE IF NOT EXISTS nearfield_cache_kwargs ({slot_cols}, "
            "key TEXT NOT NULL, value_type TEXT NOT NULL, "
            "value_text TEXT NOT NULL, "
            "PRIMARY KEY (dim, kernel_type, q_order, source_box_level, key), "
            f"{slot_fk})",
            "CREATE TABLE IF NOT EXISTS nearfield_cache_payload_chunks "
            f"({slot_cols}, chunk_index INTEGER NOT NULL, data BLOB NOT NULL, "
            "PRIMARY KEY "
            "(dim, kernel_type, q_order, source_box_level, chunk_index), "
            f"{slot_fk})",
            "CREATE TABLE IF NOT EXISTS nearfield_cache_meta "
            "(key TEXT PRIMARY KEY, value_type TEXT NOT NULL, "
            "value_text TEXT NOT NULL)",
        ):
            self.datafile.execute(ddl)

    def _table_exists(self, name):
        row = self.datafile.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        return row is not None

    def _inspect_schema(self):
        has_cache = self._table_exists("nearfield_cache")
        has_meta = self._table_exists("nearfield_cache_meta")
        cols = (
            {
                r["name"]
                for r in self.datafile.execute("PRAGMA table_info(nearfield_cache)")
            }
            if has_cache
            else set()
        )
        ver = self._get_meta_value("schema_version") if has_meta else None
        return has_cache, has_meta, cols, ver

    def _init_schema(self):
        if self._read_only:
            has_cache, has_meta, cols, ver = self._inspect_schema()
            if not has_cache or not has_meta:
                raise RuntimeError(
                    f"Table cache {self.filename} is missing required "
                    "schema tables."
                )
            if "payload" not in cols or ver != TABLE_CACHE_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Table cache {self.filename} has incompatible schema "
                    f"{ver!r} (expected {TABLE_CACHE_SCHEMA_VERSION!r})."
                )
            self.cache_schema_version = ver
            return

        self.datafile.execute("BEGIN IMMEDIATE")
        try:
            has_cache, has_meta, cols, ver = self._inspect_schema()
            if not has_cache and not has_meta:
                self._create_tables()
                self._store_meta_value("schema_version", TABLE_CACHE_SCHEMA_VERSION)
                self.cache_schema_version = TABLE_CACHE_SCHEMA_VERSION
                self.datafile.commit()
                return
            rcnt = (
                self.datafile.execute(
                    "SELECT COUNT(*) FROM nearfield_cache"
                ).fetchone()[0]
                if has_cache
                else 0
            )
            if "payload" in cols and (
                ver == TABLE_CACHE_SCHEMA_VERSION or (ver is None and rcnt == 0)
            ):
                self._create_tables()
                if ver is None:
                    self._store_meta_value(
                        "schema_version", TABLE_CACHE_SCHEMA_VERSION
                    )
                self.cache_schema_version = TABLE_CACHE_SCHEMA_VERSION
                self.datafile.commit()
                return
            self.datafile.rollback()
            raise RuntimeError(
                f"Table cache {self.filename} has incompatible or missing "
                f"schema version {ver!r} (expected {TABLE_CACHE_SCHEMA_VERSION!r})."
                " Existing cache contents were preserved; "
                "remove the legacy file or open a fresh cache path."
            )
        except Exception:
            if self.datafile.in_transaction:
                self.datafile.rollback()
            raise

    def _get_meta_value(self, key):
        row = self.datafile.execute(
            "SELECT value_type, value_text FROM nearfield_cache_meta WHERE key=?",
            (key,),
        ).fetchone()
        return (
            None
            if row is None
            else _deserialize_scalar(row["value_type"], row["value_text"])
        )

    def _store_meta_value(self, key, value):
        vt, vx = _serialize_scalar(value)
        self.datafile.execute(
            "INSERT INTO nearfield_cache_meta (key, value_type, value_text) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET "
            "value_type=excluded.value_type, value_text=excluded.value_text",
            (key, vt, vx),
        )

    def _initialize_root_extent(self):
        stored = self._get_meta_value("root_extent")
        if stored is None:
            if not self._read_only:
                self._store_meta_value("root_extent", float(self.root_extent))
                self.datafile.commit()
            return
        if abs(float(stored) - float(self.root_extent)) >= 1e-15:
            raise RuntimeError(
                f"Table cache {self.filename} was built with "
                f"root_extent={stored}, which differs from requested "
                f"root_extent={self.root_extent}"
            )

    def close(self):
        """Commit pending transactions and close the SQLite connection."""
        if not self._read_only:
            self.datafile.commit()
        self.datafile.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()

    # {{{ SQLite row helpers

    def _slot_key(self, req):
        return (req.dim, req.kernel_type, req.q_order, req.source_box_level)

    def _record_exists(self, req):
        return self._record_build_method(req)[0]

    def _record_build_method(self, req):
        row = self.datafile.execute(
            f"SELECT build_method FROM nearfield_cache WHERE {_SLOT_WHERE}",
            self._slot_key(req),
        ).fetchone()
        return (False, None) if row is None else (True, row["build_method"])

    def _load_record_with_kwargs(self, req):
        conn = self.datafile
        started = not conn.in_transaction
        if started:
            conn.execute("BEGIN")
        try:
            key = self._slot_key(req)
            record = conn.execute(
                f"SELECT * FROM nearfield_cache WHERE {_SLOT_WHERE}", key
            ).fetchone()
            rows = conn.execute(
                "SELECT key, value_type, value_text "
                f"FROM nearfield_cache_kwargs WHERE {_SLOT_WHERE}",
                key,
            ).fetchall()
            loaded_kwargs = {
                r["key"]: _deserialize_scalar(r["value_type"], r["value_text"])
                for r in rows
            }
            if record is not None and _is_payload_manifest(record["payload"]):
                record = dict(record)
                record["payload"] = self._read_payload_chunks(
                    key, record["payload"]
                )
        finally:
            if started and conn.in_transaction:
                conn.execute("ROLLBACK")
        return record, loaded_kwargs

    def _payload_chunk_bytes(self):
        limit = int(self.datafile.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)) // 2
        return max(1, min(_current_payload_chunk_bytes(), limit))

    def _read_payload_chunks(self, key, manifest_blob):
        try:
            raw_manifest = bytes(manifest_blob[len(_PAYLOAD_MANIFEST_MAGIC) :])
            manifest = json.loads(raw_manifest.decode("utf-8"))
            n_chunks = int(manifest["n_chunks"])
            total = int(manifest["total_bytes"])
            if n_chunks < 1 or not self._table_exists(
                "nearfield_cache_payload_chunks"
            ):
                return None
            stored = self.datafile.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(data)), 0) "
                f"FROM nearfield_cache_payload_chunks WHERE {_SLOT_WHERE} "
                "AND chunk_index >= 0 AND chunk_index < ?",
                (*key, n_chunks),
            ).fetchone()
            if stored[0] != n_chunks or stored[1] != total:
                return None
            payload = bytearray(total)
            offset = 0
            for idx in range(n_chunks):
                row = self.datafile.execute(
                    "SELECT data FROM nearfield_cache_payload_chunks "
                    f"WHERE {_SLOT_WHERE} AND chunk_index=?",
                    (*key, idx),
                ).fetchone()
                if row is None:
                    return None
                data = memoryview(row["data"]).cast("B")
                if offset + len(data) > total:
                    return None
                payload[offset : offset + len(data)] = data
                offset += len(data)
            if (
                offset != total
                or (zlib.crc32(payload) & 0xFFFFFFFF) != int(manifest["crc32"])
            ):
                return None
        except (KeyError, TypeError, ValueError, OverflowError, UnicodeDecodeError):
            return None
        return payload

    def _write_cache_entry(self, req, record_values, cache_kwargs):
        conn = self.datafile
        payload = record_values[-1]
        chunk_bytes = self._payload_chunk_bytes()
        chunks = None
        if payload is not None and len(payload) > chunk_bytes:
            view = memoryview(payload).cast("B")
            chunks = [
                view[s : s + chunk_bytes]
                for s in range(0, len(view), chunk_bytes)
            ]
            manifest = _PAYLOAD_MANIFEST_MAGIC + json.dumps(
                {
                    "n_chunks": len(chunks),
                    "total_bytes": len(view),
                    "chunk_bytes": chunk_bytes,
                    "crc32": zlib.crc32(view) & 0xFFFFFFFF,
                },
                sort_keys=True,
            ).encode("utf-8")
            record_values = (*record_values[:-1], manifest)

        key = self._slot_key(req)
        had_tx = conn.in_transaction
        conn.execute("SAVEPOINT table_cache_entry")
        try:
            conn.execute(
                """
                INSERT INTO nearfield_cache (
                    dim, kernel_type, q_order, source_box_level,
                    n_q_points, quad_order, n_pairs,
                    source_box_extent, source_box_level_stored,
                    case_encoding_base, case_encoding_shift,
                    build_method, kernel_type_cached, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dim, kernel_type, q_order, source_box_level)
                DO UPDATE SET
                    n_q_points=excluded.n_q_points, quad_order=excluded.quad_order,
                    n_pairs=excluded.n_pairs,
                    source_box_extent=excluded.source_box_extent,
                    source_box_level_stored=excluded.source_box_level_stored,
                    case_encoding_base=excluded.case_encoding_base,
                    case_encoding_shift=excluded.case_encoding_shift,
                    build_method=excluded.build_method,
                    kernel_type_cached=excluded.kernel_type_cached,
                    payload=excluded.payload
                """,
                record_values,
            )
            conn.execute(
                f"DELETE FROM nearfield_cache_payload_chunks WHERE {_SLOT_WHERE}",
                key,
            )
            for idx, data in enumerate(chunks or ()):
                conn.execute(
                    "INSERT INTO nearfield_cache_payload_chunks "
                    "(dim, kernel_type, q_order, source_box_level, "
                    "chunk_index, data) VALUES (?, ?, ?, ?, ?, ?)",
                    (*key, idx, data),
                )
            conn.execute(
                f"DELETE FROM nearfield_cache_kwargs WHERE {_SLOT_WHERE}", key
            )
            rows = []
            for k, v in cache_kwargs.items():
                if v is None:
                    continue
                try:
                    vt, vx = _serialize_scalar(v)
                except TypeError:
                    continue
                rows.append((*key, k, vt, str(vx)))
            if rows:
                conn.executemany(
                    "INSERT INTO nearfield_cache_kwargs "
                    "(dim, kernel_type, q_order, source_box_level, "
                    "key, value_type, value_text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
            conn.commit()
        except BaseException:
            if had_tx and conn.in_transaction:
                conn.execute("ROLLBACK TO table_cache_entry")
                conn.execute("RELEASE table_cache_entry")
            else:
                conn.rollback()
            raise

    # }}}
