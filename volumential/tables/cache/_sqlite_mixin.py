# SPDX-License-Identifier: MIT
"""SQLite connection, schema, and chunked-payload row helpers for table cache."""

from __future__ import annotations

import json
import sqlite3
import zlib

from volumential.tables.cache import _payload as _pl, _types as _t


_T_CACHE, _T_KW = "nearfield_cache", "nearfield_cache_kwargs"
_T_CH, _T_META = "nearfield_cache_payload_chunks", "nearfield_cache_meta"
_SLOT_PK = "dim, kernel_type, q_order, source_box_level"
_CACHE_COLS = (
    "n_q_points", "quad_order", "n_pairs", "source_box_extent",
    "source_box_level_stored", "case_encoding_base", "case_encoding_shift",
    "build_method", "kernel_type_cached", "payload",
)
_UPSERT_SQL = (
    f"INSERT INTO {_T_CACHE} ({_SLOT_PK}, {', '.join(_CACHE_COLS)}) "
    f"VALUES ({', '.join('?' for _ in range(14))}) ON CONFLICT({_SLOT_PK}) "
    "DO UPDATE SET " + ", ".join(f"{c}=excluded.{c}" for c in _CACHE_COLS)
)

def _current_payload_chunk_bytes() -> int:
    return int(_pl._cache_pkg_attr("PAYLOAD_CHUNK_BYTES", _t.PAYLOAD_CHUNK_BYTES))

class _TableCacheSQLiteMixin:
    """SQLite schema, connection, metadata, and chunked row I/O mixin."""
    datafile: sqlite3.Connection
    filename: str
    root_extent: float
    _read_only: bool
    cache_schema_version: str

    def _ex(self, sql, params=()):
        return self.datafile.execute(sql, params)
    def _configure_connection(self, conn):
        conn.execute("PRAGMA foreign_keys = ON")
        ps = ["temp_store = MEMORY", "cache_size = -200000"]
        if not self._read_only:
            ps += ["journal_mode = WAL", "synchronous = NORMAL"]
        try:
            for p in ps:
                conn.execute(f"PRAGMA {p}")
        except sqlite3.DatabaseError:
            _t.logger.warning("Failed to apply SQLite tuning pragmas")

    def _create_tables(self):
        s = (
            "dim INTEGER NOT NULL, kernel_type TEXT NOT NULL, "
            "q_order INTEGER NOT NULL, source_box_level INTEGER NOT NULL"
        )
        fk = (
            f"FOREIGN KEY ({_SLOT_PK}) REFERENCES {_T_CACHE} ({_SLOT_PK}) "
            "ON DELETE CASCADE"
        )
        for ddl in (
            f"{_T_CACHE} ({s}, n_q_points INTEGER NOT NULL, "
            "quad_order INTEGER NOT NULL, n_pairs INTEGER NOT NULL, "
            "source_box_extent REAL NOT NULL, source_box_level_stored INTEGER "
            "NOT NULL, case_encoding_base INTEGER, case_encoding_shift INTEGER, "
            "build_method TEXT, kernel_type_cached TEXT, payload BLOB, "
            f"PRIMARY KEY ({_SLOT_PK}))",
            f"{_T_KW} ({s}, key TEXT NOT NULL, value_type TEXT NOT NULL, "
            f"value_text TEXT NOT NULL, PRIMARY KEY ({_SLOT_PK}, key), {fk})",
            f"{_T_CH} ({s}, chunk_index INTEGER NOT NULL, data BLOB NOT NULL, "
            f"PRIMARY KEY ({_SLOT_PK}, chunk_index), {fk})",
            f"{_T_META} (key TEXT PRIMARY KEY, value_type TEXT NOT NULL, "
            "value_text TEXT NOT NULL)",
        ):
            self._ex(f"CREATE TABLE IF NOT EXISTS {ddl}")

    def _table_exists(self, name):
        q = "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?"
        return self._ex(q, (name,)).fetchone() is not None

    def _inspect_schema(self):
        hc, hm = self._table_exists(_T_CACHE), self._table_exists(_T_META)
        cols = (
            {r["name"] for r in self._ex(f"PRAGMA table_info({_T_CACHE})")}
            if hc else set()
        )
        return hc, hm, cols, self._get_meta_value("schema_version") if hm else None

    def _init_schema(self):
        exp, conn = _t.TABLE_CACHE_SCHEMA_VERSION, self.datafile
        if not self._read_only:
            conn.execute("BEGIN IMMEDIATE")
        try:
            hc, hm, cols, ver = self._inspect_schema()
            bad = (
                f"Table cache {self.filename} incompatible schema "
                f"{ver!r} (expected {exp!r})."
            )
            if self._read_only:
                if not (hc and hm):
                    raise RuntimeError(f"Cache {self.filename} missing schema.")
                if "payload" not in cols or ver != exp:
                    raise RuntimeError(bad)
                self.cache_schema_version = ver
                return
            rc = (
                self._ex(f"SELECT COUNT(*) FROM {_T_CACHE}").fetchone()[0]
                if hc else 0
            )
            fresh = not hc and not hm
            ok = fresh or (
                "payload" in cols and (ver == exp or (ver is None and rc == 0))
            )
            if not ok:
                conn.rollback()
                raise RuntimeError(f"{bad} Existing contents were preserved.")
            self._create_tables()
            if fresh or ver is None:
                self._store_meta_value("schema_version", exp)
            self.cache_schema_version = exp
            conn.commit()
        except Exception:
            if not self._read_only and conn.in_transaction:
                conn.rollback()
            raise

    def _get_meta_value(self, key):
        q = f"SELECT value_type, value_text FROM {_T_META} WHERE key=?"
        row = self._ex(q, (key,)).fetchone()
        return None if row is None else _pl._deserialize_scalar(row[0], row[1])
    def _store_meta_value(self, key, value):
        vt, vx = _pl._serialize_scalar(value)
        self._ex(
            f"INSERT INTO {_T_META} (key, value_type, value_text) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_type=excluded.value_type, "
            "value_text=excluded.value_text", (key, vt, vx),
        )
    def _initialize_root_extent(self):
        stored = self._get_meta_value("root_extent")
        if stored is None:
            if not self._read_only:
                self._store_meta_value("root_extent", float(self.root_extent))
                self.datafile.commit()
        elif abs(float(stored) - float(self.root_extent)) >= 1e-15:
            raise RuntimeError(
                f"Table cache {self.filename} root_extent={stored} differs "
                f"from requested root_extent={self.root_extent}"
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
    def _slot_key(self, req):
        return (req.dim, req.kernel_type, req.q_order, req.source_box_level)
    def _record_exists(self, req):
        return self._record_build_method(req)[0]
    def _record_build_method(self, req):
        q = f"SELECT build_method FROM {_T_CACHE} WHERE {_t._SLOT_WHERE}"
        row = self._ex(q, self._slot_key(req)).fetchone()
        return (False, None) if row is None else (True, row["build_method"])

    def _load_record_with_kwargs(self, req):
        conn, started = self.datafile, not self.datafile.in_transaction
        if started:
            conn.execute("BEGIN")
        try:
            key = self._slot_key(req)
            rec = self._ex(
                f"SELECT * FROM {_T_CACHE} WHERE {_t._SLOT_WHERE}", key
            ).fetchone()
            rows = self._ex(
                f"SELECT key, value_type, value_text FROM {_T_KW} "
                f"WHERE {_t._SLOT_WHERE}", key,
            ).fetchall()
            lkw = {r[0]: _pl._deserialize_scalar(r[1], r[2]) for r in rows}
            if rec is not None and _pl._is_payload_manifest(rec["payload"]):
                rec = dict(rec)
                rec["payload"] = self._read_payload_chunks(key, rec["payload"])
        finally:
            if started and conn.in_transaction:
                conn.execute("ROLLBACK")
        return rec, lkw

    def _payload_chunk_bytes(self):
        lim = int(self.datafile.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)) // 2
        return max(1, min(_current_payload_chunk_bytes(), lim))

    def _read_payload_chunks(self, key, mblob):
        try:
            m = json.loads(bytes(mblob[len(_t._PAYLOAD_MANIFEST_MAGIC) :]).decode())
            n_ch, tot = int(m["n_chunks"]), int(m["total_bytes"])
            if n_ch < 1 or not self._table_exists(_T_CH):
                return None
            w = f"WHERE {_t._SLOT_WHERE} AND chunk_index >= 0 AND chunk_index < ?"
            cnt, sz = self._ex(
                f"SELECT COUNT(*), COALESCE(SUM(LENGTH(data)), 0) FROM {_T_CH} {w}",
                (*key, n_ch),
            ).fetchone()
            if cnt != n_ch or sz != tot:
                return None
            pl, off, seen = bytearray(tot), 0, 0
            cur = self._ex(
                f"SELECT chunk_index, data FROM {_T_CH} {w} ORDER BY chunk_index",
                (*key, n_ch),
            )
            for idx, (ci, raw) in enumerate(cur):
                if ci != idx or off + len(d := memoryview(raw).cast("B")) > tot:
                    return None
                pl[off : off + len(d)] = d
                off, seen = off + len(d), seen + 1
            if seen != n_ch or off != tot or (
                zlib.crc32(pl) & 0xFFFFFFFF
            ) != int(m["crc32"]):
                return None
        except (KeyError, TypeError, ValueError, OverflowError, UnicodeDecodeError):
            return None
        return pl

    def _write_cache_entry(self, req, rec_vals, cache_kwargs):
        conn, pl = self.datafile, rec_vals[-1]
        cb, chunks = self._payload_chunk_bytes(), None
        if pl is not None and len(pl) > cb:
            v = memoryview(pl).cast("B")
            chunks = [v[s : s + cb] for s in range(0, len(v), cb)]
            meta = {
                "n_chunks": len(chunks), "total_bytes": len(v),
                "chunk_bytes": cb, "crc32": zlib.crc32(v) & 0xFFFFFFFF,
            }
            man = (
                _t._PAYLOAD_MANIFEST_MAGIC
                + json.dumps(meta, sort_keys=True).encode()
            )
            rec_vals = (*rec_vals[:-1], man)
        key, had_tx = self._slot_key(req), conn.in_transaction
        conn.execute("SAVEPOINT table_cache_entry")
        try:
            self._ex(_UPSERT_SQL, rec_vals)
            for tbl in (_T_CH, _T_KW):
                self._ex(f"DELETE FROM {tbl} WHERE {_t._SLOT_WHERE}", key)
            for idx, data in enumerate(chunks or ()):
                self._ex(
                    f"INSERT INTO {_T_CH} ({_SLOT_PK}, chunk_index, data) "
                    "VALUES (?, ?, ?, ?, ?, ?)", (*key, idx, data),
                )
            rows = []
            for k, val in cache_kwargs.items():
                if val is None:
                    continue
                try:
                    vt, vx = _pl._serialize_scalar(val)
                except TypeError:
                    continue
                rows.append((*key, k, vt, str(vx)))
            if rows:
                conn.executemany(
                    f"INSERT INTO {_T_KW} ({_SLOT_PK}, key, value_type, value_text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)", rows,
                )
            conn.commit()
        except BaseException:
            if had_tx and conn.in_transaction:
                conn.execute("ROLLBACK TO table_cache_entry")
                conn.execute("RELEASE table_cache_entry")
            else:
                conn.rollback()
            raise
