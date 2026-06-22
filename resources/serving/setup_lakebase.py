"""Provision the Lakebase serving layer for the Smart Metering app.

End-to-end, idempotent setup / refresh of the reverse-ETL serving path:

  1. (Re)build the compact ``app_serving_*`` Delta tables from Gold/Silver by
     running ``serving_tables.sql`` on the SQL warehouse.
  2. Register a Unity Catalog *database catalog* over the Lakebase Postgres
     instance (so synced tables have a UC target).
  3. Create / refresh a Lakebase **synced table** (reverse ETL) for each
     serving table, with the right primary key(s) and SNAPSHOT scheduling.

This is a SERVING-LAYER tool — it never touches the medallion/gold jobs
(``analytics/jobs/*``); it only reads the Gold/Silver tables and writes the
``app_serving_*`` copies + their Postgres mirrors.

Usage (from the repo root)::

    python resources/serving/setup_lakebase.py            # full setup
    python resources/serving/setup_lakebase.py --refresh  # rebuild + re-sync
    python resources/serving/setup_lakebase.py --sql-only # only rebuild Delta

Requires: databricks-sdk>=0.61, a usable CLI profile (default
``fevm-dante-classic-stable``). See docs/LAKEBASE_SERVING.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.database import (
    DatabaseCatalog,
    NewPipelineSpec,
    SyncedDatabaseTable,
    SyncedTableSchedulingPolicy,
    SyncedTableSpec,
)

# ── Deployment coordinates (the app's workspace; see app.yaml) ───────────────
PROFILE = "fevm-dante-classic-stable"
WAREHOUSE_ID = "114b2f7bfa1273b1"
SOURCE_CATALOG = "dante_classic_stable_catalog"
SOURCE_SCHEMA = "smart_metering"

INSTANCE_NAME = "smart-metering-db"
# UC database catalog over the Postgres instance + the logical PG database.
PG_CATALOG = "smart_metering_pg"
PG_DATABASE = "smart_metering"
PG_SCHEMA = "public"  # synced tables land in the Postgres `public` schema

SQL_FILE = Path(__file__).with_name("serving_tables.sql")

# Serving table -> primary key column(s). Drives both the source PK assertion
# (in serving_tables.sql) and the synced-table spec here.
SERVING_TABLES: dict[str, list[str]] = {
    "app_serving_fleet_summary": ["summary_id"],
    "app_serving_load_curve": ["event_ts"],
    "app_serving_recent_reads": ["meter_id", "event_ts"],
    "app_serving_device_mix": ["device_type"],
    "app_serving_neutral_integrity": ["meter_id"],
    "app_serving_transformer_load": ["transformer_id", "event_ts"],
    "app_serving_ev_pv_detection": ["meter_id"],
    "app_serving_ev_pv_predictions": ["meter_id"],
    "app_serving_grid_topology": ["meter_id"],
    "app_serving_cost_attribution_daily": [
        "usage_date",
        "use_case",
        "layer",
        "sku_name",
        "usage_unit",
    ],
}


def _split_statements(sql_text: str) -> list[str]:
    """Split the .sql file into executable statements.

    The statements API runs ONE statement per call and does not carry ``USE``
    across calls, so we strip ``--`` comments FIRST (they may contain ';'),
    then split on ';', and drop the ``USE`` lines (catalog/schema are passed
    per-statement instead).
    """
    # Strip line comments first — comment text can contain ';' which would
    # otherwise split a statement mid-comment.
    no_comments = "\n".join(
        ln.split("--", 1)[0] if "--" in ln else ln for ln in sql_text.splitlines()
    )
    stmts: list[str] = []
    for raw in no_comments.split(";"):
        stmt = raw.strip()
        if not stmt or stmt.upper().startswith("USE "):
            continue
        stmts.append(stmt)
    return stmts


def run_sql(w: WorkspaceClient) -> None:
    print(f"▶ Rebuilding app_serving_* Delta tables from {SQL_FILE.name} ...")
    stmts = _split_statements(SQL_FILE.read_text())
    for i, stmt in enumerate(stmts, 1):
        head = " ".join(stmt.split())[:80]
        resp = w.statement_execution.execute_statement(
            statement=stmt,
            warehouse_id=WAREHOUSE_ID,
            catalog=SOURCE_CATALOG,
            schema=SOURCE_SCHEMA,
            wait_timeout="50s",
        )
        state = resp.status.state.value if resp.status and resp.status.state else "?"
        # Long ALTER/CTAS may exceed the 50s inline wait — poll to completion.
        while state in ("PENDING", "RUNNING"):
            time.sleep(3)
            resp = w.statement_execution.get_statement(resp.statement_id)
            state = resp.status.state.value if resp.status and resp.status.state else "?"
        if state != "SUCCEEDED":
            err = resp.status.error.message if resp.status and resp.status.error else state
            raise SystemExit(f"  ✗ [{i}/{len(stmts)}] FAILED: {head}\n    {err}")
        print(f"  ✓ [{i}/{len(stmts)}] {head}")


def ensure_catalog(w: WorkspaceClient) -> None:
    try:
        cat = w.database.get_database_catalog(name=PG_CATALOG)
        print(f"▶ Database catalog '{PG_CATALOG}' already exists (db={cat.database_name}).")
        return
    except Exception:
        pass
    print(f"▶ Registering UC database catalog '{PG_CATALOG}' over {INSTANCE_NAME} ...")
    w.database.create_database_catalog(
        DatabaseCatalog(
            name=PG_CATALOG,
            database_instance_name=INSTANCE_NAME,
            database_name=PG_DATABASE,
            create_database_if_not_exists=True,
        )
    )
    print(f"  ✓ catalog '{PG_CATALOG}' -> postgres db '{PG_DATABASE}'")


def sync_tables(w: WorkspaceClient) -> None:
    print(f"▶ Creating / refreshing {len(SERVING_TABLES)} synced tables (SNAPSHOT) ...")
    created: list[str] = []
    for tbl, pk in SERVING_TABLES.items():
        target = f"{PG_CATALOG}.{PG_SCHEMA}.{tbl}"
        source = f"{SOURCE_CATALOG}.{SOURCE_SCHEMA}.{tbl}"
        try:
            w.database.create_synced_database_table(
                SyncedDatabaseTable(
                    name=target,
                    database_instance_name=INSTANCE_NAME,
                    logical_database_name=PG_DATABASE,
                    spec=SyncedTableSpec(
                        source_table_full_name=source,
                        primary_key_columns=pk,
                        scheduling_policy=SyncedTableSchedulingPolicy.SNAPSHOT,
                        create_database_objects_if_missing=True,
                        new_pipeline_spec=NewPipelineSpec(
                            storage_catalog=SOURCE_CATALOG,
                            storage_schema=SOURCE_SCHEMA,
                        ),
                    ),
                )
            )
            created.append(target)
            print(f"  ✓ created synced table {target}  (pk={','.join(pk)})")
        except Exception as e:
            msg = repr(e)
            if "already exists" in msg or "ALREADY_EXISTS" in msg:
                print(f"  • {target} already exists — re-run with a SNAPSHOT trigger to refresh")
            else:
                print(f"  ✗ {target}: {msg[:200]}")
    if created:
        print("\n▶ Waiting for initial snapshots to complete (this can take a few min) ...")
        _wait_for_syncs(w, created)


def _wait_for_syncs(w: WorkspaceClient, targets: list[str], timeout_s: int = 1200) -> None:
    deadline = time.time() + timeout_s
    pending = set(targets)
    while pending and time.time() < deadline:
        time.sleep(15)
        done = set()
        for t in pending:
            try:
                st = w.database.get_synced_database_table(name=t)
                state = (
                    st.data_synchronization_status.detailed_state
                    if st.data_synchronization_status
                    else None
                )
                state_s = str(state) if state else "?"
                if "ONLINE" in state_s or "SUCCEEDED" in state_s:
                    print(f"  ✓ {t}: {state_s}")
                    done.add(t)
                elif "FAILED" in state_s or "OFFLINE" in state_s:
                    print(f"  ✗ {t}: {state_s}")
                    done.add(t)
            except Exception as e:
                print(f"  ? {t}: {repr(e)[:120]}")
        pending -= done
    if pending:
        print(f"  … still syncing (not fatal): {', '.join(sorted(pending))}")


# ── Direct-load fallback (no UC database catalog required) ───────────────────
# The managed synced-table path (ensure_catalog + sync_tables) registers a UC
# *database catalog* over the Postgres instance, which needs CREATE CATALOG on
# the metastore. Where that grant is unavailable, this fallback performs the
# reverse-ETL directly: it reads each compact ``app_serving_*`` Delta table over
# the SQL warehouse and COPYs it straight into the Postgres ``public`` schema
# over OAuth — same destination tables, same PKs, no UC catalog. It is a
# point-in-time load (re-run to refresh); the synced-table path above is the
# managed, incrementally-scheduled equivalent once CREATE CATALOG is granted.

_ARROW_PG_TYPES = {  # arrow type-id prefix -> Postgres column type
    "string": "text",
    "large_string": "text",
    "bool": "boolean",
    "timestamp": "timestamp",
}


def _pg_type(arrow_type: object) -> str:
    import pyarrow as pa  # type: ignore

    t = arrow_type
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_timestamp(t) or pa.types.is_date(t):
        return "timestamp"
    if pa.types.is_integer(t):
        return "bigint"
    if pa.types.is_floating(t) or pa.types.is_decimal(t):
        return "double precision"
    return "text"


def _resolve_ipv4(host: str) -> str | None:
    """Resolve an IPv4 for ``host`` (macOS' resolver can't follow the Lakebase
    CNAME chain, so psycopg needs an explicit ``hostaddr``)."""
    import re
    import subprocess

    try:
        out = subprocess.run(
            ["dig", "+short", host], capture_output=True, text=True, timeout=10
        ).stdout
    except Exception:
        return None
    ips = [ln for ln in out.split() if re.match(r"^\d+\.\d+\.\d+\.\d+$", ln)]
    return ips[-1] if ips else None


def _pg_connect(w: WorkspaceClient):  # noqa: ANN201 - psycopg connection
    import uuid

    import psycopg

    inst = w.database.get_database_instance(name=INSTANCE_NAME)
    cred = w.database.generate_database_credential(
        request_id=str(uuid.uuid4()), instance_names=[INSTANCE_NAME]
    )
    user = w.current_user.me().user_name
    kwargs: dict[str, object] = dict(
        host=inst.read_write_dns,
        dbname=PG_DATABASE,
        user=user,
        password=cred.token,
        sslmode="require",
        connect_timeout=20,
    )
    ip = _resolve_ipv4(inst.read_write_dns)
    if ip:
        kwargs["hostaddr"] = ip
    return psycopg.connect(**kwargs)


def direct_load(w: WorkspaceClient) -> None:
    import pandas as pd
    from databricks import sql as dbsql
    from psycopg import sql as pgsql

    cfg = w.config
    print(f"▶ Direct-loading {len(SERVING_TABLES)} tables Delta → Postgres (public) ...")
    pg = _pg_connect(w)
    wh = dbsql.connect(
        server_hostname=cfg.host,
        http_path=f"/sql/1.0/warehouses/{WAREHOUSE_ID}",
        credentials_provider=lambda: cfg.authenticate,
    )
    try:
        for tbl, pk in SERVING_TABLES.items():
            src = f"{SOURCE_CATALOG}.{SOURCE_SCHEMA}.{tbl}"
            with wh.cursor() as c:
                c.execute(f"SELECT * FROM {src}")
                arrow = c.fetchall_arrow()
            # Build identifiers via psycopg.sql.Identifier so column/table names
            # are properly quoted/escaped (the Postgres type for each column is a
            # controlled value from _pg_type, composed as a literal SQL fragment).
            tbl_ident = pgsql.Identifier(PG_SCHEMA, tbl)
            coldefs = pgsql.SQL(", ").join(
                pgsql.SQL("{} {}").format(pgsql.Identifier(f.name), pgsql.SQL(_pg_type(f.type)))
                for f in arrow.schema
            )
            pklist = pgsql.SQL(", ").join(pgsql.Identifier(c) for c in pk)
            collist = pgsql.SQL(", ").join(pgsql.Identifier(f.name) for f in arrow.schema)
            df = arrow.to_pandas()
            # NaN/NaT -> None so psycopg writes SQL NULL.
            df = df.astype(object).where(pd.notnull(df), None)
            with pg.cursor() as cur:
                cur.execute(pgsql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(tbl_ident))
                cur.execute(
                    pgsql.SQL("CREATE TABLE {} ({}, PRIMARY KEY ({}))").format(
                        tbl_ident, coldefs, pklist
                    )
                )
                with cur.copy(
                    pgsql.SQL("COPY {} ({}) FROM STDIN").format(tbl_ident, collist)
                ) as copy:
                    for row in df.itertuples(index=False, name=None):
                        copy.write_row(row)
            pg.commit()
            print(f"  ✓ {tbl}: {len(df):,} rows  (pk={','.join(pk)})")
        # The deployed app connects as its own service-principal Postgres role;
        # let any role on the instance read the serving tables (demo-grade — for
        # tighter control, GRANT SELECT to the specific app SP role instead).
        with pg.cursor() as cur:
            schema_ident = pgsql.Identifier(PG_SCHEMA)
            cur.execute(pgsql.SQL("GRANT USAGE ON SCHEMA {} TO PUBLIC").format(schema_ident))
            cur.execute(
                pgsql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO PUBLIC").format(schema_ident)
            )
        pg.commit()
        print("  ✓ granted SELECT on serving tables to PUBLIC")
    finally:
        pg.close()
        wh.close()
    print("\n✅ Direct-load complete — Postgres serving tables ready.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Set up the Lakebase serving layer.")
    ap.add_argument("--profile", default=PROFILE)
    ap.add_argument("--sql-only", action="store_true", help="only rebuild the Delta serving tables")
    ap.add_argument("--refresh", action="store_true", help="rebuild Delta + re-sync (same as default for new tables)")
    ap.add_argument(
        "--direct-load",
        action="store_true",
        help="rebuild Delta, then COPY straight into Postgres (no UC catalog / "
        "CREATE CATALOG needed) instead of creating synced tables",
    )
    ap.add_argument(
        "--no-sql",
        action="store_true",
        help="skip the Delta rebuild (e.g. re-run only the Postgres load/sync)",
    )
    args = ap.parse_args()

    w = WorkspaceClient(profile=args.profile)
    if not args.no_sql:
        run_sql(w)
    if args.sql_only:
        print("\n✅ Serving Delta tables rebuilt (‑‑sql-only: skipped Lakebase sync).")
        return
    if args.direct_load:
        direct_load(w)
        return
    ensure_catalog(w)
    sync_tables(w)
    print("\n✅ Lakebase serving layer ready.")


if __name__ == "__main__":
    sys.exit(main())
