//! `COMMENT ON` for every public object in schema `pinecone`: `\df+`, `\dt+` and
//! `obj_description()` then describe the API in place. One line each, no newline, no bare
//! apostrophe (SQL literals in examples are doubled). A changed or added line goes verbatim
//! into the cycle's upgrade script too: the upgrade drill's catalog compare checks comments.
//! `tests::public_objects_carry_a_comment` fails on an uncommented new object.

use pgrx::prelude::*;

extension_sql!(
    r#"
-- diagnostics
COMMENT ON FUNCTION pinecone.doctor() IS 'Setup and health check, one row per check with status ok, warn or fail and a hint. Example: SELECT * FROM pinecone.doctor()';
COMMENT ON FUNCTION pinecone.worker_version() IS 'The library version (compiled) against the catalog version (installed) and whether the worker idles because they differ; then run ALTER EXTENSION pg_pinecone UPDATE.';
-- indexes
COMMENT ON FUNCTION pinecone.create_index(regclass, text, text, text, text) IS 'Creates a native USING pinecone index on a vector column, with an optional filter column. Example: SELECT pinecone.create_index(''items'', ''embedding'')';
COMMENT ON FUNCTION pinecone.index_drift(regclass) IS 'Rows inserted into a native index since its last build, as a count and a fraction of the total. Example: SELECT * FROM pinecone.index_drift(''items_embedding_pinecone_idx'')';
COMMENT ON FUNCTION pinecone.index_format(regclass) IS 'The on-disk format version of a pinecone index and whether this build reads it. Example: SELECT * FROM pinecone.index_format(''items_embedding_pinecone_idx'')';
COMMENT ON FUNCTION pinecone.index_calibration(regclass) IS 'The probe count and rescore pool a native index calibrated at build time, and the defaults its scans use. Example: SELECT * FROM pinecone.index_calibration(''items_embedding_pinecone_idx'')';
COMMENT ON FUNCTION pinecone.reindex_native_indexes(boolean) IS 'Rebuilds every native index below the current on-disk format, or only lists them with dry_run => true. Example: SELECT * FROM pinecone.reindex_native_indexes(true)';
COMMENT ON FUNCTION pinecone.schedule_maintenance(regclass, double precision) IS 'Registers a native index for automatic REINDEX by the worker once its drift reaches drift_threshold (needs pinecone.auto_maintain = on). Example: SELECT pinecone.schedule_maintenance(''items_embedding_pinecone_idx'')';
COMMENT ON FUNCTION pinecone.maintenance_status() IS 'One row per index registered with pinecone.schedule_maintenance, with its current drift and last error. Example: SELECT * FROM pinecone.maintenance_status()';
COMMENT ON FUNCTION pinecone.last_scan_mode() IS 'Which scan path the last pg_pinecone index scan of this session took (flat, h or l; none before the first scan of the session); for tuning and tests.';
COMMENT ON FUNCTION pinecone.last_scan_stats() IS 'Counters of the last pg_pinecone index scan of this session: batches, rows rescored, whether it was capped or deepened.';
-- tables
COMMENT ON TABLE pinecone.index_maintenance IS 'The native indexes registered with pinecone.schedule_maintenance and their drift threshold. Read it through pinecone.maintenance_status().';
"#,
    name = "pg_pinecone_comments",
    finalize,
);
