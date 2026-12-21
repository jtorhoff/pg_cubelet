//! `COMMENT ON` for every public object in schema `cubelet`: `\df+`,
//! `\dt+` and `obj_description()` then describe the API in place. One
//! statement each; the text holds no newline and no bare apostrophe
//! (SQL literals in examples are doubled). A long text is split into
//! adjacent `'...'` literals, one per source line, which SQL joins
//! into one. A changed or added statement goes verbatim into the
//! cycle's upgrade script too: the upgrade drill's catalog compare
//! checks comments. `tests::public_objects_carry_a_comment` fails on
//! an uncommented new object.

#![forbid(unsafe_code)]

use pgrx::prelude::*;

extension_sql!(
    r#"
        -- diagnostics

        COMMENT ON FUNCTION cubelet.doctor () IS
            'Setup and health check, one row per check with status '
        'ok, warn or fail and a hint. Example: SELECT * FROM '
        'cubelet.doctor()';

        COMMENT ON FUNCTION cubelet.worker_version () IS
            'The library version (compiled) against the catalog '
        'version (installed) and whether the worker idles '
        'because they differ; then run ALTER EXTENSION '
        'pg_cubelet UPDATE.';

        -- indexes

        COMMENT ON FUNCTION cubelet.create_index (regclass, text,
            text, text, text) IS
            'Creates a native USING cubelet index on a vector '
        'column, with an optional filter column. Example: '
        'SELECT cubelet.create_index(''items'', ''embedding'')';

        COMMENT ON FUNCTION cubelet.index_drift (regclass) IS
            'Rows inserted into a native index since its last build, '
        'as a count and a fraction of the total. Example: '
        'SELECT * FROM '
        'cubelet.index_drift(''items_embedding_cubelet_idx'')';

        COMMENT ON FUNCTION cubelet.index_fit (regclass) IS
            'How well a native index''s records fit their lists: '
        'their count against the build''s, and their mean '
        'squared distance to their centroid, which the '
        'maintenance worker compares with its build''s. Example: '
        'SELECT * FROM '
        'cubelet.index_fit(''items_embedding_cubelet_idx'')';

        COMMENT ON FUNCTION cubelet.index_format (regclass) IS
            'The on-disk format version of a cubelet index and '
        'whether this build reads it. Example: SELECT * FROM '
        'cubelet.index_format(''items_embedding_cubelet_idx'')';

        COMMENT ON FUNCTION cubelet.index_calibration (regclass) IS
            'The probe count and rescore pool a native index '
        'calibrated at build time, and the defaults its scans '
        'use. Example: SELECT * FROM '
        'cubelet.index_calibration(''items_embedding_cubelet_id'
        'x'')';

        COMMENT ON FUNCTION cubelet.schedule_maintenance (regclass,
            double precision, double precision) IS
            'Registers a native index for automatic REINDEX by the '
        'worker once its growth or misfit (cubelet.index_fit) '
        'reaches growth_threshold or misfit_threshold (needs '
        'cubelet.auto_maintain = on; a flat index only once it '
        'has grown to twice its small_n_threshold). Example: '
        'SELECT cubelet.schedule_maintenance(''items_embedding_'
        'cubelet_idx'')';

        COMMENT ON FUNCTION cubelet.maintenance_status () IS
            'One row per index scheduled for maintenance (with '
        'cubelet.schedule_maintenance, or by the worker for a '
        'flat index that outgrew its small_n_threshold), with '
        'its drift, last growth and misfit, and last error. '
        'Example: SELECT * '
        'FROM cubelet.maintenance_status()';

        COMMENT ON FUNCTION cubelet.last_scan_mode () IS
            'Which scan path the last pg_cubelet index scan of this '
        'session took (flat, h or l; none before the first scan '
        'of the session); for tuning and tests.';

        COMMENT ON FUNCTION cubelet.last_scan_stats () IS
            'Counters of the last pg_cubelet index scan of this '
        'session: batches, rows rescored, whether it was capped '
        'or deepened.';

        -- tables

        COMMENT ON TABLE cubelet.index_maintenance IS
            'The native indexes scheduled for maintenance (with '
        'cubelet.schedule_maintenance, or by the worker for a '
        'flat index that outgrew its small_n_threshold) and '
        'their thresholds. Read it through '
        'cubelet.maintenance_status().';
    "#,
    name = "pg_cubelet_comments",
    finalize,
);
