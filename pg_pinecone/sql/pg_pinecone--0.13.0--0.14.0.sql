-- 0.13.0 -> 0.14.0: only the native engine stays. The remote engine (promote, attach, partitions,
-- recovery, detach), the document lane, embed/rerank, the API key, the pgvector engine and
-- track/topk go with their registry, queues, triggers and event triggers. Native indexes are untouched.

-- Refuse while 0.13.0 still syncs anything to Pinecone or holds work for it: the triggers would lose
-- their functions, the queues would never drain and quarantined vectors may be the only copy. Rows of
-- dropped tables are moot. Nothing has changed when this raises.
DO $$
DECLARE
    v_left text;
BEGIN
    SELECT string_agg(item, '; ' ORDER BY ord) INTO v_left FROM (
        SELECT 1 AS ord, 'tables synced to Pinecone: '
               || string_agg(t.relid::text || CASE WHEN t.storage = 'detached' THEN ' (detached)' ELSE '' END,
                             ', ' ORDER BY t.relid::text) AS item
          FROM pinecone.tables t
         WHERE t.synced_by <> 'am' AND (t.mode <> 'local' OR t.storage = 'detached')
           AND EXISTS (SELECT 1 FROM pg_catalog.pg_class c WHERE c.oid = t.relid::oid)
        HAVING count(*) > 0
        UNION ALL
        SELECT 2, 'remote indexes: ' || string_agg(t.am_index_relid::regclass::text, ', ' ORDER BY t.am_index_relid::regclass::text)
          FROM pinecone.tables t
         WHERE t.synced_by = 'am' AND t.mode <> 'local'
           AND EXISTS (SELECT 1 FROM pg_catalog.pg_class c WHERE c.oid = t.am_index_relid)
        HAVING count(*) > 0
        UNION ALL
        SELECT 3, 'document tables: ' || string_agg(d.relid::text, ', ' ORDER BY d.relid::text)
          FROM pinecone.doc_tables d
         WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_class c WHERE c.oid = d.relid::oid)
        HAVING count(*) > 0
        UNION ALL
        SELECT 4, count(*) || ' queued writes (pinecone.outbox)'
          FROM pinecone.outbox o
         WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_class c WHERE c.oid = o.relid::oid)
        HAVING count(*) > 0
        UNION ALL
        SELECT 5, count(*) || ' queued document writes (pinecone.doc_outbox)'
          FROM pinecone.doc_outbox o
         WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_class c WHERE c.oid = o.relid::oid)
        HAVING count(*) > 0
        UNION ALL
        SELECT 6, count(*) || ' pending demote_index calls (pinecone.pending_demotes)'
          FROM pinecone.pending_demotes p
         WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_class c WHERE c.oid = p.index_relid)
        HAVING count(*) > 0
        UNION ALL
        SELECT 7, count(*) || ' Pinecone indexes waiting to be deleted (pinecone.pending_cleanups)'
          FROM pinecone.pending_cleanups HAVING count(*) > 0
        UNION ALL
        SELECT 8, count(*) || ' quarantined vectors (pinecone.recover_quarantine)'
          FROM pinecone.recover_quarantine q
         WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_class c WHERE c.oid = q.relid::oid)
        HAVING count(*) > 0
    ) s;
    IF v_left IS NOT NULL THEN
        RAISE EXCEPTION 'pg_pinecone 0.14.0 serves only the native engine: %', v_left
            USING ERRCODE = '55000',
                  HINT = 'with pg_pinecone 0.13.0 installed, demote, demote_index (or DROP INDEX) or untrack_docs them '
                         'and let the queues drain, then upgrade again (runbook: Upgrading to 0.14.0)';
    END IF;
END
$$;

DROP EVENT TRIGGER IF EXISTS pg_pinecone_partition_on_sql_drop;
DROP EVENT TRIGGER IF EXISTS pg_pinecone_partition_on_ddl_end;
DROP EVENT TRIGGER IF EXISTS pg_pinecone_docs_on_sql_drop;
DROP EVENT TRIGGER IF EXISTS pg_pinecone_docs_on_ddl_end;
DROP EVENT TRIGGER IF EXISTS pg_pinecone_on_sql_drop;

DROP FUNCTION IF EXISTS pinecone._partition_on_sql_drop();
DROP FUNCTION IF EXISTS pinecone._partition_on_ddl_end();
DROP FUNCTION IF EXISTS pinecone._docs_on_sql_drop();
DROP FUNCTION IF EXISTS pinecone._docs_on_ddl_end();
DROP FUNCTION IF EXISTS pinecone._on_sql_drop();
DROP FUNCTION IF EXISTS pinecone._sync_trigger();
DROP FUNCTION IF EXISTS pinecone._docs_sync_trigger();
DROP FUNCTION IF EXISTS pinecone._detached_id_guard();
DROP FUNCTION IF EXISTS pinecone._partition_check_batch(text, text, text, jsonb);
DROP FUNCTION IF EXISTS pinecone._demote_attempt(oid);
DROP FUNCTION IF EXISTS pinecone._outbox_stats(oid);
DROP FUNCTION IF EXISTS pinecone._doc_outbox_stats(oid);
DROP FUNCTION IF EXISTS pinecone._has_stored_api_key();
DROP FUNCTION IF EXISTS pinecone._delete_all(oid);
DROP FUNCTION IF EXISTS pinecone._delete_ids(oid, text[]);
DROP FUNCTION IF EXISTS pinecone._doc_text_over_limit(text);
DROP FUNCTION IF EXISTS pinecone._doc_text_oversize_message(text, text);
DROP FUNCTION IF EXISTS pinecone._doc_text_tokens(text);
DROP FUNCTION IF EXISTS pinecone._docs_round(regclass);
DROP FUNCTION IF EXISTS pinecone._drain_relid(oid);
DROP FUNCTION IF EXISTS pinecone._install_detached_id_guard(regclass);
DROP FUNCTION IF EXISTS pinecone._is_recovering(oid);
DROP FUNCTION IF EXISTS pinecone._partition_namespace_bytes(text, text);
DROP FUNCTION IF EXISTS pinecone._push_rows(oid, jsonb);
DROP FUNCTION IF EXISTS pinecone._remove_detached_id_guard(regclass);
DROP FUNCTION IF EXISTS pinecone.attach_storage(regclass);
DROP FUNCTION IF EXISTS pinecone.backfill_docs(regclass, boolean);
DROP FUNCTION IF EXISTS pinecone.backup_readiness(regclass);
DROP FUNCTION IF EXISTS pinecone.clear_api_key();
DROP FUNCTION IF EXISTS pinecone.create_doc_index(text, jsonb, text, text);
DROP FUNCTION IF EXISTS pinecone.delete_partition(regclass, anycompatible);
DROP FUNCTION IF EXISTS pinecone.demote(regclass, boolean);
DROP FUNCTION IF EXISTS pinecone.demote_index(regclass);
DROP FUNCTION IF EXISTS pinecone.detach_storage(regclass, boolean);
DROP FUNCTION IF EXISTS pinecone.drop_doc_index(text);
DROP FUNCTION IF EXISTS pinecone.embed(text, text, text);
DROP FUNCTION IF EXISTS pinecone.embed_batch(text[], text, text);
DROP FUNCTION IF EXISTS pinecone.failed_docs(regclass);
DROP FUNCTION IF EXISTS pinecone.failed_partitions(regclass);
DROP FUNCTION IF EXISTS pinecone.flush(regclass, integer);
DROP FUNCTION IF EXISTS pinecone.flush_docs(regclass, integer);
DROP FUNCTION IF EXISTS pinecone.headline(regclass, text, text, text, text);
DROP FUNCTION IF EXISTS pinecone.outbox_discard(regclass, bigint);
DROP FUNCTION IF EXISTS pinecone.outbox_retry(regclass);
DROP FUNCTION IF EXISTS pinecone.partitions_of(regclass);
DROP FUNCTION IF EXISTS pinecone.promote(regclass, text, text, text, text, jsonb, text, text, text, text[], text, text);
DROP FUNCTION IF EXISTS pinecone.promote_index(regclass);
DROP FUNCTION IF EXISTS pinecone.recover_from_remote(regclass, boolean, text, text);
DROP FUNCTION IF EXISTS pinecone.repoint(regclass, text);
DROP FUNCTION IF EXISTS pinecone.rerank(text, text[], text, integer);
DROP FUNCTION IF EXISTS pinecone.retry_failed_docs(regclass);
DROP FUNCTION IF EXISTS pinecone.retry_failed_partition(regclass, anycompatible);
DROP FUNCTION IF EXISTS pinecone.retry_failed_partitions(regclass);
DROP FUNCTION IF EXISTS pinecone.search_doc_index(text, jsonb, integer, jsonb, text[], text);
DROP FUNCTION IF EXISTS pinecone.search_docs(regclass, text, text, text, jsonb, jsonb, real[], text, integer, anycompatible);
DROP FUNCTION IF EXISTS pinecone.set_api_key(text, text);
DROP FUNCTION IF EXISTS pinecone.set_engine(regclass, text, text, text, boolean, text);
DROP FUNCTION IF EXISTS pinecone.status();
DROP FUNCTION IF EXISTS pinecone.sync(regclass);
DROP FUNCTION IF EXISTS pinecone.topk(regclass, real[], integer, jsonb, anycompatible);
DROP FUNCTION IF EXISTS pinecone.track(regclass, text, text, text, text[]);
DROP FUNCTION IF EXISTS pinecone.track_docs(regclass, jsonb, text[], text, text, text, boolean, text);
DROP FUNCTION IF EXISTS pinecone.unpark_docs(regclass);
DROP FUNCTION IF EXISTS pinecone.untrack(regclass);
DROP FUNCTION IF EXISTS pinecone.untrack_docs(regclass, boolean, boolean);
DROP FUNCTION IF EXISTS pinecone.upsert_docs(text, jsonb, text);
DROP FUNCTION IF EXISTS pinecone.user_agent();

-- A dumped table leaves pg_extension.extconfig only through ALTER EXTENSION ... DROP.
ALTER EXTENSION pg_pinecone DROP TABLE pinecone.tables;
ALTER EXTENSION pg_pinecone DROP TABLE pinecone.doc_tables;
ALTER EXTENSION pg_pinecone DROP TABLE pinecone.partitions;
ALTER EXTENSION pg_pinecone DROP TABLE pinecone.pending_demotes;
ALTER EXTENSION pg_pinecone DROP TABLE pinecone.pending_cleanups;
ALTER EXTENSION pg_pinecone DROP SEQUENCE pinecone.pending_cleanups_id_seq;
ALTER EXTENSION pg_pinecone DROP TABLE pinecone.recover_quarantine;
DROP TABLE pinecone.tables, pinecone.doc_tables, pinecone.partitions, pinecone.pending_demotes,
    pinecone.pending_cleanups, pinecone.recover_quarantine, pinecone.outbox, pinecone.doc_outbox,
    pinecone._am_engine, pinecone.secret;

-- create_index builds native only; doctor makes no request. New signatures: DROP plus CREATE.
DROP FUNCTION pinecone.create_index(regclass, text, text, text, text, text, text, boolean, text, text);
DROP FUNCTION pinecone.doctor(boolean);

CREATE FUNCTION pinecone."create_index"(
	"tbl" regclass, /* PgRelation */
	"col" TEXT, /* & str */
	"metric" TEXT DEFAULT 'cosine', /* & str */
	"index_name" TEXT DEFAULT NULL, /* Option < & str > */
	"filter_column" TEXT DEFAULT NULL /* Option < & str > */
) RETURNS void
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'create_native_index_wrapper';

CREATE FUNCTION pinecone."doctor"() RETURNS TABLE (
	"check_name" TEXT,  /* String */
	"status" TEXT,  /* String */
	"detail" TEXT,  /* String */
	"hint" TEXT  /* Option < String > */
)
STRICT
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'doctor_local_wrapper';

-- The control file's comment reaches only CREATE EXTENSION.
COMMENT ON EXTENSION pg_pinecone IS 'Pinecone for Postgres: an IVF index with RaBitQ codes for pgvector columns';
