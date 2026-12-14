-- Privilege separation for the Agent's Doc investigator (Postgres).
--
-- The investigator may READ everything, but may WRITE only:
--   * fix_proposals: new rows with status 'proposed' and no gate verdict / approval fields,
--     and edits of rows that are still 'proposed' (row-level security below)
--   * its OWN runs / llm_calls / tool_calls (rows of runs whose agent = 'investigator')
-- It can never write eval_cases, eval_results, settings_kv (gate thresholds, approval policy),
-- approvals, releases, active_versions, config_versions, incidents, chaos_events, ... :
-- those tables get SELECT only. Enforced by the database, not by asking nicely.
--
-- Apply AFTER Agent's Doc has created its tables (first use of the database), as the table owner:
--     agentsdoc db-roles --password '<secret>'
-- or: psql "$AGENTSDOC_DB_URL_PSQL" -v investigator_password="'<secret>'" -f deploy/postgres/roles.sql
-- Idempotent: safe to run again after upgrades (new tables become readable, never writable).

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agentsdoc_investigator') THEN
    CREATE ROLE agentsdoc_investigator LOGIN;
  END IF;
END
$$;
ALTER ROLE agentsdoc_investigator WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS
  PASSWORD :investigator_password;

GRANT USAGE ON SCHEMA public TO agentsdoc_investigator;
REVOKE CREATE ON SCHEMA public FROM agentsdoc_investigator;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM agentsdoc_investigator;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM agentsdoc_investigator;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO agentsdoc_investigator;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO agentsdoc_investigator;

-- the only writes
GRANT INSERT, UPDATE ON fix_proposals TO agentsdoc_investigator;
GRANT INSERT, UPDATE ON runs, llm_calls, tool_calls TO agentsdoc_investigator;
GRANT USAGE, SELECT ON SEQUENCE llm_calls_id_seq, tool_calls_id_seq TO agentsdoc_investigator;

-- Row-level security. Each table keeps a policy that leaves every OTHER role exactly as before
-- (the owner bypasses RLS anyway); the investigator gets its own, narrower policies.
ALTER TABLE runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE llm_calls ENABLE ROW LEVEL SECURITY;
ALTER TABLE tool_calls ENABLE ROW LEVEL SECURITY;
ALTER TABLE fix_proposals ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS agentsdoc_others ON runs;
CREATE POLICY agentsdoc_others ON runs USING (current_user <> 'agentsdoc_investigator')
  WITH CHECK (current_user <> 'agentsdoc_investigator');
DROP POLICY IF EXISTS investigator_read ON runs;
CREATE POLICY investigator_read ON runs FOR SELECT TO agentsdoc_investigator USING (true);
DROP POLICY IF EXISTS investigator_insert ON runs;
CREATE POLICY investigator_insert ON runs FOR INSERT TO agentsdoc_investigator WITH CHECK (agent = 'investigator');
DROP POLICY IF EXISTS investigator_update ON runs;
CREATE POLICY investigator_update ON runs FOR UPDATE TO agentsdoc_investigator
  USING (agent = 'investigator') WITH CHECK (agent = 'investigator');

DROP POLICY IF EXISTS agentsdoc_others ON llm_calls;
CREATE POLICY agentsdoc_others ON llm_calls USING (current_user <> 'agentsdoc_investigator')
  WITH CHECK (current_user <> 'agentsdoc_investigator');
DROP POLICY IF EXISTS investigator_read ON llm_calls;
CREATE POLICY investigator_read ON llm_calls FOR SELECT TO agentsdoc_investigator USING (true);
DROP POLICY IF EXISTS investigator_write ON llm_calls;
CREATE POLICY investigator_write ON llm_calls FOR INSERT TO agentsdoc_investigator WITH CHECK (
  EXISTS (SELECT 1 FROM runs r WHERE r.id = llm_calls.run_id AND r.agent = 'investigator'));

DROP POLICY IF EXISTS agentsdoc_others ON tool_calls;
CREATE POLICY agentsdoc_others ON tool_calls USING (current_user <> 'agentsdoc_investigator')
  WITH CHECK (current_user <> 'agentsdoc_investigator');
DROP POLICY IF EXISTS investigator_read ON tool_calls;
CREATE POLICY investigator_read ON tool_calls FOR SELECT TO agentsdoc_investigator USING (true);
DROP POLICY IF EXISTS investigator_write ON tool_calls;
CREATE POLICY investigator_write ON tool_calls FOR INSERT TO agentsdoc_investigator WITH CHECK (
  EXISTS (SELECT 1 FROM runs r WHERE r.id = tool_calls.run_id AND r.agent = 'investigator'));

DROP POLICY IF EXISTS agentsdoc_others ON fix_proposals;
CREATE POLICY agentsdoc_others ON fix_proposals USING (current_user <> 'agentsdoc_investigator')
  WITH CHECK (current_user <> 'agentsdoc_investigator');
DROP POLICY IF EXISTS investigator_read ON fix_proposals;
CREATE POLICY investigator_read ON fix_proposals FOR SELECT TO agentsdoc_investigator USING (true);
DROP POLICY IF EXISTS investigator_insert ON fix_proposals;
CREATE POLICY investigator_insert ON fix_proposals FOR INSERT TO agentsdoc_investigator WITH CHECK (
  status = 'proposed'
  AND gate_verdict IS NULL
  AND (gate_reasons IS NULL OR gate_reasons::text = 'null')
  AND (gate_scores IS NULL OR gate_scores::text = 'null')
  AND needs_approval IS NULL AND pr_url IS NULL AND candidate_version IS NULL);
DROP POLICY IF EXISTS investigator_update ON fix_proposals;
CREATE POLICY investigator_update ON fix_proposals FOR UPDATE TO agentsdoc_investigator
  USING (status = 'proposed')
  WITH CHECK (
    status = 'proposed'
    AND gate_verdict IS NULL
    AND (gate_reasons IS NULL OR gate_reasons::text = 'null')
    AND (gate_scores IS NULL OR gate_scores::text = 'null')
    AND needs_approval IS NULL AND pr_url IS NULL AND candidate_version IS NULL);
