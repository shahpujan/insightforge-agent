-- Apply manually to the database containing insightforge.research_runs.
BEGIN;

CREATE TABLE IF NOT EXISTS insightforge.watchlist (
    watchlist_id UUID PRIMARY KEY,
    topic TEXT NOT NULL CHECK (char_length(topic) BETWEEN 1 AND 500 AND topic ~ '[^[:space:]]'),
    schedule_frequency TEXT NOT NULL CHECK (schedule_frequency IN ('daily', 'weekly')),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    last_run TIMESTAMPTZ,
    next_run TIMESTAMPTZ NOT NULL,
    last_successful_run_id UUID REFERENCES insightforge.research_runs(run_id),
    -- Environment variable name only. Never store a webhook URL here.
    slack_webhook_ref TEXT CHECK (slack_webhook_ref ~ '^INSIGHTFORGE_SLACK_[A-Z0-9_]{1,80}$'),
    claim_token UUID UNIQUE,
    claimed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK ((claim_token IS NULL) = (claimed_at IS NULL))
);

CREATE INDEX IF NOT EXISTS watchlist_due_idx
    ON insightforge.watchlist (next_run, watchlist_id)
    WHERE is_active AND claim_token IS NULL;

CREATE TABLE IF NOT EXISTS insightforge.watchlist_alerts (
    alert_id UUID PRIMARY KEY,
    watchlist_id UUID NOT NULL REFERENCES insightforge.watchlist(watchlist_id) ON DELETE CASCADE,
    previous_run_id UUID NOT NULL REFERENCES insightforge.research_runs(run_id),
    current_run_id UUID NOT NULL REFERENCES insightforge.research_runs(run_id),
    added_findings JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(added_findings) = 'array'),
    removed_findings JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(removed_findings) = 'array'),
    changed_findings JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(changed_findings) = 'array'),
    is_read BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (previous_run_id <> current_run_id),
    UNIQUE (watchlist_id, current_run_id)
);

CREATE INDEX IF NOT EXISTS watchlist_alerts_feed_idx
    ON insightforge.watchlist_alerts (created_at DESC, alert_id);
CREATE INDEX IF NOT EXISTS watchlist_alerts_unread_idx
    ON insightforge.watchlist_alerts (created_at DESC, alert_id) WHERE NOT is_read;

COMMIT;
