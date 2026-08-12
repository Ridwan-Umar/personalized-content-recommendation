-- ============================================================
-- Personalized Content Recommendation System
-- Database Schema
-- ============================================================

-- Users table
CREATE TABLE IF NOT EXISTS users (
    user_id         SERIAL PRIMARY KEY,
    created_at      TIMESTAMP NOT NULL DEFAULT NOW(),
    age_group       VARCHAR(20),
    country         VARCHAR(50),
    device_type     VARCHAR(20),
    account_type    VARCHAR(20) DEFAULT 'free',
    is_active       BOOLEAN DEFAULT TRUE
);

-- Content items table
CREATE TABLE IF NOT EXISTS items (
    item_id         SERIAL PRIMARY KEY,
    title           TEXT NOT NULL,
    description     TEXT,
    category        VARCHAR(50) NOT NULL,
    subcategory     VARCHAR(50),
    author_id       INTEGER,
    published_at    TIMESTAMP,
    language        VARCHAR(10) DEFAULT 'en',
    tags            TEXT[],
    content_length  INTEGER,    -- word count
    created_at      TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Raw interaction events
CREATE TABLE IF NOT EXISTS interactions (
    interaction_id  BIGSERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL REFERENCES users(user_id),
    item_id         INTEGER NOT NULL REFERENCES items(item_id),
    event_type      VARCHAR(30) NOT NULL,   -- click, view, share, save, skip
    session_id      VARCHAR(64),
    dwell_time_sec  FLOAT,                  -- time spent on item (seconds)
    completion_rate FLOAT,                  -- fraction of content consumed [0,1]
    device_type     VARCHAR(20),
    timestamp       TIMESTAMP NOT NULL DEFAULT NOW(),
    source          VARCHAR(30)             -- homepage | search | recommendation
);

-- Pre-computed user-item recommendation scores (output of ML model)
CREATE TABLE IF NOT EXISTS recommendations (
    rec_id          BIGSERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL REFERENCES users(user_id),
    item_id         INTEGER NOT NULL REFERENCES items(item_id),
    score           FLOAT NOT NULL,
    model_version   VARCHAR(20),
    strategy        VARCHAR(30),            -- ann | popularity | cluster | hybrid
    generated_at    TIMESTAMP NOT NULL DEFAULT NOW(),
    served_at       TIMESTAMP,
    clicked         BOOLEAN DEFAULT FALSE,
    UNIQUE (user_id, item_id, model_version)
);

-- User cluster assignments (K-Means segmentation output)
CREATE TABLE IF NOT EXISTS user_clusters (
    user_id         INTEGER PRIMARY KEY REFERENCES users(user_id),
    cluster_id      INTEGER NOT NULL,
    cluster_dist    FLOAT,                  -- distance to cluster centroid
    assigned_at     TIMESTAMP NOT NULL DEFAULT NOW(),
    model_version   VARCHAR(20)
);

-- Item embeddings metadata (vectors stored in file system / vector DB)
CREATE TABLE IF NOT EXISTS item_embedding_meta (
    item_id         INTEGER PRIMARY KEY REFERENCES items(item_id),
    embedding_dim   INTEGER NOT NULL,
    model_name      VARCHAR(50),
    vector_path     TEXT,
    updated_at      TIMESTAMP NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Indexes for performance
-- ============================================================

CREATE INDEX IF NOT EXISTS idx_interactions_user_id  ON interactions(user_id);
CREATE INDEX IF NOT EXISTS idx_interactions_item_id  ON interactions(item_id);
CREATE INDEX IF NOT EXISTS idx_interactions_timestamp ON interactions(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_interactions_event_type ON interactions(event_type);
CREATE INDEX IF NOT EXISTS idx_recommendations_user_id ON recommendations(user_id);
CREATE INDEX IF NOT EXISTS idx_recommendations_score   ON recommendations(score DESC);
CREATE INDEX IF NOT EXISTS idx_items_category          ON items(category);
