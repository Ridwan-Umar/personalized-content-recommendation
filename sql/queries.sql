-- ============================================================
-- Personalized Content Recommendation System
-- Feature Extraction Queries
-- ============================================================


-- ----------------------------------------------------------------
-- Q1: User interaction summary features (last 30 days)
-- ----------------------------------------------------------------
SELECT
    u.user_id,
    u.age_group,
    u.device_type,
    COUNT(i.interaction_id)                         AS total_interactions_30d,
    COUNT(CASE WHEN i.event_type = 'click'  THEN 1 END) AS clicks_30d,
    COUNT(CASE WHEN i.event_type = 'view'   THEN 1 END) AS views_30d,
    COUNT(CASE WHEN i.event_type = 'share'  THEN 1 END) AS shares_30d,
    COUNT(CASE WHEN i.event_type = 'save'   THEN 1 END) AS saves_30d,
    AVG(i.dwell_time_sec)                           AS avg_dwell_sec,
    AVG(i.completion_rate)                          AS avg_completion_rate,
    COUNT(DISTINCT DATE(i.timestamp))               AS active_days_30d,
    COUNT(DISTINCT it.category)                     AS distinct_categories,
    MODE() WITHIN GROUP (ORDER BY it.category)      AS top_category,
    MODE() WITHIN GROUP (ORDER BY i.device_type)    AS primary_device
FROM users u
LEFT JOIN interactions i
    ON u.user_id = i.user_id
    AND i.timestamp >= NOW() - INTERVAL '30 days'
LEFT JOIN items it ON i.item_id = it.item_id
GROUP BY u.user_id, u.age_group, u.device_type;


-- ----------------------------------------------------------------
-- Q2: Item popularity signals
-- ----------------------------------------------------------------
SELECT
    it.item_id,
    it.title,
    it.category,
    it.subcategory,
    COUNT(i.interaction_id)                                   AS total_interactions,
    COUNT(CASE WHEN i.event_type = 'click'  THEN 1 END)      AS total_clicks,
    COUNT(DISTINCT i.user_id)                                 AS unique_users,
    AVG(i.dwell_time_sec)                                     AS avg_dwell_sec,
    AVG(i.completion_rate)                                    AS avg_completion,
    ROUND(
        1.0 * COUNT(CASE WHEN i.event_type = 'click' THEN 1 END)
        / NULLIF(COUNT(CASE WHEN i.event_type = 'view' THEN 1 END), 0),
        4
    )                                                         AS ctr,
    COUNT(CASE WHEN i.source = 'recommendation' THEN 1 END)  AS rec_driven_interactions
FROM items it
LEFT JOIN interactions i ON it.item_id = i.item_id
GROUP BY it.item_id, it.title, it.category, it.subcategory
ORDER BY total_interactions DESC;


-- ----------------------------------------------------------------
-- Q3: User-item co-interaction matrix (implicit feedback)
-- ----------------------------------------------------------------
SELECT
    i.user_id,
    i.item_id,
    -- Weighted implicit feedback score
    (
          0.5 * COUNT(CASE WHEN i.event_type = 'click'  THEN 1 END)
        + 1.0 * COUNT(CASE WHEN i.event_type = 'view'   THEN 1 END)
        + 2.0 * COUNT(CASE WHEN i.event_type = 'save'   THEN 1 END)
        + 3.0 * COUNT(CASE WHEN i.event_type = 'share'  THEN 1 END)
        + AVG(COALESCE(i.completion_rate, 0)) * 1.5
    )                                                         AS implicit_score,
    MAX(i.timestamp)                                          AS last_interaction,
    COUNT(i.interaction_id)                                   AS interaction_count
FROM interactions i
GROUP BY i.user_id, i.item_id
HAVING COUNT(i.interaction_id) >= 1
ORDER BY i.user_id, implicit_score DESC;


-- ----------------------------------------------------------------
-- Q4: Cluster-level content affinity (top categories per cluster)
-- ----------------------------------------------------------------
SELECT
    uc.cluster_id,
    it.category,
    COUNT(i.interaction_id)                                   AS cluster_category_interactions,
    COUNT(DISTINCT i.user_id)                                 AS distinct_users,
    ROUND(AVG(i.completion_rate), 3)                         AS avg_completion
FROM user_clusters uc
JOIN interactions i  ON uc.user_id = i.user_id
JOIN items it        ON i.item_id  = it.item_id
GROUP BY uc.cluster_id, it.category
ORDER BY uc.cluster_id, cluster_category_interactions DESC;


-- ----------------------------------------------------------------
-- Q5: Recommendation performance (online evaluation)
-- ----------------------------------------------------------------
SELECT
    r.model_version,
    r.strategy,
    COUNT(r.rec_id)                                           AS total_served,
    COUNT(CASE WHEN r.clicked THEN 1 END)                    AS total_clicks,
    ROUND(
        1.0 * COUNT(CASE WHEN r.clicked THEN 1 END)
        / NULLIF(COUNT(r.rec_id), 0),
        4
    )                                                         AS online_ctr,
    AVG(EXTRACT(EPOCH FROM (r.served_at - r.generated_at)))  AS avg_serving_latency_sec
FROM recommendations r
WHERE r.served_at IS NOT NULL
GROUP BY r.model_version, r.strategy
ORDER BY online_ctr DESC;
