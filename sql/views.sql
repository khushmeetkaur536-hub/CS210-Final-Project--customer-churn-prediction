CREATE OR REPLACE VIEW business_features AS

SELECT
    c.customer_id,
    c.gender,
    c.age,
    c.customer_segment,
    c.tenure_months,
    c.signup_channel,
    c.contract_type,
    c.monthly_fee,
    c.total_revenue,
    c.payment_method,
    c.discount_applied,
    b.monthly_logins,
    b.weekly_active_days,
    b.avg_session_time,
    b.usage_growth_rate,
    b.last_login_days_ago,
    b.payment_failures,
    b.support_tickets,
    b.csat_score,
    b.escalations,
    b.nps_score,
    o.churn

FROM business_customers c

JOIN business_behavior b
    ON c.customer_id = b.customer_id

JOIN business_outcomes o
    ON c.customer_id = o.customer_id;


CREATE OR REPLACE VIEW customer_features AS

SELECT
    c.customer_id,
    c.age,
    c.gender,
    c.tenure,
    c.subscription_type,
    c.contract_length,
    c.total_spend,
    b.usage_frequency,
    b.support_calls,
    b.payment_delay,
    b.last_interaction,
    o.churn

FROM customer_customers c

JOIN customer_behavior b
    ON c.customer_id = b.customer_id

JOIN customer_outcomes o
    ON c.customer_id = o.customer_id;


CREATE MATERIALIZED VIEW IF NOT EXISTS
    business_segment_summary AS

SELECT
    customer_segment,
    contract_type,
    COUNT(*) AS customers,
    AVG(churn::numeric) AS churn_rate,
    AVG(support_tickets) AS avg_support

FROM business_features

GROUP BY
    customer_segment,
    contract_type;


CREATE MATERIALIZED VIEW IF NOT EXISTS
    customer_segment_summary AS

SELECT
    subscription_type,
    contract_length,
    COUNT(*) AS customers,
    AVG(churn::numeric) AS churn_rate,
    AVG(support_calls) AS avg_support

FROM customer_features

GROUP BY
    subscription_type,
    contract_length;

REFRESH MATERIALIZED VIEW business_segment_summary;

REFRESH MATERIALIZED VIEW customer_segment_summary;