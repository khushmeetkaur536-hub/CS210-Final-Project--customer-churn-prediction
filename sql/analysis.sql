-- Overall business churn rate

SELECT
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    AVG(churn::numeric) AS churn_rate
FROM business_features;


-- Overall customer churn rate

SELECT
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    AVG(churn::numeric) AS churn_rate
FROM customer_features;


-- Business churn by contract type

SELECT
    contract_type,
    COUNT(*) AS customers,
    AVG(churn::numeric) AS churn_rate,
    AVG(monthly_fee) AS avg_monthly_fee
FROM business_features
GROUP BY contract_type
ORDER BY churn_rate DESC;


-- Customer churn by subscription type

SELECT
    subscription_type,
    COUNT(*) AS customers,
    AVG(churn::numeric) AS churn_rate,
    AVG(total_spend) AS avg_total_spend
FROM customer_features
GROUP BY subscription_type
ORDER BY churn_rate DESC;


-- Business behavioral differences by churn

SELECT
    churn,
    AVG(monthly_logins) AS avg_logins,
    AVG(weekly_active_days) AS avg_active_days,
    AVG(support_tickets) AS avg_tickets,
    AVG(payment_failures) AS avg_payment_failures,
    AVG(csat_score) AS avg_csat,
    AVG(nps_score) AS avg_nps
FROM business_features
GROUP BY churn;


-- Customer behavioral differences by churn

SELECT
    churn,
    AVG(usage_frequency) AS avg_usage,
    AVG(support_calls) AS avg_support_calls,
    AVG(payment_delay) AS avg_payment_delay,
    AVG(last_interaction) AS avg_last_interaction
FROM customer_features
GROUP BY churn;


-- Business customer segments

SELECT *
FROM business_segment_summary
ORDER BY churn_rate DESC;


-- Customer subscription segments

SELECT *
FROM customer_segment_summary
ORDER BY churn_rate DESC;