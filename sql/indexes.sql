DROP INDEX IF EXISTS ind3x_business_age;
DROP INDEX IF EXISTS index_customer_age;

CREATE INDEX IF NOT EXISTS idx_business_age
ON business_customers(age);

CREATE INDEX IF NOT EXISTS idx_customer_age
ON customer_customers(age);

CREATE INDEX IF NOT EXISTS index_business_contract
ON business_customers(contract_type);

CREATE INDEX IF NOT EXISTS index_customer_contract
ON customer_customers(contract_length);

CREATE INDEX IF NOT EXISTS idx_customer_subscription
ON customer_customers(subscription_type);

CREATE INDEX IF NOT EXISTS idx_business_churn
ON business_outcomes(churn);

CREATE INDEX IF NOT EXISTS idx_customer_churn
ON customer_outcomes(churn);