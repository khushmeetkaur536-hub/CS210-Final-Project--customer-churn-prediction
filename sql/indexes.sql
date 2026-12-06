CREATE INDEX IF NOT EXISTS ind3x_business_age
ON business_customers(age);

CREATE INDEX IF NOT EXISTS index_customer_age
ON customer_customers(age);

CREATE INDEX IF NOT EXISTS index_business_contract
ON business_customers(contract_type);

CREATE INDEX IF NOT EXISTS index_customer_contract
ON customer_customers(contract_length);