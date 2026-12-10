# Individual Contributions

## CS210 Final Project – Customer Churn Prediction

**Team Members:** Khushmeet Kaur and Rachel Hu

## Partner A – Khushmeet Kaur

### Responsibilities

- Cleaning and validating the business customer churn dataset.
- Conducting exploratory data analysis and generating business dataset visualizations.
- Designing the PostgreSQL relational database schema.
- Implementing primary keys, foreign keys, and database indexes.
- Loading both cleaned datasets into PostgreSQL and performing database quality checks.
- Developing the shared machine learning infrastructure, including preprocessing, train-test splitting, cross-validation, and evaluation metrics.
- Implementing and evaluating logistic regression across both datasets and all four feature sets.
- Benchmarking database query performance with and without indexes.
- Comparing model performance across all 24 experiments.
- Evaluating improvements from behavioral and engineered features.
- Generating model performance charts, ROC curves, precision-recall curves, and confusion matrices.
- Conducting supplementary statistical analysis.

### Files

| File | Contribution |
|---|---|
| src/cleaning/clean_behavioral.py | Business dataset cleaning |
| src/viz/eda_behavioral.py | Business exploratory data analysis |
| sql/schema.sql | Relational database schema |
| sql/indexes.sql | Database indexes |
| src/db/load_data.py | PostgreSQL data loading |
| src/db/quality_checks.py | Database integrity validation |
| src/models/model_utils.py | Shared machine learning pipeline |
| src/models/train_lr.py | Logistic regression |
| src/db/benchmark_queries.py | Database performance benchmarking |
| src/models/compare_models.py | Model and feature set comparisons |
| src/models/statistical_tests.py | Supplementary statistical evaluation |
| src/viz/make_figures.py | Model evaluation visualizations |

## Partner B – Rachel Hu

### Responsibilities

- Cleaning and validating the second customer churn dataset.
- Conducting exploratory data analysis and generating customer dataset visualizations.
- Creating SQL views to join related database tables.
- Developing SQL filtering and aggregation queries.
- Exporting joined datasets from PostgreSQL.
- Engineering additional behavioral and financial ratio features.
- Implementing and evaluating decision tree classifiers across both datasets and all four feature sets.
- Implementing and evaluating random forest classifiers across both datasets and all four feature sets.
- Comparing decision tree depths and validation performance.
- Generating and interpreting feature importance visualizations.
- Visualizing decision trees and examining their decision rules.
- Analyzing churn rates and behavioral patterns across customer segments and subscription categories.

### Files

| File | Contribution |
|---|---|
| src/cleaning/clean_telco.py | Customer dataset cleaning |
| src/viz/eda_telco.py | Customer exploratory data analysis |
| sql/views.sql | SQL joins and views |
| sql/analysis.sql | Analytical SQL queries |
| src/features/build_dataset.py | Exporting joined datasets |
| src/features/build_features.py | Feature engineering |
| src/models/train_dt.py | Decision tree classification |
| src/models/train_rf.py | Random forest classification |
| src/models/tree_depth.py | Decision tree depth analysis |
| src/viz/feature_importance.py | Feature importance visualizations |
| src/viz/decision_tree.py | Decision tree visualizations |
| src/viz/segment_analysis.py | Customer segment analysis |

## Shared Contributions

Both partners contributed to:

- Developing and refining the research question.
- Revising the original project proposal.
- Selecting the two customer churn datasets.
- Establishing the project structure and shared configuration.
- Integrating the database and machine learning components.
- Testing and debugging the project.
- Reviewing and interpreting experimental results.
- Identifying limitations and potential sources of data leakage.
- Preparing the final report and video presentation.
- Maintaining the shared GitHub repository.

## Workload Distribution

| Component | Partner A | Partner B |
|---|---:|---:|
| Data cleaning and EDA | 2 files | 2 files |
| Database and feature engineering | 4 files | 4 files |
| Machine learning | 2 files | 3 files |
| Evaluation and visualization | 4 files | 3 files |
| Total primary files | 12 | 12 |
| Main model experiments | 8 | 16 |

## Partner A also did:
predict_churn.py

## Partner A and B both worked on:
src/models/sensitivity_analysis.py

Partner B worked on more model experiments, while Partner A developed the shared code and setup used by all three models. We divided the work based on the tasks and effort involved, rather than just the number of experiments each person completed.