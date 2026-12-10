import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from src.config import processed, result
from src.models.model_utils import get_feature_sets, preprocess, evaluate_model


def main():
    data = pd.read_csv(os.path.join(processed, 'customer_model.csv'), dtype={'customer_id': str})
    data = data.sort_values('customer_id').reset_index(drop=True)
    target = data['churn'].astype(int)

    train, test = train_test_split(
        np.arange(len(data)), test_size=0.30, 
        random_state=42, stratify=target)

    columns = get_feature_sets('customer')['combined']
    
    scenarios = {
        'combined': [], 
        'without_payment_delay': ['payment_delay'],
        'without_support_calls': ['support_calls'], 
        'without_both': ['payment_delay', 'support_calls']
    }
    
    models = {
        'lr': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'dt': DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, class_weight='balanced', random_state=42),
        'rf': RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=5, class_weight='balanced', random_state=42, n_jobs=2)
    }
    
    rows = []
    for scenario, removed in scenarios.items():
        features = data[[c for c in columns if c not in removed]]
        x_train, x_test, _ = preprocess(features.iloc[train], features.iloc[test])
        for name, model in models.items():
            fitted = clone(model).fit(x_train, target.iloc[train])
            metrics = evaluate_model(target.iloc[test], fitted.predict(x_test), fitted.predict_proba(x_test)[:, 1])
            rows.append({'dataset': 'customer', 'scenario': scenario, 'model': name, **metrics})
            print(scenario, name, 'AUC:', round(metrics['roc_auc'], 4), flush=True)
    output = pd.DataFrame(rows)
    baseline = output[output['scenario'] == 'combined'].set_index('model')['roc_auc']
    output['auc_drop'] = output['model'].map(baseline) - output['roc_auc']
    output.to_csv(os.path.join(result, 'metrics', 'sensitivity_analysis.csv'), index=False)
    ax = output.pivot(index='scenario', columns='model', values='roc_auc').reindex(scenarios).plot.bar(rot=15)
    ax.set_ylabel('Held-out ROC AUC')
    ax.set_xlabel('Feature configuration')
    ax.set_ylim(0, 1.05)
    ax.figure.tight_layout()
    ax.figure.savefig(os.path.join(result, 'figures', 'sensitivity_analysis.png'), dpi=150)
    plt.close(ax.figure)
    rates = []
    for feature in ['payment_delay', 'support_calls']:
        grouped = data.groupby(feature)['churn'].agg(['size', 'mean']).reset_index()
        grouped.columns = ['value', 'count', 'churn_rate']
        grouped.insert(0, 'feature', feature)
        rates.append(grouped)
        ax = grouped.plot(x='value', y='churn_rate', marker='o', legend=False)
        ax.set_ylabel('Observed churn rate')
        ax.set_xlabel(feature.replace('_', ' ').title())
        ax.set_ylim(0, 1)
        ax.figure.tight_layout()
        ax.figure.savefig(os.path.join(result, 'figures', f'{feature}_churn_rate.png'), dpi=150)
        plt.close(ax.figure)
    pd.concat(rates).to_csv(os.path.join(result, 'metrics', 'sensitivity_thresholds.csv'), index=False)

if __name__ == '__main__':
    main()
