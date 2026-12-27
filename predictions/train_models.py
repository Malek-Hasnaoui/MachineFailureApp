import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(__file__).resolve().parent.parent / 'ml_models'
DATASET_PATH = (
    BASE_DIR
    / 'ai4i+2020+predictive+maintenance+dataset'
    / 'ai4i2020.csv'
)
FEATURE_NAMES = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]',
    'Type_L',
    'Type_M',
]


def train():
    df = pd.read_csv(DATASET_PATH)
    columns_to_drop = [
        'Machine failure', 'UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'
    ]
    X = pd.get_dummies(
        df.drop(columns=columns_to_drop, errors='ignore'),
        drop_first=True,
        dtype=int,
    )
    y = df['Machine failure']

    data = pd.concat([X, y], axis=1).drop_duplicates()
    X = data.drop(columns='Machine failure')
    y = data['Machine failure']
    if list(X.columns) != FEATURE_NAMES:
        raise ValueError(f'Unexpected feature columns: {list(X.columns)}')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.to_numpy())
    X_test = scaler.transform(X_test.to_numpy())

    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        'accuracy': round(accuracy_score(y_test, predictions), 4),
        'precision': round(precision_score(y_test, predictions, zero_division=0), 4),
        'recall': round(recall_score(y_test, predictions, zero_division=0), 4),
        'f1': round(f1_score(y_test, predictions, zero_division=0), 4),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'model': model,
        'scaler': scaler,
        'feature_names': FEATURE_NAMES,
    }, MODEL_DIR / 'random_forest_model.pkl')
    (MODEL_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    train()
