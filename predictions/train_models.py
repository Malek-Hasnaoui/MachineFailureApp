import json
from pathlib import Path

import numpy as np
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


MODEL_DIR = Path(__file__).resolve().parent.parent / 'ml_models'
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_NAMES = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]',
    'Type_L',
    'Type_M',
]


def generate_demo_data(rows=6000, random_state=42):
    rng = np.random.default_rng(random_state)
    machine_type = rng.choice([0, 1, 2], size=rows)
    air_temperature = rng.normal(300, 2.5, rows)
    process_temperature = air_temperature + rng.normal(10, 1.2, rows)
    rotational_speed = rng.normal(1550, 220, rows)
    torque = rng.normal(40, 12, rows)
    tool_wear = rng.uniform(0, 250, rows)

    risk = (
        (tool_wear > 190) * 1.4
        + (torque > 52) * 1.5
        + (rotational_speed < 1400) * 1.1
        + (machine_type == 2) * 0.4
        + ((process_temperature - air_temperature) > 12) * 0.7
    )
    probability = 1 / (1 + np.exp(-(risk - 2.2)))
    failure = rng.random(rows) < probability
    features = np.column_stack([
        air_temperature,
        process_temperature,
        rotational_speed,
        torque,
        tool_wear,
        machine_type == 0,
        machine_type == 1,
    ])
    return features, failure.astype(int)


def train():
    features, labels = generate_demo_data()
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, random_state=42, stratify=labels
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight='balanced',
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        'accuracy': round(accuracy_score(y_test, predictions), 4),
        'precision': round(precision_score(y_test, predictions, zero_division=0), 4),
        'recall': round(recall_score(y_test, predictions, zero_division=0), 4),
        'f1': round(f1_score(y_test, predictions, zero_division=0), 4),
    }

    bundle = {
        'model': model,
        'scaler': scaler,
        'feature_names': FEATURE_NAMES,
    }
    joblib.dump(bundle, MODEL_DIR / 'random_forest_model.pkl')
    (MODEL_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    train()
