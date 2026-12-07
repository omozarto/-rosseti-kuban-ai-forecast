import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score

# 1. Загрузка
df = pd.read_csv('../data/ai4i2020.csv')
features = ['Type', 'Air temperature [K]', 'Process temperature [K]', 
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
X = df[features]
y = df['Machine failure']

# 2. Предобработка
num_features = features[1:]
cat_features = ['Type']
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
])

# 3. Разбиение 60:20:20
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

# 4. Модель с тюнингом (C=0.1)
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42))
])
pipeline.fit(X_train, y_train)

# 5. Оценка на Validation с лучшим порогом 0.6
y_val_proba = pipeline.predict_proba(X_val)[:, 1]
y_val_pred = (y_val_proba >= 0.6).astype(int)

print("=== ДАРЬЯ: Logistic Regression (Validation, порог=0.6) ===")
print(f"Recall: {recall_score(y_val, y_val_pred):.4f}")
print(f"Precision: {precision_score(y_val, y_val_pred):.4f}")
print(f"F1-score: {f1_score(y_val, y_val_pred):.4f}")

# 6. Оценка на Test с порогом 0.6
y_test_proba = pipeline.predict_proba(X_test)[:, 1]
y_test_pred = (y_test_proba >= 0.6).astype(int)

print("\n=== ДАРЬЯ: Logistic Regression (Test, порог=0.6) ===")
print(f"Recall: {recall_score(y_test, y_test_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
print(f"F1-score: {f1_score(y_test, y_test_pred):.4f}")
print(classification_report(y_test, y_test_pred))