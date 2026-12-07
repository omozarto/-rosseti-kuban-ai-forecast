import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score, average_precision_score

df = pd.read_csv('../data/ai4i2020.csv')
X = df.drop('Machine failure', axis=1)
y = df['Machine failure']
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

num_features = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
cat_features = ['Type']
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
])

# Модели, где нужен кастомный порог (для Дарьи)
custom_thresholds = {'Logistic Regression (Дарья)': 0.3}

models = {
    'Dummy (stratified)': DummyClassifier(strategy='stratified', random_state=42),
    'Logistic Regression (Дарья)': LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42),
    'Decision Tree (Мария)': DecisionTreeClassifier(max_depth=10, min_samples_split=5, class_weight='balanced', random_state=42),
    'KNN (Владислав)': KNeighborsClassifier(n_neighbors=3),
    'Naive Bayes (Амила)': GaussianNB(var_smoothing=1e-9),
    'Random Forest (Светлана)': RandomForestClassifier(class_weight='balanced', random_state=42),
    'SVC (Ольга)': SVC(class_weight='balanced', probability=True, random_state=42),
    'Gradient Boosting (Радамир)': GradientBoostingClassifier(random_state=42)
}

print(f"{'Модель':<35} | {'F1':<8} | {'Recall':<8} | {'Precision':<10} | {'ROC-AUC':<8} | {'PR-AUC':<8}")
print("-" * 105)

for name, model in models.items():
    pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', model)])
    pipeline.fit(X_train, y_train)
    
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Если для модели задан кастомный порог — используем его
    if name in custom_thresholds:
        threshold = custom_thresholds[name]
        y_pred = (y_proba >= threshold).astype(int)
    else:
        y_pred = pipeline.predict(X_test)
    
    f1 = f1_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)
    
    print(f"{name:<35} | {f1:<8.4f} | {rec:<8.4f} | {prec:<10.4f} | {roc:<8.4f} | {pr:<8.4f}")