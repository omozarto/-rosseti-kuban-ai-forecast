import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score, average_precision_score

# Загрузка и разбиение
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

# Модели, которые тюним (с расширенной сеткой)
models_to_tune = {
    'Logistic Regression (Дарья)': {
        'classifier': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'params': {'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100]}
    },
    'Decision Tree (Мария)': {
        'classifier': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'params': {'classifier__max_depth': [3, 5, 7, 10, 15], 'classifier__min_samples_split': [2, 5, 10]}
    },
    'KNN (Владислав)': {
        'classifier': KNeighborsClassifier(),
        'params': {'classifier__n_neighbors': [3, 5, 7, 9, 11, 15]}
    },
    'Naive Bayes (Амила)': {
        'classifier': GaussianNB(),
        'params': {'classifier__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]}
    }
}

# Модели без тюнинга (уже лучшие)
models_best = {
    'Random Forest (Светлана)': RandomForestClassifier(class_weight='balanced', random_state=42),
    'SVC (Ольга)': SVC(class_weight='balanced', probability=True, random_state=42),
    'Gradient Boosting (Радамир)': GradientBoostingClassifier(random_state=42)
}

print("="*120)
print("ИТОГОВАЯ ТАБЛИЦА МЕТРИК (TUNED + BEST)")
print("="*120)
print(f"{'Модель':<35} | {'F1':<8} | {'Recall':<8} | {'Precision':<10} | {'ROC-AUC':<8} | {'PR-AUC':<8}")
print("-" * 120)

# 1. Выводим тюнингованные модели
for name, config in models_to_tune.items():
    pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', config['classifier'])])
    grid = GridSearchCV(pipeline, config['params'], cv=3, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    
    f1 = f1_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)
    
    print(f"{name:<35} | {f1:<8.4f} | {rec:<8.4f} | {prec:<10.4f} | {roc:<8.4f} | {pr:<8.4f}")

# 2. Выводим лучшие модели (без тюнинга)
for name, model in models_best.items():
    pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', model)])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    f1 = f1_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)
    
    print(f"{name:<35} | {f1:<8.4f} | {rec:<8.4f} | {prec:<10.4f} | {roc:<8.4f} | {pr:<8.4f}")