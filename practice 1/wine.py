# Импорт необходимых библиотек
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

# === Загрузка данных ===
df = pd.read_csv("winequality-white.csv", sep=";")

# Информация о датасете
print("Размер датасета:", df.shape)
print("Признаки:", df.columns[:-1].tolist())
print("Целевая переменная: quality")

df.info()
print(df.head())
print(df.isnull().sum())

# === Подготовка данных ===
X = df.drop("quality", axis=1)
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === Обучение моделей ===
models = {
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    if name == "Ridge":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # Метрики
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results.append({
        "Model": name,
        "MSE": mse,
        "MAE": mae,
        "MAPE": mape,
        "R2": r2
    })

    # === График фактические vs предсказанные ===
    plt.figure(figsize=(6, 4))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             'r--', linewidth=2)
    plt.xlabel("Фактические значения")
    plt.ylabel("Предсказанные значения")
    plt.title(f"{name}: фактические vs предсказанные")
    plt.tight_layout()
    plt.show()

# === Вывод метрик в таблице ===
results_df = pd.DataFrame(results)
print(results_df)

# === Графики сравнения метрик ===
plt.figure(figsize=(6, 4))
sns.barplot(data=results_df, x="Model", y="MSE")
plt.title("Сравнение MSE моделей (Wine Quality)")
plt.ylabel("Mean Squared Error")
plt.show()

plt.figure(figsize=(6, 4))
sns.barplot(data=results_df, x="Model", y="MAE")
plt.title("Сравнение MAE моделей (Wine Quality)")
plt.ylabel("Mean Absolute Error")
plt.show()

plt.figure(figsize=(6, 4))
sns.barplot(data=results_df, x="Model", y="MAPE")
plt.title("Сравнение MAPE моделей (Wine Quality)")
plt.ylabel("Mean Absolute Percentage Error")
plt.show()

plt.figure(figsize=(6, 4))
sns.barplot(data=results_df, x="Model", y="R2")
plt.title("Сравнение R² моделей (Wine Quality)")
plt.ylabel("R²")
plt.show()
