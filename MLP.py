import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

# === ЗАГРУЗКА И ПРЕДОБРАБОТКА ===
df = pd.read_csv("Flotation_Dataset.csv", dtype=str)

# Обработка чисел
for col in df.columns:
    df[col] = df[col].str.replace(",", ".", regex=False)
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Признаки
features = [
    "Время флотации, мин",
    "Частота вращетния импеллера, Гц",
    "Расход воздуха, %",
    "Ɣ Концентрат, г",
    "Ɣ Хвосты, г",
    "Ɣ Исходное, г"
]

# Удаляем строки с пропусками
df = df.dropna(subset=features + ["βcu Концентрат, %"])

# X и y
X = df[features].values
y = df["βcu Концентрат, %"].values

# === ТЕСТОВАЯ ВЫБОРКА (10%) ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# Масштабирование
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === УПРОЩЁННАЯ МАЛОПАРАМЕТРИЧЕСКАЯ МЛП ===
model = MLPRegressor(
    hidden_layer_sizes=(5,),      # маленькая архитектура
    activation="relu",
    solver="adam",
    alpha=0.001,                  # L2 регуляризация
    learning_rate_init=0.01,      # скорость обучения
    max_iter=5000,
    early_stopping=True,          # авто-остановка обучения
    n_iter_no_change=20,
    random_state=42
)

# Обучение
model.fit(X_train_scaled, y_train)

# Предсказания
y_pred = model.predict(X_test_scaled)

# === МЕТРИКИ ===
R2 = r2_score(y_test, y_pred)
MSE = mean_squared_error(y_test, y_pred)
MAPE = mean_absolute_percentage_error(y_test, y_pred)

print("=== Результаты улучшенной MLP модели ===")
print(f"R²:   {R2:.4f}")
print(f"MSE:  {MSE:.4f}")
print(f"MAPE: {MAPE:.4f}")
