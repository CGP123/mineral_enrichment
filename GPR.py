import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

# === ЗАГРУЗКА ДАННЫХ ===
df = pd.read_csv("Flotation_Dataset.csv", dtype=str)

# Преобразование чисел с запятой
for col in df.columns:
    df[col] = df[col].str.replace(",", ".", regex=False)
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.info()
# Признаки
features = [
    "Время флотации, мин",
    "Частота вращетния импеллера, Гц",
    "Расход воздуха, %",
    "Ɣ Концентрат, г",
    "Ɣ Хвосты, г",
    "Ɣ Исходное, г"
]

target = "βcu Концентрат, %"

# Удаляем NaN
df = df.dropna(subset=features + [target])

# X и y
X = df[features].values
y = df[target].values

# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Масштабирование
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === ЯДРО GPR ===
kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-3)

# === МОДЕЛЬ GPR ===
gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=20,  # перезапуски оптимизатора для лучшего решения
    normalize_y=True,
    random_state=42
)

# Обучение
gpr.fit(X_train_scaled, y_train)

# Предсказание
y_pred = gpr.predict(X_test_scaled)

# === МЕТРИКИ ===
R2 = r2_score(y_test, y_pred)
MSE = mean_squared_error(y_test, y_pred)
MAPE = mean_absolute_percentage_error(y_test, y_pred)

print("=== Gaussian Process Regression Results ===")
print(f"R²:   {R2:.4f}")
print(f"MSE:  {MSE:.4f}")
print(f"MAPE: {MAPE:.4f}")

# Показать оптимизированное ядро
print("\nOptimized Kernel:")
print(gpr.kernel_)
