import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

# === ЗАГРУЗКА ДАННЫХ ===
df = pd.read_csv("Flotation_Dataset.csv", dtype=str)

# Конвертация чисел с запятой
for col in df.columns:
    df[col] = df[col].str.replace(",", ".", regex=False)
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Признаки и целевая переменная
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

X = df[features].values
y = df[target].values.reshape(-1, 1)

# Разделение выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Масштабирование
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled  = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train)

# === ПОДБОР ЛУЧШЕГО ЧИСЛА КОМПОНЕНТ PLS ===
max_components = min(len(features), len(X_train)-1)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

best_r2 = -999
best_comp = 1

for n in range(1, max_components + 1):
    r2_list = []
    for train_idx, val_idx in kf.split(X_train_scaled):
        X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
        y_tr, y_val = y_train_scaled[train_idx], y_train_scaled[val_idx]

        pls = PLSRegression(n_components=n)
        pls.fit(X_tr, y_tr)
        y_val_pred = pls.predict(X_val)

        r2 = r2_score(y_val, y_val_pred)
        r2_list.append(r2)

    avg_r2 = np.mean(r2_list)
    print(f"Компонент: {n}, средний CV R2 = {avg_r2:.4f}")

    if avg_r2 > best_r2:
        best_r2 = avg_r2
        best_comp = n

print(f"\nОптимальное число компонент PLS = {best_comp}")

# === ФИНАЛЬНАЯ МОДЕЛЬ ===
pls_final = PLSRegression(n_components=best_comp)
pls_final.fit(X_train_scaled, y_train_scaled)

# Предсказание
y_pred_scaled = pls_final.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled)

# Метрики
R2 = r2_score(y_test, y_pred)
MSE = mean_squared_error(y_test, y_pred)
MAPE = mean_absolute_percentage_error(y_test, y_pred)

print("\n=== PLS Regression Results ===")
print(f"R²:   {R2:.4f}")
print(f"MSE:  {MSE:.4f}")
print(f"MAPE: {MAPE:.4f}")

# Коэффициенты модели
print("\nPLS coefficients:")
print(pls_final.coef_)
