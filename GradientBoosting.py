import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

# === ЗАГРУЗКА ДАННЫХ ===
df = pd.read_csv("Flotation_Dataset.csv", dtype=str)

# Замена запятых и приведение к числам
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

target = "βcu Концентрат, %"

# Удаляем пропуски
df = df.dropna(subset=features + [target])

# X и y
X = df[features].values
y = df[target].values

# === TRAIN/TEST SPLIT ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Масштабирование (необязательно, но улучшает качество)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === GRADIENT BOOSTING MODEL ===
model = GradientBoostingRegressor(
    n_estimators=500,       # количество деревьев
    learning_rate=0.03,    # скорость обучения
    max_depth=3,           # глубина деревьев
    subsample=0.9,         # стохастический бустинг
    random_state=42
)

# Обучение модели
model.fit(X_train_scaled, y_train)

# Предсказание
y_pred = model.predict(X_test_scaled)

# === МЕТРИКИ ===
R2 = r2_score(y_test, y_pred)
MSE = mean_squared_error(y_test, y_pred)
MAPE = mean_absolute_percentage_error(y_test, y_pred)

print("=== Gradient Boosting Results ===")
print(f"R²:   {R2:.4f}")
print(f"MSE:  {MSE:.4f}")
print(f"MAPE: {MAPE:.4f}")
