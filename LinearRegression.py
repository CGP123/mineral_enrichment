import seaborn as sn
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import numpy as np

def mean_absolute_percentage_error(y_true, y_pred):
    """Расчет MAPE с игнорированием нулевых значений"""
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    # Фильтруем нулевые значения
    non_zero_mask = y_true != 0
    if non_zero_mask.sum() == 0:
        return np.nan  # Если все значения нулевые

    y_true_non_zero = y_true[non_zero_mask]
    y_pred_non_zero = y_pred[non_zero_mask]

    return np.mean(np.abs((y_true_non_zero - y_pred_non_zero) / y_true_non_zero)) * 100

def plot_actual_vs_predicted(y_true, y_pred, model_name, dataset_name):
    """График реальных vs предсказанных значений"""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot(
        [y_true.min(), y_true.max()],
        [y_true.min(), y_true.max()],
        'r--',
        linewidth=2
    )
    plt.xlabel("Реальные значения")
    plt.ylabel("предсказанные значения")
    plt.title(f"{model_name} — {dataset_name}")
    plt.grid(True)
    plt.show()

def train_and_evaluate_models(x_train, x_test, y_train, y_test):
    """Обучение и оценка различных моделей"""
    models = {
        'Lasso': LassoCV(),
        'Ridge': RidgeCV(),
        'Random Forest': RandomForestRegressor(max_depth=10, n_estimators=10)
    }

    results = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_train)

        # Визуализация остатков
        plot_actual_vs_predicted(y_train, y_pred, name, "Train")

        # Сохранение метрик
        results[name] = {
            'R2': r2_score(y_train, y_pred),
            'MSE': mean_squared_error(y_train, y_pred),
            'MAPE': mean_absolute_percentage_error(y_train, y_pred)
        }

        print(f"\n{name} Model:")
        for metric, value in results[name].items():
            if metric == 'MAPE':
                print(f"{metric}: {value:.2f}%")
            else:
                print(f"{metric}: {value:.4f}")

    return results