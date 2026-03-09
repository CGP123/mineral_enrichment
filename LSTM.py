from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt


def build_and_train_rnn(x_train, x_test, y_train, y_test, model_type='lstm'):
    """
    Построение и обучение рекуррентной нейронной сети (LSTM/GRU)

    Параметры:
    - x_train, x_test: входные данные
    - y_train, y_test: целевые значения
    - model_type: 'lstm' или 'gru' (тип рекуррентного слоя)
    """
    # Нормализация данных
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    x_train_norm = scaler_x.fit_transform(x_train)
    x_test_norm = scaler_x.transform(x_test)
    y_train_norm = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    y_test_norm = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

    # Преобразование данных в 3D формат для RNN (samples, timesteps, features)
    x_train_rnn = x_train_norm.reshape(x_train_norm.shape[0], 1, x_train_norm.shape[1])
    x_test_rnn = x_test_norm.reshape(x_test_norm.shape[0], 1, x_test_norm.shape[1])

    # Создание модели RNN
    model = Sequential()

    # Выбор типа рекуррентного слоя
    if model_type.lower() == 'lstm':
        model.add(LSTM(64, return_sequences=True, input_shape=(1, x_train_norm.shape[1])))
        model.add(LSTM(32))
    elif model_type.lower() == 'gru':
        model.add(GRU(64, return_sequences=True, input_shape=(1, x_train_norm.shape[1])))
        model.add(GRU(32))
    else:
        raise ValueError("model_type должен быть 'lstm' или 'gru'")

    # Полносвязные слои
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(1))

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='mse',
                  metrics=['mae'])

    # Вывод архитектуры модели
    model.summary()

    early_stop = EarlyStopping(monitor='val_loss',
                               patience=20,
                               restore_best_weights=True)

    # Обучение модели
    history = model.fit(
        x_train_rnn, y_train_norm,
        validation_data=(x_test_rnn, y_test_norm),
        epochs=300,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    # Предсказание и обратное преобразование
    y_pred_rnn = model.predict(x_train_rnn)
    y_pred_rnn = scaler_y.inverse_transform(y_pred_rnn).flatten()

    # Оценка модели
    metrics = {
        'R2': r2_score(y_train, y_pred_rnn),
        'MSE': mean_squared_error(y_train, y_pred_rnn),
        'MAE': mean_absolute_error(y_train, y_pred_rnn)
    }

    print(f"\n{model_type.upper()} Model Performance:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # Графики обучения
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training History')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(y_train, y_pred_rnn, alpha=0.5)
    plt.plot([y_train.min(), y_train.max()],
             [y_train.min(), y_train.max()], 'r--')
    plt.title('Actual vs Predicted (Train Set)')
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')

    plt.tight_layout()
    plt.show()

    return model, metrics