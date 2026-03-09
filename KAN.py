import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2


class KANLayer(Layer):
    """Кастомный слой KAN с адаптивными активациями"""

    def __init__(self, units=32, activation='swish', **kwargs):
        super(KANLayer, self).__init__(**kwargs)
        self.units = units
        self.activation = tf.keras.activations.get(activation)

    def build(self, input_shape):
        self.w = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            regularizer=l2(0.01),
            name='weights'
        )
        self.b = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            name='bias'
        )
        super().build(input_shape)

    def call(self, inputs):
        return self.activation(tf.matmul(inputs, self.w) + self.b)

    def get_config(self):
        config = super().get_config()
        config.update({
            'units': self.units,
            'activation': tf.keras.activations.serialize(self.activation)
        })
        return config


def build_kan_model(input_shape):
    """Построение KAN модели"""
    model = Sequential([
        KANLayer(64, activation='swish', input_shape=(input_shape,)),
        Dropout(0.3),
        KANLayer(32, activation='swish'),
        Dense(1, kernel_regularizer=l2(0.01))
    ])
    return model


def train_and_evaluate_kan(x_train, x_test, y_train, y_test):
    """Обучение и оценка KAN модели"""

    model = build_kan_model(x_train.shape[1])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )

    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=200,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1
    )

    # Предсказания и преобразование
    y_pred_train =   model.predict(x_train)
    y_pred_test = model.predict(x_test)

    # Метрики
    metrics = {
        'Train': {
            'R2': r2_score(y_train, y_pred_train),
            'MSE': mean_squared_error(y_train, y_pred_train),
            'MAE': mean_absolute_error(y_train, y_pred_train)
        },
        'Test': {
            'R2': r2_score(y_test, y_pred_test),
            'MSE': mean_squared_error(y_test, y_pred_test),
            'MAE': mean_absolute_error(y_test, y_pred_test)
        }
    }

    # Визуализация
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training History')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(y_test, y_pred_test, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], 'r--')
    plt.title('Actual vs Predicted (Test Set)')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')

    plt.tight_layout()
    plt.show()

    for dataset in metrics:  # 'Train' и 'Test'
        print(f"\n{dataset} Metrics:")
        for metric_name, metric_value in metrics[dataset].items():  # 'R2', 'MSE', 'MAE'
            print(f"{metric_name}: {metric_value:.4f}")

    return model, metrics

