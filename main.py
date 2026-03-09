from sklearn.impute import SimpleImputer
import KAN
import datapreparation
import LinearRegression
import MLP
import LSTM
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# Загрузка и подготовка данных
separation_data = datapreparation.load_and_prepare_data()

# Разделение данных
target = separation_data['βcu Концентрат, %']
features = separation_data.drop('βcu Концентрат, %', axis=1)
x_train, x_test, y_train, y_test = train_test_split(
    features, target, test_size=0.5, random_state=365)

# Нормализация данных для классических моделей
scaler = StandardScaler()
x_train_norm = scaler.fit_transform(x_train)
imputer = SimpleImputer(strategy='mean')
x_train_clean = imputer.fit_transform(x_train_norm)
x_test_clean = imputer.transform(x_test)


classical_results = LinearRegression.train_and_evaluate_models(x_train_clean, x_test_clean, y_train, y_test)

