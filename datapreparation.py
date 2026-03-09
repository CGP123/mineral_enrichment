import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



def load_and_prepare_data():
    initial_dataframe = pd.read_csv('Flotation_Dataset.csv', decimal=",")
    # Приводим все значения к единому типу

    initial_dataframe.info()
    # Удаляем лишние столбцы
    #precleaned_dataframe = initial_dataframe.drop(columns=['№', 'Примечание'], axis=1)
    # precleaned_dataframe.info()
    # Удаляем пустые столбцы
    cleaned_dataframe = initial_dataframe.dropna()
    # cleaned_dataframe.info()

    # Фильтрация данных
    '''filtered_dataframe = cleaned_dataframe[cleaned_dataframe['Потери магнетита, %'] >= 1]
    filtered_dataframe.info()
    """Загрузка и подготовка данных"""
    cols_to_drop = [
        'Масса магнитного вещества до, г','Масса не магнитного вещества до, г', 'Итого до, г', 'Итого после, г',
        'Масса магнитного вещества (грязного) после, г',
        'Масса магнитного вещества (чистого) после, г',
        'Масса не магнитного вещества из грязной магнитной после, г',
        'Масса не магнитного вещества после, г', 'Ток, А', 'Потери магнетита, %', 'Частота, Гц', '% содержание магнетита'
    ]
'''
    #separation_data = filtered_dataframe.drop(columns=cols_to_drop, axis=1)
    separation_data = initial_dataframe
    separation_data = separation_data.apply(pd.to_numeric, errors='coerce')
    separation_data.dropna()
    separation_data.info()

    # Визуализация корреляций
    plt.figure(figsize=(3, 3))
    sns.heatmap(separation_data.corr(), annot=True)
    plt.show()
    return separation_data
