from pathlib import Path
import pickle
import re

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title='Стоимость автомобиля', layout='wide')

path = Path(__file__).parent

with open(path / 'model.pickle', 'rb') as f:
    saved = pickle.load(f)

model = saved['model']

st.title('Предсказание стоимости автомобиля')
st.sidebar.title('Загрузка данных')

uploaded = st.sidebar.file_uploader('Загрузите CSV', type='csv', key='cars')

df = None

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except (ValueError, UnicodeError):
        st.sidebar.error('Не удалось прочитать файл')


def clean(df):
    df = df.copy()

    for col in ['mileage', 'engine', 'max_power']:
        df[col] = df[col].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)

    if 'max_torque_rpm' not in df.columns:
        torque = []
        rpm = []

        for value in df['torque']:
            value = str(value).lower().replace(',', '')
            numbers = re.findall(r'\d+\.?\d*', value)

            t = float(numbers[0]) if numbers else np.nan

            if 'kgm' in value:
                t *= 9.80665

            torque.append(t)
            rpm.append(max(map(float, numbers[1:])) if len(numbers) > 1 else np.nan)

        df['torque'] = torque
        df['max_torque_rpm'] = rpm

    return df


def prepare(df):
    df = clean(df)
    df = df.drop(columns=['selling_price'], errors='ignore')

    cols = saved['num_cols']

    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    df[cols] = saved['imputer'].transform(df[cols])

    df['engine'] = df['engine'].astype(int)
    df['seats'] = df['seats'].astype(int).astype(str)

    df['model_name'] = df['name'].str.split().str[:2].str.join(' ')
    df['name'] = df['name'].str.split().str[0]

    df['power_per_liter'] = df['max_power'] / (df['engine'] / 1000)
    df['year_squared'] = (df['year'] - saved['min_year']) ** 2
    df['km_per_year'] = df['km_driven'] / (2020 - df['year']).clip(lower=1)

    df['first_owner'] = (df['owner'] == 'First Owner').astype(int)

    df['first_owner_dealer'] = (
        (df['owner'] == 'First Owner') &
        (df['seller_type'] == 'Dealer')
    ).astype(int)

    df = pd.get_dummies(df, drop_first=False)

    return df.reindex(columns=saved['columns'], fill_value=0)


pred_tab, eda_tab, weights_tab = st.tabs([
    'Предсказание',
    'EDA',
    'Веса модели'
])


with pred_tab:

    if df is None or df.empty:
        st.info('Загрузите CSV-файл в боковом меню')

    else:
        try:
            result = df.copy()
            result['predicted_price'] = model.predict(prepare(df))

            st.dataframe(result, hide_index=True)

            st.download_button(
                'Скачать предсказания',
                result.to_csv(index=False),
                'predictions.csv',
                mime='text/csv'
            )

        except (ValueError, KeyError, TypeError) as e:
            st.error(f'Ошибка в данных: {e}')


with eda_tab:

    if df is None or df.empty:
        st.info('Загрузите CSV-файл в боковом меню')

    else:
        st.subheader('Анализ загруженных данных')

        try:
            data = clean(df)
        except (KeyError, ValueError):
            data = df.copy()

        numeric = data.select_dtypes(include='number')
        categorical = data.select_dtypes(exclude='number')

        if len(numeric.columns) > 0:

            st.subheader('Распределение признаков')

            col = st.selectbox('Числовой признак', numeric.columns)

            fig, ax = plt.subplots(figsize=(8, 3))
            sns.histplot(data[col].dropna(), ax=ax)
            st.pyplot(fig)
            plt.close(fig)

        if len(numeric.columns) > 1:

            st.subheader('Корреляция признаков')

            fig, ax = plt.subplots(figsize=(9, 6))

            sns.heatmap(
                numeric.corr(),
                annot=True,
                fmt='.2f',
                cmap='coolwarm',
                ax=ax
            )

            st.pyplot(fig)
            plt.close(fig)

        if len(categorical.columns) > 0:

            st.subheader('Категориальные признаки')

            col = st.selectbox('Категориальный признак', categorical.columns)

            fig, ax = plt.subplots(figsize=(8, 4))
            data[col].value_counts().head(15).plot.barh(ax=ax)
            st.pyplot(fig)
            plt.close(fig)

        if 'selling_price' in numeric.columns and len(numeric.columns) > 1:

            st.subheader('Зависимость от стоимости')

            col = st.selectbox(
                'Признак',
                numeric.columns.drop('selling_price')
            )

            fig, ax = plt.subplots(figsize=(8, 4))
            sns.scatterplot(data=data, x=col, y='selling_price', ax=ax)
            st.pyplot(fig)
            plt.close(fig)


with weights_tab:

    st.subheader('Коэффициенты Ridge-регрессии')

    weights = pd.Series(
        model.named_steps['ridge'].coef_,
        index=saved['columns']
    )

    n = st.slider(
        'Количество признаков',
        1,
        min(30, len(weights)),
        min(15, len(weights))
    )

    weights = weights.loc[weights.abs().nlargest(n).index]

    fig, ax = plt.subplots(figsize=(9, 6))
    weights.sort_values().plot.barh(ax=ax)
    ax.set_xlabel('Вес признака')
    st.pyplot(fig)
    plt.close(fig)