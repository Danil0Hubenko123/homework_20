import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

import warnings
warnings.filterwarnings('ignore')

print('Усі пакети успішно імпортовано!')

# Завантажуємо датасет
housing = fetch_california_housing()

# Перетворюємо у DataFrame
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['MedHouseVal'] = housing.target

print('Форма датасету:', df.shape)
print('\nПерші 5 рядків:')
print(df.head())

# Базова статистика
print(df.describe().T.round(2))

# Базова модель — без додаткової підготовки даних
X_base = df.drop('MedHouseVal', axis=1)
y_base = df['MedHouseVal']

X_train_base, X_test_base, y_train_base, y_test_base = train_test_split(
    X_base, y_base, test_size=0.2, random_state=42
)

scaler_base = StandardScaler()
X_train_base_sc = scaler_base.fit_transform(X_train_base)
X_test_base_sc  = scaler_base.transform(X_test_base)

model_base = LinearRegression()
model_base.fit(X_train_base_sc, y_train_base)
y_pred_base = model_base.predict(X_test_base_sc)

r2_base   = model_base.score(X_test_base_sc, y_test_base)
mae_base  = mean_absolute_error(y_test_base, y_pred_base)
mape_base = mean_absolute_percentage_error(y_test_base, y_pred_base)

print('=== БАЗОВА МОДЕЛЬ (без додаткової обробки) ===')
print(f'R2: {r2_base:.2f} | MAE: {mae_base:.2f} | MAPE: {mape_base:.2f}')

# Колонки для очистки від викидів
outlier_cols = ['AveRooms', 'AveBedrms', 'AveOccup', 'Population']

# Обчислюємо абсолютні z-scores для кожної колонки
z_scores = df[outlier_cols].apply(lambda col: np.abs(stats.zscore(col)))

print('Z-scores (перші 5 рядків):')
print(z_scores.head())
print()

# Кількість аномальних значень по кожній колонці
outliers_per_col = (z_scores > 3).sum()
print('Кількість аномальних значень по колонках:')
print(outliers_per_col)

# Формуємо маску: рядки БЕЗ аномалій (всі z-scores < 3)
# any(axis=1) — True, якщо хоча б одне значення в рядку аномальне
mask_no_outliers = (z_scores < 3).all(axis=1)

df_clean = df[mask_no_outliers].copy()

print(f'Розмір датасету до очистки:   {df.shape}')
print(f'Розмір датасету після очистки: {df_clean.shape}')
print(f'Видалено рядків: {len(df) - len(df_clean)}')

# Матриця кореляції (без цільової змінної)
X_clean = df_clean.drop('MedHouseVal', axis=1)
corr_matrix = X_clean.corr()

# Візуалізація
plt.figure(figsize=(10, 8))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    square=True,
    linewidths=0.5
)
plt.title('Матриця кореляції ознак (після очистки від викидів)', fontsize=14)
plt.tight_layout()
plt.show()

print('\nМатриця кореляції:')
print(corr_matrix.round(2))

# Визначаємо пари з найвищою кореляцією
# Беремо верхній трикутник матриці (без діагоналі)
upper_tri = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

# Пари з кореляцією > 0.7 або < -0.7
high_corr = upper_tri.stack()
high_corr = high_corr[np.abs(high_corr) > 0.7]
print('Пари ознак з високою кореляцією (|r| > 0.7):')
print(high_corr.sort_values(key=abs, ascending=False))

# AveRooms та AveBedrms мають найвищу кореляцію між собою.
# Видаляємо AveBedrms як менш інформативну ознаку
# (середня к-сть спалень похідна від середньої к-сті кімнат)

df_model = df_clean.drop('AveBedrms', axis=1)

print(f'Ознаки після видалення AveBedrms: {list(df_model.drop("MedHouseVal", axis=1).columns)}')
print(f'Форма датасету для моделювання: {df_model.shape}')

X = df_model.drop('MedHouseVal', axis=1)
y = df_model['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print(f'Навчальна вибірка:  X={X_train.shape}, y={y_train.shape}')
print(f'Тестова вибірка:    X={X_test.shape}, y={y_test.shape}')

scaler = StandardScaler()

# Fit тільки на навчальних даних — щоб уникнути витоку даних (data leakage)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print('Середнє значення після масштабування (навчальна вибірка):')
print(np.round(X_train_scaled.mean(axis=0), 4))
print('\nСтандартне відхилення після масштабування (навчальна вибірка):')
print(np.round(X_train_scaled.std(axis=0), 4))

model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Прогноз на тестовій вибірці
y_pred = model.predict(X_test_scaled)

print('Модель навчена!')
print(f'\nКоефіцієнти моделі:')
for feature, coef in zip(X.columns, model.coef_):
    print(f'  {feature:12s}: {coef:+.4f}')
print(f'  Intercept:    {model.intercept_:+.4f}')

r_sq_upd   = model.score(X_test_scaled, y_test)
mae_upd    = mean_absolute_error(y_test, y_pred)
mape_upd   = mean_absolute_percentage_error(y_test, y_pred)

print('=== ОНОВЛЕНА МОДЕЛЬ (з підготовкою даних) ===')
print(f'R2: {r_sq_upd:.2f} | MAE: {mae_upd:.2f} | MAPE: {mape_upd:.2f}')

# Візуалізація: фактичні vs прогнозовані значення
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=10, color='steelblue')
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--', linewidth=2, label='Ідеальний прогноз'
)
plt.xlabel('Фактичне значення (MedHouseVal)', fontsize=12)
plt.ylabel('Прогнозоване значення', fontsize=12)
plt.title('Фактичні vs Прогнозовані значення (оновлена модель)', fontsize=13)
plt.legend()
plt.tight_layout()
plt.show()

# Порівняльна таблиця метрик
comparison = pd.DataFrame({
    'Модель': ['Базова (без обробки)', 'Оновлена (з обробкою)'],
    'R²': [round(r2_base, 2), round(r_sq_upd, 2)],
    'MAE': [round(mae_base, 2), round(mae_upd, 2)],
    'MAPE': [round(mape_base, 2), round(mape_upd, 2)],
})

print('=== ПОРІВНЯННЯ МЕТРИК ===')
print(comparison.to_string(index=False))
print()

# Покращення у відсоткових пунктах
delta_r2   = r_sq_upd - r2_base
delta_mae  = mae_base - mae_upd
delta_mape = mape_base - mape_upd

print('=== ПОКРАЩЕННЯ ===')
print(f'ΔR²:   +{delta_r2:.2f}')
print(f'ΔMAE:  -{delta_mae:.2f}  (менше — краще)')
print(f'ΔMAPE: -{delta_mape:.2f}  (менше — краще)')

# Візуалізація порівняння метрик
fig, axes = plt.subplots(1, 3, figsize=(12, 5))

metrics = {
    'R² (більше — краще)': ([r2_base, r_sq_upd], True),
    'MAE (менше — краще)': ([mae_base, mae_upd], False),
    'MAPE (менше — краще)': ([mape_base, mape_upd], False),
}

colors = ['#e07b54', '#4c9be8']
labels = ['Базова', 'Оновлена']

for ax, (metric_name, (values, higher_better)) in zip(axes, metrics.items()):
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor='white', linewidth=1.5)
    ax.set_title(metric_name, fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.25)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f'{val:.2f}',
            ha='center', va='bottom', fontsize=13, fontweight='bold'
        )
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle('Порівняння метрик: базова vs оновлена модель', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()




