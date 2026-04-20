#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Алгоритм прогнозирования затрат склада FM Logistic MSK

Входные данные:
  - fact_input_output.csv: фактические данные по входу/выходу (тонн) по месяцам
  - fact_operations.csv: фактические затраты по операциям по месяцам
  - target_month: целевой месяц для прогноза (формат YYYYMM)

Выходные данные:
  - План затрат по каждому блоку операций на целевой месяц
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import sys


def clean_numeric(val):
    """Очистка числовых значений от пробелов, неразрывных пробелов, запятых"""
    if pd.isna(val):
        return 0.0
    s = str(val).replace(' ', '').replace('\xa0', '').replace(',', '.')
    try:
        return float(s)
    except:
        return 0.0


def parse_month_name(month_ru):
    """Преобразование русского названия месяца в формат YYYYMM"""
    mapping = {
        'июл2023': '202307', 'авг2023': '202308', 'сен2023': '202309', 'окт2023': '202310',
        'ноЯ2023': '202311', 'дек2023': '202312', 'Янв2024': '202401', 'фев2024': '202402',
        'мар2024': '202403', 'апр2024': '202404', 'май2024': '202405', 'июн2024': '202406',
        'июл2024': '202407', 'авг2024': '202408', 'сен2024': '202409', 'окт2024': '202410',
        'ноЯ2024': '202411', 'дек2024': '202412', 'Янв2025': '202501', 'фев2025': '202502',
        'мар2025': '202503', 'апр2025': '202504', 'май2025': '202505', 'июн2025': '202506',
        'июл2025': '202507', 'авг2025': '202508', 'сен.25': '202509', 'окт.25': '202510',
        'ноЯ.25': '202511', 'дек.25': '202512', 'Янв.26': '202601', 'фев.26': '202602'
    }
    return mapping.get(month_ru.strip(), month_ru.strip())


def load_input_output(filepath):
    """Загрузка данных по входу/выходу"""
    df = pd.read_csv(filepath, sep=';', encoding='cp1251')
    months = [col for col in df.columns if col != 'Unnamed: 0']
    
    data = []
    for idx, row in df.iterrows():
        metric_name = row['Unnamed: 0'].strip() if pd.notna(row['Unnamed: 0']) else 'unknown'
        for month in months:
            val = clean_numeric(row[month])
            data.append({
                'metric': metric_name,
                'month': parse_month_name(month),
                'value': val
            })
    
    df_clean = pd.DataFrame(data)
    
    # Разделяем на вход и выход
    input_df = df_clean[
        df_clean['metric'].str.contains('ход', na=False) & 
        ~df_clean['metric'].str.contains('ыход', na=False)
    ].set_index('month')['value'].rename('input_tonnage')
    
    output_df = df_clean[
        df_clean['metric'].str.contains('ыход', na=False)
    ].set_index('month')['value'].rename('output_tonnage')
    
    return input_df, output_df


def load_operations(filepath):
    """Загрузка данных по операциям"""
    df = pd.read_csv(filepath, sep=';', encoding='cp1251', on_bad_lines='skip')
    df['Дата'] = df['Дата'].astype(str)
    df['Сумма затрат без НДС'] = df['Сумма затрат без НДС'].apply(clean_numeric)
    
    # Группируем по дате и блоку операций
    monthly_block = df.groupby(['Дата', 'Блок операций'])['Сумма затрат без НДС'].sum().unstack(fill_value=0)
    return monthly_block


def forecast_tonnage(series, target_month):
    """
    Прогноз тоннажа на основе авторегрессии с сезонностью
    Формула: y_t = a * y_{t-1} + b * y_{t-12} + c
    
    Для простоты используем среднее значение за аналогичный месяц прошлого года
    """
    if len(series) < 12:
        # Если мало данных, возвращаем среднее
        return series.mean()
    
    # Получаем месяц год назад
    year = int(target_month[:4])
    month = int(target_month[4:])
    prev_year_month = f"{year-1}{month:02d}"
    
    # Если есть данные за аналогичный месяц прошлого года
    if prev_year_month in series.index:
        prev_year_val = series[prev_year_month]
    else:
        prev_year_val = series.mean()
    
    # Если есть данные за предыдущий месяц
    if month == 1:
        prev_month = f"{year-1}12"
    else:
        prev_month = f"{year}{month-1:02d}"
    
    if prev_month in series.index:
        prev_month_val = series[prev_month]
    else:
        prev_month_val = series.mean()
    
    # Простая модель: 40% предыдущий месяц + 60% аналогичный месяц прошлого года
    forecast = 0.4 * prev_month_val + 0.6 * prev_year_val
    
    return forecast


def build_regression_model(df_combined, operation_block):
    """
    Построение простой линейной регрессии для блока операций
    y = a * input + b * output + c
    """
    if operation_block not in df_combined.columns:
        return None
    
    y = df_combined[operation_block].values
    X_in = df_combined['input_tonnage'].values
    X_out = df_combined['output_tonnage'].values
    
    # Используем метод наименьших квадратов
    # Для простоты: y = a * input + b * output + intercept
    X = np.column_stack([X_in, X_out, np.ones(len(y))])
    
    try:
        # Решаем нормальное уравнение
        coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
        return {
            'input_coef': coeffs[0],
            'output_coef': coeffs[1],
            'intercept': coeffs[2],
            'r_squared': 1 - residuals[0]/np.sum((y - np.mean(y))**2) if len(residuals) > 0 else 0
        }
    except:
        # Fallback: используем среднее значение
        return {
            'input_coef': 0,
            'output_coef': 0,
            'intercept': y.mean(),
            'r_squared': 0
        }


def create_forecast_plan(fact_input_output_path, fact_operations_path, target_month):
    """
    Основная функция создания плана
    
    Параметры:
      fact_input_output_path: путь к файлу с данными входа/выхода
      fact_operations_path: путь к файлу с данными операций
      target_month: целевой месяц для прогноза (YYYYMM)
    
    Возвращает:
      dict с прогнозом по каждому блоку операций
    """
    # Загружаем данные
    input_series, output_series = load_input_output(fact_input_output_path)
    operations_df = load_operations(fact_operations_path)
    
    # Объединяем данные
    df_combined = operations_df.copy()
    df_combined = df_combined.join(input_series, how='left')
    df_combined = df_combined.join(output_series, how='left')
    df_combined = df_combined.fillna(0)
    
    # Прогнозируем тоннаж на целевой месяц
    forecast_input = forecast_tonnage(input_series, target_month)
    forecast_output = forecast_tonnage(output_series, target_month)
    
    print(f"\n{'='*60}")
    print(f"ПРОГНОЗ НА {target_month[:4]}-{target_month[4:]}")
    print(f"{'='*60}")
    print(f"Прогноз входа: {forecast_input:.1f} тонн")
    print(f"Прогноз выхода: {forecast_output:.1f} тонн")
    print(f"\n{'='*60}")
    print("ПЛАН ЗАТРАТ ПО БЛОКАМ ОПЕРАЦИЙ:")
    print(f"{'='*60}\n")
    
    # Строим прогноз по каждому блоку
    results = {}
    
    for block in operations_df.columns:
        model = build_regression_model(df_combined, block)
        
        if model is None:
            forecast_value = 0
        elif model['r_squared'] < 0.1 or (model['input_coef'] == 0 and model['output_coef'] == 0):
            # Если модель плохая, используем медиану за последний год
            recent_data = df_combined[block].tail(12)
            forecast_value = recent_data.median()
            method = "медиана за 12 мес"
        else:
            # Используем регрессию
            forecast_value = (
                model['input_coef'] * forecast_input +
                model['output_coef'] * forecast_output +
                model['intercept']
            )
            method = "регрессия"
        
        # Округляем до целых рублей
        forecast_value = max(0, round(forecast_value))
        
        results[block] = {
            'forecast_rub': forecast_value,
            'method': method,
            'model': model
        }
        
        print(f"{block:30s}: {forecast_value:>12,} руб. ({method})")
    
    # Итого
    total = sum(r['forecast_rub'] for r in results.values())
    print(f"\n{'='*60}")
    print(f"ИТОГО: {total:,} руб.")
    print(f"{'='*60}\n")
    
    return {
        'target_month': target_month,
        'forecast_input_tonnage': round(forecast_input, 1),
        'forecast_output_tonnage': round(forecast_output, 1),
        'operations': results,
        'total_rub': total
    }


def main():
    """Точка входа"""
    # Пути к файлам
    base_path = Path(__file__).parent
    
    fact_input_output = base_path / 'факт вход выход.csv'
    fact_operations = base_path / 'факт операцииl.csv'
    
    # Целевой месяц (по умолчанию следующий после последнего в данных)
    if len(sys.argv) > 1:
        target_month = sys.argv[1]
    else:
        # Автоматически определяем следующий месяц
        target_month = '202603'  # Март 2026
    
    # Создаём план
    plan = create_forecast_plan(
        fact_input_output,
        fact_operations,
        target_month
    )
    
    # Сохраняем результат в JSON
    output_file = base_path / f'plan_{target_month}.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        # Упрощаем модель для JSON (убираем лишние детали)
        plan_simple = {
            'target_month': plan['target_month'],
            'forecast_input_tonnage': plan['forecast_input_tonnage'],
            'forecast_output_tonnage': plan['forecast_output_tonnage'],
            'total_rub': plan['total_rub'],
            'operations': {
                k: {'forecast_rub': v['forecast_rub'], 'method': v['method']}
                for k, v in plan['operations'].items()
            }
        }
        json.dump(plan_simple, f, ensure_ascii=False, indent=2)
    
    print(f"План сохранён в {output_file}")
    
    return plan


if __name__ == '__main__':
    main()
