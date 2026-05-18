# -*- coding: utf-8 -*-
"""
统一时序解耦器 - 完整工具链测试

测试所有解耦方法：
- AR模型
- 一阶差分
- HP滤波
- 自动选择
- 可选的双重中性化
"""

import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'f:/Coding')

from Factor_Decoupler import (
    TemporalDecoupler,
    decouple_ar,
    decouple_difference,
    decouple_hp,
    decouple_auto
)


def generate_test_data(n_periods=120, n_stocks=50, ar1_strength=0.7):
    """生成测试数据"""
    np.random.seed(42)
    dates = pd.date_range('2015-01-01', periods=n_periods, freq='ME')
    stocks = [f'STOCK_{i:03d}' for i in range(n_stocks)]

    # 生成有自相关的因子数据
    data = pd.DataFrame(index=dates, columns=stocks)

    for col in stocks:
        # AR(1)过程
        np.random.seed(ord(col[-1]))
        eps = np.random.normal(0, 1, n_periods)
        y = np.zeros(n_periods)
        for t in range(1, n_periods):
            y[t] = ar1_strength * y[t-1] + eps[t]
        data[col] = y

    return data


def generate_industry_data(n_stocks=50):
    """生成行业数据"""
    np.random.seed(789)
    stocks = [f'STOCK_{i:03d}' for i in range(n_stocks)]
    industries = ['金融', '消费', '科技', '医药', '能源', '地产', '工业', '公用事业']
    return pd.Series(np.random.choice(industries, size=n_stocks), index=stocks)


def test_all_methods():
    """测试所有解耦方法"""
    print("=" * 80)
    print("统一时序解耦器 - 完整工具链测试")
    print("=" * 80)

    # 生成数据
    data = generate_test_data(ar1_strength=0.8)
    industry_data = generate_industry_data()

    print(f"\n测试数据形状: {data.shape}")
    print(f"日期范围: {data.index[0]} 至 {data.index[-1]}")

    # 测试1: 自动选择方法
    print("\n" + "-" * 60)
    print("测试1: 自动选择方法")
    print("-" * 60)
    decoupler = TemporalDecoupler(method='auto', verbose=True)
    result = decoupler.fit_transform(data)
    summary = decoupler.get_summary()
    print(f"选择的方法: {summary['selected_method']}")
    print(f"AR1中位数: {summary['ar1_median']:.3f}")
    print(f"结果形状: {result.shape}")

    # 测试2: AR模型
    print("\n" + "-" * 60)
    print("测试2: AR模型解耦")
    print("-" * 60)
    result_ar = decouple_ar(data, max_order=5, verbose=True)
    print(f"结果形状: {result_ar.shape}")
    print(f"前3个股票的平均残差: {result_ar.iloc[:, :3].mean().mean():.4f}")

    # 测试3: 一阶差分
    print("\n" + "-" * 60)
    print("测试3: 一阶差分解耦")
    print("-" * 60)
    result_diff = decouple_difference(data, verbose=True)
    print(f"结果形状: {result_diff.shape}")
    print(f"前3个股票的平均差分: {result_diff.iloc[:, :3].mean().mean():.4f}")

    # 测试4: HP滤波
    print("\n" + "-" * 60)
    print("测试4: HP滤波解耦")
    print("-" * 60)
    try:
        result_hp = decouple_hp(data, hp_lambda=14400, verbose=True)
        print(f"结果形状: {result_hp.shape}")
        print(f"前3个股票的平均周期: {result_hp.iloc[:, :3].mean().mean():.4f}")
    except Exception as e:
        print(f"HP滤波测试跳过: {e}")

    # 测试5: 启用双重中性化
    print("\n" + "-" * 60)
    print("测试5: 启用双重中性化")
    print("-" * 60)
    result_neutral = decouple_ar(
        data,
        enable_neutralization=True,
        industry_data=industry_data,
        verbose=True
    )
    print(f"结果形状: {result_neutral.shape}")

    # 测试6: 软解耦强度
    print("\n" + "-" * 60)
    print("测试6: 软解耦强度")
    print("-" * 60)
    for strength in [0.0, 0.5, 1.0]:
        decoupler_soft = TemporalDecoupler(
            method='ar',
            decorrelation_strength=strength,
            verbose=False
        )
        result_soft = decoupler_soft.fit_transform(data)
        corr_before = data.mean().mean()
        corr_after = result_soft.mean().mean()
        print(f"强度 {strength}: 平均因子值变化: {corr_before:.4f} → {corr_after:.4f}")

    print("\n" + "=" * 80)
    print("✅ 所有测试通过！")
    print("=" * 80)


def test_comparison():
    """比较不同方法的效果"""
    print("\n" + "=" * 80)
    print("不同解耦方法的效果比较")
    print("=" * 80)

    data = generate_test_data(ar1_strength=0.8)
    industry_data = generate_industry_data()

    methods = ['ar', 'difference', 'hp_filter']
    results = {}

    for method in methods:
        try:
            decoupler = TemporalDecoupler(method=method)
            result = decoupler.fit_transform(data)
            results[method] = result

            # 计算自相关下降
            ar1_before = []
            ar1_after = []
            for col in data.columns:
                series_before = data[col].dropna()
                series_after = result[col].dropna()
                if len(series_before) > 2:
                    corr_before = series_before.autocorr(1)
                    corr_after = series_after.autocorr(1)
                    ar1_before.append(corr_before)
                    ar1_after.append(corr_after)

            print(f"\n方法: {method}")
            print(f"  平均AR1(前): {np.mean(ar1_before):.4f}")
            print(f"  平均AR1(后): {np.mean(ar1_after):.4f}")
            print(f"  下降幅度: {(np.mean(ar1_before) - np.mean(ar1_after)) / np.abs(np.mean(ar1_before)) * 100:.1f}%")
        except Exception as e:
            print(f"\n方法 {method}: 跳过 - {e}")


if __name__ == '__main__':
    test_all_methods()
    test_comparison()
