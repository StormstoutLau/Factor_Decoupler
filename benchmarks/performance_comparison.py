
# -*- coding: utf-8 -*-
"""
性能对比测试

比较原版本和优化版本的性能
"""

import sys
import time
import numpy as np
import pandas as pd
import logging

sys.path.insert(0, 'f:/Coding')

# 设置日志级别
logging.basicConfig(level=logging.ERROR)


class TestDataGenerator:
    """测试数据生成器"""
    
    @staticmethod
    def generate_dataset(n_periods, n_stocks):
        np.random.seed(42)
        dates = pd.date_range('2010-01-01', periods=n_periods, freq='ME')
        stocks = [f'STOCK_{i:05d}' for i in range(n_stocks)]
        return pd.DataFrame(np.random.randn(n_periods, n_stocks), index=dates, columns=stocks)
    
    @staticmethod
    def generate_industry_data(n_stocks):
        np.random.seed(789)
        stocks = [f'STOCK_{i:05d}' for i in range(n_stocks)]
        industries = [f'IND_{i:03d}' for i in range(10)]
        return pd.Series(np.random.choice(industries, size=n_stocks), index=stocks)


def benchmark(name, func, *args, **kwargs):
    """运行单一基准测试"""
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    print(f"{name}: {elapsed_ms:.2f} ms")
    return elapsed_ms


def main():
    print("=" * 80)
    print("原版本 vs 优化版本 性能对比")
    print("=" * 80)
    
    n_periods, n_stocks = 240, 200
    data = TestDataGenerator.generate_dataset(n_periods, n_stocks)
    industry_data = TestDataGenerator.generate_industry_data(n_stocks)
    
    print(f"\n测试规模: {n_periods} 时期 x {n_stocks} 股票")
    print("-" * 80)
    
    results = {}
    
    # 1. DualNeutralizer 对比
    print("\n1. DualNeutralizer 对比")
    from Factor_Decoupler import DualNeutralizer
    from Factor_Decoupler import OptimizedDualNeutralizer
    
    t_original = benchmark(
        "  原版本",
        lambda d: DualNeutralizer(industry_data).fit_transform(d),
        data
    )
    
    t_optimized = benchmark(
        "  优化版本",
        lambda d: OptimizedDualNeutralizer(industry_data).fit_transform(d),
        data
    )
    
    speedup_1 = t_original / t_optimized
    results['DualNeutralizer'] = (t_original, t_optimized, speedup_1)
    
    # 2. ARDecoupler 对比
    print("\n2. ARDecoupler 对比")
    from Factor_Decoupler import ARDecoupler
    from Factor_Decoupler import OptimizedARDecoupler
    
    t_original = benchmark(
        "  原版本",
        lambda d: ARDecoupler(max_order=5, criterion='aic').fit_transform(d),
        data
    )
    
    t_optimized = benchmark(
        "  优化版本",
        lambda d: OptimizedARDecoupler(max_order=5, criterion='aic').fit_transform(d),
        data
    )
    
    speedup_2 = t_original / t_optimized
    results['ARDecoupler'] = (t_original, t_optimized, speedup_2)
    
    # 3. CompositeDecoupler 对比
    print("\n3. CompositeDecoupler 对比")
    from Factor_Decoupler import CompositeDecoupler
    from Factor_Decoupler import OptimizedCompositeDecoupler
    
    t_original = benchmark(
        "  原版本",
        lambda d: CompositeDecoupler(
            industry_data=industry_data,
            max_ar_order=5,
            ar_criterion='aic'
        ).fit_transform(d),
        data
    )
    
    t_optimized = benchmark(
        "  优化版本",
        lambda d: OptimizedCompositeDecoupler(
            industry_data=industry_data,
            max_ar_order=5,
            ar_criterion='aic'
        ).fit_transform(d),
        data
    )
    
    speedup_3 = t_original / t_optimized
    results['CompositeDecoupler'] = (t_original, t_optimized, speedup_3)
    
    # 总结报告
    print("\n" + "=" * 80)
    print("性能提升总结")
    print("=" * 80)
    print(f"{'组件':&lt;25} {'原版本':&gt;12} {'优化版本':&gt;12} {'加速比':&gt;12}")
    print("-" * 80)
    
    for name, (t_orig, t_opt, s) in results.items():
        print(f"{name:&lt;25} {t_orig:&gt;10.2f} ms {t_opt:&gt;10.2f} ms {s:&gt;10.2f}x")
    
    avg_speedup = np.mean([v[2] for v in results.values()])
    print(f"\n平均加速比: {avg_speedup:.2f}x")


if __name__ == '__main__':
    main()

