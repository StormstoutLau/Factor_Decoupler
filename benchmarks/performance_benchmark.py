
# -*- coding: utf-8 -*-
"""
性能基准测试与瓶颈分析

测试 Factor_Decoupler 和相关模块的性能，
找出主要瓶颈和优化机会。
"""

import sys
import time
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass

sys.path.insert(0, 'f:/Coding')

# 关闭日志设置为ERROR级别以减少日志开销
logging.basicConfig(level=logging.ERROR)


@dataclass
class BenchmarkResult:
    """基准测试结果"""
    name: str
    function: str
    time_ms: float
    n_periods: int
    n_stocks: int
    memory_usage_mb: Optional[float] = None


class TestDataGenerator:
    """测试数据生成器"""
    
    @staticmethod
    def generate_large_dataset(n_periods: int, n_stocks: int) -> pd.DataFrame:
        """生成大规模测试数据"""
        np.random.seed(42)
        dates = pd.date_range('2010-01-01', periods=n_periods, freq='ME')
        stocks = [f'STOCK_{i:05d}' for i in range(n_stocks)]
        return pd.DataFrame(np.random.randn(n_periods, n_stocks), index=dates, columns=stocks)
    
    @staticmethod
    def generate_industry_data(n_stocks: int, n_industries: int = 10) -> pd.Series:
        """生成行业分类数据"""
        np.random.seed(789)
        stocks = [f'STOCK_{i:05d}' for i in range(n_stocks)]
        industries = [f'IND_{i:03d}' for i in range(n_industries)]
        return pd.Series(np.random.choice(industries, size=n_stocks), index=stocks)


def benchmark_function(name: str, func, data: pd.DataFrame, **kwargs) -> BenchmarkResult:
    """运行基准测试"""
    import tracemalloc
    
    tracemalloc.start()
    
    start_time = time.perf_counter()
    
    result = func(data, **kwargs)
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tracemalloc.clear_traces()
    
    return BenchmarkResult(
        name=name,
        function=func.__name__ if hasattr(func, '__name__') else str(type(func)),
        time_ms=elapsed_ms,
        n_periods=len(data),
        n_stocks=data.shape[1],
        memory_usage_mb=peak / (1024 * 1024)
    )


def test_dual_neutralizer(data: pd.DataFrame, industry_data: pd.Series) -> pd.DataFrame:
    """测试 DualNeutralizer"""
    from Factor_Decoupler import DualNeutralizer
    neutralizer = DualNeutralizer(industry_data=industry_data)
    return neutralizer.fit_transform(data)


def test_ar_decoupler(data: pd.DataFrame) -> pd.DataFrame:
    """测试 ARDecoupler"""
    from Factor_Decoupler import ARDecoupler
    decoupler = ARDecoupler(max_order=5, criterion='aic')
    return decoupler.fit_transform(data)


def test_composite_decoupler(data: pd.DataFrame, industry_data: pd.Series) -> pd.DataFrame:
    """测试 CompositeDecoupler"""
    from Factor_Decoupler import CompositeDecoupler
    decoupler = CompositeDecoupler(
        industry_data=industry_data,
        max_ar_order=5,
        ar_criterion='aic'
    )
    return decoupler.fit_transform(data)


def main():
    print("=" * 80)
    print("Factor_Decoupler 性能基准测试")
    print("=" * 80)
    
    # 测试不同规模
    test_scales = [
        (60, 50),    # 小规模
        (120, 100),  # 中等规模
        (240, 200),  # 较大规模
        (360, 500)   # 大规模
    ]
    
    results = []
    
    for n_periods, n_stocks in test_scales:
        print(f"\n测试规模: {n_periods} 时期 x {n_stocks} 股票")
        
        # 生成数据
        data = TestDataGenerator.generate_large_dataset(n_periods, n_stocks)
        industry_data = TestDataGenerator.generate_industry_data(n_stocks)
        
        # 测试各个模块
        print("-" * 60)
        for name, func, extra_args in [
            ("DualNeutralizer", test_dual_neutralizer, {'industry_data': industry_data}),
            ("ARDecoupler", test_ar_decoupler, {}),
            ("CompositeDecoupler", test_composite_decoupler, {'industry_data': industry_data}),
        ]:
            try:
                result = benchmark_function(name, func, data, **extra_args)
                results.append(result)
                print(f"{name}")
                print(f"  耗时: {result.time_ms:.2f} ms")
                print(f"  内存峰值: {result.memory_usage_mb:.2f} MB")
            except Exception as e:
                print(f"{name}: 测试失败 - {e}")
    
    # 输出汇总
    print("\n" + "=" * 80)
    print("性能汇总")
    print("=" * 80)
    
    for r in results:
        print(f"{r.name:20s} | {r.n_periods:3d}x{r.n_stocks:4d} | {r.time_ms:10.2f} ms | {r.memory_usage_mb:8.2f} MB")


if __name__ == '__main__':
    main()

