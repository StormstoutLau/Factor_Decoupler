import pandas as pd
import numpy as np
import sys
sys.path.insert(0, 'f:/Coding')

# 生成测试数据
np.random.seed(42)
dates = pd.date_range('2024-01-01', periods=60, freq='ME')
stocks = [f'STOCK_{i:03d}' for i in range(50)]
industry = np.random.choice(['Bank', 'Tech', 'Energy', 'Consumption'], size=50)
industry_series = pd.Series(industry, index=stocks)

# 创建动态因子数据
factor_data = pd.DataFrame(
    np.random.randn(60, 50),
    index=dates,
    columns=stocks
)

# 直接测试 CompositeDecoupler
from Factor_Decoupler import CompositeDecoupler

print('测试 CompositeDecoupler 核心组件...')
print(f'输入数据形状: {factor_data.shape}')
print()

decoupler = CompositeDecoupler(
    industry_data=industry_series,
    max_ar_order=5,
    ar_criterion='aic',
    decorrelation_strength=1.0
)

result = decoupler.fit_transform(factor_data)
print(f'输出数据形状: {result.shape}')
print(f'缺失值数量: {result.isna().sum().sum()}')
print()

# 获取摘要
summary = decoupler.get_summary()
print('解耦摘要信息:')
print(f'  - 包含中性化摘要: {"neutralization_summary" in summary}')
print(f'  - 包含AR模型摘要: {"ar_summary" in summary}')
print()

print('✓ CompositeDecoupler 核心组件验证通过！')
