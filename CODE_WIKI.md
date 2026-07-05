# Factor_Decoupler Code Wiki

> **版本**: v1.2.0 | **状态**: STABLE | **构建日期**: 2026.05.17  
> **GitHub**: https://github.com/StormstoutLau/factor_pipeline

---

## 目录

1. [项目概述](#1-项目概述)
2. [项目整体架构](#2-项目整体架构)
3. [文件结构](#3-文件结构)
4. [核心模块详解](#4-核心模块详解)
   - [4.1 decoupler_base.py — 基类与配置](#41-decoupler_basepy--基类与配置)
   - [4.2 ar_model.py — AR模型与阶数选择器](#42-ar_modelpy--ar模型与阶数选择器)
   - [4.3 dual_neutralizer.py — 双重中性化与组合解耦器](#43-dual_neutralizerpy--双重中性化与组合解耦器)
   - [4.4 unified_decoupler.py — 统一时序解耦器](#44-unified_decouplerpy--统一时序解耦器)
   - [4.5 optimized.py — 优化版实现](#45-optimizedpy--优化版实现)
5. [测试模块](#5-测试模块)
6. [基准测试模块](#6-基准测试模块)
7. [依赖关系](#7-依赖关系)
8. [项目运行方式](#8-项目运行方式)
9. [数据流与处理流程](#9-数据流与处理流程)
10. [API 参考](#10-api-参考)
11. [学术背景与扩展路线](#11-学术背景与扩展路线)

---

## 1. 项目概述

**Factor_Decoupler** 是面向量化投资领域的时间序列解耦模块，对动态因子进行时序去自相关处理，提取纯净的新息（innovation）成分。采用**双重中性化设计**，确保因子在横截面上剥离行业与市值暴露的同时，时序层面也能去除自相关结构。

### 核心能力

| 能力 | 说明 |
|------|------|
| **时序解耦** | AR模型残差提取、一阶差分、HP滤波等多种方法 |
| **双重中性化** | 原始值中性化 + AR残差中性化，剥离行业/市值暴露 |
| **自适应AR阶数** | 基于AIC/BIC/HQIC信息准则自动选择最优阶数 |
| **软解耦** | 支持部分保留原始信号（decorrelation_strength < 1） |
| **前瞻偏差防护** | 严格避免未来信息泄露 |
| **学术级校验** | Ljung-Box自相关检验验证解耦效果 |

### 因子分类与解耦策略

| 因子类型 | AR(1) 特征 | 典型代表 | 解耦需求 |
|----------|------------|----------|----------|
| **静态因子** | > 0.80 | 价值、盈利、质量 | 无需时序解耦 |
| **动态因子** | < 0.40 | 短期反转、波动率变化、换手率变化 | 必须解耦 |
| **混合因子** | 0.40 ~ 0.80 | 动量（部分期限结构） | 选择性解耦 |

---

## 2. 项目整体架构

### 架构图

```
┌──────────────────────────────────────────────────────────────────┐
│                     Factor_Decoupler (包入口)                      │
│  __init__.py: 导出所有公开类与便捷函数                              │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─ core/ ────────────────────────────────────────────────────┐  │
│  │                                                             │  │
│  │  decoupler_base.py          基类 + 配置                     │  │
│  │  ├── DecouplerConfig        解耦器配置 (dataclass)          │  │
│  │  └── BaseDecoupler          抽象基类 (ABC)                   │  │
│  │                                                             │  │
│  │  ar_model.py                AR模型与阶数选择                 │  │
│  │  ├── ARModelResult          AR拟合结果 (dataclass)          │  │
│  │  ├── AROrderSelector        基于AIC/BIC/HQIC的阶数选择器     │  │
│  │  └── ARDecoupler            AR解耦器                        │  │
│  │                                                             │  │
│  │  dual_neutralizer.py        双重中性化 + 组合解耦            │  │
│  │  ├── DualNeutralizer        两阶段行业/市值中性化器          │  │
│  │  └── CompositeDecoupler     三重中性化完整流程              │  │
│  │                                                             │  │
│  │  unified_decoupler.py       统一解耦器 + 便捷函数            │  │
│  │  ├── TemporalDecoupler      支持多方法自动选择的统一解耦器    │  │
│  │  ├── decouple_ar()          AR解耦便捷函数                   │  │
│  │  ├── decouple_difference()  差分解耦便捷函数                 │  │
│  │  ├── decouple_hp()          HP滤波解耦便捷函数               │  │
│  │  └── decouple_auto()        自动选择解耦便捷函数             │  │
│  │                                                             │  │
│  │  optimized.py               优化版实现                       │  │
│  │  ├── OptimizedDualNeutralizer   QR分解加速的中性化器         │  │
│  │  ├── OptimizedARDecoupler       并行AR解耦器                 │  │
│  │  └── OptimizedCompositeDecoupler 优化版组合解耦器            │  │
│  │                                                             │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌─ tests/ ───────────────────────────────────────────────────┐  │
│  │  test_decoupler_simple.py      快速集成测试                  │  │
│  │  test_decoupler_full.py        完整单元测试套件 (unittest)   │  │
│  │  test_unified_decoupler.py     统一解耦器功能测试            │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌─ benchmarks/ ───────────────────────────────────────────────┐  │
│  │  performance_benchmark.py       性能基准测试与瓶颈分析       │  │
│  │  performance_comparison.py      原版 vs 优化版对比测试       │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### 类继承与组合关系

```
BaseDecoupler (ABC)          ←──  抽象基类，定义 fit/transform 接口
    │
    ├── ARDecoupler          ←──  组合 AROrderSelector，实现AR解耦
    │       │
    │       └── AROrderSelector  ←──  独立使用的阶数选择器
    │
    ├── DualNeutralizer      ←──  独立使用的双重中性化器
    │
    └── CompositeDecoupler   ←──  组合 DualNeutralizer + ARDecoupler
            │
            └── 实现三重中性化：原始值中性化 → AR 解耦 → 残差中性化

TemporalDecoupler (独立)     ←──  统一解耦器，支持多种方法自动选择
    ├── 组合 DualNeutralizer（可选）
    └── 组合 AROrderSelector

Optimized* 系列 (独立)       ←──  性能优化版，与原始版功能等价
    ├── OptimizedDualNeutralizer
    ├── OptimizedARDecoupler
    └── OptimizedCompositeDecoupler
```

### 设计哲学

| 原则 | 说明 | 实现方式 |
|------|------|----------|
| **sklearn 风格** | 统一 fit/transform/fit_transform 接口 | BaseDecoupler 抽象基类约束 |
| **数据驱动** | AR阶数由信息准则自动选择 | AROrderSelector + AIC/BIC/HQIC |
| **前瞻偏差防护** | 严格避免未来信息泄露 | 仅使用历史信息，无滚动窗口 |
| **学术级校验** | Ljung-Box 自相关检验 | check_autocorrelation_removal() |
| **模块化设计** | 各组件可独立使用 | DualNeutralizer / ARDecoupler 可拆分 |

---

## 3. 文件结构

```
Factor_Decoupler/
├── __init__.py                   # 包入口，导出所有公开 API
├── README.md                     # 项目说明文档
├── cli_arcade_intro.html         # CLI 风格介绍页面（展示用）
│
├── core/                         # 核心模块
│   ├── __init__.py               # 核心模块入口
│   ├── decoupler_base.py         # 基类定义 (BaseDecoupler, DecouplerConfig)
│   ├── ar_model.py               # AR模型与阶数选择器 (AROrderSelector, ARDecoupler, ARModelResult)
│   ├── dual_neutralizer.py       # 双重中性化与组合解耦器 (DualNeutralizer, CompositeDecoupler)
│   ├── unified_decoupler.py      # 统一时序解耦器 (TemporalDecoupler + 便捷函数)
│   └── optimized.py              # 优化版实现 (OptimizedDualNeutralizer, OptimizedARDecoupler, OptimizedCompositeDecoupler)
│
├── tests/                        # 测试模块
│   ├── test_decoupler_simple.py  # 快速集成测试
│   ├── test_decoupler_full.py    # 完整单元测试套件 (unittest, 5个测试类)
│   └── test_unified_decoupler.py # 统一解耦器功能测试
│
└── benchmarks/                   # 基准测试
    ├── performance_benchmark.py   # 性能基准测试（多规模）
    └── performance_comparison.py  # 原版 vs 优化版对比测试
```

---

## 4. 核心模块详解

### 4.1 decoupler_base.py — 基类与配置

**文件路径**: [core/decoupler_base.py](file:///f:/Coding/Factor_Decoupler/core/decoupler_base.py)

#### 类: `DecouplerConfig`

配置数据类，集中管理所有解耦器参数。

| 属性 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_ar_order` | `int` | 5 | 最大AR阶数 |
| `min_ar_order` | `int` | 1 | 最小AR阶数 |
| `order_selection` | `str` | `'aic'` | 阶数选择准则：`'aic'`, `'bic'`, `'hqic'` |
| `min_obs_per_stock` | `int` | 20 | 每只股票最少观测数 |
| `min_stocks` | `int` | 10 | 最少股票数 |
| `decorrelation_strength` | `float` | 1.0 | 解耦强度 [0, 1] |
| `fit_intercept` | `bool` | True | 是否拟合截距 |
| `rolling_window` | `Optional[int]` | None | 滚动窗口（None = 全窗口） |
| `industry_neutralize_first` | `bool` | True | 是否先进行行业中性化 |
| `industry_neutralize_residual` | `bool` | True | 是否对残差再中性化 |
| `verbose` | `bool` | True | 是否输出详细日志 |

#### 类: `BaseDecoupler` (ABC)

所有解耦器的抽象基类，定义标准接口。

**核心方法**:

| 方法 | 签名 | 说明 |
|------|------|------|
| `fit()` | `(X: pd.DataFrame, **kwargs) -> BaseDecoupler` | 拟合模型（抽象方法） |
| `transform()` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` | 应用变换（抽象方法） |
| `fit_transform()` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` | 拟合并变换（模板方法） |
| `_validate_data()` | `(X: pd.DataFrame) -> Tuple[bool, str]` | 验证输入数据 |
| `get_model_summary()` | `() -> pd.DataFrame` | 获取模型摘要 |
| `get_residual_stats()` | `() -> Dict[str, Dict[str, float]]` | 获取残差统计量 |
| `check_autocorrelation_removal()` | `(residuals, threshold) -> Dict[str, bool]` | Ljung-Box 自相关检验 |

**内部状态**:

| 属性 | 类型 | 说明 |
|------|------|------|
| `config` | `DecouplerConfig` | 配置对象 |
| `is_fitted` | `bool` | 是否已拟合 |
| `_models` | `Dict[str, Dict]` | 每只股票的模型参数 |
| `_fitted_params` | `Dict[str, pd.DataFrame]` | 拟合参数记录 |
| `_stats` | `Dict[str, Dict[str, float]]` | 统计量记录 |

---

### 4.2 ar_model.py — AR模型与阶数选择器

**文件路径**: [core/ar_model.py](file:///f:/Coding/Factor_Decoupler/core/ar_model.py)

#### 数据类: `ARModelResult`

存储单次AR模型拟合的完整结果。

| 字段 | 类型 | 说明 |
|------|------|------|
| `order` | `int` | 选定的AR阶数 |
| `coefficients` | `np.ndarray` | AR系数 `[intercept, phi_1, ..., phi_p]` |
| `residuals` | `pd.Series` | 残差序列 |
| `fitted_values` | `pd.Series` | 拟合值序列 |
| `aic` | `float` | AIC值 |
| `bic` | `float` | BIC值 |
| `hqic` | `float` | HQIC值 |
| `r_squared` | `float` | R² |
| `sigma2` | `float` | 残差方差 |
| `log_likelihood` | `float` | 对数似然 |

#### 类: `AROrderSelector`

基于信息准则自动选择最优AR阶数。核心算法：遍历 `[min_order, max_order]` 范围内的每个阶数，使用OLS估计AR模型，计算信息准则值，选择最小准则值对应的阶数。

**构造函数参数**:

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_order` | `int` | 5 | 最大阶数 |
| `min_order` | `int` | 1 | 最小阶数 |
| `criterion` | `str` | `'aic'` | 准则：`'aic'`, `'bic'`, `'hqic'` |
| `min_obs` | `int` | 20 | 最少观测数 |

**核心方法**:

| 方法 | 说明 |
|------|------|
| `fit(series)` | 对单只股票拟合，返回 `ARModelResult` |
| `batch_fit(data)` | 批量拟合面板数据，返回 `Dict[str, ARModelResult]` |
| `_fit_ar(series, order)` | 拟合指定阶数的AR模型（OLS估计） |
| `_aic(result)` / `_bic(result)` / `_hqic(result)` | 获取对应准则值 |

**信息准则公式**:

```python
AIC  = -2 * log_likelihood + 2 * k
BIC  = -2 * log_likelihood + k * log(n)
HQIC = -2 * log_likelihood + 2 * k * log(log(n))
```

其中 `k` 为参数个数（含截距），`n` 为有效观测数。

#### 类: `ARDecoupler`

封装 `AROrderSelector`，提供完整的 AR 解耦流程。

**构造函数参数**:

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_order` | `int` | 5 | 最大AR阶数 |
| `min_order` | `int` | 1 | 最小AR阶数 |
| `criterion` | `str` | `'aic'` | 阶数选择准则 |
| `strength` | `float` | 1.0 | 解耦强度 [0, 1] |
| `min_obs` | `int` | 20 | 最少观测数 |

**核心方法**:

| 方法 | 说明 |
|------|------|
| `fit(data)` | 批量拟合所有股票的AR模型 |
| `transform(data)` | 应用AR解耦，提取残差 |
| `fit_transform(data)` | 拟合并变换 |
| `get_summary()` | 返回包含阶数、系数、AIC/BIC的DataFrame |
| `get_residual_stats()` | 返回每只股票的残差均值、标准差、偏度、峰度 |

**软解耦公式**:

```
result = (1 - strength) * original + strength * residual
```

---

### 4.3 dual_neutralizer.py — 双重中性化与组合解耦器

**文件路径**: [core/dual_neutralizer.py](file:///f:/Coding/Factor_Decoupler/core/dual_neutralizer.py)

#### 类: `DualNeutralizer`

实现两阶段行业中性化：

- **Stage 1**: 原始值中性化 — `y_t = α + β * industry_dummies + ε_t`
- **Stage 2**: AR残差中性化 — `ε_t = α' + β' * industry_dummies + δ_t`

**构造函数参数**:

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `industry_data` | `Optional[pd.Series]` | None | 行业分类，index为股票代码 |
| `market_cap_data` | `Optional[pd.DataFrame]` | None | 市值数据，shape为(T, N) |
| `method` | `str` | `'ols'` | 回归方法：`'ols'`, `'wls'`, `'robust'` |

**核心方法**:

| 方法 | 说明 |
|------|------|
| `fit(X)` | 构建行业哑变量矩阵，拟合第一阶段 |
| `transform(X)` | 逐时间截面应用双重中性化 |
| `fit_transform(X)` | 拟合并变换 |
| `get_neutralization_summary()` | 返回两阶段残差统计量及方差缩减比 |
| `check_industry_exposure(data, industry_returns)` | 验证行业暴露剥离效果 |

**内部方法**:

| 方法 | 说明 |
|------|------|
| `_build_industry_dummies(stocks)` | 构建行业哑变量矩阵（pd.get_dummies） |
| `_fit_first_stage(X)` | 第一阶段拟合，记录残差 |
| `_neutralize_residual(residual, industry_dum)` | 第二阶段中性化（OLS回归剥离） |

#### 类: `CompositeDecoupler`

将 `DualNeutralizer` 与 `ARDecoupler` 组合为完整的三重中性化流程：

```
原始值中性化 → AR建模提取残差 → 残差中性化
```

**构造函数参数**:

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `industry_data` | `Optional[pd.Series]` | None | 行业数据 |
| `market_cap_data` | `Optional[pd.DataFrame]` | None | 市值数据 |
| `max_ar_order` | `int` | 5 | 最大AR阶数 |
| `ar_criterion` | `str` | `'aic'` | AR阶数选择准则 |
| `decorrelation_strength` | `float` | 1.0 | 解耦强度 |

**核心方法**:

| 方法 | 说明 |
|------|------|
| `fit(X)` | Stage 1: 行业中性化 → Stage 2: AR模型拟合 |
| `transform(X)` | Stage 1: 中性化 → Stage 2: AR解耦 → Stage 3: 残差中性化 |
| `fit_transform(X)` | 拟合并变换 |
| `get_summary()` | 返回 AR 模型摘要 + 中性化统计量 |
| `_neutralize_ar_residuals(ar_residuals)` | 对AR残差进行最终中性化 |

---

### 4.4 unified_decoupler.py — 统一时序解耦器

**文件路径**: [core/unified_decoupler.py](file:///f:/Coding/Factor_Decoupler/core/unified_decoupler.py)

#### 类: `TemporalDecoupler`

统一解耦器，支持多种解耦方法自动选择。根据因子面板的时序特征（AR(1)系数中位数），自动选择最适合的解耦方法。

**构造函数参数**:

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `method` | `str` | `'auto'` | 解耦方法：`'auto'`, `'ar'`, `'difference'`, `'hp_filter'`, `'none'` |
| `method_selection` | `str` | `'ar1_median'` | 选择策略：`'ar1_median'`, `'fingerprint'` |
| `ar_max_order` | `int` | 5 | AR最大阶数 |
| `ar_criterion` | `str` | `'aic'` | AR阶数准则 |
| `strong_ar_threshold` | `float` | 0.8 | 强自相关阈值 |
| `medium_ar_threshold` | `float` | 0.4 | 中等自相关阈值 |
| `hp_lambda` | `float` | 1600 | HP滤波平滑参数 |
| `decorrelation_strength` | `float` | 1.0 | 解耦强度 |
| `enable_neutralization` | `bool` | False | 是否启用双重中性化 |
| `industry_data` | `Optional[pd.Series]` | None | 行业数据 |
| `market_cap_data` | `Optional[pd.DataFrame]` | None | 市值数据 |
| `verbose` | `bool` | False | 是否输出诊断 |

**自动选择逻辑** (`_select_method`):

```
AR(1)中位数 > 0.8  →  'ar'          (强自相关，AR模型)
AR(1)中位数 > 0.4  →  'difference'  (中等自相关，一阶差分)
AR(1)中位数 ≤ 0.4  →  'none'        (弱自相关，跳过解耦)
```

**核心方法**:

| 方法 | 说明 |
|------|------|
| `fit(X)` | 确定解耦方法，初始化对应组件 |
| `transform(X)` | 应用选定的解耦方法 |
| `fit_transform(X)` | 拟合并变换 |
| `get_summary()` | 返回 AR1中位数、选择的方法、AR阶数分布等 |
| `_select_method(X)` | 自动选择解耦方法 |
| `_calculate_ar1_median(X)` | 计算面板AR(1)系数中位数 |
| `_estimate_ar1(series)` | 快速估计单序列AR(1)系数 |
| `_apply_difference(series)` | 一阶差分 |
| `_apply_ar_residual(series, col)` | AR残差提取 |
| `_apply_hp_filter(series)` | HP滤波（需statsmodels） |

#### 便捷函数

| 函数 | 说明 |
|------|------|
| `decouple_ar(X, max_order, criterion, ...)` | AR模型解耦 |
| `decouple_difference(X, decorrelation_strength, ...)` | 一阶差分解耦 |
| `decouple_hp(X, hp_lambda, decorrelation_strength, ...)` | HP滤波解耦 |
| `decouple_auto(X, method_selection, ar_max_order, ...)` | 自动选择解耦 |

---

### 4.5 optimized.py — 优化版实现

**文件路径**: [core/optimized.py](file:///f:/Coding/Factor_Decoupler/core/optimized.py)

提供与原版功能等价但性能更优的组件实现。

#### 类: `OptimizedDualNeutralizer`

**优化点**:
- 缓存行业哑变量矩阵，避免重复构建
- 使用 QR 分解进行快速 OLS（比 `lstsq` 快约 2-3 倍）
- 预分配结果数组，避免逐元素分配
- 减少中间结果的内存占用

**核心方法**: `_ols_qr(X, y)` — 通过 QR 分解求解线性方程组

#### 类: `OptimizedARDecoupler`

**优化点**:
- 使用向量化滑动窗口构建滞后矩阵
- 使用快速 QR 分解
- 支持并行处理（`parallel=True` 时对大量股票启用 `ProcessPoolExecutor`）

**构造函数参数**:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `parallel` | `False` | 是否启用并行处理（股票数 > 100 时建议开启） |

#### 类: `OptimizedCompositeDecoupler`

组合 `OptimizedDualNeutralizer` 和 `OptimizedARDecoupler`，减少重复计算，合并 fit 和部分 transform 阶段。

---

## 5. 测试模块

### test_decoupler_simple.py

**文件路径**: [tests/test_decoupler_simple.py](file:///f:/Coding/Factor_Decoupler/tests/test_decoupler_simple.py)

快速集成测试，验证 `CompositeDecoupler` 的核心流程：
- 生成 60 期 x 50 只股票的测试数据
- 测试 fit_transform 流程
- 验证摘要信息完整性

### test_decoupler_full.py

**文件路径**: [tests/test_decoupler_full.py](file:///f:/Coding/Factor_Decoupler/tests/test_decoupler_full.py)

完整单元测试套件（`unittest`），包含 5 个测试类：

| 测试类 | 测试数量 | 测试内容 |
|--------|----------|----------|
| `TestAROrderSelector` | 4 | AR(1)选择、BIC准则、AR(2)识别、批量拟合 |
| `TestARDecoupler` | 3 | fit_transform、软解耦、自相关降低验证 |
| `TestDualNeutralizer` | 2 | 双重中性化、行业暴露剥离 |
| `TestCompositeDecoupler` | 3 | 三重中性化、无行业数据、AR摘要 |
| `TestAcademicProperties` | 3 | 自相关移除、信息准则合理性、残差性质 |

**辅助类**: `TestDataGenerator` — 提供 `generate_factor_data()` 和 `generate_industry_data()` 静态方法。

### test_unified_decoupler.py

**文件路径**: [tests/test_unified_decoupler.py](file:///f:/Coding/Factor_Decoupler/tests/test_unified_decoupler.py)

统一解耦器功能测试，覆盖所有解耦方法：
- 自动选择方法
- AR模型解耦
- 一阶差分解耦
- HP滤波解耦
- 启用双重中性化
- 软解耦强度对比
- 不同方法效果比较

---

## 6. 基准测试模块

### performance_benchmark.py

**文件路径**: [benchmarks/performance_benchmark.py](file:///f:/Coding/Factor_Decoupler/benchmarks/performance_benchmark.py)

多规模性能基准测试，测试 4 种规模：

| 规模 | 期数 x 股票数 |
|------|--------------|
| 小规模 | 60 x 50 |
| 中等规模 | 120 x 100 |
| 较大规模 | 240 x 200 |
| 大规模 | 360 x 500 |

使用 `tracemalloc` 跟踪内存峰值。输出每个模块的耗时和内存使用。

### performance_comparison.py

**文件路径**: [benchmarks/performance_comparison.py](file:///f:/Coding/Factor_Decoupler/benchmarks/performance_comparison.py)

原版 vs 优化版性能对比，分别测试 `DualNeutralizer`、`ARDecoupler`、`CompositeDecoupler` 三个组件的加速比。

---

## 7. 依赖关系

### 外部依赖

| 包名 | 版本要求 | 用途 | 必需 |
|------|----------|------|------|
| `numpy` | — | 数值计算、矩阵运算 | 是 |
| `pandas` | — | 面板数据处理、时间序列索引 | 是 |
| `scipy` | — | KS检验（Ljung-Box回退） | 是 |
| `statsmodels` | — | HP滤波、Ljung-Box检验 | 否（可选） |

### 内部依赖图

```
__init__.py
├── core.decoupler_base.py     (无内部依赖)
├── core.ar_model.py           → decoupler_base (无直接导入，独立)
├── core.dual_neutralizer.py   → ar_model.ARDecoupler (延迟导入)
├── core.unified_decoupler.py  → ar_model.AROrderSelector
│                              → dual_neutralizer.DualNeutralizer
│                              → statsmodels (可选)
└── core.optimized.py          (独立模块，无内部依赖)
```

### 无标准配置文件

项目无 `pyproject.toml`、`setup.py` 或 `requirements.txt`。依赖管理通过父项目 `Factor_Pipeline` 统一处理。如需独立安装，手动安装依赖：

```bash
pip install numpy pandas scipy statsmodels
```

---

## 8. 项目运行方式

### 前置条件

项目位于 `f:/Coding/Factor_Decoupler`，需要将 `f:/Coding` 加入 Python 搜索路径：

```python
import sys
sys.path.insert(0, 'f:/Coding')
```

### 方式 1: 使用 CompositeDecoupler（推荐，完整流程）

```python
import pandas as pd
from Factor_Decoupler import CompositeDecoupler

# 准备数据
factor_data = pd.DataFrame(...)   # shape: (T, N), index=日期, columns=股票代码
industry_series = pd.Series(...)  # 行业分类，index=股票代码

# 创建解耦器
decoupler = CompositeDecoupler(
    industry_data=industry_series,
    max_ar_order=5,
    ar_criterion='aic',
    decorrelation_strength=1.0
)

# 拟合并变换
decoupled = decoupler.fit_transform(factor_data)

# 获取摘要
summary = decoupler.get_summary()
```

### 方式 2: 使用 TemporalDecoupler（自动选择方法）

```python
from Factor_Decoupler import TemporalDecoupler

# 自动选择最优解耦方法
decoupler = TemporalDecoupler(method='auto', verbose=True)
result = decoupler.fit_transform(factor_data)

# 查看选择的方法
print(decoupler.get_summary())
```

### 方式 3: 使用便捷函数

```python
from Factor_Decoupler import decouple_ar, decouple_difference, decouple_auto

# AR解耦
result = decouple_ar(factor_data, max_order=5)

# 差分解耦
result = decouple_difference(factor_data)

# 自动选择
result = decouple_auto(factor_data)
```

### 方式 4: 仅使用中性化（不进行AR解耦）

```python
from Factor_Decoupler import DualNeutralizer

neutralizer = DualNeutralizer(industry_data=industry_series)
neutralized = neutralizer.fit_transform(factor_data)

# 检查中性化效果
stats = neutralizer.get_neutralization_summary()
```

### 方式 5: 仅使用AR解耦（不进行中性化）

```python
from Factor_Decoupler import ARDecoupler

ar_decoupler = ARDecoupler(max_order=5, criterion='bic', strength=0.8)
decoupled = ar_decoupler.fit_transform(factor_data)
```

### 运行测试

```bash
# 快速集成测试
python f:/Coding/Factor_Decoupler/tests/test_decoupler_simple.py

# 完整单元测试
python f:/Coding/Factor_Decoupler/tests/test_decoupler_full.py

# 统一解耦器测试
python f:/Coding/Factor_Decoupler/tests/test_unified_decoupler.py

# 性能基准测试
python f:/Coding/Factor_Decoupler/benchmarks/performance_benchmark.py

# 性能对比测试
python f:/Coding/Factor_Decoupler/benchmarks/performance_comparison.py
```

---

## 9. 数据流与处理流程

### 三重中性化完整流程

```
原始因子值 y_t (shape: T × N)
    │
    ▼
┌─────────────────────────────────────────────────┐
│ Stage 1: 原始值双重中性化 (DualNeutralizer)        │
│ y_t = α + β × Industry + γ × MktCap + ε_t        │
│ 提取 ε_t（剥离行业与市值暴露）                      │
└─────────────────────────────────────────────────┘
    │
    ▼
ε_t（残差 = 剥离后的因子）
    │
    ▼
┌─────────────────────────────────────────────────┐
│ Stage 2: AR建模 (ARDecoupler)                     │
│ ε_t = φ₁ε_{t-1} + φ₂ε_{t-2} + ... + η_t          │
│ 基于AIC/BIC自动选择阶数                            │
│ 提取 η_t（去除时序依赖）                            │
└─────────────────────────────────────────────────┘
    │
    ▼
η_t（残差 = 新息）
    │
    ▼
┌─────────────────────────────────────────────────┐
│ Stage 3: AR残差中性化 (CompositeDecoupler)         │
│ η_t = α' + β' × Industry + δ_t                   │
│ 提取 δ_t（最终纯净因子）                            │
└─────────────────────────────────────────────────┘
    │
    ▼
纯净新息 δ_t → 因子合成 / 模型输入
```

### 数据格式约定

| 维度 | 格式 | 示例 |
|------|------|------|
| 因子面板 | `pd.DataFrame`, shape (T, N) | index=日期(DatetimeIndex), columns=股票代码 |
| 行业分类 | `pd.Series` | index=股票代码, values=行业名称 |
| 市值数据 | `pd.DataFrame`, shape (T, N) | index=日期, columns=股票代码 |

---

## 10. API 参考

### 公开导出列表 (`__all__`)

```python
[
    'BaseDecoupler',              # 抽象基类
    'DecouplerConfig',            # 配置数据类
    'ARDecoupler',                # AR解耦器
    'AROrderSelector',            # AR阶数选择器
    'DualNeutralizer',            # 双重中性化器
    'CompositeDecoupler',         # 组合解耦器
    'OptimizedDualNeutralizer',   # 优化版中性化器
    'OptimizedARDecoupler',       # 优化版AR解耦器
    'OptimizedCompositeDecoupler',# 优化版组合解耦器
    'TemporalDecoupler',          # 统一解耦器
    'decouple_ar',                # AR解耦便捷函数
    'decouple_difference',        # 差分解耦便捷函数
    'decouple_hp',                # HP滤波解耦便捷函数
    'decouple_auto',              # 自动解耦便捷函数
]
```

### 类方法签名速查

#### CompositeDecoupler

| 方法 | 签名 |
|------|------|
| `__init__` | `(industry_data=None, market_cap_data=None, max_ar_order=5, ar_criterion='aic', decorrelation_strength=1.0)` |
| `fit` | `(X: pd.DataFrame, **kwargs) -> CompositeDecoupler` |
| `transform` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` |
| `fit_transform` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` |
| `get_summary` | `() -> Dict[str, Any]` |

#### DualNeutralizer

| 方法 | 签名 |
|------|------|
| `__init__` | `(industry_data=None, market_cap_data=None, method='ols')` |
| `fit` | `(X: pd.DataFrame, **kwargs) -> DualNeutralizer` |
| `transform` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` |
| `fit_transform` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` |
| `get_neutralization_summary` | `() -> Dict[str, Any]` |
| `check_industry_exposure` | `(data, industry_returns=None) -> Dict[str, float]` |

#### ARDecoupler

| 方法 | 签名 |
|------|------|
| `__init__` | `(max_order=5, min_order=1, criterion='aic', strength=1.0, min_obs=20)` |
| `fit` | `(data: pd.DataFrame) -> ARDecoupler` |
| `transform` | `(data: pd.DataFrame) -> pd.DataFrame` |
| `fit_transform` | `(data: pd.DataFrame) -> pd.DataFrame` |
| `get_summary` | `() -> pd.DataFrame` |
| `get_residual_stats` | `() -> Dict[str, Dict[str, float]]` |

#### AROrderSelector

| 方法 | 签名 |
|------|------|
| `__init__` | `(max_order=5, min_order=1, criterion='aic', min_obs=20)` |
| `fit` | `(series: pd.Series) -> ARModelResult` |
| `batch_fit` | `(data: pd.DataFrame) -> Dict[str, ARModelResult]` |

#### TemporalDecoupler

| 方法 | 签名 |
|------|------|
| `__init__` | `(method='auto', method_selection='ar1_median', ar_max_order=5, ar_criterion='aic', strong_ar_threshold=0.8, medium_ar_threshold=0.4, hp_lambda=1600, decorrelation_strength=1.0, enable_neutralization=False, industry_data=None, market_cap_data=None, verbose=False)` |
| `fit` | `(X: pd.DataFrame, y=None, **kwargs) -> TemporalDecoupler` |
| `transform` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` |
| `fit_transform` | `(X: pd.DataFrame, **kwargs) -> pd.DataFrame` |
| `get_summary` | `() -> Dict[str, Any]` |

---

## 11. 学术背景与扩展路线

### 核心文献

| 文献 | 作者 | 年份 | 期刊 | 核心方法 |
|------|------|------|------|---------|
| Determining the Number of Factors in Approximate Factor Models | Bai & Ng | 2002 | Econometrica | IC 准则 |
| Panel Data Models with Interactive Fixed Effects | Bai | 2009 | Econometrica | 交互固定效应 |
| Estimation and Inference in Large Heterogeneous Panels | Pesaran | 2006 | Econometrica | CCE 估计 |
| Estimation and Inference of Impulse Responses by Local Projections | Jordà | 2005 | AER | 脉冲响应 |
| Macroeconomic Forecasting Using Diffusion Indexes | Stock & Watson | 2002 | JBES | 扩散指数 |
| The Generalized Dynamic Factor Model | Forni et al. | 2000 | RES | 动态因子 |

### 扩展路线图

| 优先级 | 方向 | 方法 | 预期收益 |
|--------|------|------|---------|
| **P1** | 因子结构建模 | 集成 Bai-Ng IC 估计因子数 | 处理更复杂的截面相关 |
| **P1** | 交互固定效应 | 将行业/市值扩展为估计的因子载荷 | 适应时变的暴露结构 |
| **P2** | 局部投影替代 | 用 Jordà LP 替代 AR 模型 | 支持高频数据与复杂动态 |
| **P2** | 动态因子模型 | Forni et al. (2000) 广义动态因子 | 频域解耦，处理周期性 |
| **P3** | 非线性因子 | 神经网络提取非线性因子结构 | 捕捉非线性时序依赖 |
| **P3** | 混频建模 | Mariano & Murasawa (2003) 混频因子 | 支持日度/月度/季度联合 |

---

> **文档版本**: 1.0 | **生成日期**: 2026-06-30 | **对应代码版本**: v1.2.0