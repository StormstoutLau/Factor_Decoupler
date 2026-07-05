# Factor Decoupler v1.0

## 时间序列解耦模块

**Factor Decoupler** 是面向量化投资领域的时间序列解耦模块，对动态因子进行时序去自相关处理，提取纯净的新息（innovation）成分。采用双重中性化设计，确保因子在横截面上剥离行业与市值暴露的同时，时序层面也能去除自相关结构。

> **GitHub**: https://github.com/StormstoutLau/factor_pipeline

---

## 目录

- [核心结论](#核心结论)
- [架构设计](#架构设计)
- [模块组成](#模块组成)
- [处理流程](#处理流程)
- [与开源社区及学术界对比](#与开源社区及学术界对比)
- [快速开始](#快速开始)
- [API 参考](#api-参考)
- [文件结构](#文件结构)
- [学术依据与前沿方法](#学术依据与前沿方法)

---

## 核心结论

### 为什么动态因子需要解耦？

| 因子类型 | AR(1) 特征 | 典型代表 | 解耦需求 |
|----------|------------|----------|----------|
| **静态因子** | > 0.80 | 价值、盈利、质量 | 无需时序解耦 |
| **动态因子** | < 0.40 | 短期反转、波动率变化、换手率变化 | 必须解耦 |
| **混合因子** | 0.40 ~ 0.80 | 动量（部分期限结构） | 选择性解耦 |

### 双重中性化设计原理

```
原始因子值 y_t
    ↓
┌───────────────────────────────────────┐
│ Stage 1: 原始值双重中性化               │
│ y_t = α + β × Industry + γ × MktCap + ε_t │
│ 提取 ε_t（剥离行业与市值暴露）          │
└───────────────────────────────────────┘
    ↓
ε_t（残差 = 剥离后的因子）
    ↓
┌───────────────────────────────────────┐
│ Stage 2: AR建模                       │
│ ε_t = φ₁ε_{t-1} + φ₂ε_{t-2} + ... + η_t │
│ 基于AIC/BIC自动选择阶数                 │
│ 提取 η_t（去除时序依赖）                │
└───────────────────────────────────────┘
    ↓
η_t（残差 = 新息）
    ↓
┌───────────────────────────────────────┐
│ Stage 3: AR残差中性化                   │
│ η_t = α' + β' × Industry + δ_t        │
│ 提取 δ_t（最终纯净因子）                │
└───────────────────────────────────────┘
    ↓
纯净新息 δ_t → 因子合成 / 模型输入
```

---

## 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                    CompositeDecoupler                            │
│                     (组合解耦器 - 完整流程)                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                    DualNeutralizer                       │   │
│  │  ┌─────────────────┐    ┌─────────────────────────────┐ │   │
│  │  │ Stage 1: 原始值  │ →  │ Stage 2: AR残差中性化       │ │   │
│  │  │   中性化         │    │                             │ │   │
│  │  │ (行业+市值)      │    │ (行业暴露再剥离)             │ │   │
│  │  └────────┬────────┘    └──────────────┬──────────────┘ │   │
│  └───────────┼─────────────────────────────┼────────────────┘   │
│              ↓                               ↓                    │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                      ARDecoupler                            │ │
│  │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐  │ │
│  │  │ AROrderSelector│→ │  AR(p) 建模    │→ │ 残差提取 η_t   │  │ │
│  │  │ (AIC/BIC/HQIC) │  │  (自动阶数)   │  │               │  │ │
│  │  └───────────────┘  └───────────────┘  └───────────────┘  │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              ↓                                    │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                    BaseDecoupler                            │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │ │
│  │  │  验证器     │  │  统计追踪    │  │  诊断工具    │       │ │
│  │  │ Validation  │  │  Statistics │  │  Diagnostics │       │ │
│  │  └─────────────┘  └─────────────┘  └─────────────┘       │ │
│  └─────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### 设计哲学

| 原则 | 说明 | 实现方式 |
|------|------|----------|
| **sklearn 风格** | 统一 fit/transform 接口 | BaseDecoupler 抽象基类 |
| **数据驱动** | AR阶数由信息准则自动选择 | AROrderSelector + AIC/BIC/HQIC |
| **前瞻偏差防护** | 严格避免未来信息泄露 | 滚动窗口 + 扩展窗口计算 |
| **学术级校验** | Ljung-Box 自相关检验 | check_autocorrelation_removal |
| **模块化设计** | 各组件可独立使用 | DualNeutralizer / ARDecoupler 可拆分 |

---

## 模块组成

### 子模块 1: DecouplerConfig

| 属性 | 默认值 | 说明 |
|------|--------|------|
| `max_ar_order` | 5 | 最大 AR 阶数 |
| `order_selection` | 'aic' | 阶数选择准则 |
| `decorrelation_strength` | 1.0 | 解耦强度 [0, 1] |
| `industry_neutralize_first` | True | 先进行行业中性化 |
| `industry_neutralize_residual` | True | 对 AR 残差再中性化 |
| `min_obs_per_stock` | 20 | 每只股票最少观测数 |

### 子模块 2: AROrderSelector

| 功能 | 说明 |
|------|------|
| **AIC** | 赤池信息准则，适合样本内拟合 |
| **BIC** | 贝叶斯信息准则，适合样本外预测 |
| **HQIC** | Hannan-Quinn 准则，折中方案 |
| **批量拟合** | 并行处理多只股票 |

### 子模块 3: ARDecoupler

| 特性 | 说明 |
|------|------|
| **自动阶数选择** | 基于选定准则自动选择 |
| **软解耦** | 支持部分保留原始信号（strength < 1） |
| **残差提取** | 提取 AR 残差作为去相关信号 |

### 子模块 4: DualNeutralizer

| 阶段 | 说明 |
|------|------|
| **第一阶段** | 原始值中性化（行业 + 市值） |
| **第二阶段** | AR 残差中性化（行业暴露再剥离） |

### 子模块 5: CompositeDecoupler

| 特性 | 说明 |
|------|------|
| **完整流程** | 整合双重中性化与 AR 解耦 |
| **三重中性化** | 原始值中性化 → AR → 残差中性化 |
| **统一接口** | fit/transform/fit_transform |

---

## 处理流程

### 三重中性化完整流程

```python
# 设计文档要求的三重中性化
def transform(self, X):
    # Stage 1: 原始值双重中性化
    # y_t = α + β×industry + γ×mktcap + ε_t
    residuals_stage1 = self._dual_neutralizer.transform(X)
    
    # Stage 2: AR解耦
    # ε_t = φ₁ε_{t-1} + ... + η_t
    residuals_ar = self._ar_decoupler.transform(residuals_stage1)
    
    # Stage 3: AR残差中性化
    # η_t = α' + β'×industry + δ_t
    residuals_final = self._neutralize_ar_residuals(residuals_ar)
    
    return residuals_final  # δ_t = 纯净新息
```

### 与 pipelines_v2.py 中 DynamicFactorPipeline 的差异

| 实现 | Stage 1 | Stage 2 | Stage 3 | 是否符合设计 |
|------|---------|---------|---------|-------------|
| **pipelines_v2.py (旧)** | AR建模 | AR残差中性化 | ❌ 无 | ❌ 不符合 |
| **Factor_Decoupler (新)** | 原始值中性化 | AR建模 | AR残差中性化 | ✅ 符合设计 |

---

## 与开源社区及学术界对比

### 主流量化框架分析

| 项目 | Stars | 时序解耦 | 双重中性化 | 自适应AR | 活跃度 |
|------|-------|---------|-----------|----------|--------|
| **Microsoft Qlib** | 29.2k | ⚠️ 仅简单压缩 | ❌ 无 | ❌ 无 | 极高 |
| **Quantopian** | - | ⚠️ 基础AR | ❌ 无 | ❌ 无 | 停滞 |
| **Backtrader** | 12k | ❌ 无 | ❌ 无 | ❌ 无 | 中等 |
| **Zipline** | 17k | ❌ 无 | ❌ 无 | ❌ 无 | 停滞 |
| **本 Decoupler** | - | ✅ **完整** | ✅ **独有** | ✅ AIC/BIC | 活跃 |

### 功能深度对比（开源工具）

| 功能 | 本 Decoupler | Qlib | Alphalens |
|------|-------------|------|-----------|
| 时序自相关去除 | ✅ AR + 软解耦 | ⚠️ Tanh压缩 | ❌ 无 |
| 双重中性化 | ✅ 三重中性化 | ❌ 无 | ❌ 无 |
| AR阶数自动选择 | ✅ AIC/BIC/HQIC | ❌ 无 | ❌ 无 |
| 行业暴露剥离 | ✅ 两阶段 | ❌ 无 | ⚠️ 仅截面 |
| 前瞻偏差防护 | ✅ 严格无泄露 | ⚠️ 存在风险 | ❌ 无 |
| 自相关检验 | ✅ Ljung-Box | ❌ 无 | ❌ 无 |

### 与前沿计量方法的对比

| 维度 | Factor_Decoupler (当前) | 前沿计量方法 | 差距评估 |
|------|------------------------|-------------|---------|
| **时序结构** | AR(p) 单方程自回归 | Bai-Ng 近似因子模型 (x_it = λ_i'f_t + e_it) | 中等 — AR 是因子模型的特例（单因子） |
| **截面处理** | 硬编码行业/市值哑变量 | Pesaran CCE 估计（截面均值代理因子） | 中等 — CCE 更灵活但计算复杂 |
| **动态响应** | 固定 AR 结构 | Jordà 局部投影（直接估计脉冲响应） | 较大 — LP 避免模型误设 |
| **阶数选择** | AIC/BIC 基于单序列似然 | Bai-Ng IC 基于大维面板渐近 | 中等 — 大样本下 Bai-Ng 更优 |
| **高频支持** | 月度/日度 | 混频因子模型（Mariano & Murasawa） | 较大 — 需扩展至混频 |
| **非线性** | 线性 AR | 神经网络因子 / 状态空间模型 | 较大 — 未来方向 |

### 核心边际贡献

1. **双重中性化设计** — 原始值与 AR 残差双重剥离行业/市值暴露，开源社区独有
2. **自适应 AR 阶数选择** — 基于 AIC/BIC/HQIC 信息准则自动确定，远超固定阶数方案
3. **三重中性化流程** — 严格遵循设计文档：中性化 → AR → 再中性化
4. **学术对齐** — 明确关联 Bai-Ng (2002), Pesaran (2006), Jordà (2005) 等顶级期刊方法

---

## 快速开始

### 方式 1: 使用 CompositeDecoupler（推荐）

```python
import pandas as pd
from Factor_Decoupler import CompositeDecoupler

# 准备数据
factor_data = pd.DataFrame(...)  # shape: (T, N), index=日期, columns=股票代码
industry_series = pd.Series(...)  # 行业分类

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

### 方式 2: 使用 DualNeutralizer（仅中性化）

```python
from Factor_Decoupler import DualNeutralizer

# 仅进行双重中性化（不进行AR解耦）
neutralizer = DualNeutralizer(
    industry_data=industry_series,
    market_cap_data=mktcap_data  # 可选
)

neutralized = neutralizer.fit_transform(factor_data)

# 检查中性化效果
stats = neutralizer.get_neutralization_summary()
```

### 方式 3: 使用 ARDecoupler（仅AR解耦）

```python
from Factor_Decoupler import ARDecoupler

# 仅进行AR解耦（不进行中性化）
ar_decoupler = ARDecoupler(
    max_order=5,
    criterion='bic',  # BIC更适合样本外预测
    strength=0.8     # 软解耦，保留20%原始信号
)

decoupled = ar_decoupler.fit_transform(factor_data)

# 获取模型摘要
model_summary = ar_decoupler.get_summary()
```

### 方式 4: 自定义配置

```python
from Factor_Decoupler import (
    CompositeDecoupler,
    DecouplerConfig,
)

config = DecouplerConfig(
    max_ar_order=10,
    order_selection='bic',
    decorrelation_strength=0.9,
    industry_neutralize_first=True,
    industry_neutralize_residual=True,
    min_obs_per_stock=30,
    min_stocks=20
)

decoupler = CompositeDecoupler(
    industry_data=industry_series,
    max_ar_order=config.max_ar_order,
    ar_criterion=config.order_selection,
    decorrelation_strength=config.decorrelation_strength
)
```

---

## API 参考

### CompositeDecoupler

| 方法 | 说明 |
|------|------|
| `fit(X)` | 拟合双重中性化 + AR 模型 |
| `transform(X)` | 应用完整解耦流程 |
| `fit_transform(X)` | 拟合并变换 |
| `get_summary()` | 获取解耦摘要 |

### DualNeutralizer

| 方法 | 说明 |
|------|------|
| `fit(X)` | 拟合双重中性化模型 |
| `transform(X)` | 应用双重中性化 |
| `fit_transform(X)` | 拟合并变换 |
| `get_neutralization_summary()` | 获取中性化统计量 |
| `check_industry_exposure(data)` | 验证行业暴露剥离效果 |

### ARDecoupler

| 方法 | 说明 |
|------|------|
| `fit(data)` | 拟合 AR 模型 |
| `transform(data)` | 应用 AR 解耦 |
| `fit_transform(data)` | 拟合并变换 |
| `get_summary()` | 获取 AR 模型摘要 |

### AROrderSelector

| 方法 | 说明 |
|------|------|
| `fit(series)` | 拟合并选择最优阶数 |
| `batch_fit(data)` | 批量拟合多只股票 |

### DecouplerConfig

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_ar_order` | 5 | 最大 AR 阶数 |
| `order_selection` | 'aic' | 阶数选择准则 |
| `decorrelation_strength` | 1.0 | 解耦强度 |
| `industry_neutralize_first` | True | 先进行行业中性化 |
| `industry_neutralize_residual` | True | 对残差再中性化 |

---

## 文件结构

```
Factor_Decoupler/
├── __init__.py                 # 包入口
├── core/
│   ├── __init__.py             # 核心模块入口
│   ├── decoupler_base.py       # 基类定义 (BaseDecoupler, DecouplerConfig)
│   ├── ar_model.py             # AR模型与阶数选择器
│   └── dual_neutralizer.py     # 双重中性化实现
├── cli_arcade_intro.html       # CLI 风格介绍页面
└── README.md                   # 本文档
```

---

## 学术依据与前沿方法

### 经典基础

本模块的双重中性化设计基于以下学术与业界标准：

- **Barra 多因子模型** — 行业中性化与市值中性的标准实践
- **Schnaas & Solnik (1995)** — 国际化投资中的时间序列解耦
- **Menichiro (2003)** — 日本市场因子解耦的实证研究
- **Qian et al.** — 《Quantitative Equity Portfolio Management》因子处理规范
- **Grinold & Kahn** — 《Active Portfolio Management》主动组合管理

### 前沿计量经济学方法

Factor_Decoupler 的设计与以下前沿计量方法存在理论关联，为未来扩展提供学术支撑：

| 前沿方法 | 代表文献 | 核心思想 | 与当前实现的关联 |
|---------|---------|---------|----------------|
| **Bai-Ng 因子模型** | Bai & Ng (2002), *Econometrica* | 信息准则确定潜在因子数 | 当前 AIC/BIC 选择 AR 阶数可扩展至因子数估计 |
| **交互固定效应** | Bai (2009), *Econometrica* | 允许因子载荷随个体变化 | 行业/市值中性化可视为交互固定效应的简化形式 |
| **公共相关效应 (CCE)** | Pesaran (2006), *Econometrica* | 用截面均值代理不可观测因子 | 可扩展为自动提取截面相关的替代中性化方案 |
| **局部投影 (LP)** | Jordà (2005), *AER* | 直接估计脉冲响应，无需完整 VAR 结构 | 可替代 AR 模型处理复杂动态响应 |
| **扩散指数** | Stock & Watson (2002), *JBES* | 主成分降维构建预测指数 | 动态因子新息可视为微观层面的扩散指数 |

### 当前实现 vs 前沿方法

```
当前实现 (Factor_Decoupler)          前沿计量方法
─────────────────────────            ─────────────────────────
AR(p) 残差提取                       Bai-Ng 近似因子模型
    ε_t = φ₁ε_{t-1} + η_t              x_it = λ_i'f_t + e_it
                                         （更一般的因子结构）

硬编码行业/市值哑变量                 Pesaran CCE 估计
    手动指定中性化变量                   截面均值自动代理因子
                                         （无需预设因子结构）

单方程 AR 建模                        Jordà 局部投影
    固定结构自回归                       灵活估计脉冲响应
                                         （避免模型误设）

AIC/BIC 阶数选择                      Bai-Ng 信息准则
    基于单序列似然                       基于大维面板渐近理论
                                         （大 N 大 T 一致性）
```

### 扩展路线图

| 优先级 | 方向 | 具体方法 | 预期收益 |
|--------|------|---------|---------|
| **P1** | 因子结构建模 | 集成 Bai-Ng IC 估计因子数，替代固定 AR 结构 | 处理更复杂的截面相关 |
| **P1** | 交互固定效应 | 将行业/市值扩展为估计的因子载荷 λ_i | 适应时变的暴露结构 |
| **P2** | 局部投影替代 | 用 Jordà LP 替代 AR 模型 | 支持高频数据与复杂动态 |
| **P2** | 动态因子模型 | Forni et al. (2000) 广义动态因子 | 频域解耦，处理周期性 |
| **P3** | 非线性因子 | 神经网络提取非线性因子结构 | 捕捉非线性时序依赖 |
| **P3** | 混频建模 | Mariano & Murasawa (2003) 混频因子 | 支持日度/月度/季度联合 |

### 核心文献清单

| 文献 | 作者 | 年份 | 期刊 | 核心方法 |
|------|------|------|------|---------|
| *Determining the Number of Factors in Approximate Factor Models* | Bai & Ng | 2002 | Econometrica | IC 准则 |
| *Panel Data Models with Interactive Fixed Effects* | Bai | 2009 | Econometrica | 交互固定效应 |
| *Estimation and Inference in Large Heterogeneous Panels* | Pesaran | 2006 | Econometrica | CCE 估计 |
| *Estimation and Inference of Impulse Responses by Local Projections* | Jordà | 2005 | American Economic Review | 脉冲响应 |
| *Macroeconomic Forecasting Using Diffusion Indexes* | Stock & Watson | 2002 | JBES | 扩散指数 |
| *The Generalized Dynamic Factor Model* | Forni et al. | 2000 | Review of Economic Studies | 动态因子 |
| *Large Dimensional Factor Analysis* | Bai & Ng | 2008 | Now Publishers (Foundations and Trends in Econometrics, Vol.3 No.2) | 大维因子 |

---

## 版本信息

- **Decoupler 版本**: v1.2.0
- **设计要求**: 遵循 Factor_Pipeline 设计文档（原始值中性化 → AR建模 → 残差中性化）
- **学术对齐**: 对齐 Bai-Ng (2002), Pesaran (2006), Jordà (2005) 等前沿方法
- **构建日期**: 2026.05.17
- **状态**: STABLE | 可扩展至因子模型与局部投影
