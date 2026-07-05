# Factor Decoupler v1.2.0

## Time-Series Decoupling for Quantitative Factor Research

**Factor Decoupler** is a time-series decoupling module for quantitative investment. It removes autocorrelation from dynamic factors to extract pure innovation components. A **dual neutralization design** ensures factors are stripped of industry and market-cap exposure cross-sectionally, while autocorrelation structure is removed temporally.

> **GitHub**: https://github.com/StormstoutLau/factor_pipeline  
> **License**: MIT  
> **Python**: >=3.9

---

## Table of Contents

- [Why Dynamic Factors Need Decoupling](#why-dynamic-factors-need-decoupling)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [API Reference](#api-reference)
- [Module Overview](#module-overview)
- [Processing Pipeline](#processing-pipeline)
- [Comparison with Open-Source Tools](#comparison-with-open-source-tools)
- [Testing](#testing)
- [Performance & Parallelism](#performance--parallelism)
- [Academic Foundation](#academic-foundation)
- [Roadmap](#roadmap)

---

## Why Dynamic Factors Need Decoupling

| Factor Type | AR(1) Coefficient | Typical Examples | Decoupling Need |
|-------------|-------------------|------------------|-----------------|
| **Static** | > 0.80 | Value, Profitability, Quality | Not required |
| **Dynamic** | < 0.40 | Short-term reversal, Volatility change, Turnover change | **Required** |
| **Hybrid** | 0.40 ~ 0.80 | Momentum (partial term structure) | Selective |

### Dual Neutralization Principle

```
Raw factor value y_t
    ↓
┌───────────────────────────────────────────────────┐
│ Stage 1: Raw-value neutralization                  │
│ y_t = α + β × Industry + γ × MktCap + ε_t          │
│ Extract ε_t (strips industry & market-cap exposure)│
└───────────────────────────────────────────────────┘
    ↓
ε_t (residual = exposure-stripped factor)
    ↓
┌───────────────────────────────────────────────────┐
│ Stage 2: AR modeling                               │
│ ε_t = φ₁ε_{t-1} + φ₂ε_{t-2} + ... + η_t           │
│ Order selected via AIC/BIC/HQIC                    │
│ Extract η_t (removes temporal dependence)          │
└───────────────────────────────────────────────────┘
    ↓
η_t (residual = innovation)
    ↓
┌───────────────────────────────────────────────────┐
│ Stage 3: AR-residual neutralization                │
│ η_t = α' + β' × Industry + δ_t                     │
│ Extract δ_t (final pure factor)                    │
└───────────────────────────────────────────────────┘
    ↓
Pure innovation δ_t → factor synthesis / model input
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    CompositeDecoupler                            │
│                 (Full pipeline: 3-stage neutralization)          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │                    DualNeutralizer                       │    │
│  │  ┌──────────────────┐    ┌──────────────────────────┐   │    │
│  │  │ Stage 1: Raw-value│ →  │ Stage 3: AR-residual     │   │    │
│  │  │ neutralization    │    │ neutralization           │   │    │
│  │  │ (industry+mktcap) │    │ (re-strip exposure)      │   │    │
│  │  └────────┬─────────┘    └─────────────┬────────────┘   │    │
│  └───────────┼────────────────────────────┼────────────────┘    │
│              ↓                              ↓                     │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                      ARDecoupler                          │   │
│  │  ┌────────────────┐  ┌──────────────┐  ┌──────────────┐ │   │
│  │  │ AROrderSelector│→ │  AR(p) model │→ │ Extract η_t  │ │   │
│  │  │ (AIC/BIC/HQIC) │  │ (auto order) │  │              │ │   │
│  │  └────────────────┘  └──────────────┘  └──────────────┘ │   │
│  └──────────────────────────────────────────────────────────┘   │
│                              ↓                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    BaseDecoupler                          │   │
│  │  ┌───────────┐  ┌─────────────┐  ┌─────────────────┐   │   │
│  │  │ Validator │  │ Statistics  │  │ Diagnostics     │   │   │
│  │  │           │  │ Tracker     │  │ (Ljung-Box)     │   │   │
│  │  └───────────┘  └─────────────┘  └─────────────────┘   │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Design Principles

| Principle | Description | Implementation |
|-----------|-------------|----------------|
| **sklearn-style API** | Unified fit/transform/fit_transform | BaseDecoupler ABC |
| **Data-driven** | AR order auto-selected via information criteria | AROrderSelector + AIC/BIC/HQIC |
| **Look-ahead bias prevention** | No future information leakage | History-only computation |
| **Academic-grade validation** | Ljung-Box autocorrelation test | `check_autocorrelation_removal()` |
| **Modular design** | Components usable independently | DualNeutralizer / ARDecoupler separable |

---

## Installation

```bash
pip install -e .

# Or install dependencies manually:
pip install numpy>=1.21 pandas>=1.3 scipy>=1.7

# Optional: for HP filter and Ljung-Box test
pip install statsmodels>=0.13
```

---

## Quick Start

### Option 1: CompositeDecoupler (Recommended — Full Pipeline)

```python
import pandas as pd
from Factor_Decoupler import CompositeDecoupler

# Prepare data
factor_data = pd.DataFrame(...)      # shape: (T, N), index=DatetimeIndex, columns=tickers
industry_series = pd.Series(...)     # industry classification, index=tickers

# Create decoupler
decoupler = CompositeDecoupler(
    industry_data=industry_series,
    max_ar_order=5,
    ar_criterion='aic',
    decorrelation_strength=1.0
)

# Fit and transform
decoupled = decoupler.fit_transform(factor_data)

# Get summary
summary = decoupler.get_summary()
```

### Option 2: TemporalDecoupler (Auto Method Selection)

```python
from Factor_Decoupler import TemporalDecoupler

# Automatically selects AR / difference / HP-filter / none
decoupler = TemporalDecoupler(method='auto', verbose=True)
result = decoupler.fit_transform(factor_data)

# Check which method was selected
print(decoupler.get_summary())
```

### Option 3: Convenience Functions

```python
from Factor_Decoupler import decouple_ar, decouple_difference, decouple_hp, decouple_auto

# AR decoupling
result = decouple_ar(factor_data, max_order=5)

# First-order differencing
result = decouple_difference(factor_data)

# HP filter
result = decouple_hp(factor_data, hp_lambda=1600)

# Auto-select best method
result = decouple_auto(factor_data)
```

### Option 4: Optimized Pipeline (Parallel Processing)

```python
from Factor_Decoupler import OptimizedCompositeDecoupler

# Enable parallel processing for large panels
decoupler = OptimizedCompositeDecoupler(
    industry_data=industry_series,
    parallel=True,
    parallel_threshold=50,    # trigger parallel when N >= 50
    max_workers=4,
)

result = decoupler.fit_transform(factor_data)
```

### Option 5: Components Individually

```python
from Factor_Decoupler import DualNeutralizer, ARDecoupler

# Neutralization only
neutralizer = DualNeutralizer(industry_data=industry_series)
neutralized = neutralizer.fit_transform(factor_data)

# AR decoupling only (soft decoupling: keep 20% original signal)
ar_decoupler = ARDecoupler(max_order=5, criterion='bic', strength=0.8)
decoupled = ar_decoupler.fit_transform(factor_data)
```

---

## API Reference

### CompositeDecoupler

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit dual neutralization + AR model |
| `transform(X)` | Apply full 3-stage decoupling pipeline |
| `fit_transform(X)` | Fit and transform |
| `get_summary()` | Return AR model summary + neutralization stats |

### DualNeutralizer

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit dual neutralization model |
| `transform(X)` | Apply dual neutralization |
| `fit_transform(X)` | Fit and transform |
| `get_neutralization_summary()` | Return neutralization statistics |
| `check_industry_exposure(data)` | Verify industry exposure removal |

### ARDecoupler

| Method | Description |
|--------|-------------|
| `fit(data)` | Fit AR models for all stocks |
| `transform(data)` | Apply AR decoupling |
| `fit_transform(data)` | Fit and transform |
| `get_summary()` | Return AR order, coefficients, AIC/BIC |
| `get_residual_stats()` | Return residual mean/std/skew/kurtosis |

### AROrderSelector

| Method | Description |
|--------|-------------|
| `fit(series)` | Fit and select optimal order |
| `batch_fit(data)` | Batch fit multiple stocks |

### TemporalDecoupler

| Method | Description |
|--------|-------------|
| `fit(X)` | Determine decoupling method, initialize components |
| `transform(X)` | Apply selected method |
| `fit_transform(X)` | Fit and transform |
| `get_summary()` | Return AR1 median, selected method, order distribution |

### Optimized Series (Parallel)

| Class | Key Parameters |
|-------|----------------|
| `OptimizedDualNeutralizer` | `parallel`, `method='qr'` |
| `OptimizedARDecoupler` | `parallel`, `parallel_threshold=100`, `max_workers`, `chunksize` |
| `OptimizedCompositeDecoupler` | `parallel`, `parallel_threshold`, `max_workers` |

### DecouplerConfig

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_ar_order` | 5 | Maximum AR order |
| `min_ar_order` | 1 | Minimum AR order |
| `order_selection` | `'aic'` | Criterion: `'aic'`, `'bic'`, `'hqic'` |
| `decorrelation_strength` | 1.0 | Decoupling strength [0, 1] |
| `industry_neutralize_first` | True | Neutralize before AR modeling |
| `industry_neutralize_residual` | True | Neutralize AR residuals |
| `min_obs_per_stock` | 20 | Minimum observations per stock |

---

## Module Overview

### Core Modules

| File | Classes | Description |
|------|---------|-------------|
| `core/decoupler_base.py` | `BaseDecoupler`, `DecouplerConfig` | Abstract base class + configuration |
| `core/ar_model.py` | `ARModelResult`, `AROrderSelector`, `ARDecoupler` | AR modeling with auto order selection |
| `core/dual_neutralizer.py` | `DualNeutralizer`, `CompositeDecoupler` | Dual neutralization + 3-stage pipeline |
| `core/unified_decoupler.py` | `TemporalDecoupler` + 4 convenience functions | Unified decoupler with auto method selection |
| `core/optimized.py` | `OptimizedDualNeutralizer`, `OptimizedARDecoupler`, `OptimizedCompositeDecoupler` | QR-accelerated + parallel implementations |

### File Structure

```
Factor_Decoupler/
├── pyproject.toml                  # Package metadata
├── README.md                       # This file
├── __init__.py                     # Package entry, exports all public API
│
├── core/
│   ├── __init__.py
│   ├── decoupler_base.py           # BaseDecoupler (ABC) + DecouplerConfig
│   ├── ar_model.py                 # ARModelResult, AROrderSelector, ARDecoupler
│   ├── dual_neutralizer.py         # DualNeutralizer, CompositeDecoupler
│   ├── unified_decoupler.py        # TemporalDecoupler + convenience functions
│   └── optimized.py                # Optimized* series (QR + parallel)
│
├── tests/
│   ├── test_decoupler_simple.py    # Quick integration test
│   ├── test_decoupler_full.py      # Full unit test suite (15 tests)
│   ├── test_unified_decoupler.py   # TemporalDecoupler tests
│   ├── test_edge_cases.py          # Edge cases: short sample, NaN, suspension
│   ├── test_statistical_checks.py  # Ljung-Box, residual properties, IC
│   └── test_optimized_parallel.py  # Parallel consistency tests
│
└── benchmarks/
    ├── performance_benchmark.py     # Multi-scale performance benchmark
    └── performance_comparison.py    # Original vs Optimized comparison
```

---

## Processing Pipeline

### Three-Stage Neutralization

```python
# The CompositeDecoupler implements the full design:
def transform(self, X):
    # Stage 1: Raw-value dual neutralization
    # y_t = α + β×industry + γ×mktcap + ε_t
    residuals_stage1 = self._dual_neutralizer.transform(X)

    # Stage 2: AR decoupling
    # ε_t = φ₁ε_{t-1} + ... + η_t
    residuals_ar = self._ar_decoupler.transform(residuals_stage1)

    # Stage 3: AR-residual neutralization
    # η_t = α' + β'×industry + δ_t
    residuals_final = self._neutralize_ar_residuals(residuals_ar)

    return residuals_final  # δ_t = pure innovation
```

### Data Format Convention

| Input | Type | Shape | Notes |
|-------|------|-------|-------|
| Factor panel | `pd.DataFrame` | (T, N) | index=DatetimeIndex, columns=tickers |
| Industry data | `pd.Series` | (N,) | index=tickers, values=industry labels |
| Market cap | `pd.DataFrame` | (T, N) | index=DatetimeIndex, columns=tickers |

---

## Comparison with Open-Source Tools

### Feature Comparison

| Feature | Factor Decoupler | Microsoft Qlib | Alphalens | Zipline |
|---------|-----------------|----------------|-----------|---------|
| Time-series autocorrelation removal | **AR + soft decoupling** | Tanh compression | None | None |
| Dual neutralization | **3-stage** | None | None | None |
| Auto AR order selection | **AIC/BIC/HQIC** | None | None | None |
| Industry exposure stripping | **Two-stage** | None | Cross-sectional only | None |
| Look-ahead bias prevention | **Strict** | Risk exists | None | None |
| Autocorrelation test | **Ljung-Box** | None | None | None |

### Key Marginal Contributions

1. **Dual neutralization design** — Raw values and AR residuals are both stripped of industry/market-cap exposure. Unique among open-source tools.
2. **Adaptive AR order selection** — AIC/BIC/HQIC automatically determine optimal order, far superior to fixed-order approaches.
3. **Three-stage neutralization pipeline** — Strictly follows the design: neutralize → AR → re-neutralize.
4. **Academic alignment** — Explicitly connects to Bai-Ng (2002), Pesaran (2006), Jordà (2005) methods.

---

## Testing

### Test Suite (44 tests total)

| Test File | Tests | Coverage |
|-----------|-------|----------|
| `test_decoupler_full.py` | 15 | AR selection, AR decoupling, neutralization, composite, academic properties |
| `test_edge_cases.py` | 8 | Short sample (T<30), NaN, suspended trading, single stock, daily frequency |
| `test_statistical_checks.py` | 10 | Ljung-Box direct test, residual whiteness, IC monotonicity |
| `test_optimized_parallel.py` | 9 | Parallel config, serial-vs-parallel consistency |
| `test_unified_decoupler.py` | 2 | All decoupling methods, method comparison |

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_edge_cases.py -v

# Run benchmarks
python benchmarks/performance_benchmark.py
python benchmarks/performance_comparison.py
```

### Edge Case Coverage

| Scenario | Test | Behavior |
|----------|------|----------|
| T < min_obs (20) | `test_t_below_min_obs_skipped` | Stock skipped, returns original |
| T = 22, max_order = 20 | `test_t_22_limited_orders_warning` | Warning logged, reduced orders |
| NaN in middle | `test_nan_in_middle` | Processed, no crash |
| All-NaN column | `test_all_nan_column` | Skipped, returns NaN |
| Irregular index (suspension) | `test_irregular_index` | Handled correctly |
| Partial suspension (NaN block) | `test_partial_suspension` | Handled correctly |
| Single stock | `test_single_column` | Works normally |
| Daily frequency | `test_daily_data` | Works with max_order=10 |

---

## Performance & Parallelism

### Optimized Implementation

The `Optimized*` series provides performance improvements:

| Optimization | Description |
|-------------|-------------|
| **QR decomposition** | Faster OLS than `lstsq` (~2-3x speedup) |
| **Industry dummy caching** | Avoids rebuilding on each `transform()` |
| **Pre-allocated arrays** | Eliminates per-element allocation |
| **Vectorized lag matrix** | Sliding window construction |
| **Parallel batch fit** | `ThreadPoolExecutor` for multi-stock fitting |
| **Parallel neutralization** | Per-date cross-sectional parallel processing |

### Parallel Usage

```python
from Factor_Decoupler import OptimizedARDecoupler

# Enable parallel for large N
decoupler = OptimizedARDecoupler(
    parallel=True,
    parallel_threshold=100,   # trigger when N >= 100
    max_workers=4,            # number of threads
    chunksize=10,             # batch size
)
```

**Note**: Uses `ThreadPoolExecutor` (not `ProcessPoolExecutor`) because:
- No serialization overhead
- NumPy releases GIL during linear algebra operations
- Works reliably on Windows

### Benchmark Scales

| Scale | Periods × Stocks | Use Case |
|-------|------------------|----------|
| Small | 60 × 50 | Quick testing |
| Medium | 120 × 100 | Monthly factor research |
| Large | 240 × 200 | Weekly factor research |
| X-Large | 360 × 500 | Daily factor research |

---

## Academic Foundation

### Core Literature

| Paper | Authors | Year | Journal | Key Method |
|-------|---------|------|---------|------------|
| *Determining the Number of Factors in Approximate Factor Models* | Bai & Ng | 2002 | Econometrica | IC criteria |
| *Panel Data Models with Interactive Fixed Effects* | Bai | 2009 | Econometrica | Interactive FE |
| *Estimation and Inference in Large Heterogeneous Panels* | Pesaran | 2006 | Econometrica | CCE estimator |
| *Estimation and Inference of Impulse Responses by Local Projections* | Jordà | 2005 | AER | Impulse responses |
| *Macroeconomic Forecasting Using Diffusion Indexes* | Stock & Watson | 2002 | JBES | Diffusion indexes |
| *The Generalized Dynamic Factor Model* | Forni et al. | 2000 | RES | Dynamic factors |

### Current Implementation vs Frontier Methods

```
Current (Factor_Decoupler)       Frontier Econometrics
─────────────────────────        ─────────────────────────
AR(p) residual extraction        Bai-Ng approximate factor model
  ε_t = φ₁ε_{t-1} + η_t           x_it = λ_i'f_t + e_it
                                    (more general factor structure)

Hardcoded industry/mktcap        Pesaran CCE estimator
  manual neutralization vars       cross-sectional mean proxies factors
                                    (no preset factor structure)

Single-equation AR               Jordà local projections
  fixed autoregressive structure   flexible impulse response estimation
                                    (avoids model misspecification)

AIC/BIC order selection           Bai-Ng information criteria
  single-series likelihood         large-panel asymptotic theory
                                    (consistency for large N, T)
```

---

## Roadmap

| Priority | Direction | Method | Expected Benefit |
|----------|-----------|--------|------------------|
| **P1** | Factor structure modeling | Bai-Ng IC for factor number | Handle complex cross-sectional dependence |
| **P1** | Interactive fixed effects | Estimate factor loadings λ_i | Adapt to time-varying exposures |
| **P2** | Local projections | Jordà LP replacing AR | Support high-frequency & complex dynamics |
| **P2** | Dynamic factor model | Forni et al. (2000) generalized dynamic factor | Frequency-domain decoupling |
| **P3** | Nonlinear factors | Neural network factor extraction | Capture nonlinear temporal dependence |
| **P3** | Mixed-frequency modeling | Mariano & Murasawa (2003) | Support daily/monthly/quarterly jointly |

---

## Version Info

- **Version**: v1.2.0
- **Status**: STABLE
- **Build Date**: 2026.05.17
- **Python**: >=3.9
- **Dependencies**: numpy>=1.21, pandas>=1.3, scipy>=1.7
- **Optional**: statsmodels>=0.13 (HP filter, Ljung-Box test)

## Citation

```bibtex
@software{factor_decoupler,
  title  = {Factor Decoupler: Time-Series Decoupling for Quantitative Factor Research},
  author = {Scott Liu},
  year   = {2026},
  version= {1.2.0},
  url    = {https://github.com/StormstoutLau/factor_pipeline}
}
```
