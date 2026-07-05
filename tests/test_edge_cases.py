# -*- coding: utf-8 -*-
"""边界条件测试：短样本、缺失值、停牌、单股票、高频。"""
import unittest
import logging
import numpy as np
import pandas as pd
from Factor_Decoupler import ARDecoupler, DualNeutralizer, CompositeDecoupler


class TestShortSample(unittest.TestCase):
    """短样本 T<30 场景。"""

    def test_t_below_min_obs_skipped(self):
        """T=15 < min_obs=20 时，batch_fit 应跳过该股票，不崩溃。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(15, 5),
            index=pd.date_range("2020-01-01", periods=15, freq="ME"),
            columns=[f"S{i}" for i in range(5)],
        )
        decoupler = ARDecoupler(min_obs=20)
        # 不应抛异常
        result = decoupler.fit_transform(data)
        # 短序列未被拟合，返回原始数据
        self.assertEqual(result.shape, data.shape)

    def test_t_22_limited_orders_warning(self):
        """T=22 且 max_order=20 时，高阶被跳过，应记录警告。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(22, 10),
            index=pd.date_range("2020-01-01", periods=22, freq="ME"),
            columns=[f"S{i}" for i in range(10)],
        )
        with self.assertLogs(level=logging.WARNING) as cm:
            decoupler = ARDecoupler(max_order=20, min_obs=20)
            decoupler.fit_transform(data)
        # 应有警告提到阶数受限
        warned = any("阶数受限" in msg or "仅支持" in msg for msg in cm.output)
        self.assertTrue(warned, f"期望阶数受限警告，实际: {cm.output}")


class TestMissingValues(unittest.TestCase):
    """缺失值场景。"""

    def test_nan_in_middle(self):
        """序列中间有 NaN 时应跳过或处理，不崩溃。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(60, 10),
            index=pd.date_range("2020-01-01", periods=60, freq="ME"),
            columns=[f"S{i}" for i in range(10)],
        )
        data.iloc[30, 0] = np.nan
        data.iloc[10:15, 3] = np.nan

        decoupler = ARDecoupler(min_obs=20)
        result = decoupler.fit_transform(data)
        self.assertEqual(result.shape, data.shape)

    def test_all_nan_column(self):
        """整列 NaN 时应跳过，返回全 NaN。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(60, 5),
            index=pd.date_range("2020-01-01", periods=60, freq="ME"),
            columns=[f"S{i}" for i in range(5)],
        )
        data["S0"] = np.nan

        decoupler = ARDecoupler()
        result = decoupler.fit_transform(data)
        self.assertTrue(result["S0"].isna().all())


class TestSuspendedTrading(unittest.TestCase):
    """停牌场景（时间序列不连续）。"""

    def test_irregular_index(self):
        """非连续日期 index 应正常处理。"""
        rng = np.random.RandomState(42)
        dates = pd.date_range("2020-01-01", periods=90, freq="ME")
        dates = dates.delete(range(30, 60))  # 删除中间30天
        data = pd.DataFrame(
            rng.randn(len(dates), 10),
            index=dates,
            columns=[f"S{i}" for i in range(10)],
        )
        decoupler = ARDecoupler()
        result = decoupler.fit_transform(data)
        self.assertEqual(result.shape, data.shape)

    def test_partial_suspension(self):
        """部分股票在部分时段停牌（NaN block）。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(120, 20),
            index=pd.date_range("2020-01-01", periods=120, freq="ME"),
            columns=[f"S{i}" for i in range(20)],
        )
        data.iloc[50:80, 5] = np.nan   # S5 在 50-80 停牌
        data.iloc[90:120, 10] = np.nan # S10 在 90-119 停牌

        decoupler = ARDecoupler()
        result = decoupler.fit_transform(data)
        self.assertEqual(result.shape, data.shape)


class TestSingleStock(unittest.TestCase):
    """单只股票场景。"""

    def test_single_column(self):
        """仅一只股票时应正常工作。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(60, 1),
            index=pd.date_range("2020-01-01", periods=60, freq="ME"),
            columns=["S0"],
        )
        decoupler = ARDecoupler()
        result = decoupler.fit_transform(data)
        self.assertEqual(result.shape, (60, 1))


class TestHighFrequency(unittest.TestCase):
    """高频数据（日度）场景。"""

    def test_daily_data(self):
        """日度数据应正常处理。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(252, 50),
            index=pd.date_range("2020-01-01", periods=252, freq="B"),
            columns=[f"S{i}" for i in range(50)],
        )
        decoupler = ARDecoupler(max_order=10)
        result = decoupler.fit_transform(data)
        self.assertEqual(result.shape, (252, 50))


if __name__ == "__main__":
    unittest.main(verbosity=2)
