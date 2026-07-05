# -*- coding: utf-8 -*-
"""统计检验直接测试：Ljung-Box、残差白噪声性质、信息准则单调性。"""
import unittest
import numpy as np
import pandas as pd
from Factor_Decoupler import ARDecoupler, BaseDecoupler, AROrderSelector


class _MinimalDecoupler(BaseDecoupler):
    """最小可实例化的 BaseDecoupler 子类，用于测试继承方法。"""
    def fit(self, X, **kwargs):
        return self
    def transform(self, X, **kwargs):
        return X


class TestLjungBoxDirect(unittest.TestCase):
    """直接测试 check_autocorrelation_removal 方法。"""

    def setUp(self):
        self.checker = _MinimalDecoupler()

    def _generate_ar1(self, n, phi, seed=42):
        """生成 AR(1) 序列。"""
        rng = np.random.RandomState(seed)
        ar1 = np.zeros(n)
        for t in range(1, n):
            ar1[t] = phi * ar1[t - 1] + rng.randn()
        return ar1

    def test_ar1_residual_passes_ljung_box(self):
        """AR(1) 数据解耦后残差应通过 Ljung-Box 检验。"""
        n = 300
        phi = 0.7
        ar1 = self._generate_ar1(n, phi)
        data = pd.DataFrame(
            {"S0": ar1},
            index=pd.date_range("2020-01-01", periods=n, freq="ME"),
        )

        decoupler = ARDecoupler(max_order=5)
        residuals = decoupler.fit_transform(data)

        result = self.checker.check_autocorrelation_removal(
            residuals, threshold=0.05
        )
        self.assertIn("S0", result)
        self.assertTrue(result["S0"], "解耦后残差应通过 Ljung-Box 检验")

    def test_white_noise_passes_ljung_box(self):
        """白噪声数据应直接通过 Ljung-Box。"""
        rng = np.random.RandomState(42)
        white_noise = pd.DataFrame(
            rng.randn(300, 1),
            index=pd.date_range("2020-01-01", periods=300, freq="ME"),
            columns=["S0"],
        )

        result = self.checker.check_autocorrelation_removal(
            white_noise, threshold=0.05
        )
        self.assertTrue(result["S0"])

    def test_strong_ar1_raw_fails_ljung_box(self):
        """强 AR(1) 原始数据应未通过 Ljung-Box（有自相关）。"""
        n = 300
        ar1 = self._generate_ar1(n, phi=0.9)
        data = pd.DataFrame(
            {"S0": ar1},
            index=pd.date_range("2020-01-01", periods=n, freq="ME"),
        )

        result = self.checker.check_autocorrelation_removal(
            data, threshold=0.05
        )
        self.assertFalse(result["S0"], "强 AR(1) 原始数据不应通过 Ljung-Box")

    def test_short_series_returns_false(self):
        """长度 < 10 的序列应返回 False。"""
        short_data = pd.DataFrame(
            {"S0": [1.0, 2.0, 3.0]},
            index=pd.date_range("2020-01-01", periods=3, freq="ME"),
        )
        result = self.checker.check_autocorrelation_removal(short_data)
        self.assertFalse(result["S0"])


class TestResidualProperties(unittest.TestCase):
    """残差白噪声性质验证。"""

    def _generate_ar1(self, n, phi, seed=42):
        rng = np.random.RandomState(seed)
        ar1 = np.zeros(n)
        for t in range(1, n):
            ar1[t] = phi * ar1[t - 1] + rng.randn()
        return ar1

    def test_residual_mean_near_zero(self):
        """解耦后残差均值应接近 0。"""
        n = 300
        ar1 = self._generate_ar1(n, phi=0.6)
        data = pd.DataFrame(
            {"S0": ar1},
            index=pd.date_range("2020-01-01", periods=n, freq="ME"),
        )
        decoupler = ARDecoupler()
        result = decoupler.fit_transform(data)
        self.assertAlmostEqual(result["S0"].mean(), 0, delta=0.15)

    def test_residual_autocorr_significantly_reduced(self):
        """解耦后 lag-1 自相关应显著降低。"""
        n = 300
        phi = 0.7
        ar1 = self._generate_ar1(n, phi)
        data = pd.DataFrame(
            {"S0": ar1},
            index=pd.date_range("2020-01-01", periods=n, freq="ME"),
        )
        original_autocorr = data["S0"].autocorr(lag=1)

        decoupler = ARDecoupler()
        result = decoupler.fit_transform(data)
        residual_autocorr = result["S0"].autocorr(lag=1)

        self.assertLess(
            abs(residual_autocorr),
            abs(original_autocorr) * 0.3,
            f"自相关未充分降低: {original_autocorr:.3f} → {residual_autocorr:.3f}"
        )

    def test_multiple_lags_autocorr_reduced(self):
        """多阶滞后自相关均应降低。"""
        n = 500
        phi = 0.6
        ar1 = self._generate_ar1(n, phi)
        data = pd.DataFrame(
            {"S0": ar1},
            index=pd.date_range("2020-01-01", periods=n, freq="ME"),
        )
        decoupler = ARDecoupler()
        result = decoupler.fit_transform(data)

        for lag in [1, 2, 3, 5]:
            orig_ac = abs(data["S0"].autocorr(lag=lag))
            res_ac = abs(result["S0"].autocorr(lag=lag))
            if orig_ac > 0.1:  # 只检查原始有显著自相关的滞后
                self.assertLess(
                    res_ac, orig_ac * 0.4,
                    f"lag={lag}: 自相关未充分降低 {orig_ac:.3f} → {res_ac:.3f}"
                )


class TestInformationCriteria(unittest.TestCase):
    """信息准则合理性测试。"""

    def test_bic_prefers_lower_order_for_short_series(self):
        """BIC 在短样本上倾向选择更低阶（惩罚更重）。"""
        rng = np.random.RandomState(42)
        n = 50
        # 生成 AR(1) 数据
        phi = 0.5
        ar1 = np.zeros(n)
        for t in range(1, n):
            ar1[t] = phi * ar1[t - 1] + rng.randn() * 0.5
        series = pd.Series(
            ar1, index=pd.date_range("2020-01-01", periods=n, freq="ME")
        )

        selector_bic = AROrderSelector(max_order=5, criterion='bic')
        result_bic = selector_bic.fit(series)

        # BIC 应选择较低阶
        self.assertLessEqual(result_bic.order, 3)

    def test_aic_bic_both_select_at_least_1(self):
        """AIC 和 BIC 都应至少选择 AR(1)。"""
        rng = np.random.RandomState(42)
        n = 100
        ar1 = np.zeros(n)
        for t in range(1, n):
            ar1[t] = 0.6 * ar1[t - 1] + rng.randn()
        series = pd.Series(
            ar1, index=pd.date_range("2020-01-01", periods=n, freq="ME")
        )

        for criterion in ['aic', 'bic', 'hqic']:
            selector = AROrderSelector(max_order=5, criterion=criterion)
            result = selector.fit(series)
            self.assertGreaterEqual(result.order, 1, f"{criterion} 应选择至少 AR(1)")

    def test_criterion_values_are_finite(self):
        """信息准则值应为有限数。"""
        rng = np.random.RandomState(42)
        n = 100
        ar1 = np.zeros(n)
        for t in range(1, n):
            ar1[t] = 0.5 * ar1[t - 1] + rng.randn()
        series = pd.Series(
            ar1, index=pd.date_range("2020-01-01", periods=n, freq="ME")
        )

        selector = AROrderSelector(max_order=3)
        result = selector.fit(series)

        self.assertTrue(np.isfinite(result.aic), "AIC 应为有限数")
        self.assertTrue(np.isfinite(result.bic), "BIC 应为有限数")
        self.assertTrue(np.isfinite(result.hqic), "HQIC 应为有限数")
        self.assertTrue(np.isfinite(result.r_squared), "R² 应为有限数")


if __name__ == "__main__":
    unittest.main(verbosity=2)
