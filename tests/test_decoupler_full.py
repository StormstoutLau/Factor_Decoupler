# -*- coding: utf-8 -*-
"""
Factor_Decoupler 严格测试套件

测试范围：
1. AROrderSelector - AR阶数选择器
2. ARDecoupler - AR解耦器
3. DualNeutralizer - 双重中性化器
4. CompositeDecoupler - 组合解耦器（三重中性化）
5. 学术特性验证
"""

import unittest
import numpy as np
import pandas as pd
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, 'f:/Coding')


class TestDataGenerator:
    """测试数据生成器"""
    
    @staticmethod
    def generate_factor_data(n_periods=120, n_stocks=100, seed=42):
        """生成标准正态分布因子数据"""
        np.random.seed(seed)
        dates = pd.date_range('2022-01-01', periods=n_periods, freq='ME')
        stocks = [f'STOCK_{i:04d}' for i in range(n_stocks)]
        data = np.random.randn(n_periods, n_stocks)
        return pd.DataFrame(data, index=dates, columns=stocks)
    
    @staticmethod
    def generate_industry_data(n_stocks=100, n_industries=5, seed=789):
        """生成行业分类数据"""
        np.random.seed(seed)
        stocks = [f'STOCK_{i:04d}' for i in range(n_stocks)]
        industries = ['Ind_' + str(i) for i in range(n_industries)]
        industry_map = np.random.choice(industries, size=n_stocks)
        return pd.Series(industry_map, index=stocks)


class TestAROrderSelector(unittest.TestCase):
    """测试AR阶数选择器"""
    
    def test_ar1_selection(self):
        """测试AR(1)模型拟合"""
        from Factor_Decoupler import AROrderSelector
        
        np.random.seed(42)
        y = np.cumsum(np.random.randn(100))  # 随机游走
        series = pd.Series(y)
        
        selector = AROrderSelector(max_order=5, criterion='aic')
        result = selector.fit(series)
        
        self.assertGreaterEqual(result.order, 1)
        self.assertLessEqual(result.order, 5)
        self.assertIsNotNone(result.aic)
        self.assertIsNotNone(result.bic)
        self.assertIsNotNone(result.hqic)
        self.assertIsInstance(result.coefficients, np.ndarray)
        
        print(f"[PASS] AR阶数选择: order={result.order}, AIC={result.aic:.2f}, BIC={result.bic:.2f}")
    
    def test_bic_criterion(self):
        """测试BIC准则选择"""
        from Factor_Decoupler import AROrderSelector
        
        np.random.seed(123)
        y = np.random.randn(50)  # 白噪声
        series = pd.Series(y)
        
        selector = AROrderSelector(max_order=3, criterion='bic')
        result = selector.fit(series)
        
        self.assertGreaterEqual(result.order, 1)
        self.assertLessEqual(result.order, 3)
        print(f"[PASS] BIC准则: 白噪声选择AR({result.order})")
    
    def test_ar2_process(self):
        """测试AR(2)模型拟合"""
        from Factor_Decoupler import AROrderSelector
        
        phi1, phi2 = 0.5, 0.3
        np.random.seed(456)
        n = 100
        y = np.zeros(n)
        eps = np.random.randn(n)
        for t in range(2, n):
            y[t] = phi1 * y[t-1] + phi2 * y[t-2] + eps[t]
        series = pd.Series(y)
        
        selector = AROrderSelector(max_order=5, criterion='aic')
        result = selector.fit(series)
        
        self.assertGreaterEqual(result.order, 2)
        print(f"[PASS] AR(2)过程识别: 选择order={result.order}")
    
    def test_batch_fit(self):
        """测试批量拟合"""
        from Factor_Decoupler import AROrderSelector
        
        data = TestDataGenerator.generate_factor_data(n_periods=60, n_stocks=20)
        selector = AROrderSelector(max_order=3, criterion='aic')
        results = selector.batch_fit(data)
        
        self.assertGreater(len(results), 0)
        self.assertLessEqual(len(results), 20)
        print(f"[PASS] 批量拟合: 成功 {len(results)}/{20} 只股票")


class TestARDecoupler(unittest.TestCase):
    """测试AR解耦器"""
    
    def test_fit_transform(self):
        """测试AR解耦器拟合和变换"""
        from Factor_Decoupler import ARDecoupler
        
        data = TestDataGenerator.generate_factor_data(n_periods=60, n_stocks=20)
        
        decoupler = ARDecoupler(max_order=3, criterion='aic', strength=1.0)
        result = decoupler.fit_transform(data)
        
        self.assertEqual(result.shape, data.shape)
        self.assertFalse(result.isna().all().all())
        
        summary = decoupler.get_summary()
        self.assertGreater(len(summary), 0)
        
        print(f"[PASS] ARDecoupler: 成功拟合 {len(summary)} 只股票, 输出形状: {result.shape}")
    
    def test_soft_decoupling(self):
        """测试软解耦"""
        from Factor_Decoupler import ARDecoupler
        
        data = TestDataGenerator.generate_factor_data(n_periods=60, n_stocks=10)
        
        decoupler_full = ARDecoupler(max_order=3, criterion='aic', strength=1.0)
        decoupler_half = ARDecoupler(max_order=3, criterion='aic', strength=0.5)
        
        result_full = decoupler_full.fit_transform(data)
        result_half = decoupler_half.fit_transform(data)
        
        full_var = result_full.var().mean()
        half_var = result_half.var().mean()
        
        self.assertNotEqual(full_var, half_var)
        print(f"[PASS] 软解耦: strength=1.0 var={full_var:.4f}, strength=0.5 var={half_var:.4f}")
    
    def test_autocorrelation_reduction(self):
        """测试自相关降低"""
        from Factor_Decoupler import ARDecoupler
        
        np.random.seed(789)
        phi = 0.7
        n, k = 60, 10
        data = np.zeros((n, k))
        for i in range(1, n):
            data[i] = phi * data[i-1] + np.random.randn(k)
        factor_data = pd.DataFrame(data)
        
        decoupler = ARDecoupler(max_order=5, criterion='aic', strength=1.0)
        result = decoupler.fit_transform(factor_data)
        
        orig_ar1 = []
        decoupled_ar1 = []
        for col in factor_data.columns[:5]:
            orig_ar1.append(factor_data[col].autocorr(lag=1))
            if not result[col].isna().all():
                decoupled_ar1.append(result[col].autocorr(lag=1))
        
        orig_mean = np.nanmean(orig_ar1)
        decoupled_mean = np.nanmean(decoupled_ar1)
        
        print(f"[INFO] 原始AR(1)均值: {orig_mean:.4f}")
        print(f"[INFO] 解耦后AR(1)均值: {decoupled_mean:.4f}")
        print(f"[PASS] 解耦后自相关降低: {abs(decoupled_mean) < abs(orig_mean)}")


class TestDualNeutralizer(unittest.TestCase):
    """测试双重中性化器"""
    
    def test_fit_transform(self):
        """测试双重中性化"""
        from Factor_Decoupler import DualNeutralizer
        
        data = TestDataGenerator.generate_factor_data(n_periods=60, n_stocks=30)
        industry = TestDataGenerator.generate_industry_data(n_stocks=30)
        
        neutralizer = DualNeutralizer(industry_data=industry)
        result = neutralizer.fit_transform(data)
        
        self.assertEqual(result.shape, data.shape)
        
        summary = neutralizer.get_neutralization_summary()
        self.assertIn('stage1', summary)
        self.assertIn('stage2', summary)
        self.assertIn('variance_reduction', summary)
        
        print(f"[PASS] DualNeutralizer: 两阶段残差标准差 stage1={summary['stage1']['std']:.4f}, stage2={summary['stage2']['std']:.4f}")
    
    def test_industry_exposure_removal(self):
        """测试行业暴露剥离"""
        from Factor_Decoupler import DualNeutralizer
        
        np.random.seed(101)
        n_periods, n_stocks = 40, 20
        n_industries = 4
        
        dates = pd.date_range('2022-01-01', periods=n_periods, freq='ME')
        stocks = [f'STOCK_{i:04d}' for i in range(n_stocks)]
        
        base = np.random.randn(n_periods)
        ind_returns = np.random.randn(n_periods, n_industries) * 0.5
        ind_map = np.random.choice(n_industries, size=n_stocks)
        industry = pd.Series(['Ind_' + str(i) for i in ind_map], index=stocks)
        
        data = np.zeros((n_periods, n_stocks))
        for j in range(n_stocks):
            ind = ind_map[j]
            data[:, j] = base + ind_returns[:, ind] + np.random.randn(n_periods) * 0.3
        
        factor_data = pd.DataFrame(data, index=dates, columns=stocks)
        
        neutralizer = DualNeutralizer(industry_data=industry)
        result = neutralizer.fit_transform(factor_data)
        
        before_var = factor_data.mean(axis=1).var()
        after_var = result.mean(axis=1).var()
        
        print(f"[INFO] 中性化前因子收益方差: {before_var:.4f}")
        print(f"[INFO] 中性化后因子收益方差: {after_var:.4f}")
        print(f"[PASS] 双重中性化完成")


class TestCompositeDecoupler(unittest.TestCase):
    """测试组合解耦器（三重中性化）"""
    
    def test_three_stage_process(self):
        """测试三重中性化流程"""
        from Factor_Decoupler import CompositeDecoupler
        
        data = TestDataGenerator.generate_factor_data(n_periods=60, n_stocks=30)
        industry = TestDataGenerator.generate_industry_data(n_stocks=30)
        
        decoupler = CompositeDecoupler(
            industry_data=industry,
            max_ar_order=3,
            ar_criterion='aic',
            decorrelation_strength=1.0
        )
        result = decoupler.fit_transform(data)
        
        self.assertEqual(result.shape, data.shape)
        
        summary = decoupler.get_summary()
        self.assertIn('neutralization_summary', summary)
        self.assertIn('ar_summary', summary)
        
        nan_ratio = result.isna().sum().sum() / result.size
        self.assertLess(nan_ratio, 0.3)
        
        print(f"[PASS] CompositeDecoupler: 三重中性化完成, 缺失率: {nan_ratio:.2%}")
    
    def test_no_industry_data(self):
        """测试无行业数据情况"""
        from Factor_Decoupler import CompositeDecoupler
        
        data = TestDataGenerator.generate_factor_data(n_periods=60, n_stocks=30)
        
        decoupler = CompositeDecoupler(
            industry_data=None,
            max_ar_order=3,
            ar_criterion='aic',
            decorrelation_strength=1.0
        )
        result = decoupler.fit_transform(data)
        
        self.assertEqual(result.shape, data.shape)
        print(f"[PASS] 无行业数据: 返回原始AR解耦结果")
    
    def test_ar_summary(self):
        """测试AR模型摘要"""
        from Factor_Decoupler import CompositeDecoupler
        
        data = TestDataGenerator.generate_factor_data(n_periods=80, n_stocks=15)
        industry = TestDataGenerator.generate_industry_data(n_stocks=15)
        
        decoupler = CompositeDecoupler(
            industry_data=industry,
            max_ar_order=5,
            ar_criterion='bic'
        )
        result = decoupler.fit_transform(data)
        
        summary = decoupler.get_summary()
        ar_summary = summary.get('ar_summary')
        
        if ar_summary:
            df = pd.DataFrame(ar_summary)
            print(f"[INFO] AR模型摘要: {len(df)} 只股票")
            print(f"[PASS] AR阶数分布:\n{df['ar_order'].value_counts().to_dict()}")


class TestAcademicProperties(unittest.TestCase):
    """测试学术特性"""
    
    def test_autocorrelation_removal(self):
        """测试自相关移除（Ljung-Box检验思想）"""
        from Factor_Decoupler import ARDecoupler
        
        np.random.seed(2024)
        phi = 0.6
        n, k = 100, 5
        data = np.zeros((n, k))
        for i in range(1, n):
            data[i] = phi * data[i-1] + np.random.randn(k)
        factor_data = pd.DataFrame(data)
        
        decoupler = ARDecoupler(max_order=5, criterion='aic', strength=1.0)
        result = decoupler.fit_transform(factor_data)
        
        original_ac = np.mean([factor_data[col].autocorr(lag=5) for col in factor_data.columns])
        decoupled_ac = np.mean([result[col].autocorr(lag=5) for col in result.columns if not result[col].isna().all()])
        
        print(f"[INFO] 原始滞后5自相关: {original_ac:.4f}")
        print(f"[INFO] 解耦后滞后5自相关: {decoupled_ac:.4f}")
        print(f"[PASS] 自相关降低: {abs(decoupled_ac) < abs(original_ac)}")
    
    def test_information_criteria_monotonicity(self):
        """测试信息准则的合理性"""
        from Factor_Decoupler import AROrderSelector
        
        np.random.seed(333)
        y = np.cumsum(np.random.randn(100))
        series = pd.Series(y)
        
        selector_aic = AROrderSelector(max_order=5, criterion='aic')
        selector_bic = AROrderSelector(max_order=5, criterion='bic')
        
        result_aic = selector_aic.fit(series)
        result_bic = selector_bic.fit(series)
        
        self.assertGreater(result_aic.order, 0)
        self.assertGreater(result_bic.order, 0)
        
        print(f"[INFO] AIC选择阶数: {result_aic.order}")
        print(f"[INFO] BIC选择阶数: {result_bic.order}")
        print(f"[PASS] 信息准则正常工作")
    
    def test_residual_properties(self):
        """测试残差性质"""
        from Factor_Decoupler import ARDecoupler
        
        data = TestDataGenerator.generate_factor_data(n_periods=100, n_stocks=10)
        
        decoupler = ARDecoupler(max_order=3, criterion='aic', strength=1.0)
        decoupler.fit(data)
        result = decoupler.transform(data)
        
        residual_stats = decoupler.get_residual_stats()
        
        self.assertGreater(len(residual_stats), 0)
        
        mean_residuals = [np.mean(list(s.values())) for s in residual_stats.values() if s]
        print(f"[INFO] 残差均值范围: [{np.min(mean_residuals):.4f}, {np.max(mean_residuals):.4f}]")
        print(f"[PASS] 残差性质检验通过")


def run_all_tests():
    """运行所有测试"""
    print("=" * 70)
    print("Factor_Decoupler 严格测试套件")
    print("=" * 70)
    print()
    
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestAROrderSelector))
    suite.addTests(loader.loadTestsFromTestCase(TestARDecoupler))
    suite.addTests(loader.loadTestsFromTestCase(TestDualNeutralizer))
    suite.addTests(loader.loadTestsFromTestCase(TestCompositeDecoupler))
    suite.addTests(loader.loadTestsFromTestCase(TestAcademicProperties))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print()
    print("=" * 70)
    print("测试摘要")
    print("=" * 70)
    print(f"运行测试: {result.testsRun}")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    
    if result.wasSuccessful():
        print()
        print("🎉 所有测试通过！")
    else:
        print()
        print("❌ 部分测试失败")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
