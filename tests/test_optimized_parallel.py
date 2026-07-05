# -*- coding: utf-8 -*-
"""并行处理优化测试：参数可配置 + 结果一致性。"""
import unittest
import numpy as np
import pandas as pd
from Factor_Decoupler import (
    OptimizedARDecoupler,
    OptimizedDualNeutralizer,
    OptimizedCompositeDecoupler,
)


class TestOptimizedARDecouplerParallel(unittest.TestCase):
    """OptimizedARDecoupler 并行参数与一致性。"""

    def _make_data(self, n_cols=50, n_rows=100, seed=42):
        rng = np.random.RandomState(seed)
        return pd.DataFrame(
            rng.randn(n_rows, n_cols),
            index=pd.date_range("2020-01-01", periods=n_rows, freq="ME"),
            columns=[f"S{i}" for i in range(n_cols)],
        )

    def test_accepts_parallel_threshold(self):
        """应接受 parallel_threshold 参数。"""
        decoupler = OptimizedARDecoupler(parallel_threshold=50)
        self.assertEqual(decoupler.parallel_threshold, 50)

    def test_accepts_max_workers(self):
        """应接受 max_workers 参数。"""
        decoupler = OptimizedARDecoupler(max_workers=2)
        self.assertEqual(decoupler.max_workers, 2)

    def test_accepts_chunksize(self):
        """应接受 chunksize 参数。"""
        decoupler = OptimizedARDecoupler(chunksize=10)
        self.assertEqual(decoupler.chunksize, 10)

    def test_parallel_matches_serial(self):
        """并行结果应与串行结果一致。"""
        data = self._make_data(n_cols=50, n_rows=100)

        serial = OptimizedARDecoupler(parallel=False)
        result_serial = serial.fit_transform(data)

        parallel = OptimizedARDecoupler(
            parallel=True, parallel_threshold=10, max_workers=2
        )
        result_parallel = parallel.fit_transform(data)

        pd.testing.assert_frame_equal(
            result_serial, result_parallel, check_exact=False, atol=1e-10
        )

    def test_threshold_below_triggers_serial(self):
        """股票数 < threshold 时走串行路径。"""
        data = self._make_data(n_cols=5, n_rows=100)
        decoupler = OptimizedARDecoupler(
            parallel=True, parallel_threshold=100
        )
        # 不应崩溃，应走串行
        result = decoupler.fit_transform(data)
        self.assertEqual(result.shape, data.shape)


class TestOptimizedCompositeParallel(unittest.TestCase):
    """OptimizedCompositeDecoupler 透传并行参数。"""

    def test_accepts_parallel_params(self):
        """应接受并透传并行参数。"""
        decoupler = OptimizedCompositeDecoupler(
            parallel=True,
            parallel_threshold=50,
            max_workers=2,
        )
        self.assertTrue(decoupler._decoupler.parallel)
        self.assertEqual(decoupler._decoupler.parallel_threshold, 50)
        self.assertEqual(decoupler._decoupler.max_workers, 2)

    def test_composite_parallel_matches_serial(self):
        """组合解耦器并行结果应与串行一致。"""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(
            rng.randn(100, 50),
            index=pd.date_range("2020-01-01", periods=100, freq="ME"),
            columns=[f"S{i}" for i in range(50)],
        )

        serial = OptimizedCompositeDecoupler(parallel=False)
        result_serial = serial.fit_transform(data)

        parallel = OptimizedCompositeDecoupler(
            parallel=True, parallel_threshold=10, max_workers=2
        )
        result_parallel = parallel.fit_transform(data)

        pd.testing.assert_frame_equal(
            result_serial, result_parallel, check_exact=False, atol=1e-10
        )


class TestOptimizedNeutralizerParallel(unittest.TestCase):
    """OptimizedDualNeutralizer 并行参数与一致性。"""

    def _make_data_with_industry(self, n_cols=50, n_rows=100, seed=42):
        rng = np.random.RandomState(seed)
        data = pd.DataFrame(
            rng.randn(n_rows, n_cols),
            index=pd.date_range("2020-01-01", periods=n_rows, freq="ME"),
            columns=[f"S{i}" for i in range(n_cols)],
        )
        industries = pd.Series(
            [f"IND_{i % 5}" for i in range(n_cols)],
            index=data.columns,
        )
        return data, industries

    def test_accepts_parallel(self):
        """应接受 parallel 参数。"""
        neutralizer = OptimizedDualNeutralizer(parallel=True)
        self.assertTrue(neutralizer.parallel)

    def test_parallel_matches_serial(self):
        """并行结果应与串行一致。"""
        data, industries = self._make_data_with_industry()

        serial = OptimizedDualNeutralizer(industry_data=industries, parallel=False)
        result_serial = serial.fit_transform(data)

        parallel = OptimizedDualNeutralizer(industry_data=industries, parallel=True)
        result_parallel = parallel.fit_transform(data)

        pd.testing.assert_frame_equal(
            result_serial, result_parallel, check_exact=False, atol=1e-10
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
