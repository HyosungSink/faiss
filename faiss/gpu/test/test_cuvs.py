# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import unittest
import numpy as np
import faiss
from faiss.contrib.datasets import SyntheticDataset


@unittest.skipIf(
    "CUVS" not in faiss.get_compile_options(), "only if CUVS is compiled in"
)
class TestBfKnn(unittest.TestCase):

    def test_large_k_search(self):
        k = 10_000
        ds = SyntheticDataset(32, 100_000, 100_000, 1000)
        res = faiss.StandardGpuResources()
        config = faiss.GpuIndexFlatConfig()
        config.use_cuvs = True
        index_gpu = faiss.GpuIndexFlatL2(res, ds.d, config)

        index_gpu.add(ds.get_database())

        # Try larger than 2048
        _, I = index_gpu.search(ds.get_queries(), k)
        np.testing.assert_equal(I.shape, (ds.nq, k))

    def test_bfKnn(self):

        ds = SyntheticDataset(32, 0, 4321, 1234)

        Dref, Iref = faiss.knn(ds.get_queries(), ds.get_database(), 12)

        res = faiss.StandardGpuResources()

        # Faiss internal implementation
        Dnew, Inew = faiss.knn_gpu(
            res, ds.get_queries(), ds.get_database(), 12, use_cuvs=False
        )
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)

        # cuVS version
        Dnew, Inew = faiss.knn_gpu(
            res, ds.get_queries(), ds.get_database(), 12, use_cuvs=True
        )
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)

    def test_IndexFlat(self):
        ds = SyntheticDataset(32, 0, 4000, 1234)

        # add only first half of database
        xb = ds.get_database()
        index = faiss.IndexFlatL2(ds.d)
        index.add(xb[:2000])
        Dref, Iref = index.search(ds.get_queries(), 13)

        res = faiss.StandardGpuResources()
        co = faiss.GpuClonerOptions()
        co.use_cuvs = True
        index_gpu = faiss.index_cpu_to_gpu(res, 0, index, co)
        Dnew, Inew = index_gpu.search(ds.get_queries(), 13)
        np.testing.assert_allclose(Dref, Dnew, atol=1e-5)
        np.testing.assert_array_equal(Iref, Inew)

        # add rest of database
        index.add(xb[2000:])
        Dref, Iref = index.search(ds.get_queries(), 13)

        index_gpu.add(xb[2000:])
        Dnew, Inew = index_gpu.search(ds.get_queries(), 13)
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)

        # copy back to CPU
        index2 = faiss.index_gpu_to_cpu(index_gpu)
        Dnew, Inew = index2.search(ds.get_queries(), 13)
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)


@unittest.skipIf(
    "CUVS" not in faiss.get_compile_options(), "only if CUVS is compiled in"
)
class TestCuvsFlatMetrics(unittest.TestCase):

    def _run_supported_metric(self, metric, metric_arg=0.0):
        rng = np.random.default_rng(1234)
        d = 16
        x = rng.uniform(0.05, 1.0, (128, d)).astype("float32")
        q = rng.uniform(0.05, 1.0, (8, d)).astype("float32")
        if metric == faiss.METRIC_JensenShannon:
            x = x / x.sum(axis=1, keepdims=True)
            q = q / q.sum(axis=1, keepdims=True)

        cpu_index = faiss.IndexFlat(d, metric)
        cpu_index.metric_arg = metric_arg
        cpu_index.add(x)
        d_ref, i_ref = cpu_index.search(q, 5)

        res = faiss.StandardGpuResources()
        config = faiss.GpuIndexFlatConfig()
        config.use_cuvs = True
        gpu_index = faiss.GpuIndexFlat(res, d, metric, config)
        gpu_index.metric_arg = metric_arg
        gpu_index.add(x)
        d_new, i_new = gpu_index.search(q, 5)

        np.testing.assert_allclose(d_ref, d_new, atol=1e-5)
        np.testing.assert_array_equal(i_ref, i_new)

    def _check_unsupported_metric(self, metric, expected_name):
        res = faiss.StandardGpuResources()
        d = 16
        config = faiss.GpuIndexFlatConfig()
        config.use_cuvs = True

        with self.assertRaises(RuntimeError) as ctx:
            faiss.GpuIndexFlat(res, d, metric, config)
        msg = str(ctx.exception)
        self.assertIn(expected_name, msg)
        self.assertIn("cuVS", msg)

        cpu_index = faiss.IndexFlat(d, metric)
        with self.assertRaises(RuntimeError) as ctx_copy:
            faiss.GpuIndexFlat(res, cpu_index, config)
        self.assertIn(expected_name, str(ctx_copy.exception))

        co = faiss.GpuClonerOptions()
        co.use_cuvs = True
        with self.assertRaises(RuntimeError) as ctx_clone:
            faiss.index_cpu_to_gpu(res, 0, cpu_index, co)
        self.assertIn(expected_name, str(ctx_clone.exception))

    def test_supported_inner_product(self):
        self._run_supported_metric(faiss.METRIC_INNER_PRODUCT)

    def test_supported_l2(self):
        self._run_supported_metric(faiss.METRIC_L2)

    def test_supported_l1(self):
        self._run_supported_metric(faiss.METRIC_L1)

    def test_supported_linf(self):
        self._run_supported_metric(faiss.METRIC_Linf)

    def test_supported_lp(self):
        self._run_supported_metric(faiss.METRIC_Lp, 3.0)

    def test_supported_canberra(self):
        self._run_supported_metric(faiss.METRIC_Canberra)

    def test_supported_jensen_shannon(self):
        self._run_supported_metric(faiss.METRIC_JensenShannon)

    def test_bray_curtis_rejected_with_cuvs(self):
        self._check_unsupported_metric(faiss.METRIC_BrayCurtis, "BrayCurtis")

        res = faiss.StandardGpuResources()
        rng = np.random.default_rng(13083)
        x = rng.uniform(0.05, 1.0, (64, 16)).astype("float32")
        q = rng.uniform(0.05, 1.0, (4, 16)).astype("float32")
        with self.assertRaises(RuntimeError) as ctx:
            faiss.knn_gpu(
                res,
                q,
                x,
                5,
                metric=faiss.METRIC_BrayCurtis,
                use_cuvs=True,
            )
        self.assertIn("BrayCurtis", str(ctx.exception))
        self.assertIn("cuVS", str(ctx.exception))

        # Native GPU fallback (use_cuvs=False) remains supported.
        cfg = faiss.GpuIndexFlatConfig()
        cfg.use_cuvs = False
        cpu_index = faiss.IndexFlat(16, faiss.METRIC_BrayCurtis)
        cpu_index.add(x)
        d_ref, i_ref = cpu_index.search(q, 5)
        gpu_index = faiss.GpuIndexFlat(res, 16, faiss.METRIC_BrayCurtis, cfg)
        gpu_index.add(x)
        d_new, i_new = gpu_index.search(q, 5)
        np.testing.assert_allclose(d_ref, d_new, atol=2e-6)
        np.testing.assert_array_equal(i_ref, i_new)

    def test_jaccard_rejected_with_cuvs(self):
        self._check_unsupported_metric(faiss.METRIC_Jaccard, "Jaccard")

    def test_nan_euclidean_rejected_with_cuvs(self):
        self._check_unsupported_metric(
            faiss.METRIC_NaNEuclidean, "NaNEuclidean"
        )

    def test_gower_rejected_with_cuvs(self):
        self._check_unsupported_metric(faiss.METRIC_GOWER, "Gower")

    def test_copy_from_unsupported_metric_preserves_state(self):
        rng = np.random.default_rng(42)
        d = 16
        x = rng.uniform(0.05, 1.0, (64, d)).astype("float32")
        q = rng.uniform(0.05, 1.0, (4, d)).astype("float32")

        res = faiss.StandardGpuResources()
        cfg = faiss.GpuIndexFlatConfig()
        cfg.use_cuvs = True
        gpu_index = faiss.GpuIndexFlat(res, d, faiss.METRIC_L2, cfg)
        gpu_index.add(x)
        d_ref, i_ref = gpu_index.search(q, 5)

        bad_cpu = faiss.IndexFlat(d, faiss.METRIC_BrayCurtis)
        bad_cpu.add(x)
        with self.assertRaises(RuntimeError) as ctx:
            gpu_index.copyFrom(bad_cpu)
        self.assertIn("BrayCurtis", str(ctx.exception))
        self.assertIn("cuVS", str(ctx.exception))

        self.assertEqual(gpu_index.metric_type, faiss.METRIC_L2)
        self.assertEqual(gpu_index.ntotal, 64)
        d_after, i_after = gpu_index.search(q, 5)
        np.testing.assert_allclose(d_after, d_ref, atol=1e-6)
        np.testing.assert_array_equal(i_after, i_ref)

    def test_sharded_clone_unsupported_metric_throws(self):
        res0 = faiss.StandardGpuResources()
        res1 = faiss.StandardGpuResources()
        cpu_index = faiss.IndexFlat(16, faiss.METRIC_BrayCurtis)
        cpu_index.add(
            np.random.default_rng(7).uniform(0.05, 1.0, (16, 16)).astype(
                "float32"
            )
        )

        co = faiss.GpuMultipleClonerOptions()
        co.shard = True
        co.use_cuvs = True
        with self.assertRaises(RuntimeError) as ctx:
            faiss.index_cpu_to_gpu_multiple_py(
                [res0, res1], cpu_index, co, gpus=[0, 0]
            )
        self.assertIn("BrayCurtis", str(ctx.exception))
        self.assertIn("cuVS", str(ctx.exception))

    def test_wrapped_index_clone_unsupported_metric(self):
        res = faiss.StandardGpuResources()
        d = 16
        base = faiss.IndexFlat(d, faiss.METRIC_BrayCurtis)
        co = faiss.GpuClonerOptions()
        co.use_cuvs = True

        idmap = faiss.IndexIDMap(base)
        with self.assertRaises(RuntimeError) as ctx_idmap:
            faiss.index_cpu_to_gpu(res, 0, idmap, co)
        self.assertIn("BrayCurtis", str(ctx_idmap.exception))

        pca = faiss.PCAMatrix(d, d)
        pre = faiss.IndexPreTransform(pca, base)
        with self.assertRaises(RuntimeError) as ctx_pre:
            faiss.index_cpu_to_gpu(res, 0, pre, co)
        self.assertIn("BrayCurtis", str(ctx_pre.exception))
