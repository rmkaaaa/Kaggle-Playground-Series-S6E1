import unittest
import pandas as pd
import numpy as np
import train as t

s = pd.read_csv("scores.csv", index_col=0)
out = pd.read_csv("submission.csv")
template = t.read("sample_submission")
x = t.read("train")


class Checks(unittest.TestCase):
    def test_results(self):
        self.assertTrue(s.index.is_unique and not s.empty)

    def test_empty_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([], dtype=int))

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([1, 1]))

    def test_missing_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([np.nan]))

    def test_infinite_values(self):
        with self.assertRaises(ValueError):
            t.finite(np.array([np.inf]))

    def test_template_columns(self):
        self.assertTrue(list(out)==list(template))

    def test_prediction_order(self):
        self.assertTrue(out.iloc[:,0].equals(template.iloc[:,0]))

    def test_complete_predictions(self):
        self.assertTrue(not out.isna().any().any())

    def test_finite_scores(self):
        self.assertTrue(np.isfinite(s.values).all())

    def test_separate_ids(self):
        self.assertTrue(not x.iloc[:,0].isin(out.iloc[:,0]).any())

    def test_five_benchmarks(self):
        self.assertTrue(len(s)==5)

    def test_selection(self):
        expected = s.iloc[:,0].sort_values(ascending=t.METRIC=="rmse").index[0]
        self.assertEqual(t.select(s.iloc[:,0]), expected)

    def test_bounds(self):
        y = x[t.TARGET] if t.METRIC=="rmse" else pd.Series([0,1])
        self.assertTrue(out[t.TARGET].between(0, 100).all())

    def test_features(self):
        a, _, b = t.split_target(*t.inputs()[:2])
        self.assertFalse({"id", t.TARGET}.intersection(a.columns))
        self.assertTrue(t.enrich(a).columns.equals(t.enrich(b).columns))
