import unittest
import numpy as np
from data import clean, load, LABEL
from main import pipeline, evaluate


class Checks(unittest.TestCase):
    def setUp(self):
        self.train, self.test = load()

    def test_no_id_or_label_in_features(self):
        model = pipeline('lr',42,'all',{})
        model.fit(self.train,self.train[LABEL])
        other = self.test.copy()
        other[LABEL] = 1-other[LABEL]
        other['stay_id'] += 987
        np.testing.assert_allclose(model.predict_proba(self.test),model.predict_proba(other))

    def test_duplicate_stays(self):
        self.train.loc[1,'stay_id'] = self.train.loc[0,'stay_id']
        with self.assertRaises(ValueError):
            clean(self.train)

    def test_metrics(self):
        stats = evaluate(np.array([0,1]),np.array([.2,.8]))
        self.assertEqual(stats['AUROC'],1)
        self.assertAlmostEqual(stats['Brier'],.04)

    def test_unknown_category(self):
        model = pipeline('lr',42,'no_vitals',{})
        model.fit(self.train,self.train[LABEL])
        self.test['arrival_transport'] = 'NEW'
        self.assertTrue(np.isfinite(model.predict_proba(self.test)).all())


if __name__ == '__main__':
    unittest.main()
