import csv
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'study'))
from screen import KEYS, ROOT, labels, read, scores, thresholds

class ScreeningTests(unittest.TestCase):
    def test_validation_threshold_has_no_larger_feasible_value(self):
        rows=read(ROOT.parent/'screening'/'validation.tsv')
        positive=scores(rows)[:,labels(rows)]
        cuts=thresholds(rows)[:,None]
        self.assertTrue(((positive>=cuts).mean(axis=1)>=.99).all())
        self.assertTrue(((positive>cuts).mean(axis=1)<.99).all())

    def test_data_separation_and_duplicates(self):
        data=read(ROOT/'partition.tsv')
        self.assertEqual(len(set(r['id'] for r in data)),5098)
        groups={r['group']:r['partition'] for r in data}
        self.assertEqual(len(groups),4349)
        self.assertTrue(all(groups[r['group']]==r['partition'] for r in data))

    def test_no_missing_or_invalid_scores(self):
        test=read(ROOT/'holdout.tsv')
        self.assertEqual(scores(test).shape,(len(KEYS),707))
        self.assertEqual(labels(test).sum(),393)
        self.assertTrue(np.isfinite(scores(test)).all())
