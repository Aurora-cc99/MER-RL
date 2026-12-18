from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from merrl.config import PathsConfig
from merrl.data.datasets import (
    DatasetBundle,
    dfme_cross_domain_splits,
    load_benchmark,
    lodo_splits,
    loso_splits,
    normalize_emotion_for_protocol,
    unseen_dataset_split,
)
from merrl.eval.metrics import (
    accuracy_score,
    core_12_au_uf1,
    evaluate_full_merrl_suite,
    unweighted_average_recall,
    unweighted_f1,
)
from merrl.schemas import MESample


def sample(source, uid, split="train"):
    return MESample(uid, source, uid, "clip", 1, 2, 3, split=split)


class ProtocolTests(unittest.TestCase):
    def test_unlisted_label_never_becomes_last_supported_emotion(self):
        project = normalize_emotion_for_protocol
        self.assertEqual(project("other", "negative", "casme3", "6class"), "other")
        self.assertEqual(project("repression", "negative", "dfme_test_a", "7class"), "other")
        self.assertEqual(project("contempt", "negative", "dfme_train", "7class"), "contempt")
        self.assertEqual(project("anger", "negative", "4dme", "5class"), "negative")
        self.assertEqual(project("Happy", "", "casme2", "3class"), "positive")

    def test_fold_membership_and_dataset_aliases(self):
        clips = [sample("samm", "a"), sample("samm", "b"), sample("samm", "c", "test")]
        samm = DatasetBundle("samm", clips)
        for subject, training, held in loso_splits(samm):
            self.assertTrue(all(s.subject != subject and s.split == "train" for s in training))
            self.assertTrue(all(s.subject == subject and s.split == "test" for s in held))
        self.assertEqual(clips[0].split, "train")
        train = DatasetBundle("dfme_train", [sample("dfme_train", "d")])
        fixed = DatasetBundle("dfme_test_b", [sample("dfme_test_b", "e")])
        for _, training, held in lodo_splits([train, samm, fixed]):
            self.assertTrue(all(s.subject in {"a", "b", "d"} for s in training))
            self.assertTrue(all(s.split == "test" for s in held))
        _, training, _ = unseen_dataset_split([train, samm], fixed)
        self.assertEqual([s.subject for s in training], ["a", "b"])
        training, held = dfme_cross_domain_splits(train, dfme_test_b=fixed)["Test-B"]
        self.assertEqual(training, train.samples)
        self.assertEqual(held[0].split, "test")

    def test_legacy_excel_and_split_column(self):
        rows = [["Annotations"], ["Subject", "Filename", "AU", "split"], [2.0, "x", 4.0, "Test"]]
        with tempfile.TemporaryDirectory() as tmp, patch("xlrd.open_workbook") as opener:
            path = Path(tmp) / "labels.xls"
            path.touch()
            sheet = opener.return_value.__enter__.return_value.sheet_by_index.return_value
            sheet.nrows = len(rows)
            sheet.row_values.side_effect = rows
            cfg = PathsConfig(dataset_root=tmp, dataset_label_rel={"casme2": path.name})
            record = load_benchmark("casme2", cfg).samples[0]
            self.assertEqual((record.subject, record.aus, record.split), ("2", ["AU4"], "test"))

    def test_pooled_f1_rounds_only_the_final_mean(self):
        true = ["AU4", "AU4", "AU7", "AU7", "AU7"]
        pred = ["AU4", "other", "AU7", "other", "other"]
        expected = round((2 / 3 + 1 / 2) / 2, 4)
        self.assertEqual(unweighted_f1(true, pred)[0], expected)
        self.assertEqual(core_12_au_uf1([[t] for t in true], [[p] for p in pred], ["AU4", "AU7"])[0], expected)
        self.assertEqual(unweighted_average_recall(["a"], ["a"], ["a", "b"]), 0.5)
        self.assertEqual(unweighted_f1(["a"], ["a"], ["a", "b"])[0], 0.5)

    def test_incomplete_predictions_are_not_silently_truncated(self):
        for metric in (accuracy_score, unweighted_average_recall, unweighted_f1, core_12_au_uf1):
            with self.assertRaises(ValueError):
                metric(["anger"], [])
        with self.assertRaises(ValueError):
            evaluate_full_merrl_suite([], [], reference_texts=["sample"])
