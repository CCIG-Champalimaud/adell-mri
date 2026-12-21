import logging
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pytest

from adell_mri.utils.folds import get_fold_generator


@pytest.fixture
def logger():
    return logging.getLogger(__name__)


def make_data(n=10, seed=0):
    rng = np.random.default_rng(seed)
    all_pids = [f"case_{i}" for i in range(n)]
    all_classes = [str(int(x)) for x in rng.integers(0, 2, size=n)]
    return all_pids, all_classes


def test_stratified_kfold(logger):
    all_pids, all_classes = make_data()
    fold_generator, n_folds = get_fold_generator(
        all_pids, all_classes, 3, None, 0, logger
    )
    assert n_folds == 3
    folds = list(fold_generator)
    assert len(folds) == 3
    for train_idxs, val_idxs in folds:
        assert len(train_idxs) + len(val_idxs) == len(all_pids)
        assert set(train_idxs).isdisjoint(val_idxs)


def test_kfold_when_not_stratified(logger):
    all_pids, _ = make_data()
    fold_generator, n_folds = get_fold_generator(
        all_pids, None, 3, None, 0, logger, stratified=False
    )
    assert n_folds == 3
    assert len(list(fold_generator)) == 3


def test_single_split_when_n_folds_is_one(logger):
    all_pids, all_classes = make_data()
    fold_generator, n_folds = get_fold_generator(
        all_pids, all_classes, 1, None, 0, logger
    )
    assert n_folds == 1
    train_idxs, val_idxs = next(fold_generator)
    # 80/20 split
    assert len(val_idxs) == 2
    assert len(train_idxs) == 8


def test_explicit_folds_from_cli_string(logger):
    all_pids, all_classes = make_data()
    # a single comma-separated string describes a single validation set
    fold_generator, n_folds = get_fold_generator(
        all_pids, all_classes, 5, ["case_0,case_1"], 0, logger
    )
    assert n_folds == 1
    train_idxs, val_idxs = next(fold_generator)
    assert [all_pids[i] for i in val_idxs] == ["case_0", "case_1"]
    assert "case_0" not in [all_pids[i] for i in train_idxs]


def test_explicit_folds_from_file(logger, tmp_path):
    all_pids, all_classes = make_data()
    folds_path = tmp_path / "folds.csv"
    folds_path.write_text("f0,case_0,case_1\nf1,case_2,case_3\n")
    fold_generator, n_folds = get_fold_generator(
        all_pids, all_classes, 5, [str(folds_path)], 0, logger
    )
    assert n_folds == 2
    _, val_idxs = next(fold_generator)
    assert [all_pids[i] for i in val_idxs] == ["case_0", "case_1"]
    _, val_idxs = next(fold_generator)
    assert [all_pids[i] for i in val_idxs] == ["case_2", "case_3"]


def test_explicit_folds_skip_empty_train(logger, tmp_path):
    all_pids, all_classes = make_data()
    # the first set contains every ID (empty train set) and is skipped
    folds_path = tmp_path / "folds.csv"
    folds_path.write_text("f0," + ",".join(all_pids) + "\nf1,case_0,case_1\n")
    fold_generator, n_folds = get_fold_generator(
        all_pids, all_classes, 5, [str(folds_path)], 0, logger
    )
    assert n_folds == 1


def test_train_sample_logging_with_excluded_ids(logger, caplog):
    all_pids, all_classes = make_data()
    with caplog.at_level(logging.INFO):
        get_fold_generator(
            all_pids,
            all_classes,
            5,
            ["case_0,case_1"],
            0,
            logger,
            excluded_ids=["case_0"],
        )
    assert "train samples" in caplog.text
