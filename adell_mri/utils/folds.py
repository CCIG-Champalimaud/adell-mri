"""
Functions to generate train/validation folds for cross-validation.
"""

from collections.abc import Iterator
from typing import Any

from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from adell_mri.utils.parser import parse_ids


def get_fold_generator(
    all_pids: list[str],
    all_classes: list | None,
    n_folds: int,
    folds: list[str] | str | None,
    seed: int,
    logger: Any,
    stratified: bool = True,
    excluded_ids: list[str] | None = None,
) -> tuple[Iterator, int]:
    """
    Builds the fold generator for cross-validation.

    If ``folds`` is None, folds are generated with a (stratified) k-fold
    splitter when ``n_folds > 1``, or with a single 80/20 train/validation
    split otherwise. If ``folds`` is specified, it is parsed into
    validation ID sets and the training set is the complement of each.

    Args:
        all_pids (list[str]): all identifiers in the dataset.
        all_classes (list | None): class of each identifier (stratified
            splitting only; ignored otherwise).
        n_folds (int): number of folds.
        folds (list[str] | str | None): explicit validation folds
            (comma-separated IDs or ID files). Defaults to None.
        seed (int): random seed.
        logger (Any): python logger.
        stratified (bool, optional): whether to stratify folds by class.
            Defaults to True.
        excluded_ids (list[str] | None, optional): IDs excluded from the
            training data (used for logging the effective number of train
            samples per fold). Defaults to None.

    Returns:
        tuple[Iterator, int]: iterator over ``[train_idxs, val_idxs]``
            pairs and the (possibly updated) number of folds.
    """
    if folds is None:
        if n_folds > 1:
            if stratified:
                fold_generator = StratifiedKFold(
                    n_folds, shuffle=True, random_state=seed
                ).split(all_pids, all_classes)
            else:
                fold_generator = KFold(
                    n_folds, shuffle=True, random_state=seed
                ).split(all_pids)
        else:
            fold_generator = iter(
                [train_test_split(range(len(all_pids)), test_size=0.2)]
            )
        return fold_generator, n_folds
    folds = parse_ids(folds)
    output_folds = []
    for fold_idx, val_ids in enumerate(folds):
        train_idxs = [i for i, x in enumerate(all_pids) if x not in val_ids]
        val_idxs = [i for i, x in enumerate(all_pids) if x in val_ids]
        if len(train_idxs) == 0:
            logger.warning("No train samples in fold %s", fold_idx)
            continue
        if len(val_idxs) == 0:
            logger.warning("No val samples in fold %s", fold_idx)
            continue
        if excluded_ids is not None:
            n_train_samples = len(
                [i for i in train_idxs if all_pids[i] not in excluded_ids]
            )
            logger.info(
                "Fold %s: %s train samples; %s val samples",
                fold_idx,
                n_train_samples,
                len(val_idxs),
            )
        output_folds.append([train_idxs, val_idxs])
    return iter(output_folds), len(output_folds)
