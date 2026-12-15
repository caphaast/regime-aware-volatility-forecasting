import numpy as np
import pandas as pd
import pytest

from volreg.splits import inner_walkforward_folds, refit_groups, train_positions


def test_refit_groups_partition_by_month():
    idx = pd.bdate_range("2007-12-01", "2008-04-30")
    groups = refit_groups(idx, "2008-01-01")
    assert len(groups) == 4
    for g in groups:
        assert len(set(zip(idx[g].year, idx[g].month))) == 1
    assert idx[groups[0][0]] >= pd.Timestamp("2008-01-01")
    # contiguous, no overlap
    allpos = np.concatenate(groups)
    assert (np.diff(allpos) == 1).all()


@pytest.mark.parametrize("h", [1, 5, 22])
def test_train_targets_realised_before_first_origin(h):
    first = 3000
    tr = train_positions(first, h)
    assert tr.max() + h <= first      # target of last train row ends by first origin
    assert tr.max() + h + 1 > first   # ... and no row is wasted


@pytest.mark.parametrize("h", [1, 5, 22])
def test_inner_folds_have_gap_and_are_ordered(h):
    folds = inner_walkforward_folds(2000, h, n_folds=3, val_size=126)
    assert len(folds) == 3
    prev_val_end = -1
    for tr, va in folds:
        assert tr.max() + h <= va.min()          # gap: train targets realised before val starts
        assert va.min() > tr.max()               # strictly time ordered
        assert va.min() > prev_val_end
        prev_val_end = va.max()
    assert folds[-1][1].max() == 1999


def test_inner_folds_too_short_raises():
    with pytest.raises(ValueError):
        inner_walkforward_folds(100, 5)
