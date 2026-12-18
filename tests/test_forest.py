import numpy as np
import pytest

from isoforest import IsolationForest, average_path_length


def blob(seed=0, n=300, dims=2):
    return np.random.default_rng(seed).normal(size=(n, dims))


def test_average_path_length_grows_slowly():
    assert average_path_length(1) == 0.0
    assert average_path_length(2) < average_path_length(10) < average_path_length(1000)
    assert 6 < average_path_length(1000) < 14          # roughly 2 ln n


def test_outlier_scores_higher_than_the_crowd():
    data = blob()
    outliers = np.array([[9.0, 9.0], [-8.0, -9.0]])
    model = IsolationForest(n_trees=120, random_state=1).fit(data)
    scores = model.score_samples(np.vstack([data, outliers]))
    crowd = scores[:-2]
    injected = scores[-2:]
    assert injected.min() > np.percentile(crowd, 99)
    assert injected.mean() > 0.6


def test_predict_flags_the_injected_points():
    data = blob(seed=3)
    outliers = np.array([[7.0, 7.0], [-7.0, 7.0], [7.0, -7.0]])
    model = IsolationForest(n_trees=150, random_state=2).fit(data)
    labels = model.predict(np.vstack([data, outliers]), contamination=0.03)
    assert (labels[-3:] == -1).sum() >= 2
    assert (labels[:-3] == -1).mean() < 0.05


def test_contamination_controls_the_flagged_fraction():
    data = blob(seed=5, n=400)
    model = IsolationForest(n_trees=80, random_state=0).fit(data)
    for contamination in (0.05, 0.1, 0.2):
        flagged = (model.predict(data, contamination=contamination) == -1).sum()
        assert abs(flagged - contamination * len(data)) <= 2


def test_same_seed_same_scores():
    data = blob(seed=8, n=120)
    first = IsolationForest(n_trees=40, random_state=42).fit(data).score_samples(data)
    second = IsolationForest(n_trees=40, random_state=42).fit(data).score_samples(data)
    assert np.array_equal(first, second)


def test_constant_column_and_duplicates_do_not_break_it():
    data = np.column_stack([np.ones(50), np.linspace(0, 1, 50)])
    data = np.vstack([data, np.ones((10, 2))])        # duplicate rows on a constant feature
    model = IsolationForest(n_trees=30, random_state=0).fit(data)
    scores = model.score_samples(data)
    assert scores.shape == (60,)
    assert np.all((scores > 0) & (scores <= 1))


def test_validation():
    with pytest.raises(ValueError):
        IsolationForest().fit(np.arange(10))
    with pytest.raises(ValueError):
        IsolationForest().fit(np.empty((0, 3)))
    with pytest.raises(ValueError):
        IsolationForest(n_trees=0)
    model = IsolationForest(n_trees=10, random_state=0).fit(blob(n=50))
    with pytest.raises(ValueError):
        model.predict(blob(n=5), contamination=0)
    with pytest.raises(RuntimeError):
        IsolationForest().score_samples(blob(n=5))
