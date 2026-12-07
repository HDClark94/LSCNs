"""The MERFISH comparison helpers, on small synthetic tables."""

import numpy as np
import pandas as pd

from starter_project import merfish

GENES = [f'g{i}' for i in range(12)]


def cells(n_per_type, scale, offset, seed):
    """Three cell types, each high in its own block of four genes; `scale`
    and `offset` mimic a dataset on a different expression scale."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for t in range(3):
        mean = np.zeros(len(GENES))
        mean[4 * t:4 * t + 4] = 3.0
        rows.append(rng.normal(mean, 0.7, size=(n_per_type, len(GENES))))
        labels += [f'type{t}'] * n_per_type
    x = np.vstack(rows) * scale + offset
    return pd.DataFrame(x, columns=GENES).assign(subclass=labels)


def test_zscore_has_zero_mean_unit_sd_and_handles_constant_genes():
    table = cells(50, 1.0, 0.0, 0).assign(flat=1.0)
    z = merfish.zscore(table, [*GENES, 'flat'], clip=100)
    assert np.allclose(z.mean(0), 0)
    assert np.allclose(z[:, :-1].std(0), 1)
    assert np.all(z[:, -1] == 0)


def test_labels_transfer_across_scales():
    source = cells(200, 1.0, 0.0, 1)
    target = cells(100, 0.02, 0.01, 2)          # a different scale, as Reid is to ABC
    clf, held_out = merfish.fit_transfer(source, GENES, 'subclass')
    labels, confidence = merfish.transfer(clf, target, GENES)
    assert held_out > 0.95
    assert (labels == target['subclass'].to_numpy()).mean() > 0.95
    assert confidence.min() > 0 and confidence.max() <= 1


def test_group_profiles_correlate_with_their_own_type():
    a = merfish.group_means(cells(100, 1.0, 0.0, 3), GENES, 'subclass')
    b = merfish.group_means(cells(100, 0.02, 0.0, 4), GENES, 'subclass')
    corr = merfish.correlate(a, b)
    assert list(corr.idxmax(1)) == list(corr.index)
    assert np.allclose(np.diag(merfish.correlate(a, a)), 1)


def test_sections_are_separate_pieces_of_tissue():
    rng = np.random.default_rng(5)
    blobs = [(0, 0), (5000, 0), (0, 5000)]      # three sections on one slide, in um
    xy = np.vstack([rng.normal(c, 400, size=(1000, 2)) for c in blobs])
    table = pd.DataFrame({'spatial_x': xy[:, 0], 'spatial_y': xy[:, 1], 'library_id': '0'})
    sections = merfish.find_sections(table)
    assert sorted(sections.unique()) == ['0-0', '0-1', '0-2']
    for i in range(3):                           # each blob is one section
        assert sections.iloc[1000 * i:1000 * (i + 1)].nunique() == 1


def test_composition_rows_sum_to_one():
    comp = merfish.composition(['a', 'b', 'a', 'a'], ['s1', 's1', 's2', 's2'])
    assert np.allclose(comp.sum(1), 1)
    assert comp.loc['s2', 'a'] == 1
