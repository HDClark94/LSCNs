"""Compare the two lateral-septum MERFISH datasets: the Allen Brain Cell Atlas
septum subset (ABC, Yao et al. 2023) and Reid et al. (GSE282127).

The two panels share only 146 genes and are on different scales (ABC is log2
expression, Reid is already normalised), so everything here works in the
shared genes, each gene z-scored within its own dataset. ABC carries the
cell-type taxonomy; Reid has only Leiden clusters, so ABC labels are carried
to Reid cells with a classifier trained on ABC.

    abc, reid, genes = load('/path/to/LS_MERFISH')
    clf, held_out = fit_transfer(abc, genes, 'subclass')
    labels, confidence = transfer(clf, reid, genes)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ABC_FILE = 'abc_septum_tidy.parquet'
REID_FILE = 'reid_septum_tidy.parquet'
GENES_FILE = 'shared_genes.csv'

#: ABC structures in the septum subset, medial to lateral-ish, for ordering.
STRUCTURES = ['LSr', 'LSc', 'LSv', 'SF', 'SH', 'TRS', 'MS']


def load(folder):
    """(abc, reid, genes): both tidy tables and the list of shared genes."""
    folder = Path(folder)
    abc = pd.read_parquet(folder / ABC_FILE)
    reid = pd.read_parquet(folder / REID_FILE)
    genes = pd.read_csv(folder / GENES_FILE)['gene'].tolist()
    return abc, reid, genes


def zscore(table, genes, clip=5.0):
    """Cells x genes, each gene z-scored across the table's cells and clipped
    at +/- `clip`. A gene with no variance becomes 0."""
    x = table[genes].to_numpy(dtype=float)
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)
    return np.clip(z, -clip, clip)


def fit_transfer(source, genes, label, min_cells=50, test_size=0.2, C=0.5, seed=0):
    """Train a multinomial logistic regression on `source` (z-scored `genes`)
    to predict column `label`, keeping labels with at least `min_cells` cells.

    Returns (classifier refit on all kept cells, held-out accuracy of a fit
    on the other 1 - test_size)."""
    counts = source[label].value_counts()
    keep = source[label].isin(counts.index[counts >= min_cells]).to_numpy()
    x = zscore(source, genes)[keep]
    y = source[label].to_numpy()[keep].astype(str)

    def model():
        return LogisticRegression(C=C, max_iter=500)

    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=test_size, stratify=y,
                                              random_state=seed)
    held_out = float((model().fit(x_tr, y_tr).predict(x_te) == y_te).mean())
    return model().fit(x, y), held_out


def transfer(classifier, target, genes):
    """(labels, confidence) for each cell of `target`: the most probable class
    and its probability. `target` is z-scored within itself first."""
    p = classifier.predict_proba(zscore(target, genes))
    return classifier.classes_[p.argmax(1)], p.max(1)


def group_means(table, genes, by):
    """Mean z-scored expression of `genes` per group of column `by`
    (groups x genes)."""
    z = pd.DataFrame(zscore(table, genes), columns=genes, index=table.index)
    return z.groupby(table[by].astype(str).to_numpy()).mean()


def correlate(a, b):
    """Pearson correlation of every row of `a` with every row of `b` over
    their shared columns: a DataFrame of a.index x b.index."""
    cols = a.columns.intersection(b.columns)
    x = a[cols].to_numpy(float)
    y = b[cols].to_numpy(float)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    y = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)
    return pd.DataFrame(x @ y.T / len(cols), index=a.index, columns=b.index)


def find_sections(table, x='spatial_x', y='spatial_y', by='library_id', grid=100.0,
                  gap=2, min_cells=300):
    """Label each cell with the tissue section it lies in, as '{library}-{k}'.

    Reid's `region` codes are imaging regions on a slide, each holding one or
    two sections, so sections are found here as connected pieces of tissue:
    cells binned on a `grid`-sized raster, occupied bins dilated by `gap`
    bins, connected components labelled. Pieces with fewer than `min_cells`
    cells become ''. Sections are numbered top to bottom, then left to right."""
    from scipy import ndimage

    out = pd.Series('', index=table.index, dtype=object)
    for lib, cells in table.groupby(table[by].astype(str), observed=True):
        ix = ((cells[x] - cells[x].min()) // grid).astype(int).to_numpy()
        iy = ((cells[y] - cells[y].min()) // grid).astype(int).to_numpy()
        raster = np.zeros((iy.max() + 1, ix.max() + 1), bool)
        raster[iy, ix] = True
        pieces, _ = ndimage.label(ndimage.binary_dilation(raster, iterations=gap))
        piece = pieces[iy, ix]
        sizes = pd.Series(piece).value_counts()
        big = sizes.index[sizes >= min_cells]
        centre = cells.groupby(piece)[[y, x]].median().loc[big]
        order = centre.assign(row=(centre[y] // (20 * grid))).sort_values(['row', x]).index
        names = {p: f'{lib}-{k}' for k, p in enumerate(order)}
        out.loc[cells.index] = [names.get(p, '') for p in piece]
    return out


def composition(labels, groups):
    """Fraction of each label within each group: groups x labels, rows sum to 1."""
    return pd.crosstab(np.asarray(groups), np.asarray(labels), normalize='index')
