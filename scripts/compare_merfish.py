"""Compare the ABC atlas septum MERFISH with Reid et al. (GSE282127).

    uv run python scripts/compare_merfish.py ~/Downloads/THESIS/LS_MERFISH

Works in the 146 shared genes, each z-scored within its own dataset. Writes
to figures/merfish/ (default):

  overview      cells per class in each dataset; mean level per gene; how well
                gene-gene correlations agree between the panels
  clusters      Reid Leiden clusters against ABC subclasses (correlation of
                mean profiles), with the classifier's majority label per cluster
  space         Reid sections and one ABC section, coloured by subclass
  ap_position   each Reid tissue section matched to the ABC section with the
                most similar neuron-type mix: an estimate of its A-P level.
                (Reid's `region` codes are imaging regions on the slide, each
                holding one to three sections, not anatomical regions.)
  crhr2         Crhr2 (Reid only) across ABC supertypes carried to Reid LSX cells
  *.csv         the cluster, section and Crhr2 tables; reid_abc_labels.parquet
                holds the transferred labels for every Reid cell
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from raphael import style

from starter_project import merfish  # importing applies the style

LSX_CLASS = '10 LSX GABA'


def short(name):
    """'070 LSX Prdm12 Slit2 Gaba' -> 'LSX Prdm12 Slit2'."""
    words = str(name).split(' ')
    words = words[1:] if words[0].isdigit() else words
    return ' '.join(w for w in words if w not in ('Gaba', 'Glut', 'NN'))


def palette(labels, top):
    """Colour per label: the `top` most common get distinct colours, other
    neurons mid grey, non-neuronal (' NN') light grey."""
    colours = [c for i, c in enumerate(plt.get_cmap('tab10').colors) if i != 7]  # no grey
    order = [lab for lab in pd.Series(labels).value_counts().index if not lab.endswith(' NN')]
    lut = {lab: colours[i % len(colours)] for i, lab in enumerate(order[:top])}
    return lambda lab: lut.get(lab, style.GREYS['light'] if lab.endswith(' NN')
                               else style.GREYS['mid']), list(lut)


def overview(abc, reid, genes, subclass_to_class, out):
    fig, axes = plt.subplots(1, 3, figsize=style.figsize('double', height_mm=60),
                             gridspec_kw={'width_ratios': [1.6, 1, 1]})
    abc_frac = abc['class'].value_counts(normalize=True)
    reid_frac = reid['abc_subclass'].map(subclass_to_class).value_counts(normalize=True)
    classes = (abc_frac.add(reid_frac, fill_value=0)).sort_values().index[-10:]
    y = np.arange(len(classes))
    ax = axes[0]
    ax.barh(y + 0.2, abc_frac.reindex(classes).fillna(0), 0.4, label=f'ABC (n={len(abc):,})',
            color=style.CYCLE[0])
    ax.barh(y - 0.2, reid_frac.reindex(classes).fillna(0), 0.4,
            label=f'Reid, transferred (n={len(reid):,})', color=style.CYCLE[1])
    ax.set(yticks=y, yticklabels=classes, xlabel='Fraction of cells')
    ax.legend(loc='lower right')
    style.panel_label(ax, 'a', x=-0.6)

    ax = axes[1]
    # Reid's matrix is smoothed (no exact zeros, small negatives), so compare
    # each gene's mean level by rank rather than detection rates.
    rank_abc = abc[genes].mean().rank(pct=True)
    rank_reid = reid[genes].mean().rank(pct=True)
    rho = rank_abc.corr(rank_reid)
    ax.scatter(rank_abc, rank_reid, s=4, color=style.GREYS['dark'])
    for g in ['Chat', 'Calcr', 'Nts', 'Drd3', 'Gad2', 'Met', 'Lhx2']:
        ax.annotate(g, (rank_abc[g], rank_reid[g]), fontsize=style.FONT['small'],
                    color=style.CYCLE[1])
    ax.plot([0, 1], [0, 1], color=style.GREYS['light'], lw=0.5, zorder=0)
    ax.set(xlabel='ABC: mean level (percentile)', ylabel='Reid: mean level (percentile)',
           title=f'Gene levels (rho = {rho:.2f})', xlim=(0, 1), ylim=(0, 1))
    style.panel_label(ax, 'b')

    ax = axes[2]
    iu = np.triu_indices(len(genes), 1)
    ca = np.corrcoef(merfish.zscore(abc, genes).T)[iu]
    cr = np.corrcoef(merfish.zscore(reid, genes).T)[iu]
    r = np.corrcoef(ca, cr)[0, 1]
    ax.hexbin(ca, cr, gridsize=40, bins='log', cmap=style.CMAPS['density'], mincnt=1)
    ax.set(xlabel='ABC gene-gene r', ylabel='Reid gene-gene r',
           title=f'Co-expression (r = {r:.2f})')
    style.panel_label(ax, 'c')
    fig.tight_layout()
    return style.save(fig, out / 'overview', close=True), {'level_rho': rho,
                                                          'coexpression_r': r}


def clusters(abc, reid, genes, out):
    keep = abc['subclass'].value_counts()
    abc_kept = abc[abc['subclass'].isin(keep.index[keep >= 50])]
    corr = merfish.correlate(merfish.group_means(reid, genes, 'leiden_0.8'),
                             merfish.group_means(abc_kept, genes, 'subclass'))
    corr = corr.loc[sorted(corr.index, key=int)]
    comp = merfish.composition(reid['abc_subclass'], reid['leiden_0.8'].astype(str))
    table = pd.DataFrame({
        'n_cells': reid['leiden_0.8'].astype(str).value_counts(),
        'best_profile_match': corr.idxmax(1), 'profile_r': corr.max(1),
        'majority_label': comp.idxmax(1), 'majority_fraction': comp.max(1),
    }).loc[corr.index]
    table['agree'] = table['best_profile_match'] == table['majority_label']

    # Columns ordered by first appearance as a best match, then the rest.
    cols = list(dict.fromkeys(table.sort_values('best_profile_match')['best_profile_match']))
    cols += [c for c in corr.columns if c not in cols]
    rows = table.sort_values(['best_profile_match', 'profile_r'],
                             key=lambda s: s.map({c: i for i, c in enumerate(cols)})
                             if s.name == 'best_profile_match' else -s).index
    fig, ax = plt.subplots(figsize=style.figsize('double', height_mm=110))
    im = ax.imshow(corr.loc[rows, cols], cmap=style.CMAPS['correlation'], vmin=-1, vmax=1,
                   aspect='auto')
    for i, row in enumerate(rows):
        j = cols.index(table.loc[row, 'majority_label']) \
            if table.loc[row, 'majority_label'] in cols else None
        if j is not None:
            ax.plot(j, i, 'o', ms=2.5, mfc='none', mec='k', mew=0.6)
    ax.set_xticks(range(len(cols)), [short(c) for c in cols], rotation=90)
    ax.set_yticks(range(len(rows)), [f'{r}  (n={table.loc[r, "n_cells"]:,}, '
                                     f'{table.loc[r, "majority_fraction"]:.0%})' for r in rows])
    ax.set(xlabel='ABC subclass', ylabel='Reid Leiden 0.8 cluster (cells, majority share)')
    ax.set_title('Mean profile correlation; o = classifier majority label', loc='left')
    fig.colorbar(im, ax=ax, shrink=0.5, label='r')
    ax.spines[['left', 'bottom']].set_visible(False)
    fig.tight_layout()
    table.to_csv(out / 'clusters.csv')
    return style.save(fig, out / 'clusters', close=True), table


def space(abc, reid, out):
    colour, shown = palette(reid['abc_subclass'], top=9)
    section = abc['brain_section_label'].value_counts().index[0]
    one = abc[abc['brain_section_label'] == section]
    fig, axes = plt.subplots(1, 3, figsize=style.figsize('double', height_mm=75))
    for ax, lib in zip(axes[:2], sorted(reid['library_id'].astype(str).unique()), strict=True):
        cells = reid[reid['library_id'].astype(str) == lib]
        ax.scatter(cells['spatial_x'], cells['spatial_y'], s=0.3, linewidths=0,
                   c=[colour(s) for s in cells['abc_subclass']], rasterized=True)
        ax.set_title(f'Reid library {lib} ({len(cells):,} cells)')
    ax = axes[2]
    ax.scatter(one['x_section'], one['y_section'], s=1.5, linewidths=0,
               c=[colour(s) for s in one['subclass']], rasterized=True)
    ax.set_title(f'ABC {section} ({len(one):,} cells)')
    for ax in axes:
        ax.set_aspect('equal')
        ax.invert_yaxis()
        style.bare(ax)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=3, color=colour(s)) for s in shown]
    handles += [plt.Line2D([], [], ls='', marker='o', ms=3, color=style.GREYS[g])
                for g in ('mid', 'light')]
    fig.legend(handles, [short(s) for s in shown] + ['other neurons', 'non-neuronal'],
               loc='lower center', ncol=6)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return style.save(fig, out / 'space', close=True)


def ap_position(abc, reid, out):
    """Match each Reid section to the ABC section whose neuron-type mix is
    most similar, as an estimate of where along the A-P axis it was cut."""
    neurons = ~reid['abc_subclass'].str.endswith(' NN') & (reid['section'] != '')
    reid_comp = merfish.composition(reid.loc[neurons, 'abc_subclass'],
                                    reid.loc[neurons, 'section'])
    abc_n = abc[~abc['subclass'].str.endswith(' NN')]
    sizes = abc_n['brain_section_label'].value_counts()
    abc_n = abc_n[abc_n['brain_section_label'].isin(sizes.index[sizes >= 1000])]
    ap = abc_n.groupby('brain_section_label')['x_ccf'].median().sort_values()
    abc_comp = merfish.composition(abc_n['subclass'], abc_n['brain_section_label']).loc[ap.index]
    labels = reid_comp.columns.union(abc_comp.columns)
    corr = merfish.correlate(reid_comp.reindex(columns=labels, fill_value=0),
                             abc_comp.reindex(columns=labels, fill_value=0))
    best = corr.idxmax(1)
    table = pd.DataFrame({
        'region_code': reid[reid['section'] != ''].groupby('section')['region'].first()
        .astype(str),
        'n_neurons': neurons[neurons].groupby(reid.loc[neurons, 'section']).size(),
        'best_abc_section': best, 'r': corr.max(1), 'x_ccf_mm': best.map(ap)})
    table = table.sort_values(['x_ccf_mm', 'r'], ascending=[True, False])
    corr = corr.loc[table.index]

    fig, ax = plt.subplots(figsize=style.figsize('onehalf', height_mm=90))
    im = ax.imshow(corr, cmap=style.CMAPS['correlation'], vmin=-1, vmax=1, aspect='auto')
    for i, sec in enumerate(corr.index):
        ax.plot(list(corr.columns).index(table.loc[sec, 'best_abc_section']), i, 'o', ms=3,
                mfc='none', mec='k', mew=0.6)
    ax.set_xticks(range(len(ap)), [f'{v:.2f}' for v in ap])
    ax.set_yticks(range(len(corr)), [f'{s}  (region {table.loc[s, "region_code"]}, '
                                     f'{table.loc[s, "n_neurons"]:,} neurons)'
                                     for s in corr.index])
    ax.set(xlabel='ABC section, CCF A-P position (mm; larger = posterior)',
           ylabel='Reid section (library-k)')
    ax.set_title('Neuron-type composition, r; o = best match', loc='left')
    fig.colorbar(im, ax=ax, shrink=0.6)
    ax.spines[['left', 'bottom']].set_visible(False)
    fig.tight_layout()
    table.to_csv(out / 'reid_sections_ap.csv')
    return style.save(fig, out / 'ap_position', close=True), table


def crhr2(abc, reid, genes, out):
    lsx_abc = abc[abc['class'] == LSX_CLASS]
    lsx_reid = reid[reid['abc_class'] == LSX_CLASS].copy()
    clf, held_out = merfish.fit_transfer(lsx_abc, genes, 'supertype', min_cells=30)
    lsx_reid['abc_supertype'], lsx_reid['supertype_confidence'] = \
        merfish.transfer(clf, lsx_reid, genes)
    # Reid values are smoothed, so 'Crhr2 > 0' is most cells. Call a cell
    # Crhr2-high if it is in the top 10% of all Reid cells.
    high = reid['Crhr2'].quantile(0.9)
    stats = lsx_reid.groupby('abc_supertype').agg(
        n=('Crhr2', 'size'), mean=('Crhr2', 'mean'),
        frac_high=('Crhr2', lambda x: (x > high).mean()))
    stats = stats[stats['n'] >= 50].sort_values('frac_high')

    fig, axes = plt.subplots(1, 2, figsize=style.figsize('double', height_mm=90),
                             gridspec_kw={'width_ratios': [1.3, 1]})
    ax = axes[0]
    subclass = [short(s).rsplit('_', 1)[0] for s in stats.index]
    order = sorted(set(subclass))
    ax.barh(range(len(stats)), stats['frac_high'],
            color=[style.CYCLE[order.index(s) % len(style.CYCLE)] for s in subclass])
    ax.set_yticks(range(len(stats)), [f'{short(s)} (n={n:,})'
                                      for s, n in zip(stats.index, stats['n'], strict=True)])
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=style.CYCLE[i]) for i in range(len(order))],
              order, loc='lower right', title='ABC subclass')
    ax.set(xlabel='Fraction Crhr2-high (top 10% of all Reid cells)',
           title=f'ABC supertype carried to Reid LSX cells (ABC held-out acc. {held_out:.0%})')
    style.panel_label(ax, 'a', x=-0.7)

    ax = axes[1]
    lib = reid['library_id'].astype(str) == min(reid['library_id'].astype(str).unique())
    cells = reid[lib]
    order_idx = np.argsort(cells['Crhr2'].to_numpy())
    vmax = reid['Crhr2'].quantile(0.99)
    sc = ax.scatter(cells['spatial_x'].to_numpy()[order_idx],
                    cells['spatial_y'].to_numpy()[order_idx],
                    c=cells['Crhr2'].to_numpy()[order_idx], s=0.4, linewidths=0,
                    cmap=style.CMAPS['rate'], vmin=0, vmax=vmax, rasterized=True)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    style.bare(ax)
    ax.set_title('Crhr2, Reid library 0')
    fig.colorbar(sc, ax=ax, shrink=0.6, label='Crhr2 (Reid units)')
    style.panel_label(ax, 'b', x=-0.05)
    fig.tight_layout()
    stats.to_csv(out / 'crhr2_by_supertype.csv')
    return style.save(fig, out / 'crhr2', close=True), stats, held_out, lsx_reid


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', type=Path, help='folder with the LS_MERFISH tables')
    p.add_argument('--out', type=Path, default=Path('figures/merfish'))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    abc, reid, genes = merfish.load(args.folder)
    print(f'ABC {len(abc):,} cells, Reid {len(reid):,} cells, {len(genes)} shared genes')

    clf, held_out = merfish.fit_transfer(abc, genes, 'subclass')
    print(f'Subclass classifier: {len(clf.classes_)} subclasses, '
          f'ABC held-out accuracy {held_out:.1%}')
    reid['abc_subclass'], reid['subclass_confidence'] = merfish.transfer(clf, reid, genes)
    subclass_to_class = abc.drop_duplicates('subclass').set_index('subclass')['class']
    reid['abc_class'] = reid['abc_subclass'].map(subclass_to_class)
    print(f'Reid confidence: median {reid["subclass_confidence"].median():.2f}, '
          f'{(reid["subclass_confidence"] < 0.5).mean():.1%} of cells below 0.5')

    _, stats = overview(abc, reid, genes, subclass_to_class, args.out)
    print(f'Mean gene level, Spearman rho {stats["level_rho"]:.2f}; '
          f'gene-gene correlations agree r = {stats["coexpression_r"]:.2f}')
    _, table = clusters(abc, reid, genes, args.out)
    print(f'Leiden clusters where profile match and majority label agree: '
          f'{table["agree"].sum()}/{len(table)}')
    print(table[['n_cells', 'best_profile_match', 'profile_r', 'majority_label',
                 'majority_fraction']].round(2).to_string())
    space(abc, reid, args.out)
    reid['section'] = merfish.find_sections(reid)
    _, sections = ap_position(abc, reid, args.out)
    print(f'{sections.shape[0]} Reid sections; best-matching ABC section for each:')
    print(sections.round(2).to_string())
    _, crhr2_stats, st_acc, lsx = crhr2(abc, reid, genes, args.out)
    print(f'LSX supertype classifier: ABC held-out accuracy {st_acc:.1%}')
    print(crhr2_stats.sort_values('frac_high', ascending=False).head(12).round(3).to_string())

    cells = reid[['cell_id', 'library_id', 'region', 'section', 'leiden_0.8', 'abc_class', 'abc_subclass',
                  'subclass_confidence']].join(lsx[['abc_supertype', 'supertype_confidence']])
    cells.to_parquet(args.out / 'reid_abc_labels.parquet')
    print(f'Wrote figures and tables to {args.out}/')


if __name__ == '__main__':
    main()
