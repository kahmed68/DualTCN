"""Redraw Supplementary Figs S1 (irfft validation), S2 (field-representative models) and S4 (pseudo-2D line)
in the common style (dualtcn.mplstyle). The data are those of the preliminary study:
  S2, S4: CSV files of the preliminary study in preliminary/data/; no network is rerun.
  S1: waveforms recomputed with the functions of preliminary/validate_irfft_vs_timedomain.py (empymod, 20
      model-receiver pairs); the correlations are checked against preliminary/data/irfft_validation.csv.
Usage: python fig_supp_legacy.py OUTDIR   (writes irfft_validation.{pdf,png}, field_validation.{pdf,png},
pseudo2d_survey.{pdf,png} and prints the check values)."""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(HERE, 'dualtcn.mplstyle'))
V1 = os.environ.get('DUALTCN_PRELIM', os.path.join(HERE, 'preliminary'))
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
C = dict(blue='#0072B2', red='#D55E00', green='#009E73', orange='#E69F00', grey='0.45')
FIGW = 7.2  # inches, Elsevier full width is 190 mm = 7.48 in


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=600 if ext == 'png' else None)
    plt.close(fig)
    print('saved', name)


# ---------------------------------------------------------------- S2: field-representative models
def fig_field():
    rows = list(csv.DictReader(open(os.path.join(V1, 'data', 'field_validation.csv'))))
    models = [('A', 'Shelf'), ('B', 'Gas hydrate'), ('C', 'Low contrast'), ('D', 'Resistive basement'),
              ('E', 'Intermediate')]
    par = {}
    for r in rows:
        if r['model_label'].startswith('MEAN'):
            mape = float(r['rel_pct']); continue
        par.setdefault(r['model_label'][0], {})[r['param'].split()[0]] = (float(r['true']), float(r['pred']))
    assert abs(mape - 12.1) < 0.05, mape
    z = np.linspace(0, 250, 2001)
    fig, axs = plt.subplots(1, 5, figsize=(FIGW, 2.9), sharey=True)
    for ax, (k, name) in zip(axs, models):
        p = par[k]
        for which, col, ls, lab in ((0, C['blue'], '-', 'True'), (1, C['red'], '--', 'Predicted')):
            s1, s2, d1, d2 = (p[q][which] for q in ('sigma1', 'sigma2', 'd1', 'd2'))
            ax.plot(np.where(z < d1 + d2, s1, s2), z, color=col, ls=ls, label=lab)
        e1 = 100 * abs(p['sigma1'][1] - p['sigma1'][0]) / p['sigma1'][0]
        e2 = 100 * abs(p['d2'][1] - p['d2'][0]) / p['d2'][0]
        print(f'  S2 model {k}: sigma1 err {e1:.1f}%  d2 err {e2:.1f}%  d2 true {p["d2"][0]} pred {p["d2"][1]:.2f}')
        ax.set_title(f'({k.lower()}) Model {k}\n{name}', fontsize=8)
        ax.text(0.04, 0.03, f'$\\sigma_1$: {e1:.1f}%\n$d_2$: {e2:.1f}%', transform=ax.transAxes, fontsize=7,
                va='bottom', ha='left', bbox=dict(fc='white', ec='0.7', lw=0.5, pad=1.5))
        ax.set_xscale('log'); ax.set_xlim(2e-3, 10); ax.set_ylim(250, 0); ax.set_xticks([1e-2, 1e-1, 1, 10])
        ax.set_xlabel(r'$\sigma$ (S/m)')
    axs[0].set_ylabel('Depth (m)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1))
    save(fig, 'field_validation')


# ---------------------------------------------------------------- S4: pseudo-2D line
def fig_pseudo2d():
    D = np.genfromtxt(os.path.join(V1, 'data', 'pseudo2d_survey.csv'), delimiter=',', names=True)
    x = D['station_x_m']; xk = x / 1000
    # check against Table S12
    body = (x >= 1200) & (x <= 2800)
    mape = lambda a, b, m=slice(None): 100 * np.mean(np.abs(a[m] - b[m]) / (np.abs(b[m]) + 1e-10))
    for q in ('sigma1', 'sigma2', 'd1', 'd2'):
        t, r, s = D[q + '_true'], D[q + '_raw'], D[q + '_smooth']
        r2 = 1 - np.sum((s - t) ** 2) / np.sum((t - t.mean()) ** 2)
        print(f'  S4 {q}: MAPE raw {mape(r, t):.1f}  smooth {mape(s, t):.1f}  R2 {r2:.3f}')
    t, r, s = D['sigma2_true'], D['sigma2_raw'], D['sigma2_smooth']
    print(f'  S4 sigma2 in body raw {mape(r, t, body):.1f} smooth {mape(s, t, body):.1f}; '
          f'background raw {mape(r, t, ~body):.1f} smooth {mape(s, t, ~body):.1f}')

    zz = np.linspace(0, 250, 251)
    def section(tag):
        s1, s2, d1, d2 = (D[q + tag] for q in ('sigma1', 'sigma2', 'd1', 'd2'))
        return np.log10(np.where(zz[:, None] < (d1 + d2)[None, :], s1[None, :], s2[None, :])), d1, d1 + d2

    fig = plt.figure(figsize=(FIGW, 8.4))
    gs = fig.add_gridspec(5, 2, width_ratios=[1, 0.025], hspace=0.55, wspace=0.04)
    for i, (tag, title, l1, l2) in enumerate((('_true', '(a) True section', 'Seafloor', 'Source'),
                                              ('_smooth', '(b) DualTCN section (median filter, 7 stations)',
                                               'Predicted seafloor', 'Predicted source'))):
        ax = fig.add_subplot(gs[i, 0])
        sec, d1, dsf = section(tag)
        im = ax.pcolormesh(xk, zz, sec, cmap='viridis', vmin=-3.0, vmax=0.8, shading='auto', rasterized=True)
        ax.plot(xk, dsf, color='k', ls='--', lw=1.0, label=l1)
        ax.plot(xk, d1, color='w', ls=':', lw=1.0, label=l2)
        ax.set_ylim(250, 0); ax.set_ylabel('Depth (m)'); ax.set_title(title, loc='left')
        ax.grid(False); ax.tick_params(labelbottom=False)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[i, 1])); cb.set_label(r'$\log_{10}\sigma$ (S/m)')

    ax = fig.add_subplot(gs[2, 0])
    ax.semilogy(xk, t, color=C['blue'], label=r'True $\sigma_2$')
    ax.semilogy(xk, r, color=C['red'], lw=0.8, alpha=0.4, label='Predicted (raw)')
    ax.semilogy(xk, s, color=C['red'], ls='--', label='Predicted (filtered)')
    ax.set_ylabel(r'$\sigma_2$ (S/m)'); ax.set_title(r'(c) $\sigma_2$', loc='left')
    ax.tick_params(labelbottom=False)
    ax.legend(fontsize=7, ncol=3, loc='lower right', bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)

    ax = fig.add_subplot(gs[3, 0])
    ax.plot(xk, D['d1_true'], color=C['blue'], label=r'True $d_1$')
    ax.plot(xk, D['d1_smooth'], color=C['blue'], ls='--', label=r'Predicted $d_1$')
    ax.plot(xk, D['d2_true'], color=C['green'], label=r'True $d_2$')
    ax.plot(xk, D['d2_smooth'], color=C['green'], ls='--', label=r'Predicted $d_2$')
    ax.set_ylabel('Distance (m)'); ax.set_title(r'(d) $d_1$ and $d_2$', loc='left')
    ax.tick_params(labelbottom=False)
    ax.legend(fontsize=7, ncol=4, loc='lower right', bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)

    ax = fig.add_subplot(gs[4, 0])
    e_s2 = 100 * np.abs(s - t) / t
    e_d2 = 100 * np.abs(D['d2_smooth'] - D['d2_true']) / D['d2_true']
    for b in (1.2, 2.8):
        ax.axvspan(b - 0.1, b + 0.1, color=C['orange'], alpha=0.25, lw=0)
    ax.plot(xk, e_s2, color=C['red'], label=r'$\sigma_2$')
    ax.plot(xk, e_d2, color=C['green'], label=r'$d_2$')
    ax.set_ylim(0, min(200, 1.1 * max(e_s2.max(), e_d2.max())))
    ax.set_xlabel('Distance along the line (km)'); ax.set_ylabel('Error (%)')
    ax.set_title('(e) Error per station', loc='left')
    ax.legend(fontsize=7, ncol=2, loc='lower right', bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
    for a in fig.axes:
        if a.get_label() != '<colorbar>':
            a.set_xlim(xk[0], xk[-1]) if a.get_xlim()[1] > 1 else None
    save(fig, 'pseudo2d_survey')


# ---------------------------------------------------------------- S1: irfft validation
def fig_irfft():
    sys.path.insert(0, V1)
    import validate_irfft_vs_timedomain as v  # functions of the v1 script, unchanged
    ref = list(csv.DictReader(open(os.path.join(V1, 'data', 'irfft_validation.csv'))))
    t = np.arange(v.N_TIME) / (2.0 * v.F_MAX)
    NAMES = dict(A='Shelf', B='Gas hydrate', C='Low contrast', D='Resistive basement', E='Intermediate')  # Table S10
    fig, axs = plt.subplots(len(v.MODELS), len(v.RECEIVER_OFFSETS), figsize=(FIGW, 8.0), sharex=True, sharey=True)
    k = 0; worst = 0.0
    for i, (s1, s2, d1, d2, label) in enumerate(v.MODELS):
        for j, r in enumerate(v.RECEIVER_OFFSETS):
            ep, _ = v.normalise(v.compute_paper_pathway(s1, s2, d1, d2, r))
            ec, _ = v.normalise(v.compute_corrected_dc_pathway(s1, s2, d1, d2, r))
            ed, _ = v.normalise(v.compute_dense_reference(s1, s2, d1, d2, r))
            c_dc, c_de = np.corrcoef(ep, ec)[0, 1], np.corrcoef(ep, ed)[0, 1]
            worst = max(worst, abs(c_dc - float(ref[k]['corr_paper_vs_corrDC'])),
                        abs(c_de - float(ref[k]['corr_paper_vs_dense'])))
            k += 1
            ax = axs[i, j]
            ts = np.where(t >= 16, t - 32, t); o = np.argsort(ts)  # periodic trace, negative times = end of window
            ax.plot(ts[o], ep[o], color=C['blue'], lw=1.1, marker='o', ms=1.8)
            ax.plot(ts[o], ec[o], color=C['green'], ls='--', lw=1.1)
            ax.plot(ts[o], ed[o], color=C['red'], ls=':', lw=1.3)
            ax.set_xlim(-4, 4); ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_ylim(-1.15, 1.85); ax.set_yticks([-1, 0, 1])
            ax.text(0.03, 0.97, f'$r_\\mathrm{{DC}} = {c_dc:.4f}$\n$r_\\mathrm{{dense}} = {c_de:.3f}$',
                    transform=ax.transAxes, fontsize=7.5, ha='left', va='top',
                    bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5))
            if i == 0:
                ax.set_title(f'Offset {r:.0f} m')
            if j == 0:
                m = label.split(': ')[0]
                ax.set_ylabel(f'Model {m}\n{NAMES[m]}', fontsize=8)
            if i == len(v.MODELS) - 1:
                ax.set_xlabel('Time (s)')
    print(f'  S1: max |corr - stored csv| = {worst:.2e}')
    h = [Line2D([], [], color=C['blue']), Line2D([], [], color=C['green'], ls='--'),
         Line2D([], [], color=C['red'], ls=':', lw=1.3)]
    fig.legend(h, ['Preliminary generator (0.05 to 2 Hz)', 'Corrected DC (0 to 2 Hz)', 'Dense reference (0 to 8 Hz)'],
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.supylabel('Normalized $E_x$', fontsize=9, x=0.005)
    fig.tight_layout(rect=(0.02, 0, 1, 0.965), h_pad=0.4, w_pad=0.3)
    save(fig, 'irfft_validation')


if __name__ == '__main__':
    fig_field()
    fig_pseudo2d()
    fig_irfft()
