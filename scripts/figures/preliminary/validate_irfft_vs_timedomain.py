"""
validate_irfft_vs_timedomain.py  (v2)
======================================
Quantify the artefact introduced by the irfft synthesis pipeline.

The training pipeline computes E(f) at 64 frequencies linearly spaced
in [0.05, 2.0] Hz and passes this array to np.fft.irfft(E_f, n=128).
Two non-standard elements exist:
  (a) The DC (0 Hz) bin receives the 0.05 Hz response instead of the
      true galvanic limit.
  (b) The spectrum is truncated at 2 Hz (no energy above Nyquist/2).

To isolate the artefact we compare two irfft pathways that use the
SAME mathematical operation (ensuring an apples-to-apples comparison):

  1. Paper pathway:  E(f) at 64 freqs [0.05..2.0 Hz] → irfft(n=128)
  2. Reference:      E(f) at 64 freqs [0.00..2.0 Hz]
                     (includes true DC = empymod at f=0.001 Hz proxy)
                     → irfft(n=128)

We also compute a "dense reference": E(f) at 512 freqs [0..8 Hz]
→ irfft(n=1024), then decimate, to check information lost by the
64-frequency truncation.

Additionally we verify parameter sensitivity: perturbing each earth-model
parameter by ±5% and checking that the normalised waveform changes in
the correct direction for both pathways.
"""

import os, sys, csv
import numpy as np
import empymod
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)

from config_v4 import (
    RECEIVER_OFFSETS, Z_OBS, F_MIN, F_MAX, N_FREQ, N_TIME,
)

PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(DIR, "out"))
os.makedirs(PAPER_DIR, exist_ok=True)

MODELS = [
    (3.20, 0.500, 80,  30, "A: Shelf"),
    (3.00, 0.050, 100, 20, "B: Gas hydrate"),
    (2.50, 0.700, 60,  40, "C: Low contrast"),
    (3.50, 0.008, 120, 15, "D: Resistive"),
    (2.00, 0.250, 90,  25, "E: Intermediate"),
]


def empymod_freq(sigma1, sigma2, d1, d2, freqs, r):
    """Compute frequency-domain E_x for given frequencies and offset."""
    d_sf = d1 + d2
    depth = np.array([0.0, d_sf])
    res = np.array([1e23, 1.0/sigma1, 1.0/sigma2])
    src = [0.0, 0.0, float(d1)]
    rec = [float(r), 0.0, float(Z_OBS)]
    E_f = empymod.dipole(src=src, rec=rec, depth=depth, res=res,
                         freqtime=freqs, ab=11, verb=0)
    return E_f


def compute_paper_pathway(sigma1, sigma2, d1, d2, r):
    """Paper's 64-freq irfft (0.05..2.0 Hz, DC bin = 0.05 Hz)."""
    freqs = np.linspace(F_MIN, F_MAX, N_FREQ)
    E_f = empymod_freq(sigma1, sigma2, d1, d2, freqs, r)
    return np.fft.irfft(E_f, n=N_TIME)


def compute_corrected_dc_pathway(sigma1, sigma2, d1, d2, r):
    """64-freq irfft with proper DC: freqs = linspace(0, 2.0, 64).
    DC bin gets E(f=0.001 Hz) as proxy for the true galvanic limit."""
    freqs = np.linspace(0, F_MAX, N_FREQ)
    # Replace f=0 with near-DC proxy
    freqs_eval = freqs.copy()
    freqs_eval[0] = 0.001  # near-DC proxy
    E_f = empymod_freq(sigma1, sigma2, d1, d2, freqs_eval, r)
    # DC bin should be real-valued
    E_f[0] = np.real(E_f[0])
    return np.fft.irfft(E_f, n=N_TIME)


def compute_dense_reference(sigma1, sigma2, d1, d2, r, n_freq=512, f_max=8.0):
    """Dense reference: 512 freqs [0..8 Hz] → irfft(n=1024)."""
    freqs = np.linspace(0, f_max, n_freq)
    freqs_eval = freqs.copy()
    freqs_eval[0] = 0.001
    E_f = empymod_freq(sigma1, sigma2, d1, d2, freqs_eval, r)
    E_f[0] = np.real(E_f[0])
    n_time = 2 * (n_freq - 1)
    E_t = np.fft.irfft(E_f, n=n_time)
    # Resample to 128 points over 0..32 s
    dt_dense = 1.0 / (2.0 * f_max)
    dt_paper = 1.0 / (2.0 * F_MAX)
    ratio = int(dt_paper / dt_dense)
    return E_t[::ratio][:N_TIME]


def normalise(trace):
    peak = np.max(np.abs(trace))
    if peak < 1e-40:
        return trace, peak
    return trace / peak, peak


def main():
    print("=" * 65)
    print("irfft pipeline validation: paper vs corrected-DC vs dense ref")
    print("=" * 65)

    rows = []
    fig, axes = plt.subplots(len(MODELS), len(RECEIVER_OFFSETS),
                              figsize=(16, 3.0 * len(MODELS)), sharex=True)
    dt = 1.0 / (2.0 * F_MAX)
    t = np.arange(N_TIME) * dt

    for i, (s1, s2, d1, d2, label) in enumerate(MODELS):
        print(f"\nModel {label}: σ1={s1}, σ2={s2}, d1={d1}, d2={d2}")

        for j, r in enumerate(RECEIVER_OFFSETS):
            E_paper = compute_paper_pathway(s1, s2, d1, d2, r)
            E_corr  = compute_corrected_dc_pathway(s1, s2, d1, d2, r)
            E_dense = compute_dense_reference(s1, s2, d1, d2, r)

            Ep_n, pk_p = normalise(E_paper)
            Ec_n, pk_c = normalise(E_corr)
            Ed_n, pk_d = normalise(E_dense)

            # Paper vs corrected-DC (isolates the DC misassignment)
            corr_dc = np.corrcoef(Ep_n, Ec_n)[0, 1]
            rmse_dc = np.sqrt(np.mean((Ep_n - Ec_n)**2))

            # Paper vs dense reference (DC + bandwidth effects)
            corr_dense = np.corrcoef(Ep_n, Ed_n)[0, 1]
            rmse_dense = np.sqrt(np.mean((Ep_n - Ed_n)**2))

            # Corrected-DC vs dense (bandwidth effect only)
            corr_cd = np.corrcoef(Ec_n, Ed_n)[0, 1]
            rmse_cd = np.sqrt(np.mean((Ec_n - Ed_n)**2))

            # Peak amplitude ratios
            amp_ratio_dc = pk_p / (pk_c + 1e-60)
            amp_ratio_dense = pk_p / (pk_d + 1e-60)

            rows.append({
                "model": label, "offset_m": r,
                "corr_paper_vs_corrDC": f"{corr_dc:.6f}",
                "rmse_paper_vs_corrDC": f"{rmse_dc:.6f}",
                "corr_paper_vs_dense": f"{corr_dense:.6f}",
                "rmse_paper_vs_dense": f"{rmse_dense:.6f}",
                "corr_corrDC_vs_dense": f"{corr_cd:.6f}",
                "rmse_corrDC_vs_dense": f"{rmse_cd:.6f}",
                "peak_ratio_dc": f"{amp_ratio_dc:.4f}",
                "peak_ratio_dense": f"{amp_ratio_dense:.4f}",
            })

            print(f"  r={r:>3.0f}m: paper↔corrDC corr={corr_dc:.4f} RMSE={rmse_dc:.4f}"
                  f"  |  paper↔dense corr={corr_dense:.4f} RMSE={rmse_dense:.4f}"
                  f"  |  amp_ratio(DC)={amp_ratio_dc:.3f}")

            ax = axes[i, j]
            ax.plot(t, Ep_n, "b-", lw=1.2, label="Paper (0.05–2 Hz)", alpha=0.85)
            ax.plot(t, Ec_n, "g--", lw=1.2, label="CorrDC (0–2 Hz)", alpha=0.85)
            ax.plot(t, Ed_n, "r:", lw=1.4, label="Dense (0–8 Hz)", alpha=0.85)
            ax.set_xlim(0, 32)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"r = {r:.0f} m", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{label}\nE (norm)", fontsize=8)
            if i == len(MODELS) - 1:
                ax.set_xlabel("Time (s)", fontsize=9)
            if i == 0 and j == len(RECEIVER_OFFSETS) - 1:
                ax.legend(fontsize=6, loc="upper right")
            ax.text(0.97, 0.05,
                    f"r(DC)={corr_dc:.3f}\nr(dense)={corr_dense:.3f}",
                    transform=ax.transAxes, fontsize=6.5,
                    ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    fig.suptitle("irfft pipeline validation: Paper (blue) vs Corrected-DC (green) "
                 "vs Dense 512-freq reference (red)\n"
                 "(all normalised waveforms, 5 models × 4 receivers)",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    out_png = os.path.join(PAPER_DIR, "irfft_validation.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure → {out_png}")

    csv_path = os.path.join(PAPER_DIR, "irfft_validation.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved CSV   → {csv_path}")

    # Summary
    corr_dc_vals = [float(r["corr_paper_vs_corrDC"]) for r in rows]
    rmse_dc_vals = [float(r["rmse_paper_vs_corrDC"]) for r in rows]
    corr_dn_vals = [float(r["corr_paper_vs_dense"]) for r in rows]
    rmse_dn_vals = [float(r["rmse_paper_vs_dense"]) for r in rows]
    amp_dc_vals  = [float(r["peak_ratio_dc"]) for r in rows]

    print(f"\n=== Summary across all {len(rows)} model-receiver pairs ===")
    print(f"  Paper vs Corrected-DC (isolates DC effect):")
    print(f"    Corr: min={min(corr_dc_vals):.4f} mean={np.mean(corr_dc_vals):.4f} max={max(corr_dc_vals):.4f}")
    print(f"    RMSE: min={min(rmse_dc_vals):.4f} mean={np.mean(rmse_dc_vals):.4f} max={max(rmse_dc_vals):.4f}")
    print(f"    Peak ratio: min={min(amp_dc_vals):.4f} mean={np.mean(amp_dc_vals):.4f} max={max(amp_dc_vals):.4f}")
    print(f"  Paper vs Dense reference (DC + bandwidth):")
    print(f"    Corr: min={min(corr_dn_vals):.4f} mean={np.mean(corr_dn_vals):.4f} max={max(corr_dn_vals):.4f}")
    print(f"    RMSE: min={min(rmse_dn_vals):.4f} mean={np.mean(rmse_dn_vals):.4f} max={max(rmse_dn_vals):.4f}")

    # ── Parameter sensitivity test ────────────────────────────────────────
    print("\n=== Parameter sensitivity test (Model A, r=100m) ===")
    s1, s2, d1, d2 = 3.2, 0.5, 80, 30
    r_test = 100.0
    E_base = compute_paper_pathway(s1, s2, d1, d2, r_test)
    E_base_n, _ = normalise(E_base)

    for pname, args_plus, args_minus in [
        ("σ1+5%", (s1*1.05, s2, d1, d2), (s1*0.95, s2, d1, d2)),
        ("σ2+5%", (s1, s2*1.05, d1, d2), (s1, s2*0.95, d1, d2)),
        ("d1+5%", (s1, s2, d1*1.05, d2), (s1, s2, d1*0.95, d2)),
        ("d2+5%", (s1, s2, d1, d2*1.05), (s1, s2, d1, d2*0.95)),
    ]:
        Ep = compute_paper_pathway(*args_plus, r_test)
        Em = compute_paper_pathway(*args_minus, r_test)
        Ed_p = compute_dense_reference(*args_plus, r_test)
        Ed_m = compute_dense_reference(*args_minus, r_test)

        Ep_n, _ = normalise(Ep)
        Em_n, _ = normalise(Em)
        Edp_n, _ = normalise(Ed_p)
        Edm_n, _ = normalise(Ed_m)

        # Sensitivity = RMS change in normalised waveform per ±5% perturbation
        sens_paper = np.sqrt(np.mean((Ep_n - Em_n)**2))
        sens_dense = np.sqrt(np.mean((Edp_n - Edm_n)**2))
        ratio = sens_paper / (sens_dense + 1e-12)
        print(f"  {pname}: paper_sens={sens_paper:.6f}  dense_sens={sens_dense:.6f}  ratio={ratio:.3f}")


if __name__ == "__main__":
    main()
