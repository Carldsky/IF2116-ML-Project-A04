"""Gaya grafik dan penyimpanan gambar."""
import matplotlib.pyplot as plt

from .data_preprocessing import RESULTS_DIR

BIRU, ABU, ORANYE = "#1f5a99", "#9aa3ad", "#d1661f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "figure.dpi": 100})


def save_fig(nama):
    d = RESULTS_DIR / "figures"
    d.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(d / nama, dpi=180)
    print(f"[grafik] results/figures/{nama}")
    plt.show()


def rmse_dotplot(df, ref=None, ref_label="", highlight=()):
    """Titik = rata-rata RMSE, garis = simpangan baku antar-fold."""
    u = df.sort_values("CV RMSE", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(u) + 1.2))
    for i, r in u.iterrows():
        w = ORANYE if r["ID"] in highlight else BIRU
        ax.errorbar(r["CV RMSE"], i, xerr=r["CV RMSE std"], fmt="o", color=w, capsize=3)
        ax.text(r["CV RMSE"] + r["CV RMSE std"] + 0.015, i, f"{r['CV RMSE']:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(u)), u["ID"] + "  " + u["Model"])
    if ref is not None:
        ax.axvline(ref, color=ABU, ls="--")
        ax.text(ref, len(u) - 0.35, ref_label, color="#555", fontsize=8.5, ha="center")
    ax.set_ylim(-0.6, len(u) - 0.1)
    ax.set_xlabel("RMSE validasi silang (lebih kecil lebih baik)")
    return ax
