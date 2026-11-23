"""
ADIM 4 - Ara rapor icin sekiller (Ingilizce etiketli) ve ek veri analizleri

Ne yapar?
 1. Veri analizi: uzun kuyruk, kullanici etkinligi, kesif egilimi dagilimi  -> fig_data.pdf
    + ek sayilar (zaman araligi, puan dagilimi, gruplara gore film turleri,
      etkinlik ile kesif egilimi iliskisi)                                     -> adim4_ek_analizler.txt
 2. Grup paylari: kullanici gecmisi vs. EnPopuler / BPR-MF / CP                 -> fig_composition.pdf
 3. lambda taramasi (Adim 3): dogruluk-kalibrasyon dengesi                     -> fig_tradeoff.pdf
 4. Grup bazli lambda (Adim 5a): tek lambda egrisi ve grup noktalari           -> fig_group_lambda.pdf
Yeni deney YOK: sadece Adim 1-5a ciktilarini okur ve cizer.

Kurulum: pip install numpy pandas matplotlib scipy
Calistirma (depo kok klasorunden, birkac saniye):
  python kod/adim4_rapor_sekilleri.py --raw-dir veri/ml-1m --veri-dir veri/adim1 \
      --sonuclar sonuclar --sekil-dir raporlar/ara_rapor/figures --out-dir sonuclar/adim4
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# Renkler: populerlik gruplari icin sabit 3 renk (her sekilde ayni anlam).
# Renk korlugu testinden gecti (tum ciftler). Metinler her zaman koyu/gri murekkep.
C_HEAD, C_MID, C_TAIL = "#2a78d6", "#eb6834", "#1baf7a"
C_EMPH = "#6250d6"                          # kalibrasyon hatasi (JS) cizgisi
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e4e3df"
COL_W, TEXT_W = 3.5, 7.16                   # IEEE: sutun / sayfa genisligi (inc)
GRUPLAR = ["populer", "orta", "az_bilinen"]
ETIKET = {"populer": "Head", "orta": "Mid", "az_bilinen": "Tail"}
RENK = {"populer": C_HEAD, "orta": C_MID, "az_bilinen": C_TAIL}
SECILEN_LAMBDA = 0.8                        # Adim 3'te dogrulamada secilen

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.3, "lines.markersize": 3.5,
    "legend.frameon": False, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def baslik(ax, metin):
    ax.set_title(metin, loc="left", fontsize=8, color=INK, pad=4)


PNG_DIR = None                              # main() ayarlar: PNG onizlemeleri sonuclar/adim4'e


def kaydet(fig, yol):
    # bbox "tight" KULLANILMAZ: sekil tam IEEE genisliginde kalsin, LaTeX'te olceklenmesin (yazilar 7-8 pt)
    fig.savefig(yol)
    if PNG_DIR:
        fig.savefig(os.path.join(PNG_DIR, os.path.basename(yol).replace(".pdf", ".png")), dpi=200)
    plt.close(fig)


def oku_enpopuler(yol):
    """adim2_ozet.txt icindeki TEST tablosundan EnPopuler satirini okur."""
    satirlar = open(yol, encoding="utf-8").read().splitlines()
    bas = next(i for i, s in enumerate(satirlar) if s.startswith("--- TEST"))
    kolon = satirlar[bas + 1].split()
    for s in satirlar[bas + 2:]:
        if s.startswith("EnPopuler"):
            return dict(zip(kolon, map(float, s.split()[1:])))
    raise ValueError("EnPopuler satiri bulunamadi")


def sekil_veri(r, fg, pr, kg_sinir, yol):
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_W, 2.1), layout="constrained")
    # (a) uzun kuyruk: film sirasi vs egitimdeki etkilesim sayisi
    sira = np.arange(1, len(fg) + 1)
    for g in GRUPLAR:
        m = (fg.grup == g).values
        ax[0].scatter(sira[m], fg.sayi.values[m], s=2.5, color=RENK[g], lw=0, rasterized=True,
                      label=f"{ETIKET[g]} ({m.sum():,} items)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Item rank (1 = most popular)"); ax[0].set_ylabel("Training interactions")
    leg = ax[0].legend(loc="lower left", markerscale=3, handletextpad=0.3, borderaxespad=0.2)
    baslik(ax[0], "(a) Item popularity (long tail)")
    # (b) kullanici etkinligi
    n_u = r.groupby("u").size()
    kutular = np.logspace(np.log10(n_u.min()), np.log10(n_u.max()), 40)
    ax[1].hist(n_u.values, bins=kutular, color=INK3, edgecolor="white", linewidth=0.3)
    ax[1].set_xscale("log")
    med = n_u.median()
    ax[1].axvline(med, color=INK, lw=0.9, ls="--")
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.12)
    ax[1].text(med * 1.1, ax[1].get_ylim()[1] * 0.98, f"median = {med:.0f}", fontsize=7, color=INK, va="top")
    ax[1].set_xlabel("Interactions per user"); ax[1].set_ylabel("Users")
    baslik(ax[1], "(b) User activity")
    # (c) kesif egilimi (gecmisteki az bilinen payi) ve 3 esit grup
    x = pr.kesif_egilimi.values
    ax[2].hist(x, bins=np.arange(0, 0.80001, 0.02), color=C_TAIL, edgecolor="white", linewidth=0.3)
    ust = ax[2].get_ylim()[1] * 1.16
    ax[2].set_ylim(0, ust)
    for s in kg_sinir:
        ax[2].axvline(s, color=INK, lw=0.9, ls="--", ymax=0.88)
    for xm, ad in zip([kg_sinir[0] / 2, sum(kg_sinir) / 2, kg_sinir[1] + 0.07], ["low", "mid", "high"]):
        ax[2].text(xm, ust * 0.985, ad, ha="center", va="top", fontsize=6.5, color=INK)
    ax[2].set_xlabel("Tail share in user profile (exploration)"); ax[2].set_ylabel("Users")
    baslik(ax[2], "(c) Users' exploration tendency")
    kaydet(fig, yol)


def sekil_paylar(satirlar, yol):
    """satirlar: [(ad, {grup: pay})] yukaridan asagi."""
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    fig.subplots_adjust(left=0.30, right=0.87, top=0.84, bottom=0.21)
    y = np.arange(len(satirlar))[::-1]
    for yi, (ad, p) in zip(y, satirlar):
        sol = 0.0
        for g in GRUPLAR:
            w = p[g]
            ax.barh(yi, w, left=sol, height=0.62, color=RENK[g], edgecolor="white", linewidth=1.0,
                    label=ETIKET[g] if yi == y[0] else None)
            if g != "az_bilinen" and w >= 0.08:
                ax.text(sol + w / 2, yi, f"{w * 100:.0f}%", ha="center", va="center", fontsize=6.5, color="white")
            sol += w
        ax.text(1.015, yi, f"{p['az_bilinen'] * 100:.1f}%", ha="left", va="center", fontsize=7, color=INK)
    ax.text(1.015, y[0] + 0.62, "Tail", ha="left", va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, [s[0] for s in satirlar])
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(False); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of top-10 slots (test)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.1, handlelength=1.0)
    kaydet(fig, yol)


def sekil_denge(v, t, gecmis, yol):
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_W, 2.2), layout="constrained")
    # (a) NDCG (lambda=0'a oranla) vs az bilinen payi
    for d, renk, ad, mk in [(t, INK, "Test", "o"), (v, INK3, "Validation", "s")]:
        rel = d["NDCG@10"] / d.loc[0.0, "NDCG@10"] * 100
        ax[0].plot(d["pay_az_bilinen"] * 100, rel, marker=mk, ms=2.6, color=renk, label=ad)
        ax[0].plot(d.loc[SECILEN_LAMBDA, "pay_az_bilinen"] * 100, rel[SECILEN_LAMBDA], "*", ms=9, color=renk,
                   mec="white", mew=0.5, zorder=5)
    ax[0].axhline(95, color=INK2, lw=0.8, ls="--")
    ax[0].text(15.6, 95.3, "5% budget", fontsize=6.5, color=INK2, ha="right", va="bottom")
    rel_t = t["NDCG@10"] / t.loc[0.0, "NDCG@10"] * 100
    for lam, dx, dy, va in [(0.0, 5, -3, "center"), (SECILEN_LAMBDA, -4, -5, "top"), (1.0, -6, 1, "center")]:
        ax[0].annotate(f"$\\lambda$={lam:g}", (t.loc[lam, "pay_az_bilinen"] * 100, rel_t[lam]),
                       xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=INK,
                       ha="left" if dx > 0 else "right", va=va)
    ax[0].set_xlabel("Tail share in top-10 (%)"); ax[0].set_ylabel("NDCG@10 (% of $\\lambda$=0)")
    ax[0].legend(loc="lower left", borderaxespad=0.2)
    baslik(ax[0], "(a) Accuracy vs. tail exposure")
    # (b) grup paylari vs lambda (test), kesikli = kullanici gecmisi (hedef)
    for g in GRUPLAR:
        ax[1].plot(t.index, t[f"pay_{g}"] * 100, marker="o", ms=2.2, color=RENK[g], label=ETIKET[g])
        ax[1].axhline(gecmis[g] * 100, color=RENK[g], lw=0.9, ls="--")
    ax[1].axvline(SECILEN_LAMBDA, color=INK2, lw=0.8, ls=":")
    ax[1].set_xlabel("$\\lambda$"); ax[1].set_ylabel("Share of top-10 slots (%)")
    ax[1].set_ylim(0, 75)
    ax[1].legend(loc="upper left", ncol=3, borderaxespad=0.2, handlelength=1.2, columnspacing=0.8)
    baslik(ax[1], "(b) Popularity-group shares")
    # (c) lambda=0'a gore yuzde degisim (tek eksen)
    olcu = [("NDCG@10", "NDCG@10", INK, "-", "o"), ("Recall@10", "Recall@10", INK2, "--", None),
            ("katalog_kapsami", "Coverage", INK2, "-.", "s"), ("kalibrasyon_hatasi_JS", "Miscalibration (JS)", C_EMPH, "-", "^")]
    for kol, ad, renk, ls, mk in olcu:
        deg = (t[kol] / t.loc[0.0, kol] - 1) * 100
        ax[2].plot(t.index, deg, ls=ls, marker=mk, ms=2.2, color=renk, label=ad)
    ax[2].axhline(0, color=INK2, lw=0.6)
    ax[2].axvline(SECILEN_LAMBDA, color=INK2, lw=0.8, ls=":")
    ax[2].set_xlabel("$\\lambda$"); ax[2].set_ylabel("Change vs. $\\lambda$=0 (%)")
    ax[2].legend(loc="lower left", borderaxespad=0.2)
    baslik(ax[2], "(c) Relative change (test)")
    kaydet(fig, yol)


def sekil_grup(t3, butce, kayip, yol):
    fig, ax = plt.subplots(2, 1, figsize=(COL_W, 3.7), layout="constrained", gridspec_kw={"height_ratios": [1.35, 1]})
    # (a) tek lambda egrisi (0.05 izgarasi + ince izgaradan secilenler) ve grup lambda noktalari
    tek = butce[butce.yontem == "tek_lambda"]
    eg = pd.concat([
        pd.DataFrame({"lam": t3.index, "ndcg": t3["NDCG@10"].values, "js": t3["kalibrasyon_hatasi_JS"].values}),
        pd.DataFrame({"lam": tek.lambda_dusuk.values, "ndcg": tek["test_NDCG@10"].values, "js": tek.test_JS.values}),
    ]).drop_duplicates("lam").sort_values("lam")
    ax[0].plot(eg.ndcg, eg.js, color=INK2, marker="o", ms=2.0, lw=1.1, label="Single $\\lambda$ (all values)")
    gr = butce[butce.yontem == "grup_lambda"]
    ax[0].plot(gr["test_NDCG@10"], gr.test_JS, ls="none", marker="D", ms=4.2, color=C_TAIL, mec="white", mew=0.5,
               label="Group $\\lambda$ (budgets 1-10%)", zorder=5)
    for _, s in gr[gr.butce.isin([0.01, 0.05, 0.10])].iterrows():
        dxy = (0, 6) if s.butce > 0.09 else (5, -9)
        ax[0].annotate(f"{s.butce * 100:.0f}%", (s["test_NDCG@10"], s.test_JS), xytext=dxy,
                       textcoords="offset points", fontsize=6.5, color=INK, ha="left" if dxy[0] else "center")
    b0 = t3.loc[0.0]
    ax[0].annotate("BPR-MF ($\\lambda$=0)", (b0["NDCG@10"], b0["kalibrasyon_hatasi_JS"]), xytext=(-9, 2),
                   textcoords="offset points", fontsize=6.5, color=INK, ha="right", va="center")
    ax[0].set_xlabel("NDCG@10 (test)"); ax[0].set_ylabel("Miscalibration JS (test)")
    ax[0].legend(loc="upper left", borderaxespad=0.2)
    baslik(ax[0], "(a) Group-wise vs. single $\\lambda$")
    # (b) kesif gruplarina gore NDCG kaybi (lambda=0'a gore)
    xg = np.arange(3)
    for k, (lam, renk) in enumerate([(SECILEN_LAMBDA, INK2), (1.0, INK3)]):
        deg = kayip[lam]
        ax[1].bar(xg + (k - 0.5) * 0.36, deg, width=0.34, color=renk, edgecolor="white", linewidth=0.8,
                  label=f"$\\lambda$ = {lam:g}")
        for xi, d in zip(xg + (k - 0.5) * 0.36, deg):
            ax[1].text(xi, d + 0.25, f"{d:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax[1].set_xticks(xg, ["Low", "Mid", "High"])
    ax[1].set_xlabel("Exploration group"); ax[1].set_ylabel("NDCG@10 loss (%)")
    ax[1].set_ylim(0, 18); ax[1].grid(axis="x", visible=False)
    ax[1].legend(loc="upper left", ncol=2, borderaxespad=0.1)
    baslik(ax[1], "(b) Accuracy cost per exploration group")
    kaydet(fig, yol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="veri/ml-1m", help="ratings.dat ve movies.dat")
    ap.add_argument("--veri-dir", default="veri/adim1", help="Adim 1 ciktilari")
    ap.add_argument("--sonuclar", default="sonuclar")
    ap.add_argument("--sekil-dir", default="raporlar/ara_rapor/figures")
    ap.add_argument("--out-dir", default="sonuclar/adim4")
    a = ap.parse_args()
    os.makedirs(a.sekil_dir, exist_ok=True); os.makedirs(a.out_dir, exist_ok=True)
    global PNG_DIR
    PNG_DIR = a.out_dir

    r = pd.read_csv(os.path.join(a.raw_dir, "ratings.dat"), sep="::", engine="python", names=["u", "i", "r", "t"])
    m = pd.read_csv(os.path.join(a.raw_dir, "movies.dat"), sep="::", engine="python",
                    names=["i", "baslik", "turler"], encoding="latin-1")
    fg = pd.read_csv(os.path.join(a.veri_dir, "film_gruplari.csv"))
    pr = pd.read_csv(os.path.join(a.veri_dir, "kullanici_profilleri.csv")).set_index("user_id").sort_index()
    t3 = pd.read_csv(os.path.join(a.sonuclar, "adim3", "adim3_lambda_tarama.csv"))
    v, t = t3[t3.veri == "valid"].set_index("lambda"), t3[t3.veri == "test"].set_index("lambda")
    butce = pd.read_csv(os.path.join(a.sonuclar, "adim5a", "adim5a_butce_tarama.csv"))
    ep = oku_enpopuler(os.path.join(a.sonuclar, "adim2", "adim2_ozet.txt"))

    # kesif gruplari: Adim 3 / 5a ile ayni (esit buyuklukte 3 dilim)
    kg = pd.qcut(pr.kesif_egilimi.rank(method="first"), 3, labels=False).values
    kg_sinir = [pr.kesif_egilimi[kg == 0].max(), pr.kesif_egilimi[kg == 1].max()]
    gecmis = {g: pr[f"p_{g}"].mean() for g in GRUPLAR}

    # ---- Ek analizler (rapordaki veri bolumu icin) ----
    n_u = r.groupby("u").size().reindex(pr.index)
    zaman = pd.to_datetime(r.t, unit="s")
    rho = spearmanr(n_u.values, pr.kesif_egilimi.values)
    tur = m.set_index("i").turler.str.get_dummies("|")
    tg = fg.set_index("item_id").join(tur, how="left")
    tur_pay = tg.groupby("grup")[tur.columns].mean().T.reindex(columns=GRUPLAR) * 100
    tur_pay["tum"] = tg[tur.columns].mean() * 100
    kayip = {lam: [(1 - t.loc[lam, f"NDCG_{ad}_kesif"] / t.loc[0.0, f"NDCG_{ad}_kesif"]) * 100
                   for ad in ["dusuk", "orta", "yuksek"]] for lam in [SECILEN_LAMBDA, 1.0]}
    satir = [
        "ADIM 4 - Ara rapor icin ek veri analizleri (yeni deney yok)",
        f"Zaman araligi: {zaman.min():%Y-%m-%d} - {zaman.max():%Y-%m-%d}; 2000 yilindaki puan payi: "
        f"{(zaman.dt.year == 2000).mean():.3f}",
        "Puan dagilimi (1-5): " + ", ".join(f"{k}: {p:.3f}" for k, p in r.r.value_counts(normalize=True).sort_index().items()),
        f"Egitimde film: {len(fg)} (soguk, sadece dogrulama/testte: {r.i.nunique() - len(fg)})",
        "Grup bazinda egitim etkilesim sayisi (min / medyan / maks):",
    ] + [f"  {g}: {fg[fg.grup == g].sayi.min()} / {fg[fg.grup == g].sayi.median():.0f} / {fg[fg.grup == g].sayi.max()}"
         for g in GRUPLAR] + [
        f"Kesif gruplari sinirlari (esit 3 dilim): {kg_sinir[0]:.3f}, {kg_sinir[1]:.3f}",
        f"Gecmisinde hic az bilinen film olmayan kullanici: {(pr.kesif_egilimi == 0).sum()}",
        f"Etkinlik (kullanici basina etkilesim) ile kesif egilimi: Spearman rho = {rho.statistic:.3f}, p = {rho.pvalue:.1e}",
        "Kesif gruplarinda medyan etkilesim sayisi: " + ", ".join(
            f"{ad}={n_u[kg == g].median():.0f}" for g, ad in enumerate(["dusuk", "orta", "yuksek"])),
        "Kullanici gecmisi ortalama grup paylari (hedef): " + ", ".join(f"{g}={gecmis[g]:.3f}" for g in GRUPLAR),
        "Test NDCG@10 kaybi (%), kesif gruplarina gore (dusuk/orta/yuksek): " + "; ".join(
            f"lambda={lam:g}: " + "/".join(f"{d:.1f}" for d in kayip[lam]) for lam in kayip),
        "",
        "Film turleri: gruptaki filmlerin yuzde kaci bu turu tasiyor (bir film birden cok turde olabilir):",
        tur_pay.round(1).sort_values("tum", ascending=False).to_string(),
    ]
    with open(os.path.join(a.out_dir, "adim4_ek_analizler.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satir) + "\n")
    print("\n".join(satir))

    # ---- Sekiller ----
    sekil_veri(r, fg, pr, kg_sinir, os.path.join(a.sekil_dir, "fig_data.pdf"))
    satirlar = [("User profiles (target)", gecmis),
                ("MostPop", {"populer": ep["pay_populer"], "orta": ep["pay_orta"], "az_bilinen": ep["pay_az_bilinen"]})]
    for lam, ad in [(0.0, "BPR-MF"), (SECILEN_LAMBDA, f"CP, $\\lambda$ = {SECILEN_LAMBDA:g}"), (1.0, "CP, $\\lambda$ = 1")]:
        satirlar.append((ad, {g: t.loc[lam, f"pay_{g}"] for g in GRUPLAR}))
    sekil_paylar(satirlar, os.path.join(a.sekil_dir, "fig_composition.pdf"))
    sekil_denge(v, t, gecmis, os.path.join(a.sekil_dir, "fig_tradeoff.pdf"))
    sekil_grup(t, butce, kayip, os.path.join(a.sekil_dir, "fig_group_lambda.pdf"))
    print(f"\nTamam. Sekiller (PDF): {os.path.abspath(a.sekil_dir)}  onizleme (PNG): {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
