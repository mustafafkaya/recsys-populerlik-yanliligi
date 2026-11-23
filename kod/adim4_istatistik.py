"""
ADIM 4 - Ara rapor icin istatistik kontrolleri (yeni yontem yok, Adim 2-3 ciktilarini kullanir)

Ne yapar?
 1. BPR-MF (lambda=0) ile CP (lambda=0.8) arasindaki farklar tesaduf mu? Ayni kullanicilar uzerinde
    eslestirilmis Wilcoxon testi + bootstrap %95 guven araligi (kullanicilar yeniden orneklenir).
 2. EnPopuler (MostPop) icin Adim 2'de olmayan Precision@10 ve kalibrasyon hatasini (JS) hesaplar.
 3. Aday havuzunda (ilk 100) ne kadar az bilinen film var? CP en fazla bunlari one cekebilir.

Kurulum: pip install numpy pandas scipy   (adim3_cp.py ayni klasorde olmali)
Calistirma (~1 dk):
  python kod/adim4_istatistik.py --adaylar veri/adim2 --veri-dir veri/adim1/recbole_veri \
      --gruplar veri/adim1/film_gruplari.csv --profiller veri/adim1/kullanici_profilleri.csv --out-dir sonuclar/adim4
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adim3_cp import K, GRUPLAR, inter_oku, adaylari_oku, cp_sirala, olculer, js  # noqa: E402

LAMBDA = 0.8          # Adim 3'te dogrulamada secilen
N_BOOT = 2000
KESIF_ADLARI = ["dusuk", "orta", "yuksek"]


def ndcg_hesapla(h, n_hedef):
    w = 1.0 / np.log2(np.arange(2, K + 2))
    return (h * w).sum(1) / np.cumsum(w)[np.minimum(np.maximum(n_hedef, 1), K) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaylar", default="veri/adim2")
    ap.add_argument("--veri-dir", default="veri/adim1/recbole_veri")
    ap.add_argument("--gruplar", default="veri/adim1/film_gruplari.csv")
    ap.add_argument("--profiller", default="veri/adim1/kullanici_profilleri.csv")
    ap.add_argument("--out-dir", default="sonuclar/adim4")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(2020)

    tr, va, te = inter_oku(a.veri_dir, "train"), inter_oku(a.veri_dir, "valid"), inter_oku(a.veri_dir, "test")
    fg = pd.read_csv(a.gruplar).set_index("item_id")
    pr = pd.read_csv(a.profiller).set_index("user_id").sort_index()
    kullanicilar = pr.index.values
    P = pr[["p_populer", "p_orta", "p_az_bilinen"]].values
    kg = pd.qcut(pr.kesif_egilimi.rank(method="first"), 3, labels=False).values
    pop_tr = tr.i.value_counts()
    g_no = {g: c for c, g in enumerate(GRUPLAR)}

    # --- Adim 3 ile ayni hazirlik (test) ---
    film, puan = adaylari_oku(os.path.join(a.adaylar, "adaylar_test.csv"), kullanicilar)
    mn, mx = puan.min(1, keepdims=True), puan.max(1, keepdims=True)
    puan01 = (puan - mn) / np.where(mx > mn, mx - mn, 1)
    grup = fg.grup.map(g_no).reindex(film.ravel()).values.astype(int).reshape(film.shape)
    pop = pop_tr.reindex(film.ravel()).values.reshape(film.shape)
    hedef_set = set(zip(te.u, te.i))
    u_tekrar = np.repeat(kullanicilar, film.shape[1])
    isabet = np.fromiter(((u, i) in hedef_set for u, i in zip(u_tekrar, film.ravel())), bool,
                         count=film.size).reshape(film.shape)
    n_hedef = te.groupby("u").size().reindex(kullanicilar, fill_value=0).values
    var = n_hedef > 0

    kisi = {}
    for lam in [0.0, LAMBDA]:
        liste = cp_sirala(puan01, grup, P, lam)
        o, ndcg_u, js_u = olculer(liste, isabet, n_hedef, film, pop, grup, P, kg)
        h = np.take_along_axis(isabet, liste, 1)
        g = np.take_along_axis(grup, liste, 1)
        kisi[lam] = {"NDCG@10": ndcg_u, "Precision@10": h.sum(1) / K, "Recall@10": h.sum(1) / np.maximum(n_hedef, 1),
                     "kalibrasyon_hatasi_JS": js_u, "pay_az_bilinen": (g == 2).mean(1), "pay_populer": (g == 0).mean(1)}
        kisi[lam]["_ozet"] = o

    satir = ["ADIM 4 - Istatistik kontrolleri (test, ilk 10 oneri)", "",
             f"1) BPR-MF (lambda=0) vs CP (lambda={LAMBDA}): ayni {var.sum()} kullanici, eslestirilmis Wilcoxon",
             f"   bootstrap: {N_BOOT} tekrar, kullanicilar yeniden orneklenir; GA = %95 guven araligi"]
    idx = rng.integers(0, var.sum(), size=(N_BOOT, var.sum()))
    for kol in ["NDCG@10", "Precision@10", "Recall@10", "kalibrasyon_hatasi_JS", "pay_az_bilinen", "pay_populer"]:
        x0, x1 = kisi[0.0][kol][var], kisi[LAMBDA][kol][var]
        d = x1 - x0
        p = wilcoxon(x1, x0, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
        bm = d[idx].mean(1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        goreli = d.mean() / x0.mean() * 100
        satir.append(f"   {kol:22s} ort: {x0.mean():.4f} -> {x1.mean():.4f}  fark {d.mean():+.5f} "
                     f"(GA {lo:+.5f} .. {hi:+.5f}; goreli %{goreli:+.1f})  artan/azalan/esit: "
                     f"{(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}  Wilcoxon p = {p:.1e}")

    # --- 2) EnPopuler: egitim+dogrulamada gorulenler disinda en populer 10 film ---
    sira = pop_tr.reset_index()
    sira.columns = ["i", "n"]
    sira = sira.sort_values(["n", "i"], ascending=[False, True]).i.values
    gorulen = pd.concat([tr, va]).groupby("u").i.agg(set)
    ep = np.zeros((len(kullanicilar), K), dtype=int)
    for r, u in enumerate(kullanicilar):
        s = gorulen.get(u, set())
        ep[r] = [i for i in sira[:K + len(s)] if i not in s][:K]
    h = np.array([[(u, i) in hedef_set for i in satir_i] for u, satir_i in zip(kullanicilar, ep)])
    g = fg.grup.map(g_no).reindex(ep.ravel()).values.astype(int).reshape(ep.shape)
    Q = np.stack([(g == c).mean(1) for c in range(3)], 1)
    satir += ["", "2) EnPopuler (MostPop), test:",
              f"   NDCG@10 = {ndcg_hesapla(h, n_hedef)[var].mean():.4f}  Recall@10 = {(h.sum(1) / np.maximum(n_hedef, 1))[var].mean():.4f}"
              f"  Precision@10 = {(h.sum(1) / K)[var].mean():.4f}  kalibrasyon_hatasi_JS = {js(P, Q).mean():.4f}"
              f"  pay_populer = {(g == 0).mean():.4f}  pay_az_bilinen = {(g == 2).mean():.4f}"
              f"  katalog_kapsami = {len(np.unique(ep)) / 3706:.4f}",
              "   (Adim 2 ile ayni olmali: NDCG@10 0.1101, Recall@10 0.0375)"]

    # --- 3) Aday havuzunda az bilinen film ---
    tail_aday = (grup == 2).mean(1)
    tail_isabet = (isabet & (grup == 2)).sum(1)
    satir += ["", "3) Aday havuzu (ilk 100, test):",
              f"   Adaylarda az bilinen payi: ort. {tail_aday.mean():.3f}, medyan {np.median(tail_aday):.3f}; "
              f"hic az bilinen adayi olmayan kullanici: {(tail_aday == 0).sum()}",
              f"   Adaylarda populer payi: ort. {(grup == 0).mean(1).mean():.3f}",
              f"   Testte izlenen az bilinen filmlerin kaci 100 adayin icinde: "
              f"{tail_isabet.sum()} / {te.i.map(fg.grup).eq('az_bilinen').sum()}"]
    tg = te.i.map(fg.grup).fillna("soguk")
    for gad in GRUPLAR + ["soguk"]:
        n_g = int((tg == gad).sum())
        yakalanan = int((isabet & (grup == g_no[gad])).sum()) if gad in g_no else 0
        satir.append(f"   test etkilesimi, grup {gad:10s}: {n_g:6d} (pay {n_g / len(te):.3f}); 100 adayda yakalanan: "
                     f"{yakalanan} ({yakalanan / max(n_g, 1):.3f})")
    vg = va.i.map(fg.grup).fillna("soguk")
    satir.append("   karsilastirma - grup paylari: egitim " + ", ".join(
        f"{g}={(tr.i.map(fg.grup) == g).mean():.3f}" for g in GRUPLAR) + "; dogrulama " + ", ".join(
        f"{g}={(vg == g).mean():.3f}" for g in GRUPLAR + ["soguk"]))
    for c, ad in enumerate(KESIF_ADLARI):
        s = kg == c
        satir.append(f"   kesif {ad:6s}: gecmiste az bilinen {P[s, 2].mean():.3f}, adaylarda {tail_aday[s].mean():.3f}, "
                     f"CP(lambda={LAMBDA}) listesinde {kisi[LAMBDA]['pay_az_bilinen'][s].mean():.3f}, "
                     f"lambda=1 sinirina gore bkz. Adim 3")

    with open(os.path.join(a.out_dir, "adim4_istatistik.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satir) + "\n")
    print("\n".join(satir))


if __name__ == "__main__":
    main()
