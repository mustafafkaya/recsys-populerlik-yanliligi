"""
ADIM 3 - CP (Calibrated Popularity) yeniden siralama, TEK lambda

Ne yapar?
 1. Adim 2'nin 100 adayini (adaylar_valid.csv / adaylar_test.csv) okur
 2. Her kullanici icin 100 adaydan 10 filmlik yeni bir liste kurar. Her adimda su puani en
    yuksek olan filmi ekler:
        (1 - lambda) * film_puani  -  lambda * JS(P_u, Q(liste + film))
      P_u : kullanicinin gecmisindeki grup paylari (populer / orta / az bilinen)  -> Adim 1
      Q   : listedeki grup paylari
      JS  : Jensen-Shannon iraksakligi (iki dagilim ne kadar farkli? 0 = ayni, 1 = tamamen farkli)
    lambda = 0 -> sadece puan (Adim 2 listesi aynen), lambda = 1 -> sadece kalibrasyon.
    Yontem bize ait degil: Abdollahpouri vd. (2021), arXiv 2007.12230 / 2103.06364.
 3. Bir lambda izgarasi (0, 0.05, ..., 1) dener. lambda'yi SADECE dogrulama verisiyle secer:
    "dogrulama NDCG@10'u lambda=0'a gore en fazla %5 dusen en buyuk lambda".
 4. Ayni lambda'larla test listelerini kurar; test sonuclari sadece raporlanir (secimde kullanilmaz).
 5. Ciktilar: adim3_lambda_tarama.csv, adim3_ozet.txt, adim3_egri.png, adim3_oneriler_test.csv

Bizim kucuk secimlerimiz (raporda yazilacak):
 - Film puani her kullanicinin 100 adayi icinde 0-1 arasina olceklenir (min-max). Makale ham puan
   toplamini kullaniyor; olcekleme lambda'nin herkes icin ayni anlama gelmesini saglar
   (Adim 5'teki kisisel lambda_u icin gerekli). Siralamayi degistirmez.
 - JS log2 ile hesaplanir, boylece 0-1 arasinda kalir.
 - Ortuk geri bildirim: her izleme 1 sayilir (makaledeki r(u,i) agirligi = 1).
 - P_u sadece egitim verisinden (Adim 1, kullanici_profilleri.csv); test icin de ayni P_u.

Kurulum: pip install numpy pandas matplotlib   (RecBole/torch GEREKMEZ)
Calistirma (birkac saniye-1 dk):
  python adim3_cp.py --adaylar ./adaylar --veri-dir ./recbole_veri \
      --gruplar ./film_gruplari.csv --profiller ./kullanici_profilleri.csv --out-dir ./cikti_adim3
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Ayarlanabilir kisim ------------------------------------------------------------------
K = 10                                                 # son liste uzunlugu
LAMBDALAR = np.round(np.arange(0, 1.0001, 0.05), 2)   # denenecek lambda'lar
KAYIP_SINIRI = 0.05                                    # secim: en fazla %5 NDCG kaybi (dogrulama)
GRUPLAR = ["populer", "orta", "az_bilinen"]
N_KATALOG = 3706                                       # katalog kapsami paydasi (Adim 2 ile ayni)
# -------------------------------------------------------------------------------------------


def inter_oku(veri_dir, ad):
    """RecBole .inter dosyasini okur (ml-1m/ alt klasorunde ya da dogrudan klasorde)."""
    for yol in (os.path.join(veri_dir, "ml-1m", f"ml-1m.{ad}.inter"), os.path.join(veri_dir, f"ml-1m.{ad}.inter")):
        if os.path.exists(yol):
            return pd.read_csv(yol, sep="\t", names=["u", "i", "t"], header=0)
    raise FileNotFoundError(f"ml-1m.{ad}.inter bulunamadi: {veri_dir}")


def adaylari_oku(yol, kullanicilar):
    """Aday dosyasini (kullanici x 100) film ve puan tablolarina cevirir."""
    c = pd.read_csv(yol).sort_values(["user_id", "sira"])
    n = c.groupby("user_id").size()
    assert (n == n.iloc[0]).all(), "her kullanicinin aday sayisi ayni olmali"
    m = int(n.iloc[0])
    assert (c.user_id.values.reshape(-1, m)[:, 0] == kullanicilar).all(), "kullanici sirasi"
    return c.item_id.values.reshape(-1, m), c.puan.values.reshape(-1, m).astype(float)


def js(p, q):
    """Jensen-Shannon iraksakligi (log2, 0-1 arasi). Son eksen = 3 grup. 0*log0 = 0 sayilir."""
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(p > 0, p * np.log2(p / m), 0.0).sum(-1)
        kl_q = np.where(q > 0, q * np.log2(q / m), 0.0).sum(-1)
    return 0.5 * kl_p + 0.5 * kl_q


def cp_sirala(puan01, grup, P, lam, k=K):
    """CP aciggozlu (greedy) yeniden siralama, tum kullanicilar icin ayni anda.
    puan01: (kullanici x aday) 0-1 puan, grup: (kullanici x aday) 0/1/2, P: (kullanici x 3).
    lam: tek sayi ya da her kullanici icin bir sayi (Adim 5 icin hazir).
    Dondurur: (kullanici x k) secilen adaylarin sutun numaralari (0-99)."""
    n_u, m = puan01.shape
    lam = np.broadcast_to(np.asarray(lam, dtype=float), (n_u,))[:, None]
    tek = np.eye(3)[grup]                                  # (u x aday x 3) film hangi grupta
    sayac = np.zeros((n_u, 3))                             # listede su ana kadar her gruptan kac film
    secildi = np.zeros((n_u, m), dtype=bool)
    liste = np.zeros((n_u, k), dtype=int)
    for adim in range(1, k + 1):
        Q = (sayac[:, None, :] + tek) / adim               # bu film eklenirse listenin grup paylari
        hedef = (1 - lam) * puan01 - lam * js(P[:, None, :], Q)
        hedef[secildi] = -np.inf                           # ayni film iki kez secilmesin
        j = hedef.argmax(1)                                # esitlikte en yuksek puanli (ilk) aday
        liste[:, adim - 1] = j
        secildi[np.arange(n_u), j] = True
        sayac += tek[np.arange(n_u), j]
    return liste


def olculer(liste, isabet, n_hedef, film, pop, grup, P, kesif_grubu=None):
    """Ilk k oneri icin olculer. isabet: (u x aday) aday gercekte izlendi mi?
    n_hedef: kullanicinin hedef (dogrulama/test) film sayisi (100 adayin disindakiler dahil)."""
    k = liste.shape[1]
    sec = lambda a: np.take_along_axis(a, liste, 1)
    h = sec(isabet).astype(float)
    var = n_hedef > 0
    w = 1.0 / np.log2(np.arange(2, k + 2))
    ndcg_u = (h * w).sum(1) / np.cumsum(w)[np.minimum(np.maximum(n_hedef, 1), k) - 1]
    g = sec(grup)
    Q = np.stack([(g == c).mean(1) for c in range(3)], 1)
    js_u = js(P, Q)
    o = {
        f"NDCG@{k}": ndcg_u[var].mean(),
        f"Recall@{k}": (h.sum(1)[var] / n_hedef[var]).mean(),
        f"Precision@{k}": (h.sum(1)[var] / k).mean(),     # ilk k onerinin kaci gercekten izlendi
        f"ARP@{k}": sec(pop).mean(),                       # onerilen filmlerin egitimdeki ort. izlenme sayisi
        "pay_populer": (g == 0).mean(),
        "pay_orta": (g == 1).mean(),
        "pay_az_bilinen": (g == 2).mean(),
        "katalog_kapsami": len(np.unique(sec(film))) / N_KATALOG,
        "farkli_film": len(np.unique(sec(film))),
        "kalibrasyon_hatasi_JS": js_u.mean(),              # ort. JS(P_u, Q_u); dusuk = gecmise uygun
    }
    if kesif_grubu is not None:                            # kesif gruplarina gore (Adim 5'e hazirlik)
        for c, ad in enumerate(["dusuk", "orta", "yuksek"]):
            s = kesif_grubu == c
            o[f"NDCG_{ad}_kesif"] = ndcg_u[s & var].mean()
            o[f"JS_{ad}_kesif"] = js_u[s].mean()
            o[f"az_bilinen_{ad}_kesif"] = (g[s] == 2).mean()
    return o, ndcg_u, js_u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaylar", default="./adaylar", help="adaylar_valid.csv ve adaylar_test.csv klasoru")
    ap.add_argument("--veri-dir", default="./recbole_veri", help="ml-1m.train/valid/test.inter klasoru")
    ap.add_argument("--gruplar", default="./film_gruplari.csv")
    ap.add_argument("--profiller", default="./kullanici_profilleri.csv")
    ap.add_argument("--out-dir", default="./cikti_adim3")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tr, va, te = inter_oku(a.veri_dir, "train"), inter_oku(a.veri_dir, "valid"), inter_oku(a.veri_dir, "test")
    fg = pd.read_csv(a.gruplar).set_index("item_id")
    pr = pd.read_csv(a.profiller).set_index("user_id").sort_index()
    kullanicilar = pr.index.values

    # --- Girdi kontrolleri (Adim 1 ile tutarli mi?) ---
    pop_tr = tr.i.value_counts()
    assert (fg.sayi == pop_tr.reindex(fg.index)).all(), "film_gruplari.sayi egitim sayilariyla uyusmuyor"
    P = pr[["p_populer", "p_orta", "p_az_bilinen"]].values
    assert np.allclose(P.sum(1), 1), "P_u toplami 1 olmali"
    P_kontrol = (tr.assign(g=tr.i.map(fg.grup)).groupby("u").g.value_counts(normalize=True)
                 .unstack(fill_value=0).reindex(index=kullanicilar, columns=GRUPLAR).values)
    assert np.allclose(P, P_kontrol), "kullanici_profilleri egitim verisiyle uyusmuyor"
    # kesif grubu: kesif egilimine (gecmisteki az bilinen payi) gore esit buyuklukte 3 dilim
    kesif_grubu = pd.qcut(pr.kesif_egilimi.rank(method="first"), 3, labels=False).values

    satirlar = [
        "ADIM 3 - CP yeniden siralama (tek lambda)",
        f"Amac: (1-lambda)*puan - lambda*JS(P_u, Q_liste), aciggozlu, 100 adaydan ilk {K}.",
        f"lambda izgarasi: {LAMBDALAR.tolist()}",
        f"Secim kurali (sadece dogrulama): NDCG@{K} kaybi <= %{KAYIP_SINIRI*100:.0f} olan en buyuk lambda.",
        "",
    ]
    tablo, listeler, kullanici_sonuc = [], {}, {}
    for ad, hedef_df in [("valid", va), ("test", te)]:
        film, puan = adaylari_oku(os.path.join(a.adaylar, f"adaylar_{ad}.csv"), kullanicilar)
        mn, mx = puan.min(1, keepdims=True), puan.max(1, keepdims=True)
        puan01 = (puan - mn) / np.where(mx > mn, mx - mn, 1)
        grup = fg.grup.map({g: c for c, g in enumerate(GRUPLAR)}).reindex(film.ravel()).values
        assert not np.isnan(grup).any(), "aday listesinde grubu olmayan (soguk) film var"
        grup = grup.astype(int).reshape(film.shape)
        pop = pop_tr.reindex(film.ravel()).values.reshape(film.shape)
        hedef_set = set(zip(hedef_df.u, hedef_df.i))
        u_tekrar = np.repeat(kullanicilar, film.shape[1])
        isabet = np.fromiter(((u, i) in hedef_set for u, i in zip(u_tekrar, film.ravel())), bool,
                             count=film.size).reshape(film.shape)
        n_hedef = hedef_df.groupby("u").size().reindex(kullanicilar, fill_value=0).values

        for lam in LAMBDALAR:
            liste = cp_sirala(puan01, grup, P, lam)
            o, ndcg_u, js_u = olculer(liste, isabet, n_hedef, film, pop, grup, P, kesif_grubu)
            tablo.append({"veri": ad, "lambda": lam, **o})
            listeler[(ad, lam)] = film[np.arange(len(film))[:, None], liste]
            kullanici_sonuc[(ad, lam)] = (ndcg_u, js_u)
        # yeniden siralamanin ulasabilecegi ust sinir
        satirlar.append(f"{ad}: Recall@100 (ust sinir) = {(isabet.sum(1)[n_hedef > 0] / n_hedef[n_hedef > 0]).mean():.4f}")

    t = pd.DataFrame(tablo)
    t.round(5).to_csv(os.path.join(a.out_dir, "adim3_lambda_tarama.csv"), index=False)

    # --- lambda secimi: SADECE dogrulama ---
    v = t[t.veri == "valid"].set_index("lambda")
    taban = v.loc[0.0, f"NDCG@{K}"]
    uygun = v.index[v[f"NDCG@{K}"] >= (1 - KAYIP_SINIRI) * taban]
    lam_sec = float(uygun.max())
    ts = t[t.veri == "test"].set_index("lambda")

    goster = [f"NDCG@{K}", f"Recall@{K}", f"Precision@{K}", f"ARP@{K}", "pay_populer", "pay_orta", "pay_az_bilinen",
              "katalog_kapsami", "kalibrasyon_hatasi_JS"]
    for ad, d in [("DOGRULAMA", v), ("TEST", ts)]:
        satirlar += ["", f"--- {ad}: lambda taramasi (ilk {K} oneri) ---", d[goster].round(4).to_string()]
    satirlar += [
        "",
        f"Secilen lambda = {lam_sec} (dogrulama NDCG@{K}: {taban:.4f} -> {v.loc[lam_sec, f'NDCG@{K}']:.4f}, "
        f"kayip %{(1 - v.loc[lam_sec, f'NDCG@{K}'] / taban) * 100:.1f})",
        "",
        "--- TEST: yeniden siralamadan once / sonra ---",
        ts.loc[[0.0, lam_sec], goster].rename(index={0.0: "BPR-MF (lambda=0)", lam_sec: f"CP (lambda={lam_sec})"})
        .round(4).to_string(),
    ]
    ek = [c for c in ts.columns if c.endswith("_kesif")]
    satirlar += ["", "--- TEST: kesif gruplarina gore (kullanicilar kesif egilimine gore 3 esit dilim) ---",
                 ts.loc[[0.0, lam_sec], ek].round(4).T.rename(columns={0.0: "lambda=0", lam_sec: f"lambda={lam_sec}"})
                 .to_string()]
    gecmis = [P[:, c].mean() for c in range(3)]
    satirlar += ["", f"Kullanici gecmisi (P_u ortalamasi): populer={gecmis[0]:.3f} orta={gecmis[1]:.3f} "
                     f"az_bilinen={gecmis[2]:.3f}",
                 "JS = Jensen-Shannon iraksakligi (log2): 0 = liste gecmisle ayni dagilimda, 1 = tamamen farkli."]

    # --- secilen lambda ile test onerileri ---
    oneri = listeler[("test", lam_sec)]
    pd.DataFrame({"user_id": np.repeat(kullanicilar, K), "item_id": oneri.ravel(),
                  "sira": np.tile(np.arange(1, K + 1), len(kullanicilar))}).to_csv(
        os.path.join(a.out_dir, "adim3_oneriler_test.csv"), index=False)

    # --- Grafik ---
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for d, renk, etiket in [(ts, "#d62728", "test"), (v, "#1f77b4", "doğrulama")]:
        ax[0].plot(d["pay_az_bilinen"], d[f"NDCG@{K}"], "o-", ms=3, color=renk, label=etiket)
    for lam in [0.0, 0.5, 0.9, 0.95, 1.0]:
        ax[0].annotate(f"λ={lam:g}", (ts.loc[lam, "pay_az_bilinen"], ts.loc[lam, f"NDCG@{K}"]),
                       fontsize=7, xytext=(2, 5), textcoords="offset points")
    ax[0].plot(ts.loc[lam_sec, "pay_az_bilinen"], ts.loc[lam_sec, f"NDCG@{K}"], "*", ms=14, color="k",
               label=f"seçilen λ={lam_sec:g}")
    ax[0].margins(x=0.1)
    ax[0].set_xlabel("Az bilinen film payı (ilk 10)"); ax[0].set_ylabel(f"NDCG@{K}")
    ax[0].set_title("Doğruluk – popülerlik eğrisi", fontsize=10); ax[0].legend(fontsize=8)

    renkler = ["#555555", "#2ca02c", "#9467bd"]
    for c, (g_ad, renk) in enumerate(zip(["popüler", "orta", "az bilinen"], renkler)):
        ax[1].plot(ts.index, ts[f"pay_{GRUPLAR[c]}"], "o-", ms=3, color=renk, label=f"{g_ad} (öneri)")
        ax[1].axhline(gecmis[c], ls="--", lw=1, color=renk)
    ax[1].axvline(lam_sec, color="k", lw=0.8, ls=":")
    ax[1].set_xlabel("λ"); ax[1].set_ylabel("Pay (test, ilk 10)")
    ax[1].set_ylim(0, 0.75)
    ax[1].set_title("Grup payları (kesikli çizgi = kullanıcı geçmişi)", fontsize=10)
    ax[1].legend(fontsize=8, loc="upper left", ncol=3, handlelength=1.2, columnspacing=0.8)

    ax[2].plot(ts.index, ts["kalibrasyon_hatasi_JS"], "o-", ms=3, color="#d62728", label="kalibrasyon hatası (JS)")
    ax2 = ax[2].twinx()
    ax2.plot(ts.index, ts[f"NDCG@{K}"] / ts.loc[0.0, f"NDCG@{K}"], "s-", ms=3, color="#1f77b4",
             label="NDCG@10 (λ=0'a oranla)")
    ax[2].axvline(lam_sec, color="k", lw=0.8, ls=":")
    ax[2].set_xlabel("λ"); ax[2].set_ylabel("Ort. JS(P, Q)  ↓ iyi", color="#d62728")
    ax2.set_ylabel("NDCG oranı", color="#1f77b4")
    ax[2].set_title("λ arttıkça: kalibrasyon ↑, doğruluk ↓ (test)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "adim3_egri.png"), dpi=150)
    plt.close()

    with open(os.path.join(a.out_dir, "adim3_ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))
    print(f"\nTamam. Ciktilar: {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
