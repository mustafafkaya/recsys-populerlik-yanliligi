"""
ADIM 5a - KATKIMIZ (ilk deneme): GRUP BAZLI lambda

Fikir (basitce): Adim 3'te herkese ayni lambda verdik. Ama kullanicilar farkli: kimi hep populer
film izler, kimi az bilinen filmleri arar. Burada kullanicilari kesif egilimine (gecmisteki az bilinen
film payi) gore 3 esit gruba ayiriyoruz ve HER GRUBA AYRI bir lambda seciyoruz.

Adil karsilastirma icin:
 - Ayni adaylar, ayni CP (adim3_cp.py'deki cp_sirala), secim SADECE dogrulamada, test sadece raporlanir.
 - Ayni dogruluk butcesi: dogrulamada NDCG@10, lambda=0'a gore en fazla %5 dusebilir. Bu butce icinde
   ortalama kalibrasyon hatasini (JS) en kucuk yapan secim yapilir.
     grup lambda: her gruba 0, 0.05, ..., 1'den biri (21 x 21 x 21 = 9.261 secenek)
     tek lambda : herkese ayni lambda, INCE izgara 0, 0.01, ..., 1 (101 secenek)
 - Neden tek lambda icin ince izgara? Uc gruba farkli lambda vermek, kaba izgarada "ara degerler"
   uretir (orn. 0.8 ile 0.85'in karisimi). Bu kazanc gruplamadan degil, izgaradan gelir. Ince izgara
   bu haksiz avantaji kaldirir.
 - Iki ek kontrol:
     (1) Ayni test dogrulugunda (NDCG) grup lambda'nin JS'si, ince tek-lambda egrisindekinden dusuk mu?
     (2) Rastgele 3 grup (ayni buyuklukte, 20 deneme) ayni kazanci veriyor mu? Veriyorsa kazanc
         kesif egiliminden degil, sadece "uc ayri ayar" esnekliginden geliyordur.

Not: CP her kullanicinin listesini ayri kurar; bu yuzden grup lambda listesi = her kullanicinin kendi
grubunun lambda'siyla kurulmus liste. Kod bunu ayrica kontrol eder.

Kurulum: pip install numpy pandas matplotlib scipy   (adim3_cp.py ayni klasorde olmali)
Calistirma (~2 dk):
  python adim5a_grup_lambda.py --adaylar ./adaylar --veri-dir ./recbole_veri \
      --gruplar ./film_gruplari.csv --profiller ./kullanici_profilleri.csv --out-dir ./cikti_adim5a
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adim3_cp import K, GRUPLAR, inter_oku, adaylari_oku, cp_sirala, olculer  # noqa: E402

INCE = np.round(np.arange(0, 1.0001, 0.01), 2)         # tek lambda izgarasi
KABA = np.arange(0, len(INCE), 5)                        # grup lambda izgarasi: 0, 0.05, ..., 1 (INCE icindeki sira)
ANA_BUTCE = 0.05                                         # Adim 3 ile ayni dogruluk butcesi
BUTCELER = np.round(np.arange(0.01, 0.1001, 0.01), 2)    # egri icin
N_RASTGELE = 20
KESIF_ADLARI = ["dusuk", "orta", "yuksek"]


def hazirla(a, ad, hedef_df, kullanicilar, fg, pop_tr):
    """Bir veri parcasi (valid/test) icin aday tablolarini hazirlar (Adim 3 ile ayni)."""
    film, puan = adaylari_oku(os.path.join(a.adaylar, f"adaylar_{ad}.csv"), kullanicilar)
    mn, mx = puan.min(1, keepdims=True), puan.max(1, keepdims=True)
    puan01 = (puan - mn) / np.where(mx > mn, mx - mn, 1)
    grup = fg.grup.map({g: c for c, g in enumerate(GRUPLAR)}).reindex(film.ravel()).values
    assert not np.isnan(grup).any(), "aday listesinde grubu olmayan film var"
    grup = grup.astype(int).reshape(film.shape)
    pop = pop_tr.reindex(film.ravel()).values.reshape(film.shape)
    hedef_set = set(zip(hedef_df.u, hedef_df.i))
    u_tekrar = np.repeat(kullanicilar, film.shape[1])
    isabet = np.fromiter(((u, i) in hedef_set for u, i in zip(u_tekrar, film.ravel())), bool,
                         count=film.size).reshape(film.shape)
    n_hedef = hedef_df.groupby("u").size().reindex(kullanicilar, fill_value=0).values
    return dict(film=film, puan01=puan01, grup=grup, pop=pop, isabet=isabet, n_hedef=n_hedef)


def grup_sec(nd, js, var, grp, butce):
    """Dogrulamada: her gruba KABA izgaradan bir lambda; NDCG kaybi <= butce iken ort. JS en kucuk.
    nd, js: (len(INCE) x kullanici). Dondurur: her grubun INCE icindeki lambda sirasi (3,)."""
    N = np.array([[nd[i][(grp == g) & var].sum() for i in KABA] for g in range(3)])
    J = np.array([[js[i][grp == g].sum() for i in KABA] for g in range(3)])
    s = np.array(list(itertools.product(range(len(KABA)), repeat=3)))
    ndcg = N[[0, 1, 2], s].sum(1) / var.sum()
    jsm = J[[0, 1, 2], s].sum(1) / len(grp)
    taban = nd[0][var].mean()
    sira = np.lexsort((-ndcg, jsm))                      # once JS kucuk, esitlikte NDCG buyuk
    b = next(i for i in sira if ndcg[i] >= (1 - butce) * taban)
    return KABA[s[b]]


def tek_sec(nd, js, var, butce):
    """Dogrulamada: herkese ayni lambda (INCE izgara); NDCG kaybi <= butce iken ort. JS en kucuk."""
    ndcg, jsm = nd[:, var].mean(1), js.mean(1)
    sira = np.lexsort((-ndcg, jsm))
    return next(i for i in sira if ndcg[i] >= (1 - butce) * ndcg[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaylar", default="./adaylar")
    ap.add_argument("--veri-dir", default="./recbole_veri")
    ap.add_argument("--gruplar", default="./film_gruplari.csv")
    ap.add_argument("--profiller", default="./kullanici_profilleri.csv")
    ap.add_argument("--out-dir", default="./cikti_adim5a")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tr, va, te = inter_oku(a.veri_dir, "train"), inter_oku(a.veri_dir, "valid"), inter_oku(a.veri_dir, "test")
    fg = pd.read_csv(a.gruplar).set_index("item_id")
    pr = pd.read_csv(a.profiller).set_index("user_id").sort_index()
    kullanicilar = pr.index.values
    n_u = len(kullanicilar)
    pop_tr = tr.i.value_counts()
    P = pr[["p_populer", "p_orta", "p_az_bilinen"]].values
    # Adim 3 ile ayni kesif gruplari: kesif egilimine gore 3 esit dilim (0=dusuk, 1=orta, 2=yuksek)
    kg = pd.qcut(pr.kesif_egilimi.rank(method="first"), 3, labels=False).values
    sinir = [pr.kesif_egilimi[kg == g].agg(["min", "max"]).round(3).tolist() for g in range(3)]

    # ---- 1) Her lambda (ince izgara) icin listeleri bir kez kur, kullanici bazli sonuclari sakla ----
    D, liste, ND, JS = {}, {}, {}, {}
    for ad, hedef_df in [("valid", va), ("test", te)]:
        D[ad] = d = hazirla(a, ad, hedef_df, kullanicilar, fg, pop_tr)
        ND[ad], JS[ad] = np.zeros((len(INCE), n_u)), np.zeros((len(INCE), n_u))
        for li, lam in enumerate(INCE):
            liste[ad, li] = cp_sirala(d["puan01"], d["grup"], P, lam)
            _, nu, ju = olculer(liste[ad, li], d["isabet"], d["n_hedef"], d["film"], d["pop"], d["grup"], P)
            ND[ad][li], JS[ad][li] = np.where(d["n_hedef"] > 0, nu, 0.0), ju

    def kisi_lambda(lam_sira_grup, grp=kg):
        return np.asarray(lam_sira_grup)[grp]                # her kullanicinin INCE icindeki lambda sirasi

    def degerlendir(ad, lam_sira_u):
        """Her kullaniciya kendi lambda'si -> liste ve olculer (kesif gruplarina gore ayrintili)."""
        L = np.empty((n_u, K), dtype=int)
        for li in np.unique(lam_sira_u):
            m = lam_sira_u == li
            L[m] = liste[ad, li][m]
        d = D[ad]
        return L, olculer(L, d["isabet"], d["n_hedef"], d["film"], d["pop"], d["grup"], P, kg)

    def ozet_test(lam_sira_u):
        r = np.arange(n_u)
        var = D["test"]["n_hedef"] > 0
        return ND["test"][lam_sira_u, r][var].mean(), JS["test"][lam_sira_u, r].mean()

    var_v, var_t = D["valid"]["n_hedef"] > 0, D["test"]["n_hedef"] > 0
    tN, tJ = ND["test"][:, var_t].mean(1), JS["test"].mean(1)
    o_ = np.argsort(tN)
    egri_js = lambda ndcg: float(np.interp(ndcg, tN[o_], tJ[o_]))   # ince tek-lambda test egrisinde ayni NDCG'deki JS

    # ---- 2) Secim: SADECE dogrulama ----
    tarama = []
    for butce in BUTCELER:
        ti = tek_sec(ND["valid"], JS["valid"], var_v, butce)
        gi = grup_sec(ND["valid"], JS["valid"], var_v, kg, butce)
        for yontem, lam_u, lamlar in [("tek_lambda", np.full(n_u, ti), (INCE[ti],) * 3), ("grup_lambda", kisi_lambda(gi), tuple(INCE[gi]))]:
            nd_t, js_t = ozet_test(lam_u)
            tarama.append({"butce": butce, "yontem": yontem, "lambda_dusuk": lamlar[0], "lambda_orta": lamlar[1],
                           "lambda_yuksek": lamlar[2], "test_NDCG@10": nd_t, "test_JS": js_t,
                           "egride_ayni_NDCGdeki_JS": egri_js(nd_t), "JS_farki_%": 100 * (js_t / egri_js(nd_t) - 1)})
    tarama = pd.DataFrame(tarama)
    tarama.round(5).to_csv(os.path.join(a.out_dir, "adim5a_butce_tarama.csv"), index=False)

    ti = tek_sec(ND["valid"], JS["valid"], var_v, ANA_BUTCE)
    gi = grup_sec(ND["valid"], JS["valid"], var_v, kg, ANA_BUTCE)
    for ad in ["valid", "test"]:                            # kontrol: kisi basi lambda ile cp_sirala ayni listeyi vermeli
        L, _ = degerlendir(ad, kisi_lambda(gi))
        d = D[ad]
        assert (L == cp_sirala(d["puan01"], d["grup"], P, INCE[kisi_lambda(gi)])).all(), "grup listesi tutarsiz"

    # rastgele grup kontrolu (ayni grup buyuklukleri)
    rng = np.random.default_rng(0)
    rastgele = []
    for _ in range(N_RASTGELE):
        rg = rng.permutation(kg)
        ri = grup_sec(ND["valid"], JS["valid"], var_v, rg, ANA_BUTCE)
        nd_t, js_t = ozet_test(kisi_lambda(ri, rg))
        rastgele.append((nd_t, js_t, 100 * (js_t / egri_js(nd_t) - 1)))
    rastgele = np.array(rastgele)

    # ---- 3) Ana karsilastirma (test) ----
    i08 = int(np.argmin(np.abs(INCE - 0.8)))
    satir_adlari = ["BPR-MF (lambda=0)", "Tek lambda = 0.8 (Adim 3)", f"Tek lambda = {INCE[ti]:g} (ince izgara)",
                    "Grup lambda = " + "/".join(f"{INCE[x]:g}" for x in gi)]
    lam_listesi = [np.zeros(n_u, int), np.full(n_u, i08), np.full(n_u, ti), kisi_lambda(gi)]
    sonuc, kullanici = {}, {}
    for ad_y, lam_u in zip(satir_adlari, lam_listesi):
        L, (o, nu, ju) = degerlendir("test", lam_u)
        sonuc[ad_y], kullanici[ad_y] = o, (nu, ju, L)
    S = pd.DataFrame(sonuc).T
    ad_tek, ad_grp = satir_adlari[2], satir_adlari[3]

    testler = []
    for olcu, i, iyi_buyuk in [("NDCG@10", 0, True), ("kalibrasyon hatasi JS", 1, False)]:
        x, y = kullanici[ad_grp][i], kullanici[ad_tek][i]
        if i == 0:
            x, y = x[var_t], y[var_t]
        f = x - y
        iyi, kotu = ((f > 0).sum(), (f < 0).sum()) if iyi_buyuk else ((f < 0).sum(), (f > 0).sum())
        testler.append(f"  {olcu}: ort. fark (grup - tek) = {f.mean():+.5f} (grup daha iyi {iyi} / daha kotu {kotu} / "
                       f"esit {(f == 0).sum()} kullanici)  Wilcoxon p = {stats.wilcoxon(x, y, zero_method='zsplit').pvalue:.2g}")

    goster = ["NDCG@10", "Recall@10", "Precision@10", "ARP@10", "pay_populer", "pay_orta", "pay_az_bilinen",
              "katalog_kapsami", "kalibrasyon_hatasi_JS"]
    ek = [c for c in S.columns if c.endswith("_kesif")]
    gecmis_az = [P[kg == g, 2].mean() for g in range(3)]
    ana = tarama[(tarama.butce == ANA_BUTCE) & (tarama.yontem == "grup_lambda")].iloc[0]
    kayip_grup = [[1 - ND["test"][li][(kg == g) & var_t].mean() / ND["test"][0][(kg == g) & var_t].mean()
                   for li in (i08, len(INCE) - 1)] for g in range(3)]
    satirlar = [
        "ADIM 5a - GRUP BAZLI lambda (katkimizin ilk denemesi)",
        "Gruplar (kesif egilimine gore 3 esit dilim): "
        + ", ".join(f"{KESIF_ADLARI[g]} ({sinir[g][0]}-{sinir[g][1]}, {int((kg == g).sum())} kisi, gecmiste az bilinen "
                    f"%{gecmis_az[g] * 100:.1f})" for g in range(3)),
        f"Secim (sadece dogrulama): NDCG@10 kaybi <= %{ANA_BUTCE * 100:.0f} iken ortalama JS en kucuk.",
        f"  tek lambda (ince izgara 0.01): {INCE[ti]:g}",
        f"  grup lambda (izgara 0.05)    : dusuk={INCE[gi[0]]:g}, orta={INCE[gi[1]]:g}, yuksek={INCE[gi[2]]:g}",
        "",
        "--- SONUC (kisaca) ---",
        f"  Ayni test dogrulugunda grup lambda'nin JS'si, ince tek-lambda egrisine gore %{ana['JS_farki_%']:+.1f} "
        f"(negatif = grup daha iyi). Butce %1-%10 arasinda bu fark "
        f"%{tarama[tarama.yontem == 'grup_lambda']['JS_farki_%'].min():+.1f} ile %{tarama[tarama.yontem == 'grup_lambda']['JS_farki_%'].max():+.1f} arasinda.",
        f"  Rastgele 3 grup ({N_RASTGELE} deneme, %5 butce): fark ort. %{rastgele[:, 2].mean():+.1f} "
        f"(en az %{rastgele[:, 2].min():+.1f}, en cok %{rastgele[:, 2].max():+.1f}).",
        "  -> Kesif egilimine gore gruplamak, tek lambda'ya gore belirgin bir kazanc saglamadi.",
        f"  Neden: uc grubun dogruluk bedeli neredeyse ayni. Test NDCG kaybi lambda=0.8'de "
        + ", ".join(f"{KESIF_ADLARI[g]} %{kayip_grup[g][0] * 100:.1f}" for g in range(3))
        + "; lambda=1'de " + ", ".join(f"{KESIF_ADLARI[g]} %{kayip_grup[g][1] * 100:.1f}" for g in range(3)) + ".",
        "  CP zaten her kullaniciyi KENDI gecmisine (P_u) benzetiyor; kisisellestirme yontemin icinde var.",
        "",
        "--- TEST sonuclari (ilk 10 oneri) ---",
        S[goster].round(4).to_string(),
        "",
        "--- TEST: kesif gruplarina gore ---",
        S[ek].round(4).T.to_string(),
        f"(gecmiste az bilinen payi: dusuk %{gecmis_az[0]*100:.1f}, orta %{gecmis_az[1]*100:.1f}, yuksek %{gecmis_az[2]*100:.1f})",
        "",
        f"--- TEST: grup lambda vs tek lambda={INCE[ti]:g} (ayni kullanicilar, eslestirilmis Wilcoxon testi) ---",
        *testler,
        "  Not: JS farki kucuk ve grup lambda biraz daha dusuk NDCG noktasinda; ayni NDCG'de tek-lambda egrisiyle "
        f"karsilastirinca fark %{ana['JS_farki_%']:+.1f}. Yani anlamli p-degeri, egri uzerinde biraz kaymaktan geliyor.",
        "",
        "--- Butce taramasi (dogrulamada secilen lambda'lar, TEST sonuclari) ---",
        tarama.round(4).to_string(index=False),
    ]

    L = kullanici[ad_grp][2]
    oneri = D["test"]["film"][np.arange(n_u)[:, None], L]
    pd.DataFrame({"user_id": np.repeat(kullanicilar, K), "item_id": oneri.ravel(),
                  "sira": np.tile(np.arange(1, K + 1), n_u),
                  "kesif_grubu": np.repeat(np.array(KESIF_ADLARI)[kg], K)}).to_csv(
        os.path.join(a.out_dir, "adim5a_oneriler_test.csv"), index=False)

    # ---- 4) Grafik ----
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.5))
    ax[0].plot(tJ, tN, "-", lw=1.5, color="#d62728", label="tek λ (0 … 1, adım 0,01)")
    g_ = tarama[tarama.yontem == "grup_lambda"]
    ax[0].plot(g_["test_JS"], g_["test_NDCG@10"], "s", ms=5, color="#1f77b4", label="grup λ, keşif grupları (bütçe %1 … %10)")
    ax[0].plot(rastgele[:, 1], rastgele[:, 0], "x", ms=5, color="#888888", label="grup λ, RASTGELE gruplar (%5 bütçe)")
    ax[0].plot(S.loc[ad_tek, "kalibrasyon_hatasi_JS"], S.loc[ad_tek, "NDCG@10"], "*", ms=15, color="#d62728", mec="k",
               label=f"tek λ={INCE[ti]:g} (%5 bütçe)")
    ax[0].plot(S.loc[ad_grp, "kalibrasyon_hatasi_JS"], S.loc[ad_grp, "NDCG@10"], "*", ms=15, color="#1f77b4", mec="k",
               label="grup λ=" + "/".join(f"{INCE[x]:g}" for x in gi) + " (%5 bütçe)")
    ax[0].set_xlim(0, 0.1); ax[0].set_ylim(0.107, 0.121)
    ax[0].set_xlabel("Kalibrasyon hatası JS (test)  ↓ iyi"); ax[0].set_ylabel("NDCG@10 (test)  ↑ iyi")
    ax[0].set_title("Grup λ, tek λ eğrisinden ayrışmıyor", fontsize=10); ax[0].legend(fontsize=7, loc="lower right")

    renk3 = ["#9ecae1", "#4292c6", "#08306b"]
    for g in range(3):
        m = (kg == g) & var_t
        ax[1].plot(INCE, ND["test"][:, m].mean(1) / ND["test"][0, m].mean(), "-", color=renk3[g],
                   label=f"{['düşük', 'orta', 'yüksek'][g]} keşif")
    ax[1].set_xlabel("λ"); ax[1].set_ylabel("NDCG (λ=0'a oranla, test)")
    ax[1].set_title("Neden kazanç yok: üç grubun bedeli aynı", fontsize=10); ax[1].legend(fontsize=8)

    x3, w = np.arange(3), 0.2
    seri = [(gecmis_az, "geçmiş (hedef)", "#555555"),
            ([S.loc[satir_adlari[0], f"az_bilinen_{k}_kesif"] for k in KESIF_ADLARI], "BPR-MF", "#bbbbbb"),
            ([S.loc[ad_tek, f"az_bilinen_{k}_kesif"] for k in KESIF_ADLARI], f"tek λ={INCE[ti]:g}", "#d62728"),
            ([S.loc[ad_grp, f"az_bilinen_{k}_kesif"] for k in KESIF_ADLARI], "grup λ", "#1f77b4")]
    for i, (dv, et, rk) in enumerate(seri):
        ax[2].bar(x3 + (i - 1.5) * w, dv, w, label=et, color=rk)
    ax[2].set_xticks(x3)
    ax[2].set_xticklabels([f"{k} keşif\ngrup λ={INCE[v]:g}" for k, v in zip(["düşük", "orta", "yüksek"], gi)])
    ax[2].set_ylabel("Az bilinen film payı (test)"); ax[2].legend(fontsize=7)
    ax[2].set_title("Keşif gruplarına göre az bilinen payı", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "adim5a_egri.png"), dpi=150)
    plt.close()

    with open(os.path.join(a.out_dir, "adim5a_ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))
    print(f"\nTamam. Ciktilar: {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
