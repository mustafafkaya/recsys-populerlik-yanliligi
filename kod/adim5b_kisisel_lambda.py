"""
ADIM 5b - KATKIMIZ (ikinci deneme): ADAY SAYISI (5b-1) ve KISISEL lambda_u (5b-2)

5b-1  Aday listesi = BPR-MF'in her kullanici icin sectigi ilk M film. CP sadece bu listenin sirasini
      degistirebilir. Liste buyurse (M = 100, 200, 500) daha cok az bilinen film one cekilebilir mi?
      (Adim 4: testte izlenen az bilinen filmlerin sadece %5,9'u 100 adayin icindeydi.)
5b-2  Her kullaniciya kendi lambda'si (lambda_u) tek lambda'dan daha iyi denge verir mi?
      A) kisisel lambda: dogrulamada her kullanici icin ayri secilir (JS - mu * NDCG en kucuk), sonra ortak
         lambda'ya dogru cekilir: lambda_u = w * kendi + (1 - w) * ortak, w = n / (n + kappa)
         (n = kullanicinin dogrulama film sayisi; az verisi olanin lambda'si sansa kalmasin diye).
      B) formul: lambda_u = a + b * (BPR-MF listesinin kullanicinin gecmisinden sapma sirasi - 0.5)
      Kontrol: ayni lambda_u degerleri kullanicilara RASTGELE dagitilir (20 kez). Sonuc ayni kaliyorsa
      kazanc "kime hangi lambda" sorusundan degil, sadece farkli lambda'larin karisimindan geliyordur.

Kurallar Adim 5a ile ayni:
 - Ayni CP, secim SADECE dogrulamada, test sadece raporlanir.
 - Butce: dogrulama NDCG@10'u lambda=0'a gore en fazla %5 dusebilir; bu butcede ortalama JS en kucuk.
 - Tek lambda ince izgarada (0.01). Ana olcu (JS_farki_%): ayni TEST NDCG@10'unda JS, tek lambda egrisine
   gore yuzde kac farkli (negatif = tek lambda'dan iyi).
 - A'da ayni veriye iki kez bakmamak icin dogrulama her kullanicida zamana gore ikiye bolunur: eski yari (V1)
   ile kisisel lambda'lar kurulur, yeni yari (V2) ile ayar (mu, kappa) secilir. Sonra ayni ayarla tum
   dogrulamadan kurulur ve teste uygulanir.

Hiz: CP'de JS terimi sadece filmin GRUBUNA bagli. Bu yuzden her adimda sadece her gruptan en yuksek puanli
kalan aday yarisir (3 aday). cp_hizli, cp_sirala ile ayni listeyi verir (kod kontrol eder); 500 adayla da hizli.

Kurulum: pip install numpy pandas matplotlib scipy   (adim3_cp.py ve adim5a_grup_lambda.py ayni klasorde)
Calistirma (~2 dk; once Adim 2'yi --aday 500 ile calistir):
  python adim5b_kisisel_lambda.py --adaylar ./adim2_500 --veri-dir ./recbole_veri \
      --gruplar ./film_gruplari.csv --profiller ./kullanici_profilleri.csv --out-dir ./cikti_adim5b
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adim3_cp import K, GRUPLAR, inter_oku, adaylari_oku, js, cp_sirala, olculer  # noqa: E402
from adim5a_grup_lambda import INCE, KABA, ANA_BUTCE, BUTCELER, hazirla, tek_sec  # noqa: E402

ADAY_SAYILARI = [100, 200, 500]
MU = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]   # A: JS ile NDCG arasindaki takas orani
KAPPA = [0, 1, 2, 5, 10, 20, 50, 100, np.inf]                   # A: ortak lambda'ya cekme gucu (inf = tek lambda)
EGIM = np.round(np.arange(-1, 1.0001, 0.2), 1) + 0.0            # B: formuldeki b (0 = tek lambda; +0.0: "-0" yazmasin)
N_RASTGELE = 20
GOSTER = ["lambda_ort", "NDCG@10", "NDCG_kaybi_%", "Recall@10", "Precision@10", "pay_populer", "pay_az_bilinen",
          "katalog_kapsami", "kalibrasyon_hatasi_JS", "JS_farki_%"]


def cp_hizli(puan01, grup, P, lam, k=K):
    """cp_sirala ile ayni liste. Bir grubun icindeki adaylarin JS terimi ayni oldugundan o gruptan sadece
    en yuksek puanli kalan aday (= siradaki ilk aday) kazanabilir. Adaylar puana gore sirali olmali."""
    n_u, m = puan01.shape
    r = np.arange(n_u)
    lam = np.broadcast_to(np.asarray(lam, dtype=float), (n_u,))[:, None]
    say = np.stack([(grup == g).sum(1) for g in range(3)], 1)                                # (u x 3)
    sira = np.stack([np.argsort(grup != g, axis=1, kind="stable")[:, :k] for g in range(3)], 1)  # g grubunun adaylari
    sira = np.where(np.arange(k) < say[:, :, None], sira, m)                                # olmayan aday -> m
    sayac = np.zeros((n_u, 3))                                   # listede her gruptan kac film var
    alinan = np.zeros((n_u, 3), dtype=int)                       # her gruptan kac aday alindi
    liste = np.zeros((n_u, k), dtype=int)
    for adim in range(1, k + 1):
        j = sira[r[:, None], np.arange(3)[None, :], alinan]       # (u x 3) her grubun siradaki adayi
        Q = (sayac[:, None, :] + np.eye(3)[None]) / adim         # o gruptan film eklenirse listenin grup paylari
        h = (1 - lam) * np.take_along_axis(puan01, np.minimum(j, m - 1), 1) - lam * js(P[:, None, :], Q)
        h = np.where(j < m, h, -np.inf)
        g = np.where(h == h.max(1, keepdims=True), j, m + 1).argmin(1)   # esitlikte ilk sutun (cp_sirala gibi)
        liste[:, adim - 1] = j[r, g]
        sayac[r, g] += 1
        alinan[r, g] += 1
    return liste


def kisisel(JSv, ND_fit, n_fit, mu, kappa, ti):
    """A: her kullanici icin kaba izgarada (0.05) JS - mu*NDCG en kucuk lambda; sonra ortak lambda'ya (ti) cekilir.
    Dondurur: her kullanicinin INCE icindeki lambda sirasi (sira = lambda * 100)."""
    kendi = KABA[(JSv[KABA] - mu * ND_fit[KABA]).argmin(0)]
    w = n_fit / (n_fit + kappa)
    return np.rint(w * kendi + (1 - w) * ti).astype(int)


def formul(rr, ai, b):
    """B: lambda_u = a + b * rr (rr: BPR-MF kalibrasyon hatasinin sirasi, -0.5 ... 0.5). Dondurur: INCE sirasi."""
    return np.clip(np.rint(ai + 100 * b * rr), 0, len(INCE) - 1).astype(int)


def sec(secenekler, ND_sec, JS_sec, var, butce):
    """Dogrulamada NDCG kaybi <= butce olanlar icinde ortalama JS'si en kucuk secenegin adini dondurur."""
    r = np.arange(ND_sec.shape[1])
    taban = ND_sec[0][var].mean()
    en_iyi = None
    for ad, idx in secenekler:
        nd, j = ND_sec[idx, r][var].mean(), JS_sec[idx, r].mean()
        if nd >= (1 - butce) * taban and (en_iyi is None or j < en_iyi[1]):
            en_iyi = (ad, j)
    return en_iyi[0] if en_iyi else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaylar", default="./adim2_500", help="Adim 2'nin --aday 500 ciktisi")
    ap.add_argument("--veri-dir", default="./recbole_veri")
    ap.add_argument("--gruplar", default="./film_gruplari.csv")
    ap.add_argument("--profiller", default="./kullanici_profilleri.csv")
    ap.add_argument("--out-dir", default="./cikti_adim5b")
    ap.add_argument("--aday-sayilari", type=int, nargs="+", default=ADAY_SAYILARI)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tr, va, te = inter_oku(a.veri_dir, "train"), inter_oku(a.veri_dir, "valid"), inter_oku(a.veri_dir, "test")
    fg = pd.read_csv(a.gruplar).set_index("item_id")
    pr = pd.read_csv(a.profiller).set_index("user_id").sort_index()
    kullanicilar = pr.index.values
    n_u, r = len(kullanicilar), np.arange(len(kullanicilar))
    pop_tr = tr.i.value_counts()
    P = pr[["p_populer", "p_orta", "p_az_bilinen"]].values

    # dogrulama her kullanicida zamana gore ikiye: eski yari V1, yeni yari V2
    va = va.sort_values(["u", "t", "i"], kind="mergesort")
    eski = (va.groupby("u").cumcount() < va.groupby("u").u.transform("size") // 2).values
    D = {ad: hazirla(a, dosya, h, kullanicilar, fg, pop_tr)
         for ad, dosya, h in [("valid", "valid", va), ("v1", "valid", va[eski]), ("v2", "valid", va[~eski]),
                              ("test", "test", te)]}
    assert D["v1"]["n_hedef"].min() >= 1 and D["v2"]["n_hedef"].min() >= 1, "V1/V2'de filmi olmayan kullanici"
    PUAN = {ad: adaylari_oku(os.path.join(a.adaylar, f"adaylar_{ad}.csv"), kullanicilar)[1] for ad in ("valid", "test")}
    assert all((np.diff(p, axis=1) <= 0).all() for p in PUAN.values()), "adaylar puana gore sirali degil"
    assert max(a.aday_sayilari) <= PUAN["test"].shape[1], "aday dosyasinda yeterli aday yok"
    n_v1, n_v = D["v1"]["n_hedef"], D["valid"]["n_hedef"]
    te_grup = te.i.map(fg.grup)                                   # soguk film: NaN

    tablo, havuz, rastgele_noktalar, E = [], [], {}, {}
    for M in a.aday_sayilari:
        S = {}
        for ad, d in D.items():
            p = PUAN["test" if ad == "test" else "valid"][:, :M]
            mn, mx = p.min(1, keepdims=True), p.max(1, keepdims=True)
            S[ad] = {**{x: d[x][:, :M] for x in ("film", "grup", "pop", "isabet")}, "n_hedef": d["n_hedef"],
                     "puan01": (p - mn) / np.where(mx > mn, mx - mn, 1)}
        sv, st = S["valid"], S["test"]
        for lam in (0.3, 0.9, 1.0):                               # hizli CP = Adim 3'teki CP (ilk 1000 kullanici)
            assert (cp_hizli(sv["puan01"][:1000], sv["grup"][:1000], P[:1000], lam)
                    == cp_sirala(sv["puan01"][:1000], sv["grup"][:1000], P[:1000], lam)).all(), "cp_hizli farkli"

        # ---- 1) Her lambda (ince izgara) icin listeler ve kullanici bazli sonuclar ----
        ND = {x: np.zeros((len(INCE), n_u)) for x in ("valid", "v1", "v2", "test")}
        JS = {x: np.zeros((len(INCE), n_u)) for x in ("valid", "test")}
        AZ = np.zeros(len(INCE))                                  # test listesinde az bilinen payi
        LT = np.zeros((len(INCE), n_u, K), dtype=np.int16)        # test listeleri
        for li, lam in enumerate(INCE):
            for ad, hedefler in [("valid", ("valid", "v1", "v2")), ("test", ("test",))]:
                s = S[ad]
                L = cp_hizli(s["puan01"], s["grup"], P, lam)
                for x in hedefler:
                    o, nu, ju = olculer(L, S[x]["isabet"], S[x]["n_hedef"], s["film"], s["pop"], s["grup"], P)
                    ND[x][li] = np.where(S[x]["n_hedef"] > 0, nu, 0.0)
                JS[ad][li] = ju
            LT[li], AZ[li] = L, o["pay_az_bilinen"]

        var_v, var_t, tum = n_v > 0, st["n_hedef"] > 0, np.ones(n_u, bool)
        tN, tJ = ND["test"][:, var_t].mean(1), JS["test"].mean(1)
        o_ = np.argsort(tN)
        fark = lambda nd, j: 100 * (j / np.interp(nd, tN[o_], tJ[o_]) - 1)   # tek lambda egrisine gore JS farki (%)
        rr = pd.Series(JS["valid"][0]).rank(pct=True).values - 0.5           # BPR-MF'in gecmisten sapma sirasi

        def test_sonuc(idx):
            L = LT[idx, r].astype(int)
            o, _, _ = olculer(L, st["isabet"], st["n_hedef"], st["film"], st["pop"], st["grup"], P)
            return {**o, "lambda_ort": INCE[idx].mean(), "NDCG_kaybi_%": 100 * (1 - o["NDCG@10"] / tN[0]),
                    "JS_farki_%": fark(o["NDCG@10"], o["kalibrasyon_hatasi_JS"])}, L

        def secimler(butce):
            ti = tek_sec(ND["valid"], JS["valid"], var_v, butce)
            mu, kappa = sec((((mu, k), kisisel(JS["valid"], ND["v1"], n_v1, mu, k, ti)) for mu in MU for k in KAPPA),
                            ND["v2"], JS["valid"], tum, butce) or (0, np.inf)
            ai, b = sec((((ai, b), formul(rr, ai, b)) for ai in range(len(INCE)) for b in EGIM),
                        ND["valid"], JS["valid"], var_v, butce)
            return {"tek_lambda": (np.full(n_u, ti), f"lambda={INCE[ti]:g}"),
                    "kisisel_A": (kisisel(JS["valid"], ND["valid"], n_v, mu, kappa, ti), f"mu={mu:g}, kappa={kappa:g}"),
                    "formul_B": (formul(rr, ai, b), f"a={INCE[ai]:g}, b={b:g}")}

        # ---- 2) Butce taramasi (secim dogrulamada, sonuc testte) ----
        tablo.append({"M": M, "butce": 0.0, "yontem": "BPR-MF", "ayar": "lambda=0", **test_sonuc(np.zeros(n_u, int))[0]})
        nokta = {}
        secilen = {}                                              # Adim 5d (bootstrap) icin kullanici bazli kayit
        for butce in BUTCELER:
            for yontem, (idx, ayar) in secimler(butce).items():
                secilen[f"{yontem}_{butce:g}"] = idx
                o, L = test_sonuc(idx)
                rng = np.random.default_rng(0)
                pn = [(ND["test"][p, r][var_t].mean(), JS["test"][p, r].mean())
                      for p in (rng.permutation(idx) for _ in range(N_RASTGELE))]
                rg = [fark(*x) for x in pn]
                tablo.append({"M": M, "butce": butce, "yontem": yontem, "ayar": ayar, **o,
                              "rastgele_ort_%": np.mean(rg), "rastgele_min_%": np.min(rg), "rastgele_max_%": np.max(rg),
                              "lambda_u_%5": np.percentile(INCE[idx], 5), "lambda_u_%95": np.percentile(INCE[idx], 95)})
                if np.isclose(butce, ANA_BUTCE):
                    nokta[yontem] = (idx, L)
                    if yontem == "kisisel_A":
                        rastgele_noktalar[M] = pn
        np.savez_compressed(os.path.join(a.out_dir, f"adim5b_kullanici_M{M}.npz"), ND=ND["test"],
                            JS=JS["test"], var=var_t, **secilen)

        # ---- 3) Aday havuzu (test adaylari) ----
        g = st["grup"]
        havuz.append({"M": M, "adaylarda_az_bilinen_payi": (g == 2).mean(),
                      "az_bilinen_adayi_olmayan_kullanici": int(((g == 2).sum(1) == 0).sum()),
                      **{f"yakalanan_{gad}_%": 100 * (st["isabet"] & (g == c)).sum() / (te_grup == gad).sum()
                         for c, gad in enumerate(GRUPLAR)},
                      "Recall@M": (st["isabet"].sum(1)[var_t] / st["n_hedef"][var_t]).mean()})
        E[M] = dict(tN=tN, tJ=tJ, AZ=AZ, nokta=nokta, st=st,
                    valid_JS=JS["valid"][tek_sec(ND["valid"], JS["valid"], var_v, ANA_BUTCE)].mean())
        print(f"M={M} bitti", flush=True)

    T = pd.DataFrame(tablo)
    H = pd.DataFrame(havuz).set_index("M")
    T.round(5).to_csv(os.path.join(a.out_dir, "adim5b_sonuclar.csv"), index=False)
    H.round(5).to_csv(os.path.join(a.out_dir, "adim5b_aday_havuzu.csv"))
    m_ana = min(E, key=lambda M: E[M]["valid_JS"])               # dogrulamada en dusuk JS veren aday sayisi
    A5 = T[np.isclose(T.butce, ANA_BUTCE) | (T.yontem == "BPR-MF")]

    pd.set_option("display.width", 250)
    satirlar = [
        "ADIM 5b - ADAY SAYISI (5b-1) ve KISISEL lambda_u (5b-2)",
        f"Secim (sadece dogrulama): NDCG@10 kaybi <= %{ANA_BUTCE * 100:.0f} iken ortalama JS en kucuk. Tek lambda ince izgara (0.01).",
        "JS_farki_% = ayni TEST NDCG@10'unda, tek lambda egrisine gore JS farki (negatif = tek lambda'dan iyi).",
        "",
        "--- 5b-1: Aday havuzu (test adaylari) ---",
        "yakalanan_X_% = testte izlenen X grubundaki filmlerin yuzde kaci aday listesinde (CP sadece bunlari one cekebilir)",
        H.round(4).to_string(),
        "",
        "--- 5b-1: Tek lambda, aday sayisina gore (TEST, ilk 10 oneri, %5 butce) ---",
        A5[A5.yontem.isin(["BPR-MF", "tek_lambda"])].set_index(["M", "yontem"])[["ayar"] + GOSTER].round(4).to_string(),
        "",
        "--- 5b-2: Kisisel lambda_u (TEST, %5 butce) ---",
        "kisisel_A: dogrulamada kisi basi secilip ortak lambda'ya cekilen lambda; formul_B: a + b * (BPR-MF sapma sirasi - 0.5)",
        "rastgele_*: ayni lambda_u degerleri kullanicilara rastgele dagitilinca JS_farki_% (20 deneme)",
        A5[A5.yontem != "BPR-MF"].set_index(["M", "yontem"])[
            ["ayar", "lambda_ort", "lambda_u_%5", "lambda_u_%95", "NDCG_kaybi_%", "pay_az_bilinen",
             "kalibrasyon_hatasi_JS", "JS_farki_%", "rastgele_ort_%", "rastgele_min_%", "rastgele_max_%"]].round(4).to_string(),
        "",
        f"Ana aday sayisi (dogrulamada en dusuk JS): M={m_ana}. Grafik ve oneri dosyasi bu M icin.",
        "",
        "--- Butce taramasi: JS_farki_% (her butcede secim dogrulamada; negatif = tek lambda'dan iyi) ---",
        T[T.yontem.isin(["kisisel_A", "formul_B"])].pivot_table(index="butce", columns=["yontem", "M"],
                                                                values="JS_farki_%").round(1).to_string(),
        "",
        "--- Ayni lambda_u'lar kullanicilara rastgele dagitilinca JS_farki_% (20 deneme ortalamasi) ---",
        T[T.yontem.isin(["kisisel_A", "formul_B"])].pivot_table(index="butce", columns=["yontem", "M"],
                                                                values="rastgele_ort_%").round(1).to_string(),
        "Tum satirlar (secilen ayarlar, tum olculer): adim5b_sonuclar.csv",
    ]

    # ---- 4) Oneri dosyasi (kisisel_A, ana M, %5 butce) ----
    idx, L = E[m_ana]["nokta"]["kisisel_A"]
    st = E[m_ana]["st"]
    pd.DataFrame({"user_id": np.repeat(kullanicilar, K), "item_id": st["film"][r[:, None], L].ravel(),
                  "sira": np.tile(np.arange(1, K + 1), n_u), "lambda_u": np.repeat(INCE[idx], K)}).to_csv(
        os.path.join(a.out_dir, "adim5b_oneriler_test.csv"), index=False)

    # ---- 5) Grafik ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    renk = dict(zip(a.aday_sayilari, ["#9ecae1", "#4292c6", "#08306b"]))
    for M, e in E.items():
        ax[0].plot(e["AZ"], e["tN"], "-", color=renk[M], label=f"{M} aday")
        t = T[(T.M == M) & (T.yontem == "tek_lambda") & np.isclose(T.butce, ANA_BUTCE)].iloc[0]
        ax[0].plot(t["pay_az_bilinen"], t["NDCG@10"], "*", ms=13, color=renk[M], mec="k")
    ax[0].set_xlabel("Az bilinen film payı (test, ilk 10)"); ax[0].set_ylabel("NDCG@10 (test)")
    ax[0].set_title("Tek λ: aday sayısı büyüyünce (yıldız = %5 bütçe)", fontsize=10); ax[0].legend(fontsize=8)

    e = E[m_ana]
    ax[1].plot(e["tJ"], e["tN"], "-", lw=1.5, color="#d62728", label="tek λ (0 … 1, adım 0,01)")
    for yontem, isaret, rk, et in [("kisisel_A", "s", "#1f77b4", "kişisel λ_u (A)"), ("formul_B", "^", "#2ca02c", "formül λ_u (B)")]:
        t = T[(T.M == m_ana) & (T.yontem == yontem)]
        ax[1].plot(t["kalibrasyon_hatasi_JS"], t["NDCG@10"], isaret, ms=5, color=rk, label=f"{et}, bütçe %1 … %10")
    rn = np.array(rastgele_noktalar[m_ana])
    ax[1].plot(rn[:, 1], rn[:, 0], "x", ms=5, color="#888888", label="A'nın λ_u'ları RASTGELE dağıtılınca (%5)")
    ax[1].set_xlim(0, max(0.12, float(T[T.M == m_ana]["kalibrasyon_hatasi_JS"].max()) * 1.05))
    ax[1].set_ylim(e["tN"].min() * 0.98, e["tN"][0] * 1.01)
    ax[1].set_xlabel("Kalibrasyon hatası JS (test)  ↓ iyi"); ax[1].set_ylabel("NDCG@10 (test)  ↑ iyi")
    ax[1].set_title(f"Kişisel λ_u vs tek λ ({m_ana} aday)", fontsize=10); ax[1].legend(fontsize=7, loc="lower right")

    x3, w = np.arange(3), 0.8 / len(E)
    for i, M in enumerate(E):
        ax[2].bar(x3 + (i - (len(E) - 1) / 2) * w, [H.loc[M, f"yakalanan_{gad}_%"] for gad in GRUPLAR], w,
                  color=renk[M], label=f"{M} aday")
    ax[2].set_xticks(x3); ax[2].set_xticklabels(["popüler", "orta", "az bilinen"])
    ax[2].set_ylabel("Testte izlenenlerin aday listesindeki payı (%)")
    ax[2].set_title("Darboğaz: aday listesi neyi kapsıyor?", fontsize=10); ax[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "adim5b_egri.png"), dpi=150)
    plt.close()

    with open(os.path.join(a.out_dir, "adim5b_ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))
    print(f"\nTamam. Ciktilar: {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
