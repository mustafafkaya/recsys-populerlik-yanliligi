"""
ADIM 5c - CP HEDEFINI SON IZLENENLERDEN HESAPLAMAK

CP her kullaniciya bir hedef koyar: "onerilerdeki populer / orta / az bilinen orani, gecmisindeki orana benzesin".
Simdiye kadar bu oran kullanicinin TUM egitim gecmisinden hesaplandi (P_u). Ama kullanicilar zamanla daha cok az
bilinen film izliyor. Hedefi kullanicinin egitimdeki SON 20 filminden hesaplarsak:
 - oneriler kullanicinin sonra gercekten izlediklerine daha cok benzer mi?
   gelecek_JS = liste ile kullanicinin TEST doneminde izlediklerinin grup dagilimi arasindaki fark (kucuk = iyi)
 - ayni dogrulukta daha cok az bilinen film onerilir mi?
 - buyuk aday listesi (500) bu sefer ise yarar mi? (Adim 5b'de yaramamisti; RQ4)

Kurallar 5a/5b ile ayni: ayni CP, lambda sadece dogrulamada secilir (NDCG@10 kaybi <= %5 iken kendi hedefine gore
JS en kucuk, ince izgara 0.01), test sadece raporlanir. Hedef sadece egitim verisinden hesaplanir (onceki adimlar gibi).
Karsilastirma: ayni TEST NDCG@10'unda, (tum gecmis, 100 aday) egrisine gore az bilinen payi ve gelecek_JS farki.

Kurulum: pip install numpy pandas matplotlib scipy   (adim3_cp.py, adim5a_grup_lambda.py, adim5b_kisisel_lambda.py ayni klasorde)
Calistirma (~1 dk; once Adim 2'yi --aday 500 ile calistir):
  python adim5c_hedef.py --adaylar ./adim2_500 --veri-dir ./recbole_veri --gruplar ./film_gruplari.csv \
      --profiller ./kullanici_profilleri.csv --out-dir ./cikti_adim5c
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
from adim5a_grup_lambda import INCE, ANA_BUTCE, hazirla, tek_sec  # noqa: E402
from adim5b_kisisel_lambda import cp_hizli  # noqa: E402

SON = 20                      # son 20 film: MovieLens'te her kullanicinin en az 20 puani var
ADAY_SAYILARI = [100, 500]
GOSTER = ["NDCG@10", "Recall@10", "Precision@10", "pay_populer", "pay_az_bilinen", "katalog_kapsami",
          "kalibrasyon_hatasi_JS", "gelecek_JS"]


def dagilim(df, fg, kullanicilar):
    """Kullanici basina populer / orta / az bilinen orani. Soguk film (grubu yok) sayilmaz; hic filmi yoksa NaN."""
    t = pd.crosstab(df.u, df.i.map(fg.grup)).reindex(index=kullanicilar, columns=GRUPLAR).fillna(0)
    return t.div(t.sum(1), axis=0).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaylar", default="./adim2_500", help="Adim 2'nin --aday 500 ciktisi")
    ap.add_argument("--veri-dir", default="./recbole_veri")
    ap.add_argument("--gruplar", default="./film_gruplari.csv")
    ap.add_argument("--profiller", default="./kullanici_profilleri.csv")
    ap.add_argument("--out-dir", default="./cikti_adim5c")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tr, va, te = inter_oku(a.veri_dir, "train"), inter_oku(a.veri_dir, "valid"), inter_oku(a.veri_dir, "test")
    fg = pd.read_csv(a.gruplar).set_index("item_id")
    pr = pd.read_csv(a.profiller).set_index("user_id").sort_index()
    kullanicilar = pr.index.values
    n_u, r = len(kullanicilar), np.arange(len(kullanicilar))
    son = tr.sort_values(["u", "t", "i"], kind="mergesort").groupby("u").tail(SON)
    HEDEF = {"tum": pr[["p_populer", "p_orta", "p_az_bilinen"]].values, f"son{SON}": dagilim(son, fg, kullanicilar)}
    assert np.allclose(dagilim(tr, fg, kullanicilar), HEDEF["tum"]), "hedef hesabi Adim 1 ile ayni degil"
    G = dagilim(te, fg, kullanicilar)                            # test doneminde gercekte izlenenler
    var_g = ~np.isnan(G).any(1)
    D = {ad: hazirla(a, ad, h, kullanicilar, fg, tr.i.value_counts()) for ad, h in [("valid", va), ("test", te)]}
    PUAN = {ad: adaylari_oku(os.path.join(a.adaylar, f"adaylar_{ad}.csv"), kullanicilar)[1] for ad in D}
    assert all((np.diff(p, axis=1) <= 0).all() for p in PUAN.values()), "adaylar puana gore sirali degil"

    egri, secim, S_hepsi = {}, {}, {}
    for hd, P in HEDEF.items():
        for M in ADAY_SAYILARI:
            S = {}
            for ad, d in D.items():
                p = PUAN[ad][:, :M]
                mn, mx = p.min(1, keepdims=True), p.max(1, keepdims=True)
                S[ad] = {**{x: d[x][:, :M] for x in ("film", "grup", "pop", "isabet")}, "n_hedef": d["n_hedef"],
                         "puan01": (p - mn) / np.where(mx > mn, mx - mn, 1)}
            sv, st = S["valid"], S["test"]
            assert (cp_hizli(sv["puan01"][:1000], sv["grup"][:1000], P[:1000], 0.9)
                    == cp_sirala(sv["puan01"][:1000], sv["grup"][:1000], P[:1000], 0.9)).all(), "cp_hizli farkli"
            ND, JSv, O = np.zeros((len(INCE), n_u)), np.zeros((len(INCE), n_u)), []
            for li, lam in enumerate(INCE):
                L = cp_hizli(sv["puan01"], sv["grup"], P, lam)
                _, nu, JSv[li] = olculer(L, sv["isabet"], sv["n_hedef"], sv["film"], sv["pop"], sv["grup"], P)
                ND[li] = np.where(sv["n_hedef"] > 0, nu, 0.0)
                L = cp_hizli(st["puan01"], st["grup"], P, lam)
                o, _, _ = olculer(L, st["isabet"], st["n_hedef"], st["film"], st["pop"], st["grup"], P)
                o["gelecek_JS"] = olculer(L, st["isabet"], st["n_hedef"], st["film"], st["pop"], st["grup"], G)[2][var_g].mean()
                O.append(o)
            egri[(hd, M)] = pd.DataFrame(O)
            secim[(hd, M)] = tek_sec(ND, JSv, sv["n_hedef"] > 0, ANA_BUTCE)
            S_hepsi[(hd, M)] = st
            print(f"hedef={hd} M={M} bitti", flush=True)

    # ---- Tablo: %5 butcede secilen lambda, TEST; ayni NDCG'de (tum, 100) egrisine gore fark ----
    b = egri[("tum", ADAY_SAYILARI[0])].sort_values("NDCG@10")
    ayni = lambda kol, nd: np.interp(nd, b["NDCG@10"], b[kol])
    bpr = egri[("tum", ADAY_SAYILARI[0])].iloc[0]
    tablo = [{"hedef": "BPR-MF", "M": 0, "lambda": 0.0, **bpr[GOSTER], "NDCG_kaybi_%": 0.0}]
    for (hd, M), e in egri.items():
        o = e.iloc[secim[(hd, M)]]
        tablo.append({"hedef": hd, "M": M, "lambda": INCE[secim[(hd, M)]], **o[GOSTER],
                      "NDCG_kaybi_%": 100 * (1 - o["NDCG@10"] / bpr["NDCG@10"]),
                      "az_bilinen_farki_puan": 100 * (o["pay_az_bilinen"] - ayni("pay_az_bilinen", o["NDCG@10"])),
                      "gelecek_JS_farki_%": 100 * (o["gelecek_JS"] / ayni("gelecek_JS", o["NDCG@10"]) - 1)})
    T = pd.DataFrame(tablo)
    T.round(5).to_csv(os.path.join(a.out_dir, "adim5c_sonuclar.csv"), index=False)

    # ---- Oneri dosyasi: son 20 hedef, 500 aday (kontrol icin) ----
    hd, M = f"son{SON}", ADAY_SAYILARI[-1]
    st, lam = S_hepsi[(hd, M)], INCE[secim[(hd, M)]]
    L = cp_hizli(st["puan01"], st["grup"], HEDEF[hd], lam)
    pd.DataFrame({"user_id": np.repeat(kullanicilar, K), "item_id": st["film"][r[:, None], L].ravel(),
                  "sira": np.tile(np.arange(1, K + 1), n_u), "lambda": lam}).to_csv(
        os.path.join(a.out_dir, "adim5c_oneriler_test.csv"), index=False)

    # ---- Grafik ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    stil = {("tum", 100): ("#9ecae1", "-"), ("tum", 500): ("#08306b", "-"),
            (f"son{SON}", 100): ("#fdae6b", "--"), (f"son{SON}", 500): ("#a63603", "--")}
    for (hd, M), e in egri.items():
        rk, cz = stil[(hd, M)]
        et = f"{'tüm geçmiş' if hd == 'tum' else f'son {SON} film'}, {M} aday"
        for i, x in enumerate(["pay_az_bilinen", "gelecek_JS"]):
            ax[i].plot(e[x], e["NDCG@10"], cz, color=rk, label=et)
            ax[i].plot(e[x].iloc[secim[(hd, M)]], e["NDCG@10"].iloc[secim[(hd, M)]], "*", ms=12, color=rk, mec="k")
    ax[0].set_xlabel("Az bilinen film payı (test, ilk 10)  → çok")
    ax[1].set_xlabel("Gelecek JS: liste ile test döneminde izlenenler arasındaki fark  ↓ iyi")
    for i, bas in enumerate(["CP hedefi: tüm geçmiş mi, son 20 film mi?", "Öneriler geleceğe ne kadar benziyor?"]):
        ax[i].set_ylabel("NDCG@10 (test)  ↑ iyi"); ax[i].set_title(bas + " (yıldız = %5 bütçe)", fontsize=10)
        ax[i].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "adim5c_egri.png"), dpi=150)
    plt.close()

    pd.set_option("display.width", 250)
    az = lambda X: np.nanmean(X[:, 2])
    satirlar = [
        "ADIM 5c - CP HEDEFI: TUM GECMIS mi, SON 20 FILM mi?",
        f"Secim (sadece dogrulama): NDCG@10 kaybi <= %{ANA_BUTCE * 100:.0f} iken kendi hedefine gore JS en kucuk. Ince izgara (0.01).",
        "gelecek_JS: liste ile kullanicinin test doneminde izlediklerinin grup dagilimi arasindaki fark (kucuk = iyi).",
        "*_farki: ayni TEST NDCG@10'unda (tum gecmis, 100 aday) egrisine gore fark. az_bilinen_farki_puan: yuzde puan (+ = daha cok);",
        "gelecek_JS_farki_%: yuzde (- = gelecege daha yakin).",
        "",
        "--- Hedeflerin az bilinen payi (kullanici ortalamasi) ve test donemine uzakligi ---",
        f"tum gecmis: %{100 * az(HEDEF['tum']):.1f}   son {SON} film: %{100 * az(HEDEF[f'son{SON}']):.1f}   "
        f"test doneminde gercekte: %{100 * az(G):.1f}",
        f"JS(hedef, test donemi): tum gecmis {js(HEDEF['tum'], G)[var_g].mean():.4f}   "
        f"son {SON} film {js(HEDEF[f'son{SON}'], G)[var_g].mean():.4f}",
        "",
        "--- TEST, ilk 10 oneri, %5 butcede secilen lambda ---",
        T.set_index(["hedef", "M"]).round(4).to_string(),
    ]
    with open(os.path.join(a.out_dir, "adim5c_ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))
    print(f"\nTamam. Ciktilar: {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
