"""
ADIM 5d - EK ANALIZLER (yeni deney yok; 5b'nin 5 tohumluk ciktilari ve aday dosyalari kullanilir)

 1. Butce asimi: lambda dogrulamada "NDCG kaybi <= %X" ile secildi; testte kayip ne kadar? Testte %5'i asmamak icin
    dogrulamada hangi butce gerekirdi?  (adim5b_sonuclar.csv'den, 100 aday, tek lambda)
 2. Anlamlilik: kisisel lambda'nin (A, B) tek lambda'ya gore JS_farki_% icin %95 guven araligi. Kullanicilar 1000 kez
    yeniden ornekleniyor (bootstrap); her ornekte tek lambda egrisi ve yontemin noktasi bastan hesaplaniyor.
    Aralik tamamen 0'in altindaysa kazanc sans eseri degil.  (adim5b_kullanici_M*.npz'den)
 3. CP kimin isine yariyor? %5 butcedeki tek lambda (100 aday) ile BPR-MF, kullanici gruplarina gore karsilastirilir:
    kesif egilimi (gecmisteki az bilinen payi) ve etkinlik (egitimdeki film sayisi), ucer esit grup.

Kurulum: pip install numpy pandas   (adim3_cp.py, adim5a_grup_lambda.py, adim5b_kisisel_lambda.py ayni klasorde)
Calistirma (~1 dk; once calistir_tohumlar.sh ile 5b her tohumda calismis olmali):
  python kod/adim5d_ek_analizler.py --tohumlar veri/tohum_2020 veri/tohum_2021 ... --veri-dir veri/adim1/recbole_veri \
      --gruplar veri/adim1/film_gruplari.csv --profiller veri/adim1/kullanici_profilleri.csv --out-dir sonuclar/adim5d
"""
import argparse
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adim3_cp import GRUPLAR, inter_oku, adaylari_oku, olculer  # noqa: E402
from adim5a_grup_lambda import INCE, hazirla  # noqa: E402
from adim5b_kisisel_lambda import cp_hizli  # noqa: E402

N_BOOT = 1000


def bootstrap_fark(ND, JS, var, idx, rng):
    """JS_farki_% (yontem noktasi vs tek lambda egrisi, ayni NDCG'de) ve kullanici bootstrap'i ile %95 araligi."""
    W = rng.multinomial(var.sum(), np.full(var.sum(), 1 / var.sum()), size=N_BOOT).astype(float)  # (boot x u)
    nd_e, js_e = ND[:, var] @ W.T / var.sum(), JS[:, var] @ W.T / var.sum()      # tek lambda egrisi: (lambda x boot)
    r = np.arange(ND.shape[1])[var]
    nd_y, js_y = W @ ND[idx[var], r] / var.sum(), W @ JS[idx[var], r] / var.sum()  # yontem noktasi: (boot,)
    f = lambda nd, js, ne, je: 100 * (js / np.interp(nd, ne[np.argsort(ne)], je[np.argsort(ne)]) - 1)
    nokta = f(ND[idx[var], r].mean(), JS[idx[var], r].mean(), ND[:, var].mean(1), JS[:, var].mean(1))
    b = np.array([f(nd_y[k], js_y[k], nd_e[:, k], js_e[:, k]) for k in range(N_BOOT)])
    return nokta, *np.percentile(b, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tohumlar", nargs="+", required=True, help="her biri adim2_500/ ve adim5b/ iceren klasorler")
    ap.add_argument("--veri-dir", default="./recbole_veri")
    ap.add_argument("--gruplar", default="./film_gruplari.csv")
    ap.add_argument("--profiller", default="./kullanici_profilleri.csv")
    ap.add_argument("--out-dir", default="./cikti_adim5d")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    ad = lambda d: os.path.basename(os.path.abspath(d))
    satirlar = ["ADIM 5d - EK ANALIZLER (5 tohum; yeni deney yok)", ""]

    # ---- 1) Butce asimi ----
    T = pd.concat([pd.read_csv(f"{d}/adim5b/adim5b_sonuclar.csv").assign(tohum=ad(d)) for d in a.tohumlar])
    t = T[(T.M == 100) & (T.yontem == "tek_lambda")]
    b = t.groupby("butce")["NDCG_kaybi_%"].agg(["mean", "std", "max"]).rename(
        columns={"mean": "test_kaybi_ort_%", "std": "std", "max": "en_kotu_tohum_%"})
    uygun = b.index[b["en_kotu_tohum_%"] <= 5].max()
    satirlar += ["--- 1) Butce asimi (100 aday, tek lambda): dogrulamadaki butce -> TEST NDCG@10 kaybi ---", b.round(2).to_string(),
                 f"-> Testte her tohumda kaybin %5'i asmamasi icin dogrulama butcesi en fazla %{100 * uygun:.0f} olmali.", ""]

    # ---- 2) Bootstrap ----
    rng, satir = np.random.default_rng(0), []
    for d in a.tohumlar:
        for M in (100, 200, 500):
            z = np.load(f"{d}/adim5b/adim5b_kullanici_M{M}.npz")
            for butce in (0.01, 0.02, 0.03, 0.05):
                for y in ("kisisel_A", "formul_B"):
                    nokta, alt, ust = bootstrap_fark(z["ND"], z["JS"], z["var"], z[f"{y}_{butce:g}"], rng)
                    dosya = T[(T.tohum == ad(d)) & (T.M == M) & np.isclose(T.butce, butce) & (T.yontem == y)]["JS_farki_%"].iloc[0]
                    assert abs(nokta - dosya) < 0.01, f"{ad(d)} M={M} {y} {butce}: {nokta} != {dosya}"   # 5b ile ayni nokta
                    satir.append({"tohum": ad(d), "M": M, "butce": butce, "yontem": y, "JS_farki_%": nokta, "alt_%": alt, "ust_%": ust})
    B = pd.DataFrame(satir)
    B.round(3).to_csv(os.path.join(a.out_dir, "adim5d_bootstrap.csv"), index=False)
    ozet = B.groupby(["yontem", "butce", "M"]).apply(lambda g: pd.Series({
        "JS_farki_ort_%": g["JS_farki_%"].mean(), "anlamli_iyi (ust<0)": f"{(g['ust_%'] < 0).sum()}/{len(g)}",
        "anlamli_kotu (alt>0)": f"{(g['alt_%'] > 0).sum()}/{len(g)}"}), include_groups=False)
    satirlar += ["--- 2) Anlamlilik: tek lambda'ya gore JS_farki_% icin %95 bootstrap araligi (kac tohumda) ---",
                 "anlamli_iyi: aralik tamamen 0'in altinda (kazanc sans degil); anlamli_kotu: tamamen ustunde.",
                 ozet.round(1).to_string(), "Tohum bazinda araliklar: adim5d_bootstrap.csv", ""]

    # ---- 3) Kullanici gruplari ----
    tr, te = inter_oku(a.veri_dir, "train"), inter_oku(a.veri_dir, "test")
    fg = pd.read_csv(a.gruplar).set_index("item_id")
    pr = pd.read_csv(a.profiller).set_index("user_id").sort_index()
    k = pr.index.values
    P = pr[["p_populer", "p_orta", "p_az_bilinen"]].values
    G = pd.crosstab(te.u, te.i.map(fg.grup)).reindex(index=k, columns=GRUPLAR).fillna(0)
    var_g = (G.sum(1) > 0).values
    G = (G.div(G.sum(1).replace(0, 1), axis=0)).values
    grp = {"kesif": pd.qcut(pr.kesif_egilimi, 3, labels=["dusuk", "orta", "yuksek"]).values,
           "etkinlik": pd.qcut(tr.groupby("u").size().reindex(k), 3, labels=["az", "orta", "cok"]).values}
    kayit = []
    for d in a.tohumlar:
        s = hazirla(SimpleNamespace(adaylar=f"{d}/adim2_500"), "test", te, k, fg, tr.i.value_counts())
        p = adaylari_oku(f"{d}/adim2_500/adaylar_test.csv", k)[1][:, :100]
        mn, mx = p.min(1, keepdims=True), p.max(1, keepdims=True)
        s = {**{x: s[x][:, :100] for x in ("film", "grup", "pop", "isabet")}, "n_hedef": s["n_hedef"],
             "puan01": (p - mn) / np.where(mx > mn, mx - mn, 1)}
        lam = float(t[t.tohum == ad(d)].query("butce == 0.05").ayar.iloc[0].split("=")[1])
        for yontem, l in [("BPR-MF", 0.0), ("CP", lam)]:
            L = cp_hizli(s["puan01"], s["grup"], P, l)
            _, nu, ju = olculer(L, s["isabet"], s["n_hedef"], s["film"], s["pop"], s["grup"], P)
            gu = olculer(L, s["isabet"], s["n_hedef"], s["film"], s["pop"], s["grup"], G)[2]
            if yontem == "CP":   # 5b ile ayni liste mi
                assert abs(nu[s["n_hedef"] > 0].mean() - t[t.tohum == ad(d)].query("butce == 0.05")["NDCG@10"].iloc[0]) < 1e-4
            az = (np.take_along_axis(s["grup"], L, 1) == 2)
            for boyut, etiket in grp.items():
                for e in pd.unique(etiket):
                    m = etiket == e
                    kayit.append({"tohum": ad(d), "boyut": boyut, "grup": e, "yontem": yontem, "NDCG@10": nu[m].mean(),
                                  "az_bilinen_payi": az[m].mean(), "en_az_1_az_bilinen_%": 100 * az[m].any(1).mean(),
                                  "JS_gecmis": ju[m].mean(), "gelecek_JS": gu[m & var_g].mean()})
    K = pd.DataFrame(kayit).groupby(["boyut", "grup", "yontem"]).mean(numeric_only=True).unstack("yontem")
    K = K.reindex([("etkinlik", g) for g in ("az", "orta", "cok")] + [("kesif", g) for g in ("dusuk", "orta", "yuksek")])
    deg = pd.DataFrame({"NDCG_kaybi_%": 100 * (1 - K[("NDCG@10", "CP")] / K[("NDCG@10", "BPR-MF")]),
                        "az_bilinen_payi": K[("az_bilinen_payi", "BPR-MF")].map("{:.3f}".format) + " -> " + K[("az_bilinen_payi", "CP")].map("{:.3f}".format),
                        "en_az_1_az_bilinen_%": K[("en_az_1_az_bilinen_%", "BPR-MF")].map("{:.0f}".format) + " -> " + K[("en_az_1_az_bilinen_%", "CP")].map("{:.0f}".format),
                        "JS_gecmis_dusus_%": 100 * (1 - K[("JS_gecmis", "CP")] / K[("JS_gecmis", "BPR-MF")]),
                        "gelecek_JS_dusus_%": 100 * (1 - K[("gelecek_JS", "CP")] / K[("gelecek_JS", "BPR-MF")])})
    K.round(4).to_csv(os.path.join(a.out_dir, "adim5d_kullanici_gruplari.csv"))
    satirlar += ["--- 3) CP (%5 butce, 100 aday) BPR-MF'e gore: kullanici gruplari (5 tohum ortalamasi; ucer esit grup) ---",
                 "etkinlik: egitimdeki film sayisi; kesif: gecmisteki az bilinen payi. Dusus % pozitif = CP daha iyi.",
                 deg.round(1).to_string(), "Ham degerler: adim5d_kullanici_gruplari.csv"]

    with open(os.path.join(a.out_dir, "adim5d_ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))


if __name__ == "__main__":
    main()
