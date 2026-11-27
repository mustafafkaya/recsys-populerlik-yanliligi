"""ADIM 5b kontrolu (adim5b_kisisel_lambda.py'den bagimsiz):
 1. 500 adayin ilk 100'u, Adim 2'nin 100 adayiyla ayni mi? (ayni filmler ve puanlar; sadece esit puanlilarin sirasi farkli olabilir)
 2. "Testte izlenen az bilinen filmlerin yuzde kaci adaylarda" degerini her M icin pandas ile bastan hesaplar.
 3. Rastgele 300 kullanici icin CP'yi makaledeki tanimla, yavas bir donguyle ve kullanicinin kendi lambda_u'su ile
    (ana M'nin adaylari) yeniden kurar; oneri dosyasindaki listeyle ayni mi bakar.
 4. Test olculerini oneri dosyasindan bastan hesaplar ve adim5b_sonuclar.csv'deki satirla karsilastirir.
Calistirma: python adim5b_kontrol.py ./adim2_500 ./adim2 ./recbole_veri ./film_gruplari.csv ./kullanici_profilleri.csv ./cikti_adim5b
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

aday500, aday100, veri, gruplar, profiller, out = sys.argv[1:7]
oku = lambda ad: pd.read_csv(next(p for p in (f"{veri}/ml-1m.{ad}.inter", f"{veri}/ml-1m/ml-1m.{ad}.inter") if os.path.exists(p)),
                             sep="\t", names=["u", "i", "t"], header=0)
tr, va, te = oku("train"), oku("valid"), oku("test")
fg = pd.read_csv(gruplar).set_index("item_id")
pr = pd.read_csv(profiller).set_index("user_id").sort_index()
G = {"populer": 0, "orta": 1, "az_bilinen": 2}
c = pd.read_csv(f"{aday500}/adaylar_test.csv").sort_values(["user_id", "sira"])
T = pd.read_csv(f"{out}/adim5b_sonuclar.csv")
H = pd.read_csv(f"{out}/adim5b_aday_havuzu.csv").set_index("M")
o = pd.read_csv(f"{out}/adim5b_oneriler_test.csv")
M_ana = int(re.search(r"Ana aday sayisi .*?M=(\d+)", open(f"{out}/adim5b_ozet.txt", encoding="utf-8").read()).group(1))

# 1) ilk 100 aday
for ad in ["valid", "test"]:
    a = pd.read_csv(f"{aday100}/adaylar_{ad}.csv").sort_values(["user_id", "sira"]).reset_index(drop=True)
    b = pd.read_csv(f"{aday500}/adaylar_{ad}.csv").query("sira <= 100").sort_values(["user_id", "sira"]).reset_index(drop=True)
    farkli = (a.item_id != b.item_id).values
    assert (a.user_id == b.user_id).all() and (a.puan == b.puan).all(), "ilk 100 adayin puanlari farkli"
    assert set(zip(a.user_id, a.item_id)) == set(zip(b.user_id, b.item_id)), "ilk 100 adayin filmleri farkli"
    print(f"{ad}: ilk 100 aday ayni (esit puanli oldugu icin sirasi farkli satir: {farkli.sum()})")

# 2) aday havuzu: testte izlenen her gruptan filmlerin yuzde kaci ilk M adayda
tg = te.assign(g=te.i.map(fg.grup))
for M in H.index:
    m = tg.merge(c[c.sira <= M], left_on=["u", "i"], right_on=["user_id", "item_id"], how="left")
    for gad in G:
        benim = 100 * m[m.g == gad].sira.notna().mean()
        assert abs(benim - H.loc[M, f"yakalanan_{gad}_%"]) < 1e-3, f"M={M} {gad}: {benim} != {H.loc[M, f'yakalanan_{gad}_%']}"
    print(f"M={M}: az bilinen yakalanan %{100 * m[m.g == 'az_bilinen'].sira.notna().mean():.2f} -> dosyayla ayni")


def cp_yavas(puan, grup, p, lam, k=10):
    """Makaledeki tanim: her adimda (1-lam)*Rel(liste+i) - lam*JS(P, Q(liste+i)) en buyuk olan i eklenir."""
    puan = (puan - puan.min()) / (puan.max() - puan.min())
    liste = []
    for _ in range(k):
        en_iyi, en_iyi_deger = None, -np.inf
        for i in range(len(puan)):
            if i in liste:
                continue
            aday = liste + [i]
            q = np.bincount(grup[aday], minlength=3) / len(aday)
            deger = (1 - lam) * puan[aday].sum() - lam * jensenshannon(p, q, base=2) ** 2
            if deger > en_iyi_deger + 1e-12:
                en_iyi, en_iyi_deger = i, deger
        liste.append(en_iyi)
    return liste


# 3) yavas CP, 300 kullanici, kendi lambda_u'lariyla
rng = np.random.default_rng(1)
lam_u = o.groupby("user_id").lambda_u.first()
ayni = 0
for u in rng.choice(pr.index.values, 300, replace=False):
    cu = c[(c.user_id == u) & (c.sira <= M_ana)]
    l = cp_yavas(cu.puan.values, cu.item_id.map(fg.grup).map(G).values,
                 pr.loc[u, ["p_populer", "p_orta", "p_az_bilinen"]].values.astype(float), lam_u[u])
    ayni += list(cu.item_id.values[l]) == list(o[o.user_id == u].sort_values("sira").item_id)
print(f"yavas CP (M={M_ana}, kisisel lambda_u) ile ayni liste: {ayni}/300")
assert ayni >= 297, "kisisel lambda listeleri tutarsiz"

# 4) test olculeri
assert len(o) == 60400 and not o.duplicated(["user_id", "item_id"]).any()
assert len(o.merge(pd.concat([tr, va]), left_on=["user_id", "item_id"], right_on=["u", "i"])) == 0, "gorulmus film"
m = o.merge(te[["u", "i"]].assign(isabet=1), left_on=["user_id", "item_id"], right_on=["u", "i"], how="left").fillna({"isabet": 0})
nh = te.groupby("u").size()
dcg = (m.isabet / np.log2(m.sira + 1)).groupby(m.user_id).sum()
w = np.cumsum(1 / np.log2(np.arange(2, 12)))
hit = m.groupby("user_id").isabet.sum()
pay = m.item_id.map(fg.grup).value_counts(normalize=True)
q = m.assign(g=m.item_id.map(fg.grup)).groupby("user_id").g.value_counts(normalize=True).unstack(fill_value=0)[list(G)]
js = np.mean([jensenshannon(pr.loc[u, ["p_populer", "p_orta", "p_az_bilinen"]].values.astype(float), q.loc[u].values, base=2) ** 2
              for u in q.index])
benim = {"NDCG@10": (dcg / nh.clip(upper=10).map(lambda k: w[k - 1])).mean(), "Recall@10": (hit / nh).mean(),
         "Precision@10": (hit.reindex(nh.index) / 10).mean(), "pay_populer": pay["populer"], "pay_az_bilinen": pay["az_bilinen"],
         "katalog_kapsami": m.item_id.nunique() / 3706, "kalibrasyon_hatasi_JS": js, "lambda_ort": lam_u.mean()}
satir = T[(T.M == M_ana) & (T.yontem == "kisisel_A") & np.isclose(T.butce, 0.05)].iloc[0]
for k, b in benim.items():
    assert abs(b - satir[k]) <= 1e-4 * max(1, abs(satir[k])) + 5e-5, f"{k}: {b} != {satir[k]}"
print("test olculeri (bastan): " + " ".join(f"{k}={v:.4f}" for k, v in benim.items()) + " -> dosyayla ayni, kontroller TAMAM")
