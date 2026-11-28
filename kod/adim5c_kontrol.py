"""ADIM 5c kontrolu (adim5c_hedef.py'den bagimsiz):
 1. "Son 20 film" hedefini ve test donemi dagilimini pandas ile bastan hesaplar, ozetteki ortalamalarla karsilastirir.
 2. Rastgele 300 kullanici icin CP'yi makaledeki tanimla (yavas dongu), son 20 hedefiyle, 500 adayla ve secilen
    lambda ile yeniden kurar; oneri dosyasindaki listeyle ayni mi bakar.
 3. NDCG@10, az bilinen payi, hedefe gore JS ve gelecek_JS'yi oneri dosyasindan bastan hesaplar ve
    adim5c_sonuclar.csv'deki (son20, 500 aday) satiriyla karsilastirir.
Calistirma: python adim5c_kontrol.py ./adim2_500 ./recbole_veri ./film_gruplari.csv ./cikti_adim5c
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

aday500, veri, gruplar, out = sys.argv[1:5]
oku = lambda ad: pd.read_csv(next(p for p in (f"{veri}/ml-1m.{ad}.inter", f"{veri}/ml-1m/ml-1m.{ad}.inter") if os.path.exists(p)),
                             sep="\t", names=["u", "i", "t"], header=0)
tr, te = oku("train"), oku("test")
fg = pd.read_csv(gruplar).set_index("item_id")
G = {"populer": 0, "orta": 1, "az_bilinen": 2}
o = pd.read_csv(f"{out}/adim5c_oneriler_test.csv")
satir = pd.read_csv(f"{out}/adim5c_sonuclar.csv").query("hedef == 'son20' and M == 500").iloc[0]
ozet = open(f"{out}/adim5c_ozet.txt", encoding="utf-8").read()
lam = o["lambda"].iloc[0]


def pay(df):
    """Kullanici basina grup paylari; soguk film (grubu yok) sayilmaz."""
    d = df.assign(g=df.i.map(fg.grup)).dropna(subset=["g"])
    return d.groupby("u").g.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=list(G), fill_value=0)


# 1) hedefler
son20 = pay(tr.sort_values(["u", "t", "i"]).groupby("u").tail(20))
gel = pay(te)
for ad, df in [("son 20 film", son20), ("test doneminde gercekte", gel)]:
    dosya = float(re.search(rf"{ad}: %([\d.]+)", ozet).group(1))
    assert len(df) >= 6000 and abs(100 * df.az_bilinen.mean() - dosya) < 0.06, f"{ad}: {100 * df.az_bilinen.mean()} != {dosya}"
print(f"hedefler: son 20 film az bilinen %{100 * son20.az_bilinen.mean():.1f}, test donemi %{100 * gel.az_bilinen.mean():.1f} -> ozetle ayni")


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


# 2) yavas CP, 300 kullanici, son 20 hedefi, 500 aday
c = pd.read_csv(f"{aday500}/adaylar_test.csv").sort_values(["user_id", "sira"])
ayni = 0
for u in np.random.default_rng(1).choice(son20.index.values, 300, replace=False):
    cu = c[c.user_id == u]
    l = cp_yavas(cu.puan.values, cu.item_id.map(fg.grup).map(G).values, son20.loc[u].values.astype(float), lam)
    ayni += list(cu.item_id.values[l]) == list(o[o.user_id == u].sort_values("sira").item_id)
print(f"yavas CP (son 20 hedefi, 500 aday, lambda={lam}) ile ayni liste: {ayni}/300")
assert ayni >= 297, "son 20 hedefli listeler tutarsiz"

# 3) test olculeri
m = o.merge(te[["u", "i"]].assign(isabet=1), left_on=["user_id", "item_id"], right_on=["u", "i"], how="left").fillna({"isabet": 0})
nh = te.groupby("u").size()
dcg = (m.isabet / np.log2(m.sira + 1)).groupby(m.user_id).sum()
w = np.cumsum(1 / np.log2(np.arange(2, 12)))
q = pay(m[["user_id", "item_id"]].set_axis(["u", "i"], axis=1))
jsu = lambda P: np.mean([jensenshannon(P.loc[u].values, q.loc[u].values, base=2) ** 2 for u in P.index])
benim = {"NDCG@10": (dcg / nh.clip(upper=10).map(lambda k: w[k - 1])).mean(),
         "pay_az_bilinen": (m.item_id.map(fg.grup) == "az_bilinen").mean(),
         "kalibrasyon_hatasi_JS": jsu(son20), "gelecek_JS": jsu(gel)}
for k, b in benim.items():
    assert abs(b - satir[k]) <= 1e-4 * max(1, abs(satir[k])) + 5e-5, f"{k}: {b} != {satir[k]}"
print("test olculeri (bastan): " + " ".join(f"{k}={v:.4f}" for k, v in benim.items()) + " -> dosyayla ayni, kontroller TAMAM")
