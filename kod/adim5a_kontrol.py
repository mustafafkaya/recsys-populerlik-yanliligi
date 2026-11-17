"""ADIM 5a kontrolu (adim5a_grup_lambda.py'den bagimsiz):
 1. Kesif gruplarini bastan hesaplar (siralayip uce bolerek) ve oneri dosyasindakiyle karsilastirir.
 2. Rastgele 300 kullanici icin CP'yi makaledeki tanimla, yavas bir donguyle, kullanicinin GRUP lambda'si ile
    yeniden kurar; oneri dosyasindaki listeyle ayni mi bakar.
 3. Test olculerini oneri dosyasindan pandas ile bastan hesaplar ve adim5a_ozet.txt'deki satirla karsilastirir.
Calistirma: python adim5a_kontrol.py ./adaylar ./recbole_veri ./film_gruplari.csv ./kullanici_profilleri.csv ./cikti_adim5a
"""
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

aday_dir, veri, gruplar, profiller, out = sys.argv[1:6]
oku = lambda ad: pd.read_csv(f"{veri}/ml-1m.{ad}.inter", sep="\t", names=["u", "i", "t"], header=0) \
    if __import__("os").path.exists(f"{veri}/ml-1m.{ad}.inter") else \
    pd.read_csv(f"{veri}/ml-1m/ml-1m.{ad}.inter", sep="\t", names=["u", "i", "t"], header=0)
tr, va, te = oku("train"), oku("valid"), oku("test")
fg = pd.read_csv(gruplar).set_index("item_id")
pr = pd.read_csv(profiller).set_index("user_id").sort_index()
G = {"populer": 0, "orta": 1, "az_bilinen": 2}
c = pd.read_csv(f"{aday_dir}/adaylar_test.csv").sort_values(["user_id", "sira"])
o = pd.read_csv(f"{out}/adim5a_oneriler_test.csv")
ozet = open(f"{out}/adim5a_ozet.txt", encoding="utf-8").read()
lam = dict(re.findall(r"(dusuk|orta|yuksek)=([0-9.]+)", ozet.split("grup lambda (izgara 0.05)")[1].splitlines()[0]))
lam = {k: float(v) for k, v in lam.items()}
print("grup lambda'lari:", lam)

# 1) kesif gruplari: kullanicilari kesif egilimine gore sirala (esitlikte user_id), uce bol
s = pr.reset_index().sort_values(["kesif_egilimi", "user_id"]).user_id.values
benim_grup = pd.Series(np.repeat(["dusuk", "orta", "yuksek"], [len(s) - 2 * (len(s) // 3), len(s) // 3, len(s) // 3]), index=s)
dosya_grup = o.groupby("user_id").kesif_grubu.first()
uyum = (benim_grup.reindex(dosya_grup.index) == dosya_grup).mean()
print(f"kesif gruplari ayni olan kullanici orani: {uyum:.4f}")
assert uyum > 0.999, "kesif gruplari tutarsiz"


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


# 2) yavas CP ile 300 kullanici
rng = np.random.default_rng(1)
ayni = 0
orneklem = rng.choice(pr.index.values, 300, replace=False)
for u in orneklem:
    cu = c[c.user_id == u]
    l = cp_yavas(cu.puan.values, cu.item_id.map(fg.grup).map(G).values,
                 pr.loc[u, ["p_populer", "p_orta", "p_az_bilinen"]].values.astype(float), lam[dosya_grup[u]])
    ayni += list(cu.item_id.values[l]) == list(o[o.user_id == u].sort_values("sira").item_id)
print(f"yavas CP ile ayni liste: {ayni}/300")
assert ayni >= 297, "grup lambda listeleri tutarsiz"

# 3) test olculeri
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
benim = [(dcg / nh.clip(upper=10).map(lambda k: w[k - 1])).mean(), (hit / nh).mean(), (hit.reindex(nh.index) / 10).mean(),
         m.item_id.map(tr.i.value_counts()).mean(), pay["populer"], pay["orta"], pay["az_bilinen"],
         m.item_id.nunique() / 3706, js]
satir = next(s for s in ozet.splitlines() if s.startswith("Grup lambda ="))
ozetteki = [float(x) for x in satir.split()[-9:]]
for b, z in zip(benim, ozetteki):
    assert abs(b - z) <= 1e-4 * max(1, abs(z)) + 5e-5, f"{b} != {z}"
print("test olculeri (bastan): " + " ".join(f"{x:.4f}" for x in benim) + " -> ozetle ayni, kontroller TAMAM")
