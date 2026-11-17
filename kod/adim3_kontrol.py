"""ADIM 3 kontrolu (adim3_cp.py'den bagimsiz):
 1. CP'yi makaledeki tanimla, kullanici kullanici, yavas ve sade bir dongu ile yeniden yazar
    (Rel = secilen filmlerin puan TOPLAMI, JS = scipy) ve hizli surumle ayni listeyi verdigini kontrol eder.
 2. adim3_oneriler_test.csv'den olculeri pandas ile bastan hesaplar, adim3_lambda_tarama.csv ile karsilastirir.
Calistirma: python adim3_kontrol.py ./adaylar ./recbole_veri ./film_gruplari.csv ./kullanici_profilleri.csv ./cikti_adim3
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adim3_cp import cp_sirala, inter_oku  # noqa: E402

aday_dir, veri, gruplar, profiller, out = sys.argv[1:6]
fg = pd.read_csv(gruplar).set_index("item_id")
pr = pd.read_csv(profiller).set_index("user_id").sort_index()
G = {"populer": 0, "orta": 1, "az_bilinen": 2}
c = pd.read_csv(f"{aday_dir}/adaylar_test.csv").sort_values(["user_id", "sira"])
tarama = pd.read_csv(f"{out}/adim3_lambda_tarama.csv")
lam_sec = float(open(f"{out}/adim3_ozet.txt", encoding="utf-8").read().split("Secilen lambda = ")[1].split()[0])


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


# --- 1) yavas vs hizli (rastgele 300 kullanici, 3 lambda) ---
rng = np.random.default_rng(0)
orneklem = rng.choice(pr.index.values, 300, replace=False)
for lam in [0.3, lam_sec, 1.0]:
    ayni = 0
    for u in orneklem:
        cu = c[c.user_id == u]
        puan, grup = cu.puan.values, cu.item_id.map(fg.grup).map(G).values
        p = pr.loc[u, ["p_populer", "p_orta", "p_az_bilinen"]].values.astype(float)
        p01 = (puan - puan.min()) / (puan.max() - puan.min())
        hizli = cp_sirala(p01[None], grup[None], p[None], lam)[0].tolist()
        ayni += hizli == cp_yavas(puan, grup, p, lam)
    print(f"lambda={lam}: yavas ve hizli surum {ayni}/{len(orneklem)} kullanicida ayni liste")
    assert ayni >= 0.99 * len(orneklem), "CP uygulamasi tutarsiz"

# --- 2) secilen lambda'nin test olculerini bastan hesapla ---
tr, va, te = inter_oku(veri, "train"), inter_oku(veri, "valid"), inter_oku(veri, "test")
o = pd.read_csv(f"{out}/adim3_oneriler_test.csv")
assert len(o) == 60400 and (o.groupby("user_id").size() == 10).all(), "liste boyu"
assert not o.duplicated(["user_id", "item_id"]).any(), "tekrar eden film"
assert len(o.merge(pd.concat([tr, va]), left_on=["user_id", "item_id"], right_on=["u", "i"])) == 0, "gorulmus film"
assert len(o.merge(c, on=["user_id", "item_id"])) == len(o), "aday disi film"
o = o.merge(te[["u", "i"]].assign(isabet=1), left_on=["user_id", "item_id"], right_on=["u", "i"], how="left").fillna({"isabet": 0})
nh = te.groupby("u").size()
dcg = (o.isabet / np.log2(o.sira + 1)).groupby(o.user_id).sum()
w = np.cumsum(1 / np.log2(np.arange(2, 12)))
idcg = nh.clip(upper=10).map(lambda k: w[k - 1]).reindex(dcg.index)
pay = o.item_id.map(fg.grup).value_counts(normalize=True)
q = o.assign(g=o.item_id.map(fg.grup)).groupby("user_id").g.value_counts(normalize=True).unstack(fill_value=0)[list(G)]
js = [jensenshannon(pr.loc[u, ["p_populer", "p_orta", "p_az_bilinen"]].values.astype(float), q.loc[u].values, base=2) ** 2
      for u in q.index]
benim = {"NDCG@10": (dcg / idcg).mean(), "Recall@10": (o.groupby("user_id").isabet.sum() / nh).mean(),
         "Precision@10": (o.groupby("user_id").isabet.sum().reindex(nh.index) / 10).mean(),
         "ARP@10": o.item_id.map(tr.i.value_counts()).mean(), "pay_populer": pay["populer"],
         "pay_az_bilinen": pay["az_bilinen"], "katalog_kapsami": o.item_id.nunique() / 3706,
         "kalibrasyon_hatasi_JS": np.mean(js)}
satir = tarama[(tarama.veri == "test") & (tarama["lambda"] == lam_sec)].iloc[0]
for ad, deger in benim.items():
    assert abs(deger - satir[ad]) < 1e-3 * max(1, abs(deger)), f"{ad}: {deger} != {satir[ad]}"
print(f"test, lambda={lam_sec}: " + " ".join(f"{k}={v:.4f}" for k, v in benim.items()) + " -> kontroller TAMAM")
