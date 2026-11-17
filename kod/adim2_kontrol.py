"""ADIM 2 kontrolu: aday dosyalarini RecBole'dan bagimsiz kontrol eder ve olculeri yeniden hesaplar.
Calistirma: python adim2_kontrol.py ./recbole_veri ./film_gruplari.csv ./cikti_adim2
"""
import sys
import numpy as np
import pandas as pd

veri, gruplar, out = sys.argv[1], sys.argv[2], sys.argv[3]
oku = lambda ad: pd.read_csv(f"{veri}/ml-1m/ml-1m.{ad}.inter", sep="\t", names=["u", "i", "t"], header=0)
tr, va, te = oku("train"), oku("valid"), oku("test")
gr = pd.read_csv(gruplar)
pop = tr.i.value_counts()

for ad, gecmis, hedef in [("valid", tr, va), ("test", pd.concat([tr, va]), te)]:
    c = pd.read_csv(f"{out}/adaylar_{ad}.csv")
    n = c.groupby("user_id").size()
    assert len(n) == 6040 and (n == 100).all(), "kullanici/aday sayisi"
    assert set(c.user_id) == set(tr.u), "kullanici kumesi"
    assert not c.duplicated(["user_id", "item_id"]).any(), "tekrar eden film"
    assert c.item_id.isin(pop.index).all(), "soguk film var"
    gor = c.merge(gecmis[["u", "i"]], left_on=["user_id", "item_id"], right_on=["u", "i"], how="inner")
    assert len(gor) == 0, "gorulmus film var"
    assert (c.groupby("user_id").sira.apply(list).map(lambda x: x == list(range(1, 101)))).all(), "sira"
    assert (c.sort_values(["user_id", "sira"]).groupby("user_id").puan.apply(lambda s: s.is_monotonic_decreasing)).all(), "puan sirasi"
    # olculer (ilk 10)
    ust = c[c.sira <= 10].merge(hedef[["u", "i"]].assign(isabet=1), left_on=["user_id", "item_id"],
                               right_on=["u", "i"], how="left").fillna({"isabet": 0})
    nh = hedef.groupby("u").size()
    ust["dcg"] = ust.isabet / np.log2(ust.sira + 1)
    dcg = ust.groupby("user_id").dcg.sum()
    w = np.cumsum(1 / np.log2(np.arange(2, 12)))
    idcg = nh.clip(upper=10).map(lambda k: w[k - 1])
    ndcg = (dcg / idcg.reindex(dcg.index)).mean()
    rec = (ust.groupby("user_id").isabet.sum() / nh.reindex(dcg.index)).mean()
    tum = c.merge(hedef[["u", "i"]].assign(isabet=1), left_on=["user_id", "item_id"], right_on=["u", "i"], how="left")
    rec100 = (tum.groupby("user_id").isabet.sum() / nh.reindex(dcg.index)).mean()
    g = ust.item_id.map(gr.set_index("item_id").grup).value_counts(normalize=True)
    print(f"{ad}: NDCG@10={ndcg:.4f} Recall@10={rec:.4f} Recall@100={rec100:.4f} "
          f"ARP@10={ust.item_id.map(pop).mean():.1f} az_bilinen={g.get('az_bilinen', 0):.4f} "
          f"populer={g.get('populer', 0):.4f} kapsam={ust.item_id.nunique() / 3706:.4f}  -> kontroller TAMAM")
