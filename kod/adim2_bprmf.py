"""
ADIM 2 - Temel model: BPR-MF (RecBole) + her kullanici icin ilk 100 aday

Ne yapar?
  1. Adim 1'in hazirladigi bolmeyi (ml-1m.train/valid/test.inter) RecBole'a verir
  2. BPR-MF modelini egitir; her tur sonunda dogrulama verisinde NDCG@10'a bakar,
     en iyi turdaki modeli saklar (erken durdurma)
  3. Her kullanici icin, daha once izlemedigi filmlerden en yuksek puanli 100'unu yazar
       - adaylar_valid.csv : sadece egitimde gorulenler cikarilir  -> Adim 3'te lambda SECMEK icin
       - adaylar_test.csv  : egitim + dogrulamada gorulenler cikarilir -> SON sonuclari raporlamak icin
  4. Ilk 10 oneri icin dogruluk (NDCG, Recall) ve populerlik olculerini (ARP, az bilinen
     orani, katalog kapsami) hesaplar. Bu satir, Adim 3'te "yeniden siralamadan once" satiri olur.
  5. Bir grafik cizer: kullanicilarin gecmisi vs. BPR-MF'in onerdikleri (grup paylari)

Kurulum (bir kez):
  pip install torch recbole kmeans-pytorch
  recbole_veri.zip'i ac, 3 dosyayi ./recbole_veri/ml-1m/ klasorune koy

Calistirma (CPU'da ~2-3 dk):
  python adim2_bprmf.py --veri-dir ./recbole_veri --gruplar ./film_gruplari.csv
  python adim2_bprmf.py ... --arama      # kucuk ayar aramasi (dogrulama verisiyle), sonra en iyisiyle devam
  python adim2_bprmf.py ... --aday 500   # Adim 5b: 500 aday (ilk 100'u, 100'luk calismayla ayni)

Secilen ayar: embedding_size=128, learning_rate=0.001, weight_decay=0 (ayar_aramasi.csv)

Not: "soguk" 52 film (egitimde hic gecmeyen) aday listesine alinmaz; model onlari hic gormedi.
"""
import argparse
import itertools
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")        # eski RecBole'un zararsiz uyarilarini gizle

import numpy as np
import pandas as pd
import torch

# ---- Eski RecBole (1.2.0) + yeni numpy/torch uyumu icin kucuk yamalar --------------------
for _eski, _yeni in [("float_", np.float64), ("complex_", np.complex128), ("unicode_", np.str_)]:
    if not hasattr(np, _eski):
        setattr(np, _eski, _yeni)
_torch_load = torch.load
def _load(*a, **k):                      # kendi kaydettigimiz modeli geri yuklerken gerekli
    k.setdefault("weights_only", False)
    return _torch_load(*a, **k)
torch.load = _load
# -------------------------------------------------------------------------------------------

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.model.general_recommender import BPR
from recbole.trainer import Trainer
from recbole.utils import init_seed

# ---- Ayarlanabilir kisim ------------------------------------------------------------------
ADAY_SAYISI = 100            # her kullanici icin kac aday
K = 10                       # olculer ilk 10 oneri icin
# Secilen ayar (--arama ile bulundu; dogrulama NDCG@10'a gore)
VARSAYILAN = dict(embedding_size=128, learning_rate=1e-3, weight_decay=0.0)
# --arama ile denenecek ayarlar
# --arama ile denenecek ayarlar. Once 32 boyutta 4 ayar denendi; weight_decay=1e-5 ikisinde de
# daha kotu cikti, bu yuzden 64 ve 128 boyutta sadece weight_decay=0 denendi.
IZGARA = ([dict(embedding_size=32, learning_rate=lr, weight_decay=wd) for lr in (1e-3, 2e-3) for wd in (0.0, 1e-5)]
          + [dict(embedding_size=e, learning_rate=lr, weight_decay=0.0) for e in (64, 128) for lr in (1e-3, 2e-3)])
GRUPLAR = ["populer", "orta", "az_bilinen"]
# -------------------------------------------------------------------------------------------


def ayarlar(veri_dir, out_dir, hp, tohum, epochs):
    return dict(
        data_path=veri_dir, dataset="ml-1m",
        benchmark_filename=["train", "valid", "test"],        # hazir bolmeyi kullan
        USER_ID_FIELD="user_id", ITEM_ID_FIELD="item_id", TIME_FIELD="timestamp",
        load_col={"inter": ["user_id", "item_id", "timestamp"]},
        train_neg_sample_args={"distribution": "uniform", "sample_num": 1},
        eval_args={"group_by": "user", "order": "TO", "mode": "full"},   # tum filmler arasinda sirala
        metrics=["Recall", "NDCG"], topk=[10, 100], valid_metric="NDCG@10",
        epochs=epochs, stopping_step=10, eval_step=1,
        train_batch_size=4096, eval_batch_size=1_000_000,
        seed=tohum, reproducibility=True, show_progress=False,
        checkpoint_dir=os.path.join(out_dir, "model"), state="WARNING",
        **hp,
    )


def egit(veri_dir, out_dir, hp, tohum, epochs):
    """Modeli egitir; (config, veri parcalari, model, sonuclar) dondurur."""
    config = Config(model="BPR", config_dict=ayarlar(veri_dir, out_dir, hp, tohum, epochs))
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = BPR(config, train_data.dataset).to(config["device"])
    trainer = Trainer(config, model)
    t0 = time.time()
    gecmis = []                                               # her turun dogrulama NDCG@10'u
    _, en_iyi_valid = trainer.fit(train_data, valid_data, saved=True, show_progress=False,
                                  callback_fn=lambda tur, skor: gecmis.append(skor))
    test_sonuc = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    bilgi = dict(valid=dict(en_iyi_valid), test=dict(test_sonuc), sure=time.time() - t0,
                 tur=len(gecmis), en_iyi_tur=int(np.argmax(gecmis)) + 1)
    return config, dataset, (train_data, valid_data, test_data), model, bilgi


def etkilesimler(ds, n_user, n_item):
    """Bir veri parcasini (kullanici x film) dogru/yanlis tablosuna cevirir (RecBole ic numaralariyla)."""
    m = np.zeros((n_user, n_item), dtype=bool)
    m[ds.inter_feat["user_id"].numpy(), ds.inter_feat["item_id"].numpy()] = True
    return m


@torch.no_grad()
def tum_puanlar(model, n_user, device, parca=1024):
    """Her kullanici icin tum filmlerin puani (kullanici x film tablosu)."""
    model.eval()
    cikti = []
    for bas in range(0, n_user, parca):
        u = torch.arange(bas, min(bas + parca, n_user), device=device)
        s = model.full_sort_predict(Interaction({"user_id": u})).view(len(u), -1)
        cikti.append(s.cpu())
    return torch.cat(cikti).numpy()


def ilk_n(puan, yasak, n):
    """Yasak (gorulmus/soguk) filmleri eleyip en yuksek puanli n filmi sirali dondurur."""
    p = np.where(yasak, -np.inf, puan)
    idx = np.argpartition(-p, n, axis=1)[:, :n]
    sira = np.argsort(-np.take_along_axis(p, idx, 1), axis=1, kind="stable")
    idx = np.take_along_axis(idx, sira, 1)
    return idx, np.take_along_axis(p, idx, 1)


def olculer(liste, hedef, pop, grup_no, n_katalog, k=K):
    """liste: (kullanici x >=k) onerilen film ic numaralari. hedef: gercekte izlenenler tablosu."""
    ust = liste[:, :k]
    isabet = np.take_along_axis(hedef, ust, 1)
    n_hedef = hedef.sum(1)
    var = n_hedef > 0
    agirlik = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (isabet * agirlik).sum(1)
    idcg = np.cumsum(agirlik)[np.minimum(n_hedef, k) - 1]
    g = grup_no[ust]
    return {
        f"NDCG@{k}": float((dcg[var] / idcg[var]).mean()),
        f"Recall@{k}": float((isabet.sum(1)[var] / n_hedef[var]).mean()),
        f"ARP@{k}": float(pop[ust].mean()),                       # onerilen filmlerin ortalama izlenme sayisi
        "pay_populer": float((g == 0).mean()),
        "pay_orta": float((g == 1).mean()),
        "pay_az_bilinen": float((g == 2).mean()),                 # "az bilinen orani"
        "katalog_kapsami": float(len(np.unique(ust)) / n_katalog),
        "farkli_film": int(len(np.unique(ust))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri-dir", default="./recbole_veri", help="icinde ml-1m/ klasoru olan klasor")
    ap.add_argument("--gruplar", default="./film_gruplari.csv", help="Adim 1 ciktisi")
    ap.add_argument("--out-dir", default="./cikti_adim2")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--tohum", type=int, default=2020)
    ap.add_argument("--arama", action="store_true", help="kucuk ayar aramasi yap")
    ap.add_argument("--aday", type=int, default=ADAY_SAYISI, help="kullanici basina aday sayisi (Adim 5b: 500)")
    a = ap.parse_args()
    sys.argv = sys.argv[:1]                                   # RecBole bu secenekleri kendi sanmasin
    os.makedirs(a.out_dir, exist_ok=True)
    satirlar = []

    # ---- 1) (istege bagli) ayar aramasi: SADECE dogrulama verisine bakilir ----
    hp = dict(VARSAYILAN)
    if a.arama:
        kayit = os.path.join(a.out_dir, "ayar_aramasi.csv")   # yarida kalirsa kaldigi yerden devam
        tablo = pd.read_csv(kayit).to_dict("records") if os.path.exists(kayit) else []
        anahtar = lambda d: (int(d["embedding_size"]), float(d["learning_rate"]), float(d["weight_decay"]))
        bitti = {anahtar(r) for r in tablo}
        for aday in IZGARA:
            if anahtar(aday) in bitti:
                continue
            *_, bilgi = egit(a.veri_dir, a.out_dir, aday, a.tohum, a.epochs)
            tablo.append({**aday, "valid_NDCG@10": round(float(bilgi["valid"]["ndcg@10"]), 4),
                          "valid_Recall@10": round(float(bilgi["valid"]["recall@10"]), 4),
                          "en_iyi_tur": bilgi["en_iyi_tur"], "sure_sn": round(bilgi["sure"])})
            pd.DataFrame(tablo).to_csv(kayit, index=False)
            print(tablo[-1], flush=True)
        tablo = pd.DataFrame(tablo).sort_values("valid_NDCG@10", ascending=False)
        tablo.to_csv(os.path.join(a.out_dir, "ayar_aramasi.csv"), index=False)
        hp = dict(embedding_size=int(tablo.iloc[0]["embedding_size"]),
                  learning_rate=float(tablo.iloc[0]["learning_rate"]),
                  weight_decay=float(tablo.iloc[0]["weight_decay"]))
        satirlar += ["Ayar aramasi (dogrulama verisi, en iyiden kotuye):", tablo.to_string(index=False), ""]

    # ---- 2) Secilen ayarla egit ----
    config, dataset, (train_data, valid_data, test_data), model, bilgi = egit(
        a.veri_dir, a.out_dir, hp, a.tohum, a.epochs)
    satirlar += [
        f"Model: BPR-MF (RecBole)  ayar: {hp}  tohum: {a.tohum}",
        f"Egitim: {bilgi['tur']} tur surdu, en iyi tur: {bilgi['en_iyi_tur']}, {bilgi['sure']:.0f} sn "
        f"(erken durdurma: 10 tur iyilesme yoksa dur)",
        f"RecBole dogrulama: NDCG@10={bilgi['valid']['ndcg@10']:.4f}  Recall@10={bilgi['valid']['recall@10']:.4f}",
        f"RecBole test     : NDCG@10={bilgi['test']['ndcg@10']:.4f}  Recall@10={bilgi['test']['recall@10']:.4f}"
        f"  Recall@100={bilgi['test']['recall@100']:.4f}",
    ]

    # ---- 3) Aday listeleri ----
    n_user, n_item = dataset.user_num, dataset.item_num            # 0 numara RecBole'un bos (dolgu) kaydi
    film_adi = dataset.field2id_token["item_id"]                   # ic numara -> gercek film numarasi
    kull_adi = dataset.field2id_token["user_id"]
    tr = etkilesimler(train_data.dataset, n_user, n_item)
    va = etkilesimler(valid_data.dataset, n_user, n_item)
    te = etkilesimler(test_data.dataset, n_user, n_item)

    pop = tr.sum(0)                                                # egitimdeki izlenme sayisi
    soguk = pop == 0                                               # egitimde hic gecmeyen (0 numara dahil)
    gr = pd.read_csv(a.gruplar).set_index("item_id")["grup"]
    gr.index = gr.index.astype(str)
    grup_no = np.array([GRUPLAR.index(gr[t]) if t in gr.index else -1 for t in film_adi])
    assert (grup_no[~soguk] >= 0).all() and (grup_no[soguk] == -1).all(), "grup dosyasi egitim verisiyle uyusmuyor"
    n_katalog = n_item - 1                                         # 3706 film (soguklar dahil)

    puan = tum_puanlar(model, n_user, config["device"])
    sonuc = {}
    for ad, yasak_gecmis, hedef in [("valid", tr, va), ("test", tr | va, te)]:
        yasak = yasak_gecmis | soguk[None, :]
        idx, skor = ilk_n(puan[1:], yasak[1:], a.aday)        # 1: -> dolgu kullaniciyi atla
        df = pd.DataFrame({
            "user_id": np.repeat(kull_adi[1:], a.aday),
            "item_id": film_adi[idx.ravel()],
            "sira": np.tile(np.arange(1, a.aday + 1), n_user - 1),
            "puan": np.round(skor.ravel(), 5),
        })
        df.to_csv(os.path.join(a.out_dir, f"adaylar_{ad}.csv"), index=False)
        o = olculer(idx, hedef[1:], pop, grup_no, n_katalog)
        o[f"Recall@{a.aday}"] = float(
            (np.take_along_axis(hedef[1:], idx, 1).sum(1) / np.maximum(hedef[1:].sum(1), 1)).mean())
        # karsilastirma: herkese ayni "en populer" filmleri onermek
        pidx, _ = ilk_n(np.tile(pop.astype(float), (n_user - 1, 1)), yasak[1:], K)
        sonuc[ad] = {"BPR-MF": o, "EnPopuler": olculer(pidx, hedef[1:], pop, grup_no, n_katalog)}

    # kullanicilarin gecmisindeki grup paylari (egitim verisi)
    u_idx, i_idx = np.nonzero(tr)
    gecmis = [float((grup_no[i_idx] == g).mean()) for g in range(3)]
    gecmis_arp = float(pop[i_idx].mean())

    for ad in ["valid", "test"]:
        satirlar += ["", f"--- {ad.upper()} listesi (ilk {K} oneri; aday dosyasi: adaylar_{ad}.csv) ---"]
        t = pd.DataFrame(sonuc[ad]).T
        satirlar += [t.round(4).to_string()]
    satirlar += [
        "",
        f"Kullanici gecmisi (egitim): populer={gecmis[0]:.3f} orta={gecmis[1]:.3f} "
        f"az_bilinen={gecmis[2]:.3f}  ortalama izlenme sayisi={gecmis_arp:.0f}",
        f"Katalog kapsami paydasi: {n_katalog} film. ARP = onerilen filmlerin egitimdeki ortalama izlenme sayisi.",
        f"Recall@{a.aday} = yeniden siralamanin ulasabilecegi ust sinir (test filmlerinin kaci {a.aday} adayin icinde).",
    ]

    # ---- 4) Grafik: gecmis vs oneriler ----
    b = sonuc["test"]["BPR-MF"]
    oneriler = [b["pay_populer"], b["pay_orta"], b["pay_az_bilinen"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(3)
    ax.bar(x - 0.2, gecmis, 0.4, label="Kullanici gecmisi (egitim)", color="#555")
    ax.bar(x + 0.2, oneriler, 0.4, label=f"BPR-MF ilk {K} oneri (test)", color="#d62728")
    for xi, (g1, g2) in enumerate(zip(gecmis, oneriler)):
        ax.text(xi - 0.2, g1 + 0.01, f"{g1:.2f}", ha="center", fontsize=9)
        ax.text(xi + 0.2, g2 + 0.01, f"{g2:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["populer", "orta", "az bilinen"])
    ax.set_ylabel("Pay"); ax.set_title("Populerlik yanliligi: gecmis vs. oneriler", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "adim2_grafik.png"), dpi=150)
    plt.close()

    with open(os.path.join(a.out_dir, "adim2_ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))
    print("\n".join(satirlar))
    print(f"\nTamam. Ciktilar: {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
