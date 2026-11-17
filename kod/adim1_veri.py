"""
ADIM 1 - Veri hazirligi (MovieLens-1M, populerlik gruplari)

Ne yapar?
  1. ml-1m.zip'i indirir (yoksa) ve acar
  2. Temel istatistikleri yazar (kac kullanici, film, etkilesim)
  3. Her kullanicinin son %20 etkilesimini test, kalan kisminin son %10'unu dogrulama yapar
  4. Filmleri populerlige gore 3 gruba boler (populer / orta / az bilinen)
     -> gruplar SADECE egitim verisinden hesaplanir (test verisi sizmasin diye)
  5. Her kullanicinin gecmisindeki grup dagilimini (p) ve kesif egilimini cikarir
  6. 2 grafik uretir: uzun kuyruk ve kullanici etkinligi
  7. Adim 2 icin RecBole'un okuyabilecegi .inter dosyalarini yazar

Calistirma:
  python adim1_veri.py                 # indirir ve calistirir
  python adim1_veri.py --raw-dir ./ml-1m   # zaten indirdiysen
"""
import argparse
import os
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- Ayarlanabilir kisim (esikleri analizden sonra burada degistir) -------------
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
TEST_ORANI = 0.20        # her kullanicinin zaman sirasina gore son %20'si test
DOGRULAMA_ORANI = 0.10   # kalan (egitim) kismin son %10'u dogrulama
POPULER_PAYI = 0.20      # toplam etkilesimin ilk %20'sini toplayan filmler = populer
ORTA_PAYI = 0.60         # sonraki %60'ini toplayanlar = orta, kalani = az bilinen
# --------------------------------------------------------------------------------


def indir_ve_ac(raw_dir):
    """ratings.dat yoksa zip'i indirip acar."""
    ratings = os.path.join(raw_dir, "ratings.dat")
    if os.path.exists(ratings):
        return ratings
    os.makedirs(os.path.dirname(os.path.abspath(raw_dir)), exist_ok=True)
    zip_yolu = os.path.join(os.path.dirname(os.path.abspath(raw_dir)), "ml-1m.zip")
    if not os.path.exists(zip_yolu):
        print("Indiriliyor:", URL)
        urllib.request.urlretrieve(URL, zip_yolu)
    with zipfile.ZipFile(zip_yolu) as z:
        z.extractall(os.path.dirname(os.path.abspath(raw_dir)))
    return ratings


def bol(df):
    """Her kullanici icin zaman sirasina gore train / valid / test ayirir."""
    df = df.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort").copy()
    df["sira"] = df.groupby("user_id").cumcount()
    df["n"] = df.groupby("user_id")["item_id"].transform("size")
    test_basi = (df["n"] * (1 - TEST_ORANI)).round().astype(int)
    test = df[df["sira"] >= test_basi]
    egitim_tum = df[df["sira"] < test_basi].copy()
    egitim_tum["n2"] = egitim_tum.groupby("user_id")["item_id"].transform("size")
    dogr_basi = (egitim_tum["n2"] * (1 - DOGRULAMA_ORANI)).round().astype(int)
    valid = egitim_tum[egitim_tum["sira"] >= dogr_basi]
    train = egitim_tum[egitim_tum["sira"] < dogr_basi]
    kolonlar = ["user_id", "item_id", "timestamp"]
    return train[kolonlar], valid[kolonlar], test[kolonlar]


def gruplari_hesapla(train):
    """Filmleri egitim verisindeki etkilesim sayisina gore 3 gruba boler."""
    sayim = train.groupby("item_id").size().sort_values(ascending=False)
    kumulatif = sayim.cumsum() / sayim.sum()
    grup = np.where(kumulatif <= POPULER_PAYI, "populer",
            np.where(kumulatif <= POPULER_PAYI + ORTA_PAYI, "orta", "az_bilinen"))
    # esigi asan ilk film de gruba girsin (en az 1 film olsun)
    grup = pd.Series(grup, index=sayim.index)
    if (grup == "populer").sum() == 0:
        grup.iloc[0] = "populer"
    return pd.DataFrame({"item_id": sayim.index, "sayi": sayim.values, "grup": grup.values})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="./ml-1m")
    ap.add_argument("--out-dir", default="./cikti")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    ratings_yolu = indir_ve_ac(a.raw_dir)

    # Puanlar (1-5) -> ornuk geri bildirim: puan verdiyse "etkilesim var" say
    df = pd.read_csv(ratings_yolu, sep="::", engine="python",
                     names=["user_id", "item_id", "rating", "timestamp"])
    df = df[["user_id", "item_id", "timestamp"]]

    # ---- 1) Temel istatistikler ----
    n_u, n_i, n_r = df.user_id.nunique(), df.item_id.nunique(), len(df)
    seyreklik = 1 - n_r / (n_u * n_i)
    kullanici_say = df.groupby("user_id").size()
    film_say = df.groupby("item_id").size()
    satirlar = [
        f"Kullanici sayisi        : {n_u}",
        f"Film sayisi             : {n_i}",
        f"Etkilesim sayisi        : {n_r}",
        f"Seyreklik (bos oran)    : {seyreklik:.4f}",
        f"Kullanici basina etkilesim: min={kullanici_say.min()}, medyan={int(kullanici_say.median())}, "
        f"ort={kullanici_say.mean():.1f}, maks={kullanici_say.max()}",
        f"Film basina etkilesim   : min={film_say.min()}, medyan={int(film_say.median())}, "
        f"ort={film_say.mean():.1f}, maks={film_say.max()}",
    ]

    # ---- 2) Bol ----
    train, valid, test = bol(df)
    satirlar += ["", f"Egitim: {len(train)}  Dogrulama: {len(valid)}  Test: {len(test)}"]

    # ---- 3) Populerlik gruplari (sadece egitimden) ----
    gruplar = gruplari_hesapla(train)
    gruplar.to_csv(os.path.join(a.out_dir, "film_gruplari.csv"), index=False)
    ozet = gruplar.groupby("grup").agg(film_sayisi=("item_id", "size"), etkilesim=("sayi", "sum"))
    ozet["etkilesim_payi"] = ozet["etkilesim"] / ozet["etkilesim"].sum()
    ozet["film_payi"] = ozet["film_sayisi"] / ozet["film_sayisi"].sum()
    satirlar += ["", "Populerlik gruplari (egitim verisi):", ozet.round(3).to_string()]

    # ---- 4) Kullanici profilleri (p dagilimi + kesif egilimi) ----
    g_map = gruplar.set_index("item_id")["grup"]
    tr = train.copy()
    tr["grup"] = tr["item_id"].map(g_map)
    p = (tr.groupby(["user_id", "grup"]).size().unstack(fill_value=0))
    for g in ["populer", "orta", "az_bilinen"]:
        if g not in p.columns:
            p[g] = 0
    p = p[["populer", "orta", "az_bilinen"]]
    p = p.div(p.sum(axis=1), axis=0)
    p.columns = ["p_populer", "p_orta", "p_az_bilinen"]
    p["kesif_egilimi"] = p["p_az_bilinen"]   # Adim 5'te lambda_u buna baglanacak
    p.to_csv(os.path.join(a.out_dir, "kullanici_profilleri.csv"))
    satirlar += ["", "Kullanici profilleri - az bilinen payi (kesif egilimi):",
                 p["kesif_egilimi"].describe().round(3).to_string()]

    # ---- 5) Grafikler ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sirali = gruplar["sayi"].values
    renk = gruplar["grup"].map({"populer": "#d62728", "orta": "#ff7f0e", "az_bilinen": "#1f77b4"})
    ax[0].scatter(np.arange(1, len(sirali) + 1), sirali, s=6, c=renk)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Film sirasi (1 = en populer)"); ax[0].set_ylabel("Etkilesim sayisi")
    ax[0].set_title("Uzun kuyruk (kirmizi: populer, turuncu: orta, mavi: az bilinen)", fontsize=9)
    ax[1].hist(kullanici_say.values, bins=60, color="#555")
    ax[1].set_xlabel("Kullanici basina etkilesim"); ax[1].set_ylabel("Kullanici sayisi")
    ax[1].set_title("Kullanici etkinligi", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "veri_analizi.png"), dpi=150)
    plt.close()

    # ---- 6) RecBole icin dosyalar (Adim 2) ----
    rb = os.path.join(a.out_dir, "recbole_veri", "ml-1m")
    os.makedirs(rb, exist_ok=True)
    for ad, d in [("train", train), ("valid", valid), ("test", test)]:
        d = d.rename(columns={"user_id": "user_id:token", "item_id": "item_id:token",
                              "timestamp": "timestamp:float"})
        d.to_csv(os.path.join(rb, f"ml-1m.{ad}.inter"), sep="\t", index=False)

    with open(os.path.join(a.out_dir, "ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))
    print("\n".join(satirlar))
    print(f"\nTamam. Ciktilar: {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
