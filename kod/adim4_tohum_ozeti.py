"""
ADIM 4 - Tohum (seed) saglamlik ozeti

Ne yapar?
  Adim 2, 3 ve 5a'yi farkli tohumlarla calistirdiktan sonra (bkz. calistir_tohumlar.sh) her tohumun
  sonuclarini okur ve tek tabloda toplar: secilen lambda, BPR-MF ve CP test olculeri, grup lambda'nin
  tek lambda egrisine gore farki. Sonda ortalama ve standart sapma verir.
  Tohum 2020 = depodaki ana sonuclar. Yeni yontem yok.

Calistirma:
  python kod/adim4_tohum_ozeti.py veri/tohum_2020 veri/tohum_2021 ... --out sonuclar/adim4/adim4_tohum_ozeti.txt
  (her klasorde adim2/, adim3/, adim5a/ alt klasorleri olmali)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

OLCULER = ["NDCG@10", "Recall@10", "Precision@10", "ARP@10", "pay_populer", "pay_az_bilinen",
           "katalog_kapsami", "kalibrasyon_hatasi_JS"]


def bul(desen, metin, tip=float):
    m = re.search(desen, metin)
    if not m:
        raise ValueError(f"bulunamadi: {desen}")
    return [tip(x) for x in m.groups()]


def tohum_oku(d):
    o2 = open(os.path.join(d, "adim2", "adim2_ozet.txt"), encoding="utf-8").read()
    o3 = open(os.path.join(d, "adim3", "adim3_ozet.txt"), encoding="utf-8").read()
    o5 = open(os.path.join(d, "adim5a", "adim5a_ozet.txt"), encoding="utf-8").read()
    tohum = bul(r"tohum:\s*(\d+)", o2, int)[0]
    tur, en_iyi = bul(r"Egitim:\s*(\d+) tur surdu, en iyi tur:\s*(\d+)", o2, int)
    lam = bul(r"Secilen lambda = ([\d.]+)", o3)[0]
    t = pd.read_csv(os.path.join(d, "adim3", "adim3_lambda_tarama.csv"))
    t = t[t.veri == "test"].set_index("lambda")
    v = pd.read_csv(os.path.join(d, "adim3", "adim3_lambda_tarama.csv"))
    v = v[v.veri == "valid"].set_index("lambda")
    b = pd.read_csv(os.path.join(d, "adim5a", "adim5a_butce_tarama.csv"))
    b5 = b[np.isclose(b.butce, 0.05)].set_index("yontem")
    r_ort, r_min, r_max = bul(r"fark ort\. %([+-][\d.]+) \(en az %([+-][\d.]+), en cok %([+-][\d.]+)\)", o5)
    s = {"tohum": tohum, "tur": tur, "en_iyi_tur": en_iyi, "valid_NDCG": v.loc[0.0, "NDCG@10"], "lambda": lam,
         "valid_kayip_%": (1 - v.loc[lam, "NDCG@10"] / v.loc[0.0, "NDCG@10"]) * 100}
    for o in OLCULER:
        s[f"BPR_{o}"] = t.loc[0.0, o]
        s[f"CP_{o}"] = t.loc[lam, o]
    s["NDCG_kayip_%"] = (1 - s["CP_NDCG@10"] / s["BPR_NDCG@10"]) * 100
    s["Recall_kayip_%"] = (1 - s["CP_Recall@10"] / s["BPR_Recall@10"]) * 100
    s["JS_azalma_%"] = (1 - s["CP_kalibrasyon_hatasi_JS"] / s["BPR_kalibrasyon_hatasi_JS"]) * 100
    s["tek_lambda_ince"] = b5.loc["tek_lambda", "lambda_dusuk"]
    s["grup_lambda"] = "/".join(f"{b5.loc['grup_lambda', k]:g}" for k in ["lambda_dusuk", "lambda_orta", "lambda_yuksek"])
    s["grup_JS_farki_%"] = b5.loc["grup_lambda", "JS_farki_%"]
    s["grup_JS_farki_min_%"] = b[b.yontem == "grup_lambda"]["JS_farki_%"].min()
    s["grup_JS_farki_max_%"] = b[b.yontem == "grup_lambda"]["JS_farki_%"].max()
    s["rastgele_ort_%"], s["rastgele_min_%"], s["rastgele_max_%"] = r_ort, r_min, r_max
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasorler", nargs="+")
    ap.add_argument("--out", default="sonuclar/adim4/adim4_tohum_ozeti.txt")
    a = ap.parse_args()
    df = pd.DataFrame([tohum_oku(d) for d in a.klasorler]).set_index("tohum").sort_index()
    sayisal = df.select_dtypes("number")
    ozet = pd.DataFrame({"ortalama": sayisal.mean(), "std": sayisal.std(ddof=1),
                         "min": sayisal.min(), "maks": sayisal.max()})
    pd.set_option("display.width", 200)
    satir = [f"ADIM 4 - Tohum saglamlik ozeti ({len(df)} tohum: {', '.join(map(str, df.index))})",
             "Her tohumda Adim 2 (BPR-MF), Adim 3 (CP, lambda dogrulamada secilir) ve Adim 5a (grup lambda) bastan calisti.",
             "Ayarlar (embedding 128, lr 0.001, wd 0) tohum 2020 ile secilmisti; diger tohumlarda degistirilmedi.",
             "", "--- Tohum bazinda ---", df.T.to_string(), "", "--- Ortalama / std (ddof=1) / min / maks ---",
             ozet.to_string(float_format=lambda x: f"{x:.4f}")]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(satir) + "\n")
    print("\n".join(satir))


if __name__ == "__main__":
    main()
