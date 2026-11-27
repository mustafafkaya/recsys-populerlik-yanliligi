"""
ADIM 5b - Tohum (seed) saglamlik ozeti

Her tohumun adim5b_sonuclar.csv ve adim5b_aday_havuzu.csv dosyasini okur, ortalama / std ile tek dosyada toplar.
"(3/5)" gibi sayilar: o yontemin kac tohumda tek lambda'dan iyi oldugu (JS_farki_% < 0). Yeni yontem yok.

Calistirma (bkz. calistir_tohumlar.sh):
  python kod/adim5b_tohum_ozeti.py veri/tohum_2020/adim5b ... --out sonuclar/adim5b/adim5b_tohum_ozeti.txt
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("klasorler", nargs="+")
ap.add_argument("--out", default="sonuclar/adim5b/adim5b_tohum_ozeti.txt")
a = ap.parse_args()

T = pd.concat([pd.read_csv(os.path.join(d, "adim5b_sonuclar.csv")).assign(tohum=os.path.basename(os.path.dirname(os.path.abspath(d))))
               for d in a.klasorler])
H = pd.concat([pd.read_csv(os.path.join(d, "adim5b_aday_havuzu.csv")) for d in a.klasorler])
ort_std = lambda s: f"{s.mean():+.1f} ± {s.std(ddof=1):.1f} ({(s < 0).sum()}/{len(s)})"
kisisel = T[T.yontem.isin(["kisisel_A", "formul_B"])]
A5 = T[np.isclose(T.butce, 0.05) & (T.yontem != "BPR-MF")]

pd.set_option("display.width", 250)
satir = [
    f"ADIM 5b - Tohum saglamlik ozeti ({T.tohum.nunique()} tohum: {', '.join(sorted(T.tohum.unique()))})",
    "Her tohumda BPR-MF (500 aday) ve Adim 5b bastan calisti. JS_farki_%: ayni test NDCG'sinde tek lambda egrisine gore",
    "JS farki (negatif = tek lambda'dan iyi). Parantez: kac tohumda negatif.",
    "",
    "--- 5b-1: Aday havuzu (ortalama / std) ---",
    H.groupby("M").agg(["mean", "std"]).round(3).to_string(),
    "",
    "--- %5 butce: yontem ve aday sayisina gore (ortalama / std) ---",
    A5.groupby(["M", "yontem"])[["lambda_ort", "NDCG_kaybi_%", "pay_az_bilinen", "kalibrasyon_hatasi_JS", "JS_farki_%",
                                 "rastgele_ort_%"]].agg(["mean", "std"]).round(4).to_string(),
    "",
    "--- %5 butce: JS_farki_% tohum bazinda ---",
    A5[A5.yontem != "tek_lambda"].pivot_table(index="tohum", columns=["yontem", "M"], values="JS_farki_%").round(1).to_string(),
    "",
    "--- Butce taramasi: JS_farki_% ortalama ± std (kac tohumda negatif) ---",
    kisisel.groupby(["butce", "yontem", "M"])["JS_farki_%"].apply(ort_std).unstack(["yontem", "M"]).to_string(),
    "",
    "--- Ayni lambda_u'lar rastgele dagitilinca JS_farki_% (ortalama ± std) ---",
    kisisel.groupby(["butce", "yontem", "M"])["rastgele_ort_%"].apply(ort_std).unstack(["yontem", "M"]).to_string(),
]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    f.write("\n".join(satir) + "\n")
print("\n".join(satir))
