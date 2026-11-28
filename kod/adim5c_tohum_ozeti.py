"""
ADIM 5c - Tohum (seed) saglamlik ozeti

Her tohumun adim5c_sonuclar.csv dosyasini okur, ortalama / std ile tek dosyada toplar. Yeni yontem yok.

Calistirma (bkz. calistir_tohumlar.sh):
  python kod/adim5c_tohum_ozeti.py veri/tohum_2020/adim5c ... --out sonuclar/adim5c/adim5c_tohum_ozeti.txt
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("klasorler", nargs="+")
ap.add_argument("--out", default="sonuclar/adim5c/adim5c_tohum_ozeti.txt")
a = ap.parse_args()

T = pd.concat([pd.read_csv(os.path.join(d, "adim5c_sonuclar.csv")).assign(tohum=os.path.basename(os.path.dirname(os.path.abspath(d))))
               for d in a.klasorler])
T = T[T.hedef != "BPR-MF"]
pd.set_option("display.width", 250)
satir = [
    f"ADIM 5c - Tohum saglamlik ozeti ({T.tohum.nunique()} tohum: {', '.join(sorted(T.tohum.unique()))})",
    "Her tohumda BPR-MF (500 aday) ve Adim 5c bastan calisti; %5 butcede secilen lambda, TEST.",
    "*_farki: ayni test NDCG'sinde (tum gecmis, 100 aday) egrisine gore. az_bilinen_farki_puan: + = daha cok az bilinen;",
    "gelecek_JS_farki_%: - = oneriler test doneminde izlenenlere daha yakin.",
    "",
    T.groupby(["hedef", "M"])[["lambda", "NDCG_kaybi_%", "pay_az_bilinen", "kalibrasyon_hatasi_JS", "gelecek_JS",
                                "az_bilinen_farki_puan", "gelecek_JS_farki_%"]].agg(["mean", "std"]).round(4).to_string(),
    "",
    "--- gelecek_JS_farki_% tohum bazinda ---",
    T.pivot_table(index="tohum", columns=["hedef", "M"], values="gelecek_JS_farki_%").round(1).to_string(),
]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    f.write("\n".join(satir) + "\n")
print("\n".join(satir))
