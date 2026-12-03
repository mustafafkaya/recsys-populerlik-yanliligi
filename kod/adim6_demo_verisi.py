"""
ADIM 6 (final) - Demo verisi: ornek kullanicilar icin her lambda'daki listeler (onceden hesaplanir)

Ne yapar?
 1. Adim 2'nin test adaylarini (100 aday) ve Adim 3'un CP kodunu kullanir (yeni yontem yok).
 2. TUM kullanicilar icin lambda = 0, 0.05, ..., 1 listelerini kurar ve olculeri Adim 3'un
    sonuc tablosuyla (adim3_lambda_tarama.csv) karsilastirir: ayni cikmazsa durur.
 3. Sunum icin 18 ornek kullanici secer:
      - kesif egilimi (gecmisteki az bilinen payi) x etkinlik (egitimdeki film sayisi): 3 x 3 = 9 dilim
      - her dilimden 2 kullanici, rastgele (tohum 2020), su sartla:
          secilen lambda'da (0.8) CP listesi BPR-MF listesinden en az 2 filmde farkli olsun
          ve iki listeden birinde test doneminde gercekten izlenen en az 1 film olsun
        (sart sadece "sunumda gosterilecek bir degisiklik olsun" diye; genel sonuclar 6.040 kullanicidan)
 4. Demo sayfasinin okudugu demo/demo_verisi.js dosyasini ve kisa bir ozet yazar.

Veri notu: MovieLens-1M depoya konmaz. demo_verisi.js sadece 18 kullanicinin ozetini, son izledigi
6 filmin adini ve onerilen filmleri icerir (kucuk bir ornek; tam veri yok).

Kurulum: pip install numpy pandas matplotlib   (RecBole/torch GEREKMEZ; Adim 2 adaylari hazir olmali)
Calistirma (~1 dk):
  python kod/adim6_demo_verisi.py --adaylar veri/adim2 --veri-dir veri/adim1/recbole_veri \
      --gruplar veri/adim1/film_gruplari.csv --profiller veri/adim1/kullanici_profilleri.csv \
      --filmler veri/ml-1m/movies.dat --tarama sonuclar/adim3/adim3_lambda_tarama.csv \
      --cikti demo/demo_verisi.js --ozet-dir sonuclar/adim6
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adim3_cp import (GRUPLAR, K, KAYIP_SINIRI, LAMBDALAR, adaylari_oku, cp_sirala,  # noqa: E402
                      inter_oku, js, olculer)

# ---- Ayarlanabilir kisim ------------------------------------------------------------------
TOHUM = 2020          # ornek kullanici secimi icin
DILIM_BASINA = 2      # her (kesif x etkinlik) diliminden kac kullanici
SON_FILM = 6          # profil kartinda gosterilecek son izlenen film sayisi
EN_AZ_FARK = 2        # secilen lambda'da BPR-MF ile CP listesi en az kac filmde farkli olmali
# -------------------------------------------------------------------------------------------
ARTIKEL = r"(The|A|An|Les|La|Le|L'|Il|Das|Der|Die|El|Los|Las)"


def film_adi_duzelt(ham):
    """'Shawshank Redemption, The (1994)' -> ('The Shawshank Redemption', 1994).
    Parantez icindeki ikinci ad (orijinal / aka) atilir."""
    m = re.match(r"^(.*) \((\d{4})\)\s*$", ham)
    ad, yil = (m.group(1), int(m.group(2))) if m else (ham, None)
    while re.search(r" \([^()]*\)$", ad):                     # '... (Cite des enfants perdus, La)' at
        ad = re.sub(r" \([^()]*\)$", "", ad)
    m2 = re.match(rf"^(.*), {ARTIKEL}$", ad)
    if m2:
        ad = f"{m2.group(2)}{'' if m2.group(2).endswith(chr(39)) else ' '}{m2.group(1)}"
    return ad, yil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaylar", default="veri/adim2", help="adaylar_test.csv klasoru (Adim 2)")
    ap.add_argument("--veri-dir", default="veri/adim1/recbole_veri")
    ap.add_argument("--gruplar", default="veri/adim1/film_gruplari.csv")
    ap.add_argument("--profiller", default="veri/adim1/kullanici_profilleri.csv")
    ap.add_argument("--filmler", default="veri/ml-1m/movies.dat")
    ap.add_argument("--tarama", default="sonuclar/adim3/adim3_lambda_tarama.csv", help="Adim 3 sonuc tablosu")
    ap.add_argument("--cikti", default="demo/demo_verisi.js")
    ap.add_argument("--ozet-dir", default="sonuclar/adim6")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.cikti)), exist_ok=True)
    os.makedirs(a.ozet_dir, exist_ok=True)

    tr, va, te = inter_oku(a.veri_dir, "train"), inter_oku(a.veri_dir, "valid"), inter_oku(a.veri_dir, "test")
    fg = pd.read_csv(a.gruplar).set_index("item_id")
    pr = pd.read_csv(a.profiller).set_index("user_id").sort_index()
    kullanicilar = pr.index.values
    P = pr[["p_populer", "p_orta", "p_az_bilinen"]].values
    pop_tr = tr.i.value_counts()

    # --- test adaylari (Adim 3 ile ayni hazirlik) ---
    film, puan = adaylari_oku(os.path.join(a.adaylar, "adaylar_test.csv"), kullanicilar)
    mn, mx = puan.min(1, keepdims=True), puan.max(1, keepdims=True)
    puan01 = (puan - mn) / np.where(mx > mn, mx - mn, 1)
    grup = fg.grup.map({g: c for c, g in enumerate(GRUPLAR)}).reindex(film.ravel()).values
    grup = grup.astype(int).reshape(film.shape)
    pop = pop_tr.reindex(film.ravel()).values.reshape(film.shape)
    hedef_set = set(zip(te.u, te.i))
    isabet = np.fromiter(((u, i) in hedef_set for u, i in zip(np.repeat(kullanicilar, film.shape[1]), film.ravel())),
                         bool, count=film.size).reshape(film.shape)
    n_hedef = te.groupby("u").size().reindex(kullanicilar, fill_value=0).values

    # --- 1) tum kullanicilar, tum lambda'lar + Adim 3 ile karsilastirma ---
    tarama = pd.read_csv(a.tarama)
    t3 = tarama[tarama.veri == "test"].set_index("lambda")
    v3 = tarama[tarama.veri == "valid"].set_index("lambda")
    uygun = v3.index[v3[f"NDCG@{K}"] >= (1 - KAYIP_SINIRI) * v3.loc[0.0, f"NDCG@{K}"]]
    lam_sec = float(uygun.max())                                      # Adim 3'un secimi (sadece dogrulama)
    listeler, js_u, ndcg_u, genel = {}, {}, {}, []
    olcu_adlari = [f"NDCG@{K}", f"Recall@{K}", f"Precision@{K}", "pay_populer", "pay_orta", "pay_az_bilinen",
                   "katalog_kapsami", "kalibrasyon_hatasi_JS"]
    for lam in LAMBDALAR:
        liste = cp_sirala(puan01, grup, P, lam)
        o, n_u, j_u = olculer(liste, isabet, n_hedef, film, pop, grup, P)
        for c in olcu_adlari:
            assert abs(o[c] - t3.loc[lam, c]) < 1e-4, f"lambda={lam} {c}: {o[c]:.5f} != Adim 3 {t3.loc[lam, c]:.5f}"
        listeler[lam], js_u[lam], ndcg_u[lam] = liste, j_u, n_u
        degisen = K - (np.sort(liste, 1)[:, :, None] == np.sort(listeler[0.0], 1)[:, None, :]).any(2).sum(1)
        genel.append({"lambda": float(lam), **{c: round(float(o[c]), 6) for c in olcu_adlari},
                      "degisen_film": round(float(degisen.mean()), 3)})   # BPR-MF listesinde olmayan film sayisi

    # --- 2) ornek kullanici secimi ---
    n_gecmis = tr.groupby("u").size().reindex(kullanicilar).values
    kesif = pd.qcut(pr.kesif_egilimi.rank(method="first"), 3, labels=False).values
    etkinlik = pd.qcut(pd.Series(n_gecmis).rank(method="first"), 3, labels=False).values
    satir = np.arange(len(kullanicilar))[:, None]
    bpr, cp = listeler[0.0], listeler[lam_sec]
    fark = K - np.array([len(set(b) & set(c)) for b, c in zip(bpr, cp)])
    isabet_var = isabet[satir, bpr].any(1) | isabet[satir, cp].any(1)
    uygun_u = (fark >= EN_AZ_FARK) & isabet_var
    rng = np.random.default_rng(TOHUM)
    secilen = []
    for k_ in range(3):
        for e_ in range(3):
            aday = np.flatnonzero(uygun_u & (kesif == k_) & (etkinlik == e_))
            secilen += sorted(rng.choice(aday, DILIM_BASINA, replace=False).tolist(),
                              key=lambda x: n_gecmis[x])

    # --- 3) film bilgileri ---
    fl = pd.read_csv(a.filmler, sep="::", engine="python", encoding="latin-1", names=["item_id", "baslik", "tur"])
    fl[["ad", "yil"]] = fl.baslik.apply(lambda s: pd.Series(film_adi_duzelt(s)))
    fl = fl.set_index("item_id")
    tr_sirali = tr.sort_values(["u", "t", "i"], kind="mergesort")

    def film_kaydi(i, g=None, puan=None, isb=None):
        r = fl.loc[int(i)]
        d = {"id": int(i), "ad": r.ad, "yil": None if pd.isna(r.yil) else int(r.yil),
             "tur": r.tur.split("|")[:2], "grup": int(g) if g is not None else int(GRUPLAR.index(fg.grup[int(i)])),
             "izlenme": int(pop_tr.get(int(i), 0))}
        if puan is not None:
            d["puan"] = round(float(puan), 3)
            d["testte_izledi"] = bool(isb)
        return d

    ornekler, ozet = [], []
    for x in secilen:
        u = int(kullanicilar[x])
        gorulen = sorted(set(np.concatenate([listeler[lam][x] for lam in LAMBDALAR]).tolist()),
                         key=lambda j: -puan01[x, j])           # listelerde gecen adaylar, puana gore
        yer = {j: n for n, j in enumerate(gorulen)}
        son = tr_sirali[tr_sirali.u == u].i.values[-SON_FILM:][::-1]
        ornekler.append({
            "kullanici": u,
            "gecmis_film": int(n_gecmis[x]),
            "gecmis_pay": [round(float(p), 4) for p in P[x]],
            "kesif": int(kesif[x]), "etkinlik": int(etkinlik[x]),
            "testte_film": int(n_hedef[x]),
            "son_izlenenler": [film_kaydi(i) for i in son],
            "adaylar": [film_kaydi(film[x, j], grup[x, j], puan01[x, j], isabet[x, j]) for j in gorulen],
            "listeler": [[yer[j] for j in listeler[lam][x]] for lam in LAMBDALAR],
            "js": [round(float(js_u[lam][x]), 4) for lam in LAMBDALAR],
            "ndcg": [round(float(ndcg_u[lam][x]), 4) for lam in LAMBDALAR],
        })
        ozet.append(f"  {u:>5}  kesif={['dusuk', 'orta', 'yuksek'][kesif[x]]:<6} etkinlik={['az', 'orta', 'cok'][etkinlik[x]]:<4}"
                    f" gecmis={n_gecmis[x]:>4} film  az bilinen payi={P[x, 2]:.2f}  degisen film={fark[x]}"
                    f"  isabet BPR/CP={int(isabet[x, bpr[x]].sum())}/{int(isabet[x, cp[x]].sum())}")

    veri = {
        "aciklama": "Otomatik uretildi: kod/adim6_demo_verisi.py (MovieLens-1M, BPR-MF tohum 2020, CP Adim 3). "
                    "Ornek 18 kullanici; genel sonuclar 6.040 kullanicinin test listelerinden.",
        "lambdalar": [float(l) for l in LAMBDALAR], "secilen_lambda": lam_sec, "k": K,
        "gruplar": ["populer", "orta", "az_bilinen"],
        "genel_gecmis_pay": [round(float(P[:, c].mean()), 4) for c in range(3)],
        "kullanici_sayisi": int(len(kullanicilar)),
        "genel": genel,
        "ornekler": ornekler,
    }
    metin = json.dumps(veri, ensure_ascii=False, separators=(",", ":"))
    with open(a.cikti, "w", encoding="utf-8") as f:
        f.write("// Otomatik uretildi: kod/adim6_demo_verisi.py. Elle degistirme.\n")
        f.write(f"window.DEMO_VERISI = {metin};\n")

    # --- 4) ozet ---
    oran = lambda lam, c: next(g[c] for g in genel if g["lambda"] == lam)
    satirlar = [
        "ADIM 6 - Demo verisi (onceden hesaplanmis listeler)",
        f"Kontrol: {len(LAMBDALAR)} lambda x {len(kullanicilar)} kullanici, 8 olcu Adim 3 tablosuyla ayni (fark < 1e-4).",
        f"Secilen lambda (Adim 3, sadece dogrulama) = {lam_sec}",
        f"Test, tum kullanicilar: NDCG@10 {oran(0.0, 'NDCG@10'):.4f} -> {oran(lam_sec, 'NDCG@10'):.4f}, "
        f"az bilinen payi {oran(0.0, 'pay_az_bilinen'):.3f} -> {oran(lam_sec, 'pay_az_bilinen'):.3f}, "
        f"JS {oran(0.0, 'kalibrasyon_hatasi_JS'):.3f} -> {oran(lam_sec, 'kalibrasyon_hatasi_JS'):.3f}",
        "",
        f"Secime uygun kullanici: {uygun_u.sum()} / {len(kullanicilar)} "
        f"(lambda={lam_sec}'de >= {EN_AZ_FARK} film degisiyor: {(fark >= EN_AZ_FARK).sum()}, "
        f"listelerde >= 1 isabet: {isabet_var.sum()})",
        f"Ornek kullanicilar ({len(secilen)}; 3 kesif x 3 etkinlik dilimi, dilim basina {DILIM_BASINA}, tohum {TOHUM}):",
        *ozet,
        "",
        f"Ornekler ortalamasi (lambda=0 -> {lam_sec}): az bilinen payi "
        f"{np.mean([(grup[x, bpr[x]] == 2).mean() for x in secilen]):.3f} -> "
        f"{np.mean([(grup[x, cp[x]] == 2).mean() for x in secilen]):.3f}, degisen film ort. {fark[secilen].mean():.1f}",
        f"Tum kullanicilarda degisen film ortalamasi (lambda={lam_sec}): {fark.mean():.2f}",
        f"Cikti: {a.cikti} ({os.path.getsize(a.cikti) / 1024:.0f} KB)",
    ]
    with open(os.path.join(a.ozet_dir, "adim6_demo_ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))


if __name__ == "__main__":
    main()
