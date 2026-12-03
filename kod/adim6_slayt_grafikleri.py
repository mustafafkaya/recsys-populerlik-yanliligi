"""Adım 6 - Sunum slaytları için iki çizgi grafiği (yeni deney yok).

Girdi : sonuclar/adim3/adim3_lambda_tarama.csv (tohum 2020, test)
        sonuclar/adim5b/adim5b_tohum_ozeti.txt (5 tohum, bütçe taraması, 100 aday)
Çıktı : sonuclar/adim6/slayt/egri_dengesi.png, sonuclar/adim6/slayt/kisisel_lambda.png

Grafikler slaytta ~1000 px genişlikte gösterilir; PNG'ler 2 kat çözünürlüktedir.
Yazı tipi: Inter (slaytların gövde yazı tipi; λ harfini de içerir). Kurulu değilse varsayılan yazı tipi kullanılır.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

KOK = Path(__file__).resolve().parent.parent
CIKTI = KOK / "sonuclar" / "adim6" / "slayt"
CIKTI.mkdir(parents=True, exist_ok=True)

# Slayt ve demo ile aynı renkler
MUREKKEP, SOLUK, CIZGI = "#10162B", "#596277", "#E1E5EE"
GRI, MAVI, PEMBE = "#8B95A8", "#3C6FD1", "#E0115F"
ZEMIN = "#FBFBFD"

plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
plt.rcParams.update({
    "font.size": 18, "axes.edgecolor": CIZGI, "axes.labelcolor": SOLUK, "xtick.color": SOLUK,
    "ytick.color": SOLUK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": ZEMIN, "axes.facecolor": ZEMIN, "savefig.facecolor": ZEMIN,
})
DPI = 200  # 1 slayt pikseli = 2 görüntü pikseli


def egri_dengesi():
    d = pd.read_csv(KOK / "sonuclar" / "adim3" / "adim3_lambda_tarama.csv")
    t = d[d.veri == "test"].sort_values("lambda")
    x = t.pay_az_bilinen * 100
    y = (t["NDCG@10"] / t["NDCG@10"].iloc[0] - 1) * 100
    fig, ax = plt.subplots(figsize=(9.8, 6.2), dpi=DPI)
    ax.axvline(16.6, color=PEMBE, ls=(0, (4, 4)), lw=1.6)
    ax.text(16.4, -0.4, "users' history\n16.6%", ha="right", va="top", color=PEMBE, fontsize=17)
    ax.plot(x, y, color=MUREKKEP, lw=2.2, zorder=2)
    ax.scatter(x, y, s=34, color=ZEMIN, edgecolor=MUREKKEP, lw=1.6, zorder=3)
    s = t[t["lambda"].round(2) == 0.8].index[0]
    ax.scatter(x[s], y[s], s=260, color=PEMBE, zorder=4)
    ax.annotate("λ = 0.8, chosen on validation\ntail 7.7%, NDCG −5.5%", (x[s], y[s]), xytext=(x[s] - 0.6, y[s] - 1.4),
                fontsize=18, color=MUREKKEP, fontweight="bold", ha="right", va="top")
    ax.annotate("λ = 0 (BPR-MF)", (x.iloc[0], y.iloc[0]), xytext=(x.iloc[0] + 0.5, y.iloc[0] + 0.15),
                fontsize=17, color=SOLUK, va="bottom")
    ax.annotate("λ = 1", (x.iloc[-1], y.iloc[-1]), xytext=(x.iloc[-1] - 0.5, y.iloc[-1] - 0.2),
                fontsize=17, color=SOLUK, ha="right", va="center")
    ax.set_xlim(0, 18.5)
    ax.set_ylim(-13, 1)
    ax.set_xticks(range(0, 19, 3))
    ax.set_xticklabels([f"{v}%" for v in range(0, 19, 3)])
    ax.set_yticks(range(-12, 1, 3))
    ax.set_yticklabels([f"{v}%".replace("-", "−") if v else "0" for v in range(-12, 1, 3)])
    ax.set_xlabel("Tail movies in the top-10 lists")
    ax.set_ylabel("NDCG@10 change vs. BPR-MF")
    ax.grid(color=CIZGI, lw=1)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(CIKTI / "egri_dengesi.png")
    plt.close(fig)


def kisisel_lambda():
    metin = (KOK / "sonuclar" / "adim5b" / "adim5b_tohum_ozeti.txt").read_text(encoding="utf-8")
    blok = metin.split("Butce taramasi: JS_farki_%")[1].split("\n\n")[0]
    satir = re.compile(r"^(0\.\d+)\s+(.*)$")
    hucre = re.compile(r"([+-]?\d+\.\d) ± (\d+\.\d)")
    kayit = []
    for s in blok.splitlines():
        m = satir.match(s.strip())
        if not m:
            continue
        h = hucre.findall(m.group(2))  # sıra: B100 B200 B500 A100 A200 A500
        kayit.append({"butce": float(m.group(1)) * 100, "B": float(h[0][0]), "B_s": float(h[0][1]),
                      "A": float(h[3][0]), "A_s": float(h[3][1])})
    k = pd.DataFrame(kayit)
    fig, ax = plt.subplots(figsize=(9.8, 6.0), dpi=DPI)
    ax.axhspan(-30, 0, color="#EEF3FC", zorder=0)
    ax.text(10.2, -21.5, "below 0: better than a single λ", ha="right", color=MAVI, fontsize=17)
    ax.axhline(0, color=MUREKKEP, lw=2)
    ax.text(10.2, -1.6, "single λ", ha="right", va="top", color=MUREKKEP, fontsize=17, fontweight="bold")
    for kol, renk, ad in [("A", GRI, "per-user λ tuned on validation"), ("B", MAVI, "λ from a formula")]:
        ax.fill_between(k.butce, k[kol] - k[kol + "_s"], k[kol] + k[kol + "_s"], color=renk, alpha=.14, lw=0)
        ax.plot(k.butce, k[kol], color=renk, lw=2.6, marker="o", ms=7, label=ad)
    ax.set_xlim(0.7, 10.3)
    ax.set_ylim(-24, 40)
    ax.set_xticks(range(1, 11))
    ax.set_xticklabels([f"{v}%" for v in range(1, 11)])
    ax.set_yticks(range(-20, 41, 10))
    ax.set_yticklabels([f"{v:+d}%".replace("-", "−") if v else "0" for v in range(-20, 41, 10)])
    ax.set_xlabel("Accuracy budget on validation (allowed NDCG@10 loss)")
    ax.set_ylabel("Miscalibration vs. single λ\n(same test NDCG)")
    ax.legend(frameon=False, loc="upper right", fontsize=17)
    ax.grid(axis="y", color=CIZGI, lw=1)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(CIKTI / "kisisel_lambda.png")
    plt.close(fig)
    return k


if __name__ == "__main__":
    egri_dengesi()
    print(kisisel_lambda().to_string(index=False))
    print("Yazıldı:", *sorted(p.name for p in CIKTI.glob("*.png")))
