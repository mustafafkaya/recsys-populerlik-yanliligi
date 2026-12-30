# Film Önerilerinde Popülerlik Yanlılığını Azaltan Kişiselleştirilmiş Yeniden Sıralama

Doktora dersi **Öneri Sistemleri (RecSys)** dönem projesi — Dr. Öğr. Üyesi Resul Tuğay

Mustafa Kaya, Bilgisayar Mühendisliği, Atatürk Üniversitesi

## Problem

Öneri sistemleri çok izlenen (popüler) filmleri gereğinden fazla önerir; az bilinen ama kullanıcıya uygun filmler görünmez kalır.
Bu projede BPR-MF modelinin aday listeleri, kullanıcının geçmişindeki popülerlik dağılımına yaklaştırılacak şekilde **yeniden sıralanır**
(Calibrated Popularity, CP — Abdollahpouri vd.). Önerdiğimiz iyileştirme: doğruluk ile kalibrasyon arasındaki dengeyi ayarlayan
λ'nın herkes için aynı değil, kullanıcıya göre seçilmesi.

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Veri: MovieLens-1M, zaman sıralı bölme, popülerlik grupları | Tamam |
| 2 | Temel model: BPR-MF (RecBole), kullanıcı başına 100 aday | Tamam |
| 3 | CP yeniden sıralama, tek λ, doğruluk-popülerlik eğrisi | Tamam |
| 5a | Katkı, ilk deneme: grup bazlı λ (keşif eğilimine göre 3 grup) | Tamam: belirgin kazanç yok |
| 4 | Ara rapor taslağı: İngilizce, IEEE, 6 sayfa + 5 tohumla sağlamlık kontrolü | Teslimi istenmedi; final raporun iskeleti: [`raporlar/ara_rapor/`](raporlar/ara_rapor/) |
| 5b | Katkı: aday sayısı (100/200/500) ve kişisel λ_u | Tamam: aday sayısı dengeyi değiştirmedi; kişisel λ_u %5 bütçede kazanç yok |
| 5c | CP hedefi: tüm geçmiş mi, son 20 film mi? | Tamam: son 20 film daha kötü; tüm geçmiş kalıyor |
| 5d | Ek analizler: bütçe aşımı, anlamlılık, kullanıcı grupları | Tamam (yeni deney yok) |
| 6 | Final rapor ve kod (31 Aralık 00:00), sunum (31 Aralık) | Final rapor [`raporlar/final_rapor/`](raporlar/final_rapor/); demo sayfası hazır ([`demo/`](demo/)); sunum slaytları hazır (12 sayfa, İngilizce; konuşma notları [`raporlar/sunum/`](raporlar/sunum/)) |

## Ana sonuçlar (test, ilk 10 öneri)

| Yöntem | NDCG@10 | Recall@10 | Precision@10 | az bilinen payı | katalog kapsamı | kalibrasyon hatası (JS) ↓ |
|---|---|---|---|---|---|---|
| En popüler | 0,1101 | 0,0375 | — | %0 | %3,2 | — |
| BPR-MF | 0,1227 | 0,0585 | 0,1100 | %3,9 | %46,4 | 0,139 |
| CP, tek λ = 0,8 | 0,1159 | 0,0582 | 0,1075 | %7,7 | %51,5 | 0,056 |
| CP, tek λ = 0,83 (ince ızgara) | 0,1152 | 0,0580 | 0,1069 | %8,4 | %52,1 | 0,048 |
| CP, grup λ = 0,8 / 0,85 / 0,85 | 0,1150 | 0,0579 | 0,1067 | %8,8 | %52,5 | 0,046 |

- λ doğrulama verisiyle seçildi (NDCG@10 kaybı en fazla %5). Kullanıcıların geçmişinde az bilinen film payı ortalama %16,6.
- CP, %5,5 doğruluk kaybıyla az bilinen payını iki katına çıkarıyor ve kalibrasyon hatasını %60 azaltıyor.
- Grup bazlı λ, aynı doğrulukta tek λ ile neredeyse aynı (fark %-0,6; rastgele gruplar da benzer). Nedeni: üç grubun doğruluk bedeli aynı.
  Ayrıntılar: [`sonuclar/adim5a/adim5a_ozet.txt`](sonuclar/adim5a/adim5a_ozet.txt).
- 5 tohum (2020-2024): seçilen λ 0,8-0,9; CP'nin NDCG kaybı ort. %6,9 ± 1,2, kalibrasyon hatası düşüşü %73 ± 9;
  grup λ hiçbir tohumda belirgin şekilde daha iyi değil. Ayrıntılar: [`sonuclar/adim4/adim4_tohum_ozeti.txt`](sonuclar/adim4/adim4_tohum_ozeti.txt).
- Darboğaz aday listesi: testte izlenen az bilinen filmlerin sadece %5,9'u BPR-MF'in 100 adayı içinde (popülerlerde %56,3);
  1.198 kullanıcının adaylarında hiç az bilinen film yok. Ayrıntılar: [`sonuclar/adim4/adim4_istatistik.txt`](sonuclar/adim4/adim4_istatistik.txt).
- Adım 5b, aday sayısı (5 tohum): 100 → 200 → 500 adayda, testte izlenen az bilinen filmlerin aday listesindeki payı
  %5,7 → %12,6 → %33,4. Ama CP'nin sonucu değişmiyor: %5 bütçede az bilinen payı %9,4 / %9,4 / %9,5, doğruluk-popülerlik
  eğrileri üst üste. Neden: CP'nin hedefi kullanıcının geçmişindeki az bilinen oranı (ort. %16,6); bu oran 100 adayla da
  tutturulabiliyor ve CP az bilinen filmlerin en yüksek puanlılarını seçiyor, onlar zaten ilk 100'de.
- Adım 5b, kişisel λ_u (5 tohum, aynı test doğruluğunda tek λ eğrisine göre kalibrasyon hatası farkı; eksi = daha iyi):
  (A) doğrulamada kişi başı seçilip ortak λ'ya çekilen λ_u tek λ'dan kötü (%5 bütçede +%9 … +%15). (B) BPR-MF listesi
  geçmişinden çok sapan kullanıcıya daha büyük λ veren formül %5 bütçede farksız (+%1 … +%2); sadece küçük bütçelerde
  (%1-%2) %7-%11 daha iyi (5 tohumun 4-5'inde). Ayrıntılar: [`sonuclar/adim5b/`](sonuclar/adim5b/).
- Adım 5c, CP hedefi (5 tohum): hedefi tüm geçmiş yerine son 20 filmden hesaplamak işe yaramadı. Aynı test doğruluğunda
  %2,8 puan daha az az bilinen film ve test döneminde izlenenlerden %26 daha uzak listeler (5 tohumun 5'inde). Neden: son 20
  film az bilinen payında geleceğe daha yakın (%18,2 vs %16,6; testte %21,9) ama daha gürültülü; kullanıcı bazında tüm
  geçmiş geleceği daha iyi tahmin ediyor (JS 0,086 vs 0,099). 500 aday burada da fark yaratmadı.
  Ayrıntılar: [`sonuclar/adim5c/`](sonuclar/adim5c/).
- Adım 5d, ek analizler (5 tohum): (1) Doğrulamada %5 bütçe testte ~%7,2 kayıp veriyor; testte her tohumda ≤%5 için
  doğrulama bütçesi ≤%2 olmalı. (2) Bootstrap: formül λ_u'nun (B) %1 bütçedeki kazancı 5 tohumun 3-4'ünde anlamlı, %3 ve
  üstünde hiçbirinde değil; kişisel λ_u (A) hiçbir yerde anlamlı iyi değil, çoğu tohumda anlamlı kötü. (3) CP her
  kullanıcı grubunda geçmişe uyumu %72-80, geleceğe uyumu %45-55 iyileştiriyor; doğruluk bedeli az aktif kullanıcıda
  %1,6, çok aktifte %9,4. Listesinde en az bir az bilinen film olan kullanıcı %13-21'den %51-78'e çıkıyor.
  Ayrıntılar: [`sonuclar/adim5d/`](sonuclar/adim5d/).

![Adım 3 eğrisi](sonuclar/adim3/adim3_egri.png)

## Klasörler

```
kod/        adim1_veri.py, adim2_bprmf.py (+ _kontrol), adim3_cp.py (+ _kontrol), adim5a_grup_lambda.py (+ _kontrol),
            adim4_rapor_sekilleri.py, adim4_istatistik.py, adim4_tohum_ozeti.py,
            adim5b_kisisel_lambda.py (+ _kontrol, _tohum_ozeti), adim5c_hedef.py (+ _kontrol, _tohum_ozeti), adim5d_ek_analizler.py,
            adim6_demo_verisi.py (demo için önceden hesaplanan listeler), adim6_slayt_grafikleri.py (sunumdaki iki çizgi grafiği)
demo/       index.html (etkileşimli demo sayfası) + demo_verisi.js: 18 örnek kullanıcı için her λ'daki BPR-MF ve CP listeleri
            (Adım 3'ün sonuçlarıyla birebir kontrol edilir)
sonuclar/   her adımın özet dosyası, grafikleri ve tabloları
raporlar/   proje önerisi (.pdf, .tex, .md); ara_rapor/ (İngilizce .tex + figures/ + .pdf; Overleaf'e olduğu gibi yüklenir);
            sunum/konusma_notlari.md (sunumun slayt slayt konuşma notları)
veri/       (git'e girmez) Adım 1'in indirdiği MovieLens-1M ve ara dosyalar
```

## Çalıştırma

```bash
pip install -r gereksinimler.txt   # Python 3.13; torch/recbole sadece Adım 2 için
bash calistir.sh                    # tüm adımlar + kontroller + rapor şekilleri, CPU'da ~12 dk
bash calistir_tohumlar.sh           # isteğe bağlı: 5 tohumla sağlamlık kontrolü, ~45 dk
```

- Adım 1, MovieLens-1M'i GroupLens sitesinden kendisi indirir. Veri, lisansı gereği bu depoya konmadı.
  `demo/demo_verisi.js` sadece 18 örnek kullanıcının özetini, son izlediği 6 filmin adını ve önerilen filmleri içerir.
- **Demo:** `demo/index.html` dosyasını tarayıcıda açın (çift tıklamak yeterli, sunucu gerekmez). Kullanıcı seçilir,
  λ kaydırılır; BPR-MF ve CP listeleri yan yana, altta tüm kullanıcılar için doğruluk-popülerlik eğrisi. TR/EN düğmesi var;
  klavyede ← → λ'yı, ↑ ↓ kullanıcıyı değiştirir. Veri dosyası `kod/adim6_demo_verisi.py` ile yeniden üretilir.
- Her `*_kontrol.py`, ilgili adımın sonuçlarını ayrı ve sade bir kodla baştan hesaplar.
- Tohum 2020 ile Adım 2 aynı sonucu verir; paket sürümleri `gereksinimler.txt` dosyasında.
- Raporlar (ara ve final) İngilizce yazılır; proje önerisi Türkçeydi.

## Kaynaklar

- F. M. Harper, J. A. Konstan. The MovieLens datasets: History and context. ACM TiiS, 2015.
- S. Rendle vd. BPR: Bayesian personalized ranking from implicit feedback. UAI, 2009.
- H. Steck. Calibrated recommendations. ACM RecSys, 2018.
- H. Abdollahpouri, M. Mansoury, R. Burke, B. Mobasher. Addressing the multistakeholder impact of popularity bias in recommendation through calibration. arXiv, 2020.
- H. Abdollahpouri, M. Mansoury, R. Burke, B. Mobasher, E. Malthouse. User-centered evaluation of popularity bias in recommender systems. ACM UMAP, 2021.
- W. X. Zhao vd. RecBole: Towards a unified, comprehensive and efficient framework for recommendation algorithms. ACM CIKM, 2021.
