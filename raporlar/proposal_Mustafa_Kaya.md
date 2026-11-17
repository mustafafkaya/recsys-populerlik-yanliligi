# Film Önerilerinde Popülerlik Yanlılığını Azaltan Kişiselleştirilmiş Yeniden Sıralama
### Proje Önerisi

**Mustafa Kaya**
Bilgisayar Mühendisliği Bölümü, Atatürk Üniversitesi, Erzurum, Türkiye
kayamustafa@atauni.edu.tr

> Not: Bu dosya, 4 Kasım 2026'da teslim edilen proje önerisinin (`proposal_Mustafa_Kaya.pdf` / `.tex`) Markdown hâlidir. İçerik değiştirilmedi.

---

## Özet

Öneri sistemleri, çok etkileşim almış popüler öğeleri orantısız biçimde öne çıkarma eğilimindedir. Bu durum popülerlik yanlılığı olarak adlandırılır ve az bilinen ama kullanıcıya uygun öğelerin görünmez kalmasına yol açar. Bu projede MovieLens-1M veri setinde BPR-MF modelinin ürettiği aday listeleri, kalibrasyon tabanlı bir yeniden sıralama yöntemiyle kullanıcının geçmişindeki popülerlik dağılımına yaklaştırılacaktır. Önerilen iyileştirme, doğruluk ile çeşitlilik arasındaki dengeyi belirleyen $\lambda$ parametresinin her kullanıcı için ayrı ayarlanmasıdır. Yöntemler NDCG@10, Recall@10 ve Precision@10 ile birlikte ortalama öneri popülerliği, uzun kuyruk oranı ve katalog kapsamı ölçütleriyle değerlendirilecektir.

**Anahtar Kelimeler:** öneri sistemleri, popülerlik yanlılığı, yeniden sıralama, kalibrasyon, matris ayrıştırma

## 1. Problem ve Önemi

Öneri sistemleri genellikle geçmişte çok etkileşim almış öğeleri daha yüksek puanlar. Sonuçta az sayıda popüler öğe listelerin büyük kısmını kaplar, katalogdaki öğelerin çoğu ise neredeyse hiç önerilmez [3]. Bu durum kullanıcının yeni içerik keşfetmesini engeller, önerileri tek düzeleştirir ve küçük içerik üreticilerini görünmez kılar.

Bu projenin amacı, doğruluğu belirgin biçimde düşürmeden önerilerdeki az bilinen öğe payını artırmaktır. Problem, derste işlenen yeniden sıralama (re-ranking) aşamasında ele alınacaktır.

## 2. Veri Seti

Çalışmada MovieLens-1M veri seti [1] kullanılacaktır. Veri seti 6.040 kullanıcının yaklaşık 3.700 filme verdiği yaklaşık 1 milyon puandan (1-5 yıldız) oluşur. Puanlar, kullanıcının filmle etkileşime girip girmediğini gösteren örtük geri bildirime dönüştürülecektir.

Veri analizinde kullanıcı başına etkileşim sayısı, film popülerliğinin dağılımı (uzun kuyruk yapısı) ve film türlerinin dağılımı incelenecektir. Filmler, aldıkları etkileşim sayısına göre *popüler*, *orta* ve *az bilinen* olmak üzere üç gruba ayrılacak; grup eşikleri bu analizden sonra belirlenecektir.

## 3. Yöntem

### 3.1 Temel Model

Aday listeleri, örtük geri bildirim için yaygın olarak kullanılan BPR-MF modeliyle [2] üretilecektir. Model, kullanıcıları ve filmleri ortak bir vektör uzayına yerleştirir ve her kullanıcı için en yüksek puanlı 100 filmi aday olarak çıkarır.

### 3.2 Kalibrasyon Tabanlı Yeniden Sıralama

Steck'in kalibre edilmiş öneri yöntemi [4] film türleri yerine popülerlik gruplarına uyarlanacaktır. $p$ kullanıcının geçmişindeki popülerlik grubu dağılımını, $q(I)$ ise önerilen $I$ listesindeki dağılımı göstermek üzere, $N$ uzunluklu liste şu amaçla seçilir:

$$
I^{*} = \arg\max_{|I| = N} \; (1-\lambda) \sum_{i \in I} s(u,i) \; - \; \lambda \, C_{\mathrm{KL}}\big(p, q(I)\big) \qquad (1)
$$

Burada $s(u,i)$ BPR-MF puanı, $C_{\mathrm{KL}}$ iki dağılım arasındaki Kullback-Leibler ayrışmasıdır. $\lambda$ büyüdükçe liste kullanıcının popülerlik profiline daha çok yaklaşır. Liste, açgözlü (greedy) bir yöntemle öğe öğe oluşturulacaktır.

### 3.3 Önerilen İyileştirme

Yöntemin bilinen zayıflığı, tüm kullanıcılar için tek bir $\lambda$ değeri kullanmasıdır. Bu projede her kullanıcı için ayrı bir $\lambda_u$ denenecektir. $\lambda_u$, kullanıcının keşif eğilimine, yani geçmişindeki az bilinen film oranına bağlı olarak belirlenecek ve doğrulama verisinde ayarlanacaktır.

## 4. Değerlendirme

Her kullanıcının zaman sırasına göre son %20 etkileşimi test, eğitim kısmının son %10'u doğrulama için ayrılacaktır. Değerlendirmede iki grup ölçüt kullanılacaktır:

- **Doğruluk:** NDCG@10, Recall@10, Precision@10.
- **Popülerlik ve çeşitlilik:** ortalama öneri popülerliği (ARP), listedeki az bilinen öğe oranı ve katalog kapsamı (en az bir kez önerilen öğelerin oranı).

Karşılaştırılacak yöntemler: en popüler öğeleri öneren model, sade BPR-MF, tek $\lambda$ ile yeniden sıralama ve kişisel $\lambda_u$ ile yeniden sıralama. Sonuçlar, $\lambda$ değiştikçe doğruluk ile çeşitliliğin nasıl değiştiğini gösteren bir eğriyle sunulacaktır.

Uygulama Python ile yapılacak; BPR-MF ve LightGCN için RecBole kütüphanesi [6] kullanılacaktır. Tüm kod ve raporlar GitHub üzerinde tutulacaktır.

## 5. Zaman Planı

Proje adımları ve her adımın beklenen çıktısı Tablo 1'de verilmiştir.

**Tablo 1. Zaman Planı ve Beklenen Çıktılar**

| Tarih | Adım | Beklenen çıktı |
|---|---|---|
| 4 Kas. | Proje önerisi | Onaylanan konu |
| 5-12 Kas. | Veri hazırlığı ve analiz | Analiz grafikleri, GitHub deposu |
| 13-20 Kas. | Rakip modeller | İlk ölçüt değerleri |
| 21-30 Kas. | Yeniden sıralama prototipi | Çalışan prototip, ilk karşılaştırma |
| 2 Ara. | Ara rapor | 5-6 sayfalık rapor |
| 3-16 Ara. | Kişisel $\lambda_u$ ve deneyler | Karşılaştırma tabloları ve eğriler |
| 17-22 Ara. | Demo ve sunum hazırlığı | Sunum, demo, düzenli kod |
| 23-30 Ara. | Kod teslimi, sunum | Sunum |
| 2 Oca. | Final rapor | Bulgular ve sınırlılıklar |

## 6. Yedek Plan

- BPR-MF zayıf kalırsa temel model olarak LightGCN [5] kullanılacaktır.
- Kişisel $\lambda_u$ beklenen kazancı sağlamazsa, tek $\lambda$ ile yeniden sıralama ve doğruluk-çeşitlilik eğrisi ana sonuç olarak raporlanacaktır.
- Bulguların genellenebilirliği ikinci bir veri setinde (örneğin Last.fm) sınanacaktır.

## Kaynaklar

1. F. M. Harper and J. A. Konstan, "The MovieLens datasets: History and context," *ACM Trans. Interact. Intell. Syst.*, vol. 5, no. 4, 2015.
2. S. Rendle, C. Freudenthaler, Z. Gantner, and L. Schmidt-Thieme, "BPR: Bayesian personalized ranking from implicit feedback," in *Proc. UAI*, 2009.
3. H. Abdollahpouri, R. Burke, and B. Mobasher, "Controlling popularity bias in learning-to-rank recommendation," in *Proc. ACM RecSys*, 2017.
4. H. Steck, "Calibrated recommendations," in *Proc. ACM RecSys*, 2018.
5. X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, and M. Wang, "LightGCN: Simplifying and powering graph convolution network for recommendation," in *Proc. ACM SIGIR*, 2020.
6. W. X. Zhao *et al.*, "RecBole: Towards a unified, comprehensive and efficient framework for recommendation algorithms," in *Proc. ACM CIKM*, 2021.
