#!/usr/bin/env bash
# Tum adimlari sirayla calistirir (CPU'da toplam ~12 dk). Depo kok klasorunden calistir: bash calistir.sh
set -e
V=veri
python kod/adim1_veri.py --raw-dir $V/ml-1m --out-dir $V/adim1                       # veriyi indirir, boler, gruplar
python kod/adim2_bprmf.py --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --out-dir $V/adim2
python kod/adim2_kontrol.py $V/adim1/recbole_veri $V/adim1/film_gruplari.csv $V/adim2
ORTAK="--adaylar $V/adim2 --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --profiller $V/adim1/kullanici_profilleri.csv"
python kod/adim3_cp.py $ORTAK --out-dir sonuclar/adim3
python kod/adim3_kontrol.py $V/adim2 $V/adim1/recbole_veri $V/adim1/film_gruplari.csv $V/adim1/kullanici_profilleri.csv sonuclar/adim3
python kod/adim5a_grup_lambda.py $ORTAK --out-dir sonuclar/adim5a
python kod/adim5a_kontrol.py $V/adim2 $V/adim1/recbole_veri $V/adim1/film_gruplari.csv $V/adim1/kullanici_profilleri.csv sonuclar/adim5a
# Adim 4: ara rapor sekilleri (Ingilizce) + ek veri analizleri + istatistik kontrolleri (yeni deney yok)
python kod/adim4_rapor_sekilleri.py --raw-dir $V/ml-1m --veri-dir $V/adim1 --sonuclar sonuclar --sekil-dir raporlar/ara_rapor/figures --out-dir sonuclar/adim4
python kod/adim4_istatistik.py --adaylar $V/adim2 --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --profiller $V/adim1/kullanici_profilleri.csv --out-dir sonuclar/adim4
# Adim 5b: ayni model 500 adayla (ilk 100'u Adim 2 ile ayni) + aday sayisi ve kisisel lambda_u deneyi (~3 dk)
python kod/adim2_bprmf.py --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --out-dir $V/adim2_500 --aday 500
python kod/adim5b_kisisel_lambda.py --adaylar $V/adim2_500 --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --profiller $V/adim1/kullanici_profilleri.csv --out-dir sonuclar/adim5b
python kod/adim5b_kontrol.py $V/adim2_500 $V/adim2 $V/adim1/recbole_veri $V/adim1/film_gruplari.csv $V/adim1/kullanici_profilleri.csv sonuclar/adim5b
# Adim 5c: CP hedefi tum gecmis mi, son 20 film mi? (~2 dk)
python kod/adim5c_hedef.py --adaylar $V/adim2_500 --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --profiller $V/adim1/kullanici_profilleri.csv --out-dir sonuclar/adim5c
python kod/adim5c_kontrol.py $V/adim2_500 $V/adim1/recbole_veri $V/adim1/film_gruplari.csv sonuclar/adim5c
# Adim 6: demo verisi - 18 ornek kullanici icin her lambda'daki listeler, Adim 3 tablosuyla kontrol (~15 sn)
python kod/adim6_demo_verisi.py --adaylar $V/adim2 --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --profiller $V/adim1/kullanici_profilleri.csv --filmler $V/ml-1m/movies.dat --tarama sonuclar/adim3/adim3_lambda_tarama.csv --cikti demo/demo_verisi.js --ozet-dir sonuclar/adim6
# Tohum saglamligi (istege bagli, ~20 dk): bash calistir_tohumlar.sh
