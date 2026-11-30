#!/usr/bin/env bash
# Saglamlik kontrolu: Adim 2 (BPR-MF), Adim 3 (CP), Adim 5a (grup lambda) ve Adim 5b (500 aday, kisisel lambda_u)
# ve Adim 5c (son 20 film hedefi) 5 farkli tohumla bastan calisir, sonra tek tabloda ozetlenir (CPU'da ~45 dk). Once calistir.sh calismis olmali (veri/adim1 hazir).
# Ayarlar (embedding 128, lr 0.001, wd 0) tohum 2020 ile secilmisti; diger tohumlarda degismez.
set -e
V=veri
ORTAK_VERI="--veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv"
for S in 2020 2021 2022 2023 2024; do
  O=$V/tohum_$S
  python kod/adim2_bprmf.py $ORTAK_VERI --out-dir $O/adim2 --tohum $S
  ORTAK="--adaylar $O/adim2 $ORTAK_VERI --profiller $V/adim1/kullanici_profilleri.csv"
  python kod/adim3_cp.py $ORTAK --out-dir $O/adim3
  python kod/adim5a_grup_lambda.py $ORTAK --out-dir $O/adim5a
  python kod/adim2_bprmf.py $ORTAK_VERI --out-dir $O/adim2_500 --tohum $S --aday 500
  python kod/adim5b_kisisel_lambda.py --adaylar $O/adim2_500 $ORTAK_VERI --profiller $V/adim1/kullanici_profilleri.csv --out-dir $O/adim5b
  python kod/adim5c_hedef.py --adaylar $O/adim2_500 $ORTAK_VERI --profiller $V/adim1/kullanici_profilleri.csv --out-dir $O/adim5c
done
python kod/adim4_tohum_ozeti.py $V/tohum_2020 $V/tohum_2021 $V/tohum_2022 $V/tohum_2023 $V/tohum_2024 \
    --out sonuclar/adim4/adim4_tohum_ozeti.txt
python kod/adim5b_tohum_ozeti.py $V/tohum_2020/adim5b $V/tohum_2021/adim5b $V/tohum_2022/adim5b $V/tohum_2023/adim5b $V/tohum_2024/adim5b \
    --out sonuclar/adim5b/adim5b_tohum_ozeti.txt
python kod/adim5c_tohum_ozeti.py $V/tohum_2020/adim5c $V/tohum_2021/adim5c $V/tohum_2022/adim5c $V/tohum_2023/adim5c $V/tohum_2024/adim5c \
    --out sonuclar/adim5c/adim5c_tohum_ozeti.txt
# Adim 5d: ek analizler (butce asimi, bootstrap anlamlilik, kullanici gruplari) - yeni deney yok, ~1 dk
python kod/adim5d_ek_analizler.py --tohumlar $V/tohum_2020 $V/tohum_2021 $V/tohum_2022 $V/tohum_2023 $V/tohum_2024 \
    --veri-dir $V/adim1/recbole_veri --gruplar $V/adim1/film_gruplari.csv --profiller $V/adim1/kullanici_profilleri.csv --out-dir sonuclar/adim5d
