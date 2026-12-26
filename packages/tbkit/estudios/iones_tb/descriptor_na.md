# Fase 2b: descriptor geométrico de E_ins(Na)

Generado por `descriptor_na.py`. Ajuste lineal de la E_ins del cribado TB (`cribado_na.md`) frente a descriptores que solo usan la geometría del catálogo, y predicción para las celdas 3D que el cribado no cubre. Es un cribado de un cribado: al error del ajuste se suma el de 3ob frente a DFT (+0.08 a +0.19 eV para Na en la fase 1).

## Modelos (37 sitios; desviación típica de E_ins 0.49 eV)

| descriptores | coeficientes | RMSE ajuste (eV) | RMSE dejando un sitio fuera (eV) | RMSE dejando una celda fuera (eV) |
|---|---|---|---|---|
| hueco **(elegido)** | -0.28 +0.057·hueco | 0.46 | 0.48 | 0.52 |
| f_def | +0.32 -2.423·f_def | 0.41 | 0.43 | 0.58 |
| hueco + f_def | +0.19 +0.016·hueco -2.186·f_def | 0.41 | 0.44 | 0.63 |

## Datos de entrenamiento

| anfitrión | átomos C | sitio | hueco (Å) | f_def | E_ins TB | E_ins ajuste |
|---|---|---|---|---|---|---|
| super-cubic_m2n0_f2_r1_w1 | 464 | se | 2.42 | 0.052 | -0.23 | -0.14 |
| super-cubic_m1n0_f6_r1_w4 | 684 | se | 2.53 | 0.035 | -0.71 | -0.14 |
| goldberg-diamond_m1n0 | 224 | s2 | 2.68 | 0.429 | -1.04 | -0.13 |
| goldberg-diamond_m1n0 | 224 | se | 2.68 | 0.429 | -0.85 | -0.13 |
| goldberg-diamond_m1n0 | 224 | s1 | 3.14 | 0.429 | -0.97 | -0.10 |
| goldberg-primitive_m1n0 | 48 | s1 | 3.42 | 0.250 | -0.95 | -0.09 |
| goldberg-primitive_m2n0 | 192 | s2 | 3.43 | 0.062 | +0.29 | -0.09 |
| goldberg-diamond_m2n0 | 896 | se | 3.93 | 0.107 | +0.40 | -0.06 |
| goldberg-primitive_m2n1 | 336 | s2 | 4.06 | 0.036 | -0.42 | -0.05 |
| goldberg-primitive_m3n0 | 432 | se | 4.33 | 0.028 | -0.29 | -0.04 |
| goldberg-diamond_m1n1 | 672 | se | 4.63 | 0.143 | +0.72 | -0.02 |
| goldberg-diamond_m1n1 | 672 | s2 | 5.01 | 0.143 | +0.71 | +0.00 |
| goldberg-diamond_m1n1 | 672 | s1 | 5.10 | 0.143 | +0.71 | +0.01 |
| knee-schwarzite-primitive_k20_r7 | 488 | se | 5.12 | 0.049 | +0.23 | +0.01 |
| goldberg-primitive_m2n2 | 576 | s2 | 5.23 | 0.021 | +0.19 | +0.02 |
| goldberg-diamond_m2n0 | 896 | s2 | 5.26 | 0.107 | +0.67 | +0.02 |
| goldberg-diamond_m2n0 | 896 | s1 | 5.46 | 0.107 | +0.74 | +0.03 |
| goldberg-primitive_m4n0 | 768 | se | 5.66 | 0.016 | -0.08 | +0.04 |
| goldberg-primitive_m4n0 | 768 | s2 | 5.66 | 0.016 | +0.10 | +0.04 |
| goldberg-primitive_m1n1 | 144 | s1 | 5.68 | 0.083 | +0.73 | +0.04 |
| goldberg-primitive_m2n0 | 192 | s1 | 6.29 | 0.062 | +0.89 | +0.08 |
| knee-schwarzite-primitive_k20_r9 | 968 | se | 7.04 | 0.025 | +0.19 | +0.12 |
| knee-schwarzite-primitive_k20_r7 | 488 | s2 | 7.35 | 0.049 | +0.05 | +0.14 |
| super-cubic_m2n0_f2_r1_w1 | 464 | s2 | 7.38 | 0.052 | +0.21 | +0.14 |
| goldberg-primitive_m2n1 | 336 | s1 | 8.34 | 0.036 | +0.16 | +0.19 |
| super-cubic_m1n0_f6_r1_w4 | 684 | s2 | 8.57 | 0.035 | +0.22 | +0.21 |
| goldberg-primitive_m3n0 | 432 | s2 | 8.93 | 0.028 | +0.19 | +0.23 |
| goldberg-primitive_m3n0 | 432 | s1 | 9.08 | 0.028 | +0.19 | +0.24 |
| knee-schwarzite-primitive_k20_r7 | 488 | s1 | 10.34 | 0.049 | +0.16 | +0.31 |
| super-cubic_m1n0_f6_r1_w4 | 684 | s1 | 10.60 | 0.035 | +0.04 | +0.32 |
| goldberg-primitive_m2n2 | 576 | s1 | 10.81 | 0.021 | +0.31 | +0.34 |
| knee-schwarzite-primitive_k20_r9 | 968 | s2 | 10.88 | 0.025 | +0.13 | +0.34 |
| super-cubic_m2n0_f2_r1_w1 | 464 | s1 | 10.88 | 0.052 | -0.00 | +0.34 |
| goldberg-primitive_m3n1 | 624 | s2 | 10.95 | 0.019 | +0.35 | +0.34 |
| goldberg-primitive_m3n1 | 624 | s1 | 11.11 | 0.019 | +0.35 | +0.35 |
| goldberg-primitive_m4n0 | 768 | s1 | 11.72 | 0.016 | +0.09 | +0.39 |
| knee-schwarzite-primitive_k20_r9 | 968 | s1 | 14.26 | 0.025 | +0.37 | +0.53 |

## Predicción (modelo «hueco», error esperado ±0.52 eV)

Huecos de entrenamiento: 2.42–14.26 Å; fuera de ese intervalo la predicción es una extrapolación (marcada con *). «Pendiente»: celda dentro del rango del cribado que aún no ha terminado, para comparar después. «Hueco mínimo»: la cavidad más estrecha de la celda (≥ 2.4 Å); el cribado la prueba como sitio «se» cuando no es ya s1 o s2.

| celda | átomos C | estado | sitio | hueco (Å) | E_ins prevista (eV) | hueco mínimo (Å) |
|---|---|---|---|---|---|---|
| super-cubic_m2n0_f2_r2_w1_double | 1216 | grande | s1 | 5.95 | +0.06 | 2.45 |
| super-cubic_m2n0_f2_r2_w1_double | 1216 | grande | s2 | 5.85 | +0.05 | 2.45 |
| knee-schwarzite-diamond_k18_r5 | 1440 | grande | s1 | 7.31 | +0.14 | 3.57 |
| knee-schwarzite-diamond_k18_r5 | 1440 | grande | s2 | 7.12 | +0.13 | 3.57 |
| knee-schwarzite-lonsdaleite_k18_r5 | 1440 | grande | s1 | 7.32 | +0.14 | 2.83 |
| knee-schwarzite-lonsdaleite_k18_r5 | 1440 | grande | s2 | 5.93 | +0.06 | 2.83 |
| super-bcc_m2n0_f3_r1_w1 | 1440 | grande | s1 | 8.79 | +0.22 | 2.58 |
| super-bcc_m2n0_f3_r1_w1 | 1440 | grande | s2 | 6.48 | +0.09 | 2.58 |
| goldberg-diamond_m2n1 | 1568 | grande | s1 | 7.51 | +0.15 | 5.06 |
| goldberg-diamond_m2n1 | 1568 | grande | s2 | 6.66 | +0.10 | 5.06 |
| knee-schwarzite-gyroid_k20_r5 | 1744 | grande | s1 | 9.98 | +0.29 | 6.94 |
| knee-schwarzite-gyroid_k20_r5 | 1744 | grande | s2 | 9.86 | +0.28 | 6.94 |
| goldberg-diamond_m3n0 | 2016 | grande | s1 | 8.28 | +0.19 | 5.64 |
| goldberg-diamond_m3n0 | 2016 | grande | s2 | 7.63 | +0.15 | 5.64 |
| wythoff-truncated-cubic_m1n0_f4_r2_w1 | 2100 | grande | s1 | 27.94* | +1.32 | 2.40 |
| wythoff-truncated-cubic_m1n0_f4_r2_w1 | 2100 | grande | s2 | 18.53* | +0.78 | 2.40 |
| wythoff-rectified-cubic_m1n0_f6_r1_w2 | 2148 | grande | s1 | 12.50 | +0.43 | 2.43 |
| wythoff-rectified-cubic_m1n0_f6_r1_w2 | 2148 | grande | s2 | 9.18 | +0.24 | 2.43 |
| super-srs_m1n0_f4_r1_w3 | 2848 | grande | s1 | 14.78* | +0.56 | 4.23 |
| super-srs_m1n0_f4_r1_w3 | 2848 | grande | s2 | 14.72* | +0.56 | 4.23 |
| super-srs_m2n0_f2_r1_w1 | 3136 | grande | s1 | 19.93* | +0.86 | 2.53 |
| super-srs_m2n0_f2_r1_w1 | 3136 | grande | s2 | 19.83* | +0.85 | 2.53 |
| knee-schwarzite-bcc_k36_r13 | 3624 | grande | s1 | 19.02* | +0.81 | 2.42 |
| knee-schwarzite-bcc_k36_r13 | 3624 | grande | s2 | 11.33 | +0.37 | 2.42 |
| wythoff-bitruncated-cubic_m1n0_f4_r1_w2 | 3792 | grande | s1 | 18.81* | +0.80 | 2.58 |
| wythoff-bitruncated-cubic_m1n0_f4_r1_w2 | 3792 | grande | s2 | 18.51* | +0.78 | 2.58 |
| super-fcc_m2n0_f4_r1_w1 | 5120 | grande | s1 | 10.86 | +0.34 | 2.41 |
| super-fcc_m2n0_f4_r1_w1 | 5120 | grande | s2 | 9.52 | +0.26 | 2.41 |
| super-srs_m1n0_f4_r1_w3_double | 5696 | grande | s1 | 7.33 | +0.14 | 2.65 |
| super-srs_m1n0_f4_r1_w3_double | 5696 | grande | s2 | 7.28 | +0.13 | 2.65 |
| super-diamond_m2n0_f3_r1_w1 | 5760 | grande | s1 | 16.17* | +0.64 | 2.40 |
| super-diamond_m2n0_f3_r1_w1 | 5760 | grande | s2 | 16.01* | +0.63 | 2.40 |
| super-lonsdaleite_m2n0_f3_r1_w1 | 5760 | grande | s1 | 15.26* | +0.59 | 2.42 |
| super-lonsdaleite_m2n0_f3_r1_w1 | 5760 | grande | s2 | 14.73* | +0.56 | 2.42 |
| knee-schwarzite-diamond_k18_r7_double | 7488 | grande | s1 | 8.54 | +0.21 | 2.40 |
| knee-schwarzite-diamond_k18_r7_double | 7488 | grande | s2 | 7.04 | +0.12 | 2.40 |
| wythoff-cantitruncated-cubic_m1n0_f4_r1_w2 | 7680 | grande | s1 | 33.81* | +1.66 | 2.78 |
| wythoff-cantitruncated-cubic_m1n0_f4_r1_w2 | 7680 | grande | s2 | 19.44* | +0.83 | 2.78 |
| wythoff-cantellated-cubic_m1n0_f6_r1_w2 | 8640 | grande | s1 | 23.90* | +1.09 | 2.56 |
| wythoff-cantellated-cubic_m1n0_f6_r1_w2 | 8640 | grande | s2 | 15.18* | +0.59 | 2.56 |
| knee-schwarzite-gyroid_k20_r9_double | 11168 | grande | s1 | 14.62* | +0.56 | 5.11 |
| knee-schwarzite-gyroid_k20_r9_double | 11168 | grande | s2 | 14.45* | +0.55 | 5.11 |
| wythoff-omnitruncated-cubic_m1n0_f4_r1_w2 | 15360 | grande | s1 | 34.36* | +1.69 | 3.11 |
| wythoff-omnitruncated-cubic_m1n0_f4_r1_w2 | 15360 | grande | s2 | 16.87* | +0.68 | 3.11 |
| wythoff-runcitruncated-cubic_m1n0_f6_r1_w2 | 17280 | grande | s1 | 36.51* | +1.81 | 2.77 |
| wythoff-runcitruncated-cubic_m1n0_f6_r1_w2 | 17280 | grande | s2 | 26.37* | +1.23 | 2.77 |
