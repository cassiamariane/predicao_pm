# Tempo restante: baselines × LSTM (gerado por experimentos/05_tempo_restante/codigo/baselines_tempo.py)

Tolerância: ±0.5 dia. Viés negativo = subestima o tempo restante. Fases = fração do caso já percorrida (k/n): início < 1/3, meio < 2/3, fim.

## N00->sint_proprio/fold3_completo

1000 casos, 17456 prefixos; tempo restante real: média 1.56 d, mediana 1.05 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.262 | 1.263 | -0.028 | 25.0% | 1.311 | 1.186 | 1.302 |
| B1 média por tamanho do prefixo | 1.107 | 0.889 | -0.030 | 26.0% | 1.316 | 1.255 | 0.784 |
| B2 média por última atividade | 1.053 | 0.851 | -0.035 | 31.5% | 1.318 | 1.243 | 0.641 |
| B3 sistema de transição (3 últimas) | 1.054 | 0.834 | -0.035 | 32.6% | 1.317 | 1.249 | 0.639 |
| B4 sistema de transição + valor do caso | 0.987 | 0.574 | -0.048 | 40.6% | 1.236 | 1.163 | 0.603 |

## N00->sint_proprio/amostra800

800 casos, 13996 prefixos; tempo restante real: média 1.55 d, mediana 1.05 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.262 | 1.252 | -0.021 | 25.4% | 1.314 | 1.186 | 1.301 |
| B1 média por tamanho do prefixo | 1.107 | 0.886 | -0.024 | 26.2% | 1.325 | 1.257 | 0.774 |
| B2 média por última atividade | 1.053 | 0.846 | -0.028 | 31.7% | 1.327 | 1.247 | 0.631 |
| B3 sistema de transição (3 últimas) | 1.055 | 0.827 | -0.026 | 32.7% | 1.326 | 1.256 | 0.629 |
| B4 sistema de transição + valor do caso | 0.979 | 0.568 | -0.041 | 41.5% | 1.234 | 1.152 | 0.593 |
| **LSTM psp3** (3 sementes) | 0.980 ± 0.012 | — | — | — | — | — | — |

## N10->sint_proprio/fold3_completo

1000 casos, 15532 prefixos; tempo restante real: média 1.65 d, mediana 1.10 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.265 | 1.148 | -0.038 | 22.8% | 1.325 | 1.193 | 1.296 |
| B1 média por tamanho do prefixo | 1.131 | 0.895 | -0.039 | 24.4% | 1.329 | 1.263 | 0.840 |
| B2 média por última atividade | 1.099 | 0.867 | -0.048 | 28.7% | 1.328 | 1.249 | 0.765 |
| B3 sistema de transição (3 últimas) | 1.109 | 0.841 | -0.051 | 32.2% | 1.357 | 1.290 | 0.729 |
| B4 sistema de transição + valor do caso | 1.057 | 0.658 | -0.066 | 37.1% | 1.286 | 1.227 | 0.703 |

## N10->sint_proprio/amostra800

800 casos, 12441 prefixos; tempo restante real: média 1.64 d, mediana 1.11 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.263 | 1.114 | -0.034 | 23.4% | 1.329 | 1.189 | 1.291 |
| B1 média por tamanho do prefixo | 1.130 | 0.890 | -0.036 | 24.4% | 1.338 | 1.264 | 0.832 |
| B2 média por última atividade | 1.097 | 0.858 | -0.047 | 29.1% | 1.338 | 1.249 | 0.754 |
| B3 sistema de transição (3 últimas) | 1.112 | 0.830 | -0.046 | 32.4% | 1.371 | 1.295 | 0.722 |
| B4 sistema de transição + valor do caso | 1.053 | 0.644 | -0.063 | 38.0% | 1.291 | 1.223 | 0.693 |
| **LSTM psp3** (3 sementes) | 1.150 ± 0.007 | — | — | — | — | — | — |

## N10->sint_limpo/fold3_completo

1000 casos, 17456 prefixos; tempo restante real: média 1.56 d, mediana 1.05 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.284 | 1.292 | +0.051 | 20.7% | 1.307 | 1.192 | 1.363 |
| B1 média por tamanho do prefixo | 1.107 | 0.863 | -0.054 | 24.0% | 1.329 | 1.265 | 0.765 |
| B2 média por última atividade | 1.092 | 0.891 | +0.048 | 27.1% | 1.326 | 1.252 | 0.737 |
| B3 sistema de transição (3 últimas) | 1.079 | 0.871 | +0.030 | 31.1% | 1.328 | 1.263 | 0.688 |
| B4 sistema de transição + valor do caso | 1.011 | 0.616 | +0.017 | 36.5% | 1.244 | 1.178 | 0.650 |

## N10->sint_limpo/amostra800

800 casos, 13996 prefixos; tempo restante real: média 1.55 d, mediana 1.05 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.285 | 1.283 | +0.059 | 21.1% | 1.311 | 1.192 | 1.363 |
| B1 média por tamanho do prefixo | 1.107 | 0.861 | -0.048 | 24.1% | 1.339 | 1.265 | 0.756 |
| B2 média por última atividade | 1.093 | 0.886 | +0.055 | 27.3% | 1.337 | 1.256 | 0.729 |
| B3 sistema de transição (3 últimas) | 1.081 | 0.865 | +0.038 | 31.2% | 1.338 | 1.270 | 0.679 |
| B4 sistema de transição + valor do caso | 1.005 | 0.610 | +0.024 | 37.3% | 1.243 | 1.172 | 0.642 |
| **LSTM psp3** (3 sementes) | 1.038 ± 0.008 | — | — | — | — | — | — |

## N30->sint_proprio/fold3_completo

1000 casos, 11522 prefixos; tempo restante real: média 1.73 d, mediana 1.16 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.264 | 1.036 | -0.061 | 21.6% | 1.357 | 1.204 | 1.266 |
| B1 média por tamanho do prefixo | 1.165 | 0.910 | -0.051 | 24.4% | 1.360 | 1.272 | 0.917 |
| B2 média por última atividade | 1.147 | 0.891 | -0.068 | 26.4% | 1.359 | 1.238 | 0.904 |
| B3 sistema de transição (3 últimas) | 1.195 | 0.857 | -0.063 | 31.4% | 1.426 | 1.346 | 0.876 |
| B4 sistema de transição + valor do caso | 1.166 | 0.779 | -0.086 | 34.0% | 1.372 | 1.318 | 0.863 |

## N30->sint_proprio/amostra800

800 casos, 9216 prefixos; tempo restante real: média 1.73 d, mediana 1.16 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.273 | 1.029 | -0.063 | 21.8% | 1.379 | 1.213 | 1.267 |
| B1 média por tamanho do prefixo | 1.178 | 0.910 | -0.052 | 23.9% | 1.385 | 1.285 | 0.921 |
| B2 média por última atividade | 1.157 | 0.885 | -0.069 | 26.3% | 1.383 | 1.250 | 0.902 |
| B3 sistema de transição (3 últimas) | 1.203 | 0.849 | -0.065 | 31.6% | 1.448 | 1.357 | 0.870 |
| B4 sistema de transição + valor do caso | 1.169 | 0.764 | -0.090 | 34.5% | 1.388 | 1.318 | 0.860 |
| **LSTM psp3** (3 sementes) | 1.410 ± 0.010 | — | — | — | — | — | — |

## N30->sint_limpo/fold3_completo

1000 casos, 17456 prefixos; tempo restante real: média 1.56 d, mediana 1.05 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.301 | 1.255 | +0.112 | 17.9% | 1.304 | 1.196 | 1.410 |
| B1 média por tamanho do prefixo | 1.090 | 0.739 | -0.210 | 29.9% | 1.339 | 1.265 | 0.707 |
| B2 média por última atividade | 1.137 | 0.942 | +0.114 | 19.2% | 1.326 | 1.248 | 0.870 |
| B3 sistema de transição (3 últimas) | 1.107 | 0.883 | +0.070 | 32.2% | 1.351 | 1.281 | 0.729 |
| B4 sistema de transição + valor do caso | 1.054 | 0.704 | +0.070 | 35.8% | 1.275 | 1.229 | 0.694 |

## N30->sint_limpo/amostra800

800 casos, 13996 prefixos; tempo restante real: média 1.55 d, mediana 1.05 d

| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1.303 | 1.237 | +0.120 | 18.2% | 1.309 | 1.197 | 1.410 |
| B1 média por tamanho do prefixo | 1.089 | 0.728 | -0.204 | 30.3% | 1.350 | 1.261 | 0.699 |
| B2 média por última atividade | 1.139 | 0.940 | +0.122 | 19.4% | 1.337 | 1.253 | 0.863 |
| B3 sistema de transição (3 últimas) | 1.111 | 0.880 | +0.077 | 32.5% | 1.362 | 1.292 | 0.720 |
| B4 sistema de transição + valor do caso | 1.051 | 0.691 | +0.076 | 36.1% | 1.276 | 1.227 | 0.687 |
| **LSTM psp3** (3 sementes) | 1.235 ± 0.011 | — | — | — | — | — | — |
