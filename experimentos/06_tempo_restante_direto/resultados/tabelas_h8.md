# Experimento 06 (H8): tempo restante direto × soma do sufixo

Média ± desvio-padrão entre sementes. Teste = casos 2001..3000, prefixos k = 2..n-1. Baselines do experimento 05 no mesmo conjunto (fold completo).

## Treino N00, variante "direto", teste sint_proprio (N00) — 3 semente(s)

| Previsor | MAE (d) | Mediana do erro (d) | Viés (d) | % em ±0,5 d | MAE início | MAE meio | MAE fim | Acurácia próx. ativ. |
|---|---|---|---|---|---|---|---|---|
| **LSTM direto [H8]** | 0.883 ± 0.008 | 0.294 ± 0.024 | -0.549 ± 0.067 | 55.5% ± 1.0 pt | 1.189 ± 0.026 | 1.082 ± 0.028 | 0.430 ± 0.008 | 82.7% ± 0.5 pt |
| LSTM soma do sufixo | 1.007 ± 0.026 | 0.413 ± 0.013 | -0.842 ± 0.074 | 51.8% ± 0.5 pt | 1.398 ± 0.050 | 1.251 ± 0.031 | 0.439 ± 0.002 | 82.7% ± 0.5 pt |
| B0 média global | 1.262 | 1.263 | -0.028 | 25.0% | 1.311 | 1.186 | 1.302 | — |
| B3 sistema de transição (3 últimas) | 1.054 | 0.834 | -0.035 | 32.6% | 1.317 | 1.249 | 0.639 | — |
| B4 sistema de transição + valor do caso | 0.987 | 0.574 | -0.048 | 40.6% | 1.236 | 1.163 | 0.603 | — |
| B0 mediana global | 1.157 | 0.942 | -0.493 | 32.3% | 1.385 | 1.180 | 0.951 | — |
| B3 sistema de transição (3 últimas), mediana | 0.962 | 0.594 | -0.539 | 47.0% | 1.297 | 1.198 | 0.447 | — |
| B4 sistema de transição + valor do caso, mediana | 0.892 | 0.588 | -0.465 | 49.1% | 1.197 | 1.109 | 0.422 | — |

## Treino N00, variante "valor", teste sint_proprio (N00) — 3 semente(s)

| Previsor | MAE (d) | Mediana do erro (d) | Viés (d) | % em ±0,5 d | MAE início | MAE meio | MAE fim | Acurácia próx. ativ. |
|---|---|---|---|---|---|---|---|---|
| **LSTM direto [H8]** | 0.853 ± 0.021 | 0.399 ± 0.025 | -0.446 ± 0.080 | 53.0% ± 0.9 pt | 1.131 ± 0.023 | 1.055 ± 0.028 | 0.421 ± 0.014 | 83.5% ± 0.4 pt |
| LSTM soma do sufixo | 1.003 ± 0.061 | 0.429 ± 0.006 | -0.810 ± 0.173 | 53.9% ± 0.6 pt | 1.394 ± 0.103 | 1.251 ± 0.079 | 0.432 ± 0.009 | 83.5% ± 0.4 pt |
| B0 média global | 1.262 | 1.263 | -0.028 | 25.0% | 1.311 | 1.186 | 1.302 | — |
| B3 sistema de transição (3 últimas) | 1.054 | 0.834 | -0.035 | 32.6% | 1.317 | 1.249 | 0.639 | — |
| B4 sistema de transição + valor do caso | 0.987 | 0.574 | -0.048 | 40.6% | 1.236 | 1.163 | 0.603 | — |
| B0 mediana global | 1.157 | 0.942 | -0.493 | 32.3% | 1.385 | 1.180 | 0.951 | — |
| B3 sistema de transição (3 últimas), mediana | 0.962 | 0.594 | -0.539 | 47.0% | 1.297 | 1.198 | 0.447 | — |
| B4 sistema de transição + valor do caso, mediana | 0.892 | 0.588 | -0.465 | 49.1% | 1.197 | 1.109 | 0.422 | — |

## Treino N30, variante "direto", teste sint_limpo (N00) — 3 semente(s)

| Previsor | MAE (d) | Mediana do erro (d) | Viés (d) | % em ±0,5 d | MAE início | MAE meio | MAE fim | Acurácia próx. ativ. |
|---|---|---|---|---|---|---|---|---|
| **LSTM direto [H8]** | 0.947 ± 0.005 | 0.491 ± 0.023 | -0.472 ± 0.054 | 50.5% ± 1.3 pt | 1.236 ± 0.002 | 1.180 ± 0.019 | 0.472 ± 0.012 | 65.9% ± 0.7 pt |
| LSTM soma do sufixo | 1.223 ± 0.036 | 0.597 ± 0.037 | -1.176 ± 0.046 | 43.7% ± 3.0 pt | 1.739 ± 0.061 | 1.542 ± 0.044 | 0.478 ± 0.009 | 65.9% ± 0.7 pt |
| B0 média global | 1.301 | 1.255 | +0.112 | 17.9% | 1.304 | 1.196 | 1.410 | — |
| B3 sistema de transição (3 últimas) | 1.107 | 0.883 | +0.070 | 32.2% | 1.351 | 1.281 | 0.729 | — |
| B4 sistema de transição + valor do caso | 1.054 | 0.704 | +0.070 | 35.8% | 1.275 | 1.229 | 0.694 | — |
| B0 mediana global | 1.173 | 0.980 | -0.359 | 31.4% | 1.337 | 1.167 | 1.048 | — |
| B3 sistema de transição (3 últimas), mediana | 0.998 | 0.623 | -0.298 | 40.0% | 1.304 | 1.227 | 0.514 | — |
| B4 sistema de transição + valor do caso, mediana | 0.958 | 0.539 | -0.252 | 47.4% | 1.243 | 1.178 | 0.500 | — |

## Treino N30, variante "direto", teste sint_proprio (N30) — 3 semente(s)

| Previsor | MAE (d) | Mediana do erro (d) | Viés (d) | % em ±0,5 d | MAE início | MAE meio | MAE fim | Acurácia próx. ativ. |
|---|---|---|---|---|---|---|---|---|
| **LSTM direto [H8]** | 1.011 ± 0.009 | 0.552 ± 0.018 | -0.526 ± 0.075 | 46.8% ± 1.1 pt | 1.274 ± 0.008 | 1.195 ± 0.026 | 0.635 ± 0.007 | 31.2% ± 0.3 pt |
| LSTM soma do sufixo | 1.401 ± 0.032 | 0.781 ± 0.037 | -1.372 ± 0.039 | 35.9% ± 1.9 pt | 1.926 ± 0.057 | 1.710 ± 0.038 | 0.711 ± 0.010 | 31.2% ± 0.3 pt |
| B0 média global | 1.264 | 1.036 | -0.061 | 21.6% | 1.357 | 1.204 | 1.266 | — |
| B3 sistema de transição (3 últimas) | 1.195 | 0.857 | -0.063 | 31.4% | 1.426 | 1.346 | 0.876 | — |
| B4 sistema de transição + valor do caso | 1.166 | 0.779 | -0.086 | 34.0% | 1.372 | 1.318 | 0.863 | — |
| B0 mediana global | 1.193 | 0.863 | -0.532 | 32.4% | 1.479 | 1.240 | 0.948 | — |
| B3 sistema de transição (3 últimas), mediana | 1.147 | 0.677 | -0.359 | 39.0% | 1.428 | 1.330 | 0.758 | — |
| B4 sistema de transição + valor do caso, mediana | 1.130 | 0.658 | -0.325 | 40.9% | 1.378 | 1.311 | 0.765 | — |

