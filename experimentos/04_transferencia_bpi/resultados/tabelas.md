### Tabela A - Proxima atividade: treino sintetico -> teste real (BPI 2017, 443.797 prefixos)

| Treino | acc (2..n-1) | acc com fim | top-3 | DLS sufixo | 1o simb. sufixo | controle aleatorio | Markov melhor ordem (estrutural) |
|---|---|---|---|---|---|---|---|
| N00 | 0.176 ± 0.014 (n=3) | 0.209 ± 0.013 (n=3) | 0.411 ± 0.002 (n=3) | 0.169 ± 0.002 (n=3) | 0.181 ± 0.014 (n=3) | 0.037 ± 0.004 (n=3) | 0.225 |
| N10 | 0.183 ± 0.017 (n=3) | 0.207 ± 0.017 (n=3) | 0.351 ± 0.006 (n=3) | 0.156 ± 0.002 (n=3) | 0.180 ± 0.018 (n=3) | 0.035 ± 0.002 (n=3) | 0.240 |
| N30 | 0.168 ± 0.031 (n=3) | 0.209 ± 0.036 (n=3) | 0.301 ± 0.028 (n=3) | 0.132 ± 0.005 (n=3) | 0.166 ± 0.030 (n=3) | 0.027 ± 0.003 (n=3) | 0.225 |
| N00 (tempo linear, original) | 0.141 (n=1) | 0.163 (n=1) | 0.398 (n=1) | 0.168 (n=1) | 0.148 (n=1) | 0.037 (n=1) | 0.225 |

### Tabela B - Tempo ate o proximo evento no real

| Treino | MAE (h) | MAE constante=mediana real (h) | MAE log10(1+s) | Spearman | mediana prevista (s) | mediana real (s) |
|---|---|---|---|---|---|---|
| N00_log | 40.1 ± 0.0 (n=3) | 40.1 ± 0.0 (n=3) | 2.039 ± 0.047 (n=3) | 0.115 ± 0.022 (n=3) | 871 ± 202 (n=3) | 36.6 |
| N10_log | 40.1 ± 0.0 (n=3) | 40.1 ± 0.0 (n=3) | 2.082 ± 0.030 (n=3) | 0.059 ± 0.062 (n=3) | 1111 ± 265 (n=3) | 36.6 |
| N30_log | 40.2 ± 0.0 (n=3) | 40.1 ± 0.0 (n=3) | 2.154 ± 0.017 (n=3) | 0.107 ± 0.035 (n=3) | 1628 ± 19 (n=3) | 36.6 |
| N00_linear | 40.1 (n=1) | 40.1 (n=1) | 2.212 (n=1) | 0.010 (n=1) | 733 (n=1) | 36.6 |

### Tabela C - Dentro do dominio sintetico (fold3 = casos 2001-3000) - valida o porte

| Treino | teste | acc (2..n-1) | acc com fim | DLS | MAE tempo (h) | Spearman |
|---|---|---|---|---|---|---|
| N00_log | sint_proprio | 0.823 ± 0.003 (n=3) | 0.829 ± 0.002 (n=3) | 0.695 ± 0.002 (n=3) | 2.31 ± 0.04 (n=3) | 0.743 ± 0.017 (n=3) |
| N10_log | sint_proprio | 0.599 ± 0.002 (n=3) | 0.615 ± 0.002 (n=3) | 0.548 ± 0.001 (n=3) | 2.98 ± 0.02 (n=3) | 0.589 ± 0.009 (n=3) |
| N10_log | sint_limpo | 0.792 ± 0.003 (n=3) | 0.802 ± 0.004 (n=3) | 0.685 ± 0.002 (n=3) | 2.35 ± 0.02 (n=3) | 0.705 ± 0.006 (n=3) |
| N30_log | sint_proprio | 0.316 ± 0.004 (n=3) | 0.348 ± 0.004 (n=3) | 0.337 ± 0.002 (n=3) | 4.33 ± 0.02 (n=3) | 0.360 ± 0.025 (n=3) |
| N30_log | sint_limpo | 0.660 ± 0.007 (n=3) | 0.678 ± 0.007 (n=3) | 0.648 ± 0.001 (n=3) | 2.74 ± 0.07 (n=3) | 0.456 ± 0.053 (n=3) |
| N00_linear | sint_proprio | 0.817 (n=1) | 0.826 (n=1) | 0.685 (n=1) | 2.27 (n=1) | 0.668 (n=1) |

### Tabela D - Referencia: treino no proprio BPI (6.000 casos) -> ultimo 1/3 do BPI

acc (2..n-1) 0.799 | acc com fim 0.803 | top-3 0.974 | DLS 0.547 | MAE tempo 28.4 h (constante: 39.5 h) | Spearman 0.945 | MAE log10 0.399 | majoritaria 0.104

Markov (so atividade): {"REAL_ref": {"markov1": 0.744, "markov2": 0.765, "markov3": 0.769, "markov4": 0.788}, "REAL_majoritaria_teste": 0.10356146276986342}
