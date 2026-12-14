# Experimento 03 — LSTM com o valor do caso (tentativa interrompida)

> Pasta: [experimentos/03_valor_do_caso/](../../experimentos/03_valor_do_caso/). Hipótese relacionada: **H6** em [HIPOTESES.md](../HIPOTESES.md).
> **Situação: não concluído.** O código foi preparado e testado, mas o treino completo não foi executado. Este documento registra a tentativa.

## 1. Motivação

No diagnóstico de 17/11 (experimento 01 e [02_ruido.md](02_ruido.md)), o **valor do caso** (`Case_Value`: Alto/Baixo) foi o único atributo que melhorou o Markov: cerca de +2 pontos (81,1% → 83,0%). No gerador ele muda as probabilidades de três sorteios (W, M e R). O algoritmo original (Tax et al., 2017) não recebe esse atributo. Por isso a apresentação de 17/11 o colocou como "próximo passo: melhoria 1".

## 2. O que foi feito

| Item | Detalhe |
|---|---|
| Log | [psp_preparar_log_valor.py](../../scripts/psp_preparar_log_valor.py) gera `data/log_S3_calendario_valor.csv`: as mesmas 3 colunas do log do experimento 01 (mesmo mapeamento A..Z → 1..26, mesma ordem) mais `CaseValue` (Baixo = 0, Alto = 1). O script confere que o valor é constante dentro do caso |
| Código | Cópias de `train.py` e dos dois `evaluate_*.py` do experimento 01 com **uma** mudança: o valor do caso entra como **feature extra em cada passo** da entrada (`num_features = len(chars) + 6`, antes `+ 5`). Arquitetura e hiperparâmetros inalterados. Os pontos alterados estão marcados com `MELHORIA` no código |
| Execução | [rodar_melhoria.sh](../../experimentos/03_valor_do_caso/rodar_melhoria.sh): o mesmo procedimento do experimento 01 (treino → escolhe o último `.h5` salvo → avaliações), no ambiente `psp27` (WSL, Python 2.7) |

## 3. O que aconteceu

- 17/11: teste de fumaça bem-sucedido (o log é lido, o vetor de entrada passa a ter 32 features e o treino roda).
- O treino completo foi iniciado e **interrompido na época 2**, a pedido. Ficaram só o modelo da época 1 (`model_01-1.39.h5`, `val_loss` 1,385) e o [train_log.txt](../../experimentos/03_valor_do_caso/code/output_files/train_log.txt). A pasta `results/` ficou vazia e **não há números para comparar**.
- Depois disso o projeto mudou de rumo: a reimplementação em PyTorch ([04_transferencia_bpi.md](04_transferencia_bpi.md)) e o foco no tempo restante ([05a](05a_tempo_restante_baselines.md), [05b](05b_tempo_restante_culpa_do_log.md)).

## 4. O que se sabe sobre o valor do caso sem este experimento

| Previsor | Sem valor do caso | Com valor do caso |
|---|---|---|
| Markov, próxima atividade (17/11) | 81,1% | 83,0% |
| Sistema de transição, tempo restante, N00 ([05a](05a_tempo_restante_baselines.md)) | 1,055 d | 0,979 d |

O efeito do atributo **no LSTM** continua sem medida.

## 5. Cuidado para quem retomar

- O script de sufixo desta cópia tem o mesmo **erro de escala** do original (`divisor3`, ver H1 e [01a §5.4](01a_lstm_original_limpo_execucao.md)). O tempo restante que ele reportar estará inflado.
- O caminho natural para retomar é a reimplementação psp3 ([04](04_transferencia_bpi.md)), que já tem a escala corrigida, 3 sementes e avaliação por prefixo, e não exige Python 2.7.
