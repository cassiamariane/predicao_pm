# Experimentos com logs ruidosos (N10 e N30)

Complementa [execução e resultados do log limpo](01a_lstm_original_limpo_execucao.md). O procedimento é o mesmo do log limpo: mesmo código do algoritmo, mesmos hiperparâmetros, mesmo ambiente (WSL, `psp27`), treino e teste ambos ruidosos (folds 1+2 treino, fold 3 = CASE_02001–03000 teste).

## ⚠️ Tratamentos adicionais (não existem no experimento limpo)

O algoritmo original não aceita valores nulos nem tempo decrescente. Por isso o log ruidoso passou por **dois tratamentos extras**, feitos em `scripts/psp_preparar_log_ruido.py`:

| ID | Tratamento | Motivo | N10 | N30 |
|---|---|---|---|---|
| **T1** | Remoção de eventos com `Activity` ou `End_Timestamp` ausentes (decisão do usuário) | `NaN` quebra o one-hot e o cálculo de tempo | 58.360 → 52.524 eventos | → 40.852 eventos |
| **T2** | Ordenação estável por (CaseID, End_Timestamp) | o ruído "End atrasado" faz o tempo decrescer entre eventos consecutivos, o que dá intervalos negativos | 1.806 eventos reordenados | 3.784 eventos reordenados |

**T2 foi decisão minha, não do usuário.** Alternativa: manter a ordem original do arquivo (exigiria rodar de novo). T2 altera a sequência de atividades e isso influencia os resultados. Os 3.000 casos foram mantidos nos dois níveis (mínimo de 9 eventos por caso no N10 e 4 no N30).

Mudanças no código do algoritmo: somente a linha `eventlog = ...` nos 4 scripts e o caminho do modelo `.h5` nos 2 scripts de avaliação, em cópias em `experimentos/02_ruido/<N>/code/`. Execução por `experimentos/02_ruido/rodar_experimento.sh`.

## Resultados

| Métrica | Limpo | N10 | N30 |
|---|---|---|---|
| Predições (fold de teste) | 17.456 | 15.532 | 11.522 |
| Épocas treinadas / melhor época | 57 / 15 | 62 / 20 | 65 / 23 |
| Acurácia da próxima atividade | 0,816 | 0,595 | 0,309 |
| MAE do tempo da próxima atividade | 8.446 s (2,35 h) | 10.875 s (3,02 h) | 15.631 s (4,34 h) |
| DLS (sufixo) | 0,691 | 0,543 | 0,338 |
| Acurácia do 1º símbolo do sufixo | 0,822 | 0,603 | 0,317 |
| MAE do tempo restante (script original, com `divisor3`) | 5,39 d | 2,78 d | 1,35 d |

Observação: o tempo restante diminui com o ruído porque os casos ficam mais curtos (eventos removidos), então não é uma melhora do modelo. As predições com `divisor3` têm a mesma distorção do limpo (ver doc de execução).

Acurácia por tamanho de prefixo (N10): 2→0,76; 3→0,65; 4→0,52; 5→0,45; 6→0,51; 7→0,53; 8→0,55; 9→0,60. N30: 2→0,41; 3→0,32; 4→0,25; 5→0,24; 6→0,27; 7→0,27; 8→0,31; 9→0,32.

## Por que a acurácia caiu: decomposição do ruído

Primeiro, o LSTM não ficou muito abaixo do que a sequência permite. Baselines de Markov (treino = casos 1–2000, teste = 2001–3000, prefixos 2..n−1, o mesmo protocolo do algoritmo) ficam próximos do LSTM em cada nível; o LSTM é um pouco melhor nos logs ruidosos (3 a 4 pontos):

| Log | Markov ordem 1 | ordem 2 | ordem 3 | LSTM |
|---|---|---|---|---|
| Limpo | 0,648 | 0,755 | 0,801 | 0,816 |
| N10 | 0,494 | 0,552 | 0,550 | 0,595 |
| N30 | 0,278 | 0,279 | 0,241 | 0,309 |

Depois, o script (`scripts/psp_ablacao_ruido.py`) isola cada componente do ruído, aplicando só aquele componente sobre os rótulos verdadeiros (`Activity_True`). Melhor ordem de Markov:

| Variante | N10 | N30 |
|---|---|---|
| Limpo | 0,801 | 0,801 |
| Só troca de rótulos (5 % / 15 % dos eventos) | 0,710 | 0,593 |
| Só remoção de eventos ausentes, T1 (10 % / 30 %) | 0,702 | 0,530 |
| Só End atrasado + reordenação, T2 (4,9 % / 14,6 % dos eventos atrasados) | 0,736 | 0,634 |
| **Completo (o que o LSTM viu)** | **0,552** | **0,279** |

Leitura:
- Cada componente sozinho custa de 6 a 10 pontos no N10 e de 17 a 28 pontos no N30. Os efeitos se acumulam: no N10 a soma das perdas isoladas (≈ 9+10+6 = 25) é igual à perda total (25 pontos). No N30 a perda total (52 pontos) é menor que a soma das isoladas (21+28+17 = 66), com saturação.
- A remoção T1 retira também o evento do contexto: o modelo passa a ver uma transição "pulada" (por exemplo A→C sem B), que não existe no processo.
- **A ordenação T2 custa 6 pontos no N10 e 17 no N30, e é um efeito criado pelo meu tratamento.** O ruído de tempo só atrasa o End; as atividades continuam as mesmas. Sem T2, a sequência de atividades ficaria intacta e o único problema seria o tempo decrescente. Com T2, o atraso vira troca de ordem entre atividades. Ou seja, parte da queda de acurácia é consequência da escolha T2, não do ruído em si. Para medir o efeito real, seria preciso rodar o LSTM com a ordem original do arquivo; as features de tempo teriam intervalos negativos, o que o algoritmo original nunca viu. Não fiz isso.
- O teto de acurácia também cai: o alvo de teste é ruidoso (5 % / 15 % dos rótulos trocados), então nenhum modelo acerta esses eventos.

O que não foi testado: o efeito de cada componente **sobre o LSTM** (só sobre o Markov, que não usa tempo). O tempo (MAE) também não foi decomposto.

## Ressalvas

- Uma única execução por cenário, sem semente fixa (como no original); há variação entre execuções.
- O teste também é ruidoso, então a acurácia mede a previsão do log observado, não do processo real.
- Resultados em `experimentos/02_ruido/<N>/code/output_files/results/`; métricas por `python -I scripts/psp_metricas.py N10|N30`. O `accuracy_next_event.txt` gerado pelo script original continua inválido (bug de colunas do upstream).
- As tabelas de Markov são reproduzíveis com `python -I scripts/psp_ablacao_ruido.py`. A decomposição vale para o Markov, não foi refeita com o LSTM.
