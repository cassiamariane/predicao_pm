# Tempo restante — parte 1: o que é uma previsão "boa"? (baselines)

> Continuação de [execução e resultados](01a_lstm_original_limpo_execucao.md), [experimentos com ruído](02_ruido.md) e [transferência sintético → real](04_transferencia_bpi.md).
> Código em [experimentos/05_tempo_restante/codigo/](../../experimentos/05_tempo_restante/codigo/), resultados em [experimentos/05_tempo_restante/resultados/](../../experimentos/05_tempo_restante/resultados/). Nenhum código anterior foi alterado.

## 1. Motivação

O tema do projeto é a **predição do tempo restante do caso**. Até aqui o tempo foi tratado como efeito colateral da previsão de atividade:

| Etapa | O que havia sobre tempo restante |
|---|---|
| 17/11 (Keras original) | 5,39 d no script original, inflado por erro de escala (`divisor3`); 1,02 d no diagnóstico com a escala corrigida |
| 02/12 (psp3) | Escala corrigida ([M10]); 0,98 d no N00, 1 número por semente, amostra de 800 casos |

Faltava uma **régua**. Sem ela não dá para dizer se errar "1 dia" é bom ou ruim. Esta parte cria essa régua: previsores simples (baselines), aprendidos só no treino e avaliados no mesmo protocolo do LSTM.

## 2. Critério de "previsão boa" adotado (declarado antes das melhorias)

Uma previsão de tempo restante será considerada **boa** se, no mesmo conjunto de teste:

1. **vencer a melhor baseline simples**. Vencer o "chute da média" (B0) é o mínimo, não é mérito;
2. tiver **viés próximo de zero**. Subestimar sistematicamente é pior para o negócio, porque vira prazo prometido e não cumprido;
3. tiver mais previsões **dentro da tolerância de ±0,5 dia**. A métrica é intuitiva; o valor de 0,5 d é escolha nossa, cerca de 1/3 do tempo restante médio;
4. for útil **no início e no meio do caso** (MAE por fase), e não só perto do fim, quando a previsão vale pouco.

Fica para a parte 3: o **teto** (quanto erra até um previsor perfeito, por causa da aleatoriedade do simulador).

## 3. Protocolo (idêntico ao do psp3)

| Item | Valor |
|---|---|
| Logs | `experimentos/04_transferencia_bpi/data/sint_{N00,N10,N30}.csv` (os mesmos do treino do LSTM; N10/N30 já com T1/T2) |
| Treino | casos 1–2000 |
| Teste | casos 2001–3000 (fold3). Para os treinos N10/N30 também no N00 (`sint_limpo`), como no psp3 |
| Prefixos | k = 2…n−1 (como `prever_sufixo` do psp3 e o script original) |
| Alvo | tempo restante = instante do último evento do caso − instante do evento k |
| Amostra de comparação com o LSTM | 800 casos sorteados por `np.random.default_rng(7)`, a mesma do `avaliar.py`. **Conferido:** o nº de prefixos da amostra é igual ao gravado nos JSONs do LSTM (ex.: 13.996 no N00) |

## 4. Baselines

Todas preveem a **média** do tempo restante de um grupo de prefixos do treino. Quando o grupo não existe no treino, recuam para o grupo mais simples.

| ID | Previsor | Ideia |
|---|---|---|
| B0 | média global | Ignora o caso: sempre o mesmo número |
| B1 | média por tamanho do prefixo | "Casos com 5 eventos costumam ter X dias pela frente" |
| B2 | média por última atividade | "Depois de F costumam faltar X dias" |
| B3 | sistema de transição anotado, últimas 3 atividades (van der Aalst et al., 2011) | É o "Markov do tempo"; recua para B2 e depois B0 |
| B4 | B3 + valor do caso (Alto/Baixo) | Recua para B3. O LSTM **não** recebe esse atributo, então B4 tem informação a mais |

O valor do caso vem de `dados/log_S3_calendario_limpo.csv` (`Case_Value`, constante no caso; o script verifica). O ruído do `ruido.py` não altera esse atributo, por isso o mesmo valor serve para N10 e N30.

## 5. Resultados

Tabelas completas em [tabelas_baselines.md](../../experimentos/05_tempo_restante/resultados/tabelas_baselines.md); números brutos em [baselines_tempo.json](../../experimentos/05_tempo_restante/resultados/baselines_tempo.json) e [diagnostico_lstm_keras.json](../../experimentos/05_tempo_restante/resultados/diagnostico_lstm_keras.json).

Escala: no teste do N00 o caso dura em média 2,87 d, e o tempo restante real tem média de **1,56 d** e mediana de 1,05 d.

### 5.1 LSTM contra baselines: MAE do tempo restante (dias), amostra de 800 casos

| Treino → teste | B0 chute | B2 última ativ. | B3 transição | **B4 transição + valor** | **LSTM psp3 (3 sementes)** |
|---|---|---|---|---|---|
| N00 → N00 | 1,262 | 1,053 | 1,055 | **0,979** | **0,980 ± 0,012** |
| N10 → N10 | 1,263 | **1,097** | 1,112 | **1,053** | 1,150 ± 0,007 |
| N30 → N30 | **1,273** | 1,157 | 1,203 | 1,169 | **1,410 ± 0,010** |
| N10 → N00 (limpo) | 1,285 | 1,093 | 1,081 | **1,005** | 1,038 ± 0,008 |
| N30 → N00 (limpo) | 1,303 | 1,139 | 1,111 | **1,051** | 1,235 ± 0,011 |

### 5.2 Viés e fases: só para o LSTM antigo (Keras, 17/11, escala corrigida), N00, 17.456 prefixos

| Previsor | MAE (d) | Erro abs. mediano | Viés | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|---|---|
| B0 média global | 1,262 | 1,263 | −0,03 | 25,0% | 1,311 | 1,186 | 1,302 |
| B3 transição | 1,054 | 0,834 | −0,04 | 32,6% | 1,317 | 1,249 | 0,639 |
| B4 transição + valor | 0,987 | 0,574 | −0,05 | 40,6% | **1,236** | **1,163** | 0,603 |
| LSTM Keras (escala corrigida) | 1,023 | **0,401** | **−0,89** | **50,8%** | 1,419 | 1,278 | **0,441** |

## 6. Leitura

1. **No log limpo, o LSTM empata com um sistema de transição que conhece o valor do caso (0,980 × 0,979)**, e só é cerca de 7% melhor que o mesmo sistema sem o valor (1,055). É o mesmo padrão da previsão de atividade: o LSTM entrega quase o mesmo que uma tabela.
2. **Com ruído, o LSTM fica pior que tabelas simples.** No N30 fica **pior que chutar sempre a média** (1,410 × 1,273). As baselines quase não sentem o ruído (1,26 → 1,27 no B0); o LSTM sente muito (0,98 → 1,41). Uma hipótese, não testada: o tempo restante do LSTM é a **soma passo a passo** dos tempos do sufixo previsto, e quando a sequência prevista erra mais, a soma erra junto.
3. **Treinar no ruidoso e testar no limpo** melhora o LSTM (N30: 1,41 → 1,24), mas ele ainda fica atrás de B2, B3 e B4. Parte do erro vem do **teste** ruidoso, como já se viu na acurácia (doc de transferência, 6.5).
4. **O LSTM tem um viés forte:** subestima o tempo restante em quase 0,9 dia em média, enquanto as baselines têm viés perto de zero. Por isso o "erro mediano" e o "% dentro de ±0,5 d" do LSTM parecem melhores: ele acerta bem quando falta pouco (fim do caso, 0,44 d) e erra muito quando falta muito.
5. **No início e no meio do caso, ninguém vai muito além do chute** (1,24–1,42 d contra 1,31 d do B0). O LSTM é o pior nessas fases. Isso sugere que boa parte do tempo restante no começo do caso é **aleatória** (sorteios, filas, expediente), o que motiva medir o teto (parte 3).
6. **Pelo critério da seção 2, o LSTM atual não é "bom" em nenhum log:** não vence B4 (no N00 empata), tem viés grande e é o pior no início e no meio.

## 7. Decisões, tentativas e limitações

| Item | Decisão / limitação |
|---|---|
| Média, não mediana | As baselines usam a média do grupo, que é o clássico do sistema de transição anotado. A mediana minimizaria o MAE e daria baselines um pouco mais fortes; fica como variação possível |
| Tolerância de ±0,5 d | Arbitrária (cerca de 1/3 do tempo restante médio). Declarada antes de avaliar melhorias |
| B4 tem informação privilegiada | O LSTM não recebe o valor do caso. A comparação justa "mesma informação" é LSTM × B3; B4 mostra quanto esse atributo vale |
| Viés e fases do LSTM psp3 | Não calculados: os JSONs só guardam o MAE médio, e reavaliar exige PyTorch, que não está instalado nesta máquina. O diagnóstico usa o LSTM Keras de 17/11, cujo MAE (1,02 d) é próximo do psp3 (0,98 d) |
| Correção de escala do Keras | As previsões gravadas foram multiplicadas por `divisor/divisor3` (12.506/126.805). É o mesmo diagnóstico do doc de execução (seção 5.4), não uma nova execução do modelo |
| Fases | Terços de k/n (fração do caso percorrida). Usa n, o tamanho final do caso, que não se conhece em produção; serve só para análise |
| Amostra de 800 | Usada para comparar com os JSONs do LSTM. No fold completo (1.000 casos) as baselines variam menos de 0,01 d |

## 8. Como reproduzir

Ambiente: Python 3.14 com `numpy` e `pandas` num ambiente virtual fora do repositório (`mineracao-de-processos/.venv`). Não precisa de PyTorch.

```bash
# uma vez
python -m venv ../.venv && ../.venv/Scripts/python.exe -m pip install numpy pandas
# a partir da raiz do repositório PM (~10 s cada)
../.venv/Scripts/python.exe experimentos/05_tempo_restante/codigo/baselines_tempo.py
../.venv/Scripts/python.exe experimentos/05_tempo_restante/codigo/diagnostico_lstm_keras.py
```

| Arquivo | Função |
|---|---|
| [baselines_tempo.py](../../experimentos/05_tempo_restante/codigo/baselines_tempo.py) | B0–B4 nos 3 logs, fold completo e amostra de 800, lado a lado com o LSTM psp3 (lido dos JSONs) |
| [diagnostico_lstm_keras.py](../../experimentos/05_tempo_restante/codigo/diagnostico_lstm_keras.py) | Viés e MAE por fase do LSTM Keras de 17/11 contra as baselines; confere que prefixos e tempos reais batem com o protocolo |

## 9. Próximos passos

1. **Teto (parte 3):** re-simular o restante de casos em andamento com o `gerador_bizagi.py` para medir o erro irredutível.
2. **Reavaliar o LSTM psp3 por prefixo** (viés e fases, 3 sementes): requer instalar PyTorch.
3. **Melhorias candidatas**, comparadas com esta régua: previsão direta do tempo restante (em vez de somar o sufixo), o valor do caso como entrada e uma feature de calendário (tempo até o próximo horário de expediente).

## Referência

van der Aalst, W. M. P.; Schonenberg, M. H.; Song, M. Time prediction based on process mining. *Information Systems*, 36(2), 450–475, 2011.
