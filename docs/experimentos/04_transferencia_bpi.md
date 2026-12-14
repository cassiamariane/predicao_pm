# ProcessSequencePrediction — Treino no log sintético (com anomalias), teste no BPI Challenge 2017

> Continuação de [execução e resultados](01a_lstm_original_limpo_execucao.md), [interpretação do log sintético](01b_lstm_original_limpo_interpretacao.md) e [experimentos com ruído](02_ruido.md).
> Código novo em [experimentos/04_transferencia_bpi/codigo/](../../experimentos/04_transferencia_bpi/codigo/). O código original em [experimentos/01_lstm_original_limpo/](../../experimentos/01_lstm_original_limpo/) **não foi alterado**: a versão melhorada ("psp3") é uma reimplementação separada.

## 1. O que foi feito

Treinou-se o LSTM multi-tarefa do artigo (Tax et al., 2017) **somente com logs sintéticos** (limpo N00, 10 % de anomalias N10, 30 % de anomalias N30) e testou-se **no log real BPI Challenge 2017**, nunca visto no treino. Para isso o algoritmo foi portado e recebeu as modificações M1–M13 (seção 3). As que estão no código são rotuladas `[M#]` nos comentários. **Resultados na seção 6.**

## 2. Aviso central: o vocabulário de atividades não é o mesmo

O log sintético tem 26 atividades abstratas (A–Z do diagrama Bizagi). O BPI 2017 tem atividades nomeadas (`A_Create Application`, `O_Sent (mail and online)`…). O modelo recebe a atividade como *one-hot*, então **só há transferência se cada atividade real for associada a um id sintético**. Não existe correspondência semântica entre os dois processos.

**[M12] Alinhamento adotado (decisão minha, declarada, não validada semanticamente):** ordenar as atividades de cada log pela **posição relativa média** no caso (índice / (n−1)) e associar por posto, esticando as 24 reais sobre as 26 sintéticas (`sintético = posto_sint[round(i·25/23)]`). Isso alinha *fase do processo* (início, meio, fim), não significado. Tabela completa em [mapeamento_atividades.csv](../../experimentos/04_transferencia_bpi/data/mapeamento_atividades.csv). Exemplos: `A_Create Application → A`, `A_Submitted → B`, `A_Concept → C`, `O_Created → G`, `A_Pending → S`.

Como a escolha é arbitrária, todo teste no real tem um **controle**: 20 mapeamentos aleatórios (cada atividade real recebe um id sintético distinto sorteado). Só se pode dizer que o alinhamento estrutural "ajuda" se ele superar esse controle.

## 3. Modificações em relação ao algoritmo original

Legenda de tipo: **Obrig.** = sem isso não roda/ não é válido no log real · **Melhoria** = pedida/sugerida · **Orçamento** = limite de CPU.

| ID | Original | psp3 | Tipo | Motivo |
|---|---|---|---|---|
| M1 | Python 2.7, Keras 2.1.6, TF 1.6 | Python 3.13, PyTorch 2.13 (CPU). Mesma arquitetura: LSTM(100) compartilhada → BN → 2×LSTM(100) especializadas → BN → Dense; dropout 0,2 de entrada com máscara fixa no tempo; inicialização Glorot/ortogonal; Nadam lr 0,002, clip por valor 3; ReduceLROnPlateau (0,5; pac. 10; δ 1e-4); validação = últimos 20 % das amostras | Obrig. | o ambiente antigo exige WSL e versões presas; o Keras do original não roda em Python 3 recente |
| M2 | `strptime("%Y-%m-%d %H:%M:%S")`, só segundos | aceita fração de segundo | Obrig. | o BPI tem milissegundos; truncar zeraria os intervalos de sistema (mediana real: 17,7 s) |
| M3 | `maxlen` = maior caso + 1; preenche tudo | janela fixa de **W = 36** eventos (último W do prefixo), preenchimento de zeros à esquerda | Melhoria/Obrig. | o real tem casos de até 54 eventos (77 casos > 36); o treino sintético tem máx. 35 |
| M4 | tempo = segundos / média | **log1p(segundos) / média do log1p** (`--tempo log`); `--tempo linear` reproduz o original | Melhoria | cauda longa: no real 90 % dos intervalos < 4,1 dias mas o máx. é 140 dias |
| M5 | divisores calculados sobre o log **inteiro** (inclui teste) | escalas só do treino, gravadas no modelo; o teste real usa as escalas do treino sintético | Melhoria | evita vazamento; no cruzamento sintético→real é a única forma coerente |
| M6 | posição do evento = `t+1` bruto | `min(t+1, W)/W` | Obrig. | no real as posições passam de 36; sem normalizar/limitar a feature sai do intervalo visto no treino |
| M7 | avalia prefixos 2…n−1 (nunca o fim do caso) | também avalia 2…n (alvo `!`); as duas acurácias são reportadas (`acc_sem_fim` = protocolo original; `acc_com_fim`) | Melhoria | o original nunca cobra o fim do caso |
| M8 | sem sementes | sementes fixas (numpy/torch/random); 3 sementes para N00/N10/N30, 1 para a ablação linear e a referência | Melhoria | medir variância |
| M9 | batch = `maxlen` = 36 | batch **128** (256 só na referência REAL) | Orçamento | custo em CPU: ~0,28 s/passo com 4 threads |
| M10 | tempo restante do sufixo escala com `divisor3` (≈10× o `divisor` do treino) | usa a mesma escala do treino | Melhoria (corrige bug) | ver 01a, seção 5.4 |
| M11 | `calculate_accuracy_on_next_event.py` lê colunas erradas (acurácia 0,0) | acurácia calculada no avaliador | Melhoria (corrige bug) | ver 01a, seção 5.5 |
| M12 | — | alinhamento de vocabulário real→sintético + controle aleatório | Obrig. | seção 2 |
| M13 | até 500 épocas, paciência 42 | **máx. 35 épocas** (a paciência de 42 nunca dispara); a referência REAL usa 15 épocas e 6.000 casos | Orçamento | CPU: ~130 s/época com 3 treinos em paralelo (~75 min por modelo). O original parava na época 57, melhor na 15, com batch 36 |

**Não foram aplicadas (nesta etapa):**

| Melhoria discutida | Por quê |
|---|---|
| Canal de atributos (recurso, papel, `Case_Value`, valor do empréstimo) | no cruzamento sintético→real os vocabulários de recurso/papel não têm correspondência (9 recursos sintéticos × 149 reais); fica para quando se melhorar o log sintético |
| Ajustes no log sintético | combinado: só o algoritmo nesta etapa |

**Tratamento do ruído no treino (herdado dos experimentos anteriores):** os logs N10/N30 passam pelos mesmos T1 (remove eventos com `Activity`/`End` ausentes) e T2 (reordena o caso por `End_Timestamp`) de [02_ruido.md](02_ruido.md). Os arquivos são cópias idênticas dos já usados.

## 4. Dados

| Log | Casos | Eventos | Eventos/caso (mín / média / p95 / máx) | Mediana do intervalo | Média do intervalo | P99 do intervalo |
|---|---|---|---|---|---|---|
| Sintético N00 | 3.000 | 58.360 | 14 / 19,5 / 25 / 35 | 19 min | 3,7 h | 2,6 d |
| Sintético N10 | 3.000 | 52.524 | 9 / 17,5 / 23 / 33 | 23 min | 4,1 h | 2,6 d |
| Sintético N30 | 3.000 | 40.852 | 4 / 13,6 / 19 / 27 | 36 min | 5,3 h | 2,7 d |
| **BPI 2017 (só `complete`)** | **31.509** | **475.306** | **7 / 15,1 / 24 / 54** | **17,7 s** | **1,6 d** | **30,7 d** |

(Fonte: [perfil_logs.json](../../experimentos/04_transferencia_bpi/data/perfil_logs.json).)

Preparação do real ([psp_preparar_bpi2017.py](../../scripts/psp_preparar_bpi2017.py) e [preparar_dados.py](../../experimentos/04_transferencia_bpi/codigo/preparar_dados.py)):

1. O `.xes.gz` tem 1.202.267 eventos com 7 tipos de `lifecycle:transition` (`complete` 475.306; `suspend` 215.402; `schedule` 149.104; `start` 128.227; `resume` 127.160; `ate_abort` 85.224; `withdraw` 21.844). **Mantido só `complete`**: é o único tipo com um evento por atividade, como no log sintético (`End_Timestamp`). Os 31.509 casos continuam todos presentes.
2. Os 24 nomes de atividade restantes viram ids 1–24 em ordem alfabética (`bpi2017_proprio.csv`); o alinhamento M12 é aplicado na leitura.
3. Casos ordenados pelo instante do primeiro evento; dentro do caso, por timestamp (empates pela ordem do arquivo). Nenhum intervalo negativo ou zero após preservar os milissegundos.
4. Timestamps do XES tratados como UTC (o arquivo marca `Z`); hora do dia e dia da semana são calculados nesse relógio. No sintético o relógio é o do gerador (naïve).

**Divisão (igual ao original):** sintético = casos 1–2000 treino (20 % finais das amostras = validação), casos 2001–3000 = teste *dentro do domínio* (permite comparar com os resultados antigos e validar o porte). **O real inteiro é teste** (nunca usado em nada do treino). A referência `REAL_ref` treina nos primeiros 6.000 casos do BPI e testa no último 1/3.

## 5. Protocolo de avaliação

| Teste | O que é | Para que serve |
|---|---|---|
| `sint_proprio` | casos 2001–3000 do mesmo log sintético do treino | validar o porte (N00 deve ficar perto dos 81,6 % antigos) |
| `sint_limpo` | casos 2001–3000 do **N00**, para modelos treinados em N10/N30 | separar "ruído no teste" de "ruído no treino" |
| **`real`** | BPI 2017 (31.509 casos, 443.797 prefixos 2…n−1) com alinhamento M12 | **resultado principal** |
| `real_aleat` | 1.500 casos do BPI × 20 mapeamentos aleatórios | controle do alinhamento |
| `sufixo` | 800 casos (próx. atividade em passos repetidos, até `!` ou 36 passos): DLS, 1º símbolo, tempo restante | sufixo e tempo restante |
| Linhas de base | Markov ordem 1–4 (só atividade); classe majoritária; tempo constante = mediana do **próprio teste** (favorável a ela) | contexto para as acurácias |

Métricas de tempo no real são lidas contra a mediana real, não contra a sintética (19 min): a escala de tempo dos dois logs é completamente diferente. A mediana é de 17,7 s sobre todos os intervalos e de 36,6 s sobre os alvos efetivamente avaliados (prefixos ≥ 2).

## 6. Resultados

Média ± desvio-padrão de 3 sementes, salvo onde indicado. Tabelas brutas em [tabelas.md](../../experimentos/04_transferencia_bpi/resultados/tabelas.md); um JSON por modelo em [resultados/](../../experimentos/04_transferencia_bpi/resultados/).

### 6.1 Resumo

1. **O treino no sintético praticamente não transfere para o BPI 2017.** A acurácia da próxima atividade fica em 17–18 %, e a maior parte desses acertos vem do início do caso (6.3). O mesmo código treinado no próprio BPI chega a 79,9 %.
2. **O tempo não transfere.** A correlação de postos entre tempo previsto e real é ≤ 0,12.
3. **Treinar com anomalias não melhorou o teste no real** (diferenças dentro da variação entre sementes) e piorou o teste no sintético limpo.
4. **O porte reproduz os resultados antigos** dentro do domínio sintético.

### 6.2 Próxima atividade no BPI (resultado principal)

| Treino → teste no BPI | Acurácia (k = 2…n−1) | Com fim de caso | Top-3 | DLS do sufixo | Controle aleatório | Markov sintético→BPI (melhor ordem) |
|---|---|---|---|---|---|---|
| N00 | 17,6 ± 1,4 % | 20,9 ± 1,3 % | 41,1 % | 0,169 | 3,7 % | 22,5 % |
| N10 | 18,3 ± 1,7 % | 20,7 ± 1,7 % | 35,1 % | 0,156 | 3,5 % | 24,0 % |
| N30 | 16,8 ± 3,1 % | 20,9 ± 3,6 % | 30,1 % | 0,132 | 2,7 % | 22,5 % |
| N00, tempo linear (1 semente) | 14,1 % | 16,3 % | 39,8 % | 0,168 | 3,7 % | 22,5 % |
| *Classe majoritária do BPI* | *10,4 %* | | | | | |
| *Referência: BPI → BPI* | *79,9 %* | *80,3 %* | *97,4 %* | *0,547* | — | *Markov 4: 78,8 %* |

- Em todos os 10 modelos o alinhamento estrutural superou os 20 mapeamentos aleatórios daquele modelo. O melhor aleatório chegou a 14,9 %, então a margem às vezes é pequena.
- O LSTM fica **abaixo** do Markov, que só usa a sequência de atividades.
- A referência é testada no último 1/3 do BPI e os modelos sintéticos no BPI inteiro; os conjuntos de teste não são idênticos.

### 6.3 De onde vêm os acertos no real

| Medida (faixa nos 10 modelos) | Valor |
|---|---|
| Fração dos acertos vinda dos prefixos 2 a 5 | **68 a 87 %** |
| Acurácia nos prefixos ≥ 6 | **2,7 a 9,5 %** (abaixo da classe majoritária, 10,4 %) |

O BPI começa de forma muito regular (`A_Create Application` em 100 % dos casos, depois `A_Submitted`/`A_Concept`), e o gerador começa por A → B → C. Como o alinhamento M12 é feito **por posição**, ele força os dois inícios a coincidir. Parte relevante dos 17–18 % é, portanto, efeito do próprio alinhamento e não conhecimento de processo aprendido no sintético. Depois do início, os históricos reais não parecem com nada visto no treino (hipótese; não testada diretamente).

### 6.4 Tempo até o próximo evento no BPI

| Treino | MAE (h) | Constante = mediana real (h) | MAE de log10(1+s) | Spearman | Mediana prevista × real |
|---|---|---|---|---|---|
| N00 | 40,1 | 40,1 | 2,04 | 0,12 | 871 s × 36,6 s |
| N10 | 40,1 | 40,1 | 2,08 | 0,06 | 1.111 s × 36,6 s |
| N30 | 40,2 | 40,1 | 2,15 | 0,11 | 1.628 s × 36,6 s |
| N00 linear (n=1) | 40,1 | 40,1 | 2,21 | 0,01 | 733 s × 36,6 s |
| *BPI → BPI (último 1/3)* | *28,4* | *39,5* | *0,40* | *0,95* | |

O MAE em horas não discrimina nada aqui: é dominado pela cauda de dias e fica igual ao de uma constante. Use o MAE em log e o Spearman. O tempo restante do sufixo erra ~14 a 15 dias no BPI (referência: 8,3 dias, em outro conjunto de teste); não calculei uma linha de base constante para o tempo restante.

### 6.5 Dentro do domínio sintético (validação do porte e efeito do ruído)

| Treino | Teste | Acurácia | DLS | MAE tempo | Resultado antigo (Keras, 1 execução) |
|---|---|---|---|---|---|
| N00 | N00 | 82,3 ± 0,3 % | 0,695 | 2,31 h | 81,6 % · 0,691 · 2,35 h |
| N10 | N10 | 59,9 ± 0,2 % | 0,548 | 2,98 h | 59,5 % · 0,543 · 3,02 h |
| N30 | N30 | 31,6 ± 0,4 % | 0,337 | 4,33 h | 30,9 % · 0,338 · 4,34 h |
| N10 | **N00 (limpo)** | 79,2 ± 0,3 % | 0,685 | 2,35 h | não havia |
| N30 | **N00 (limpo)** | 66,0 ± 0,7 % | 0,648 | 2,74 h | não havia |

- Os três primeiros batem com os antigos, o que valida o porte (apesar de M3–M9 e M13).
- **Informação nova sobre o ruído:** o modelo treinado em N10 perde só ~3 pontos quando testado em dados limpos, e o de N30 perde ~16. A queda grande vista antes (81,6 → 59,5 e 30,9) vinha em boa parte do **teste** ruidoso, e não só de o modelo ter aprendido mal.
- O DLS e o MAE antigos usam os 1.000 casos; o DLS novo usa amostra de 800.
- **M10:** o tempo restante dentro do domínio ficou em ~1 dia (modelo N00, semente 1), contra 5,39 dias do script original com a escala errada. A amostra é diferente, então vale a ordem de grandeza.

### 6.6 Ablação do tempo (M4)

| N00 | Real: acurácia | Real: Spearman | Sintético: acurácia | Sintético: Spearman | Sintético: MAE |
|---|---|---|---|---|---|
| log1p (3 sementes: 19,5 / 16,8 / 16,4 % no real) | 17,6 % | 0,12 | 82,3 % | 0,74 | 2,31 h |
| linear (1 semente) | 14,1 % | 0,01 | 81,7 % | 0,67 | 2,27 h |

O log1p ordena melhor os tempos e não custa acurácia. Com uma só semente na variante linear, é indício e não prova. M3, M6, M9 e M13 não tiveram ablação.

## 7. Interpretação

- **O gargalo está nos dados de treino, não no algoritmo.** O mesmo código aprende o BPI quando treinado nele (79,9 %, Spearman 0,95).
- **O que falta ao log sintético para servir de treino ao BPI:** mesmo vocabulário de atividades, mesma estrutura de fluxo (aplicação → oferta → validação) e mesma escala de tempo (eventos de sistema em milissegundos e esperas de dias).
- **Anomalias no treino** só fazem sentido para robustez depois que o processo base for transferível. Hoje não há sinal suficiente no real para o ruído melhorar ou piorar.

## 8. Limitações

- O alinhamento M12 é arbitrário; outro critério daria outros números. Não testei um "melhor mapeamento possível" (usaria o próprio teste e seria um limite otimista).
- Só 3 sementes (1 na ablação linear e na referência).
- **Épocas limitadas a 35 (M13):** em alguns modelos a melhor época foi a 34 ou 35, então podem não ter convergido. A referência usou só 6.000 casos e 15 épocas.
- A reimplementação em PyTorch não é bit a bit igual ao Keras (inicialização, dropout e BatchNorm foram reproduzidos, não verificados numericamente).
- A classe majoritária e a constante de tempo são calculadas no próprio teste, o que as favorece.
- No BPI foi usado só `lifecycle = complete`; as demais transições não foram testadas.

## 9. Próximos passos (para a discussão sobre o log sintético)

1. Gerar o sintético com as atividades e o fluxo do BPI. Isso elimina o M12, que hoje é o ponto mais frágil.
2. Calibrar probabilidades e tempos em uma **parte do BPI separada** (por exemplo, os primeiros casos em ordem cronológica) e testar só no restante. Calibrar e testar nos mesmos casos seria vazamento.
3. Só então voltar às anomalias e ao canal de atributos (recurso, valor do empréstimo).

## 10. Como reproduzir

Python com PyTorch, NumPy e pandas (usado: miniconda, Python 3.13, torch 2.13 CPU).

```bash
python -I scripts/psp_preparar_bpi2017.py      # .xes.gz -> CSV (~1,5 min)
cd experimentos/04_transferencia_bpi/codigo
python preparar_dados.py                           # cópias sintéticas, BPI "complete", alinhamento M12, perfil
python baselines.py                                # Markov
bash rodar_experimento.sh                          # 11 treinos + avaliações (muitas horas em CPU)
PYTHONIOENCODING=utf-8 python agregar.py > ../resultados/tabelas.md
```

`rodar_experimento.sh` tem o caminho do Python fixo na variável `PY`. Modelos em `experimentos/04_transferencia_bpi/modelos/`, logs de treino e avaliação em `experimentos/04_transferencia_bpi/resultados/logs/`.

| Arquivo | Função |
|---|---|
| [psp3_core.py](../../experimentos/04_transferencia_bpi/codigo/psp3_core.py) | leitura, features, modelo, treino, avaliação, Markov (marcações `[M#]`) |
| [treinar.py](../../experimentos/04_transferencia_bpi/codigo/treinar.py) / [avaliar.py](../../experimentos/04_transferencia_bpi/codigo/avaliar.py) | um modelo / seus testes |
| [preparar_dados.py](../../experimentos/04_transferencia_bpi/codigo/preparar_dados.py) | dados e alinhamento de vocabulário |
| [baselines.py](../../experimentos/04_transferencia_bpi/codigo/baselines.py), [agregar.py](../../experimentos/04_transferencia_bpi/codigo/agregar.py) | linhas de base e tabelas |
