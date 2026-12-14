# ProcessSequencePrediction × log sintético S3 — Interpretação

> Complementa [a execução e os resultados](01a_lstm_original_limpo_execucao.md).
> Responde: (1) o log foi bom para o algoritmo? (2) o que precisou ser alterado? (3) o que foi desenhado de propósito e como aparece nos resultados? (4) como foram tratadas as inconsistências?
> Todos os números vêm de [psp_analise_log.py](../../scripts/psp_analise_log.py), que lê o log, [casos_S3_calendario.csv](../../dados/casos_S3_calendario.csv) e os CSVs de resultado, sem alterar nada do algoritmo. Gerador: [gerador_bizagi.py](../../gerador/gerador_bizagi.py).

## 0. Resumo das respostas

| Pergunta | Resposta curta |
|---|---|
| O log foi bom para o algoritmo? | **Foi adequado para executar e avaliar o algoritmo; não é adequado para concluir que o LSTM "aproveitou" o que foi desenhado.** O log é limpo, grande e estruturalmente rico. Mas a acurácia de próxima atividade (81,6 %) é praticamente a de um modelo de n-gramas de 4 atividades (81,5 %), e o algoritmo não enxerga `Case_Value`, recurso, papel nem fila. |
| O que precisou ser alterado? | **No log:** só conversão de formato (3 colunas, atividade → inteiro, `End_Timestamp` em segundos). Nenhuma limpeza. **No algoritmo:** 1 linha por script (nome do log) e o caminho do modelo nas avaliações. Nada na arquitetura nem nos hiperparâmetros. |
| O que foi desenhado e o que apareceu? | Laços, XOR, paralelismo e variantes inéditas **aparecem** nas métricas. Durações diferentes da mesma atividade, calendário e o gargalo do Especialista **existem no log mas o modelo não os capturou**; o gargalo/calendário concentra 81 % do erro de tempo. |
| Inconsistências? | O log não tinha nulos nem violações; os testes são mostrados abaixo. O algoritmo **não tem tratamento** de nulos (o gerador tem versões ruidosas N10/N30 que não foram usadas). |

## 1. O que o log tem de proposital × o que o algoritmo enxerga

O algoritmo usa **apenas** a atividade e o instante de término de cada evento. Tudo o mais é invisível para ele.

| Característica desenhada | Onde está no log | O algoritmo vê? |
|---|---|---|
| Fluxo do Bizagi: XOR, AND (paralelismo), 3 laços, 3 finais | sequência das atividades | **Sim** (pela sequência) |
| Retrabalho B-C-D-E (15 %), retorno a Q (≈14 % dos casos), repetição de Z (≈6 %) | atividades repetidas, `Visit` | Sim (sequência); `Visit` não |
| Ramos dependentes de `Case_Value` (R, W, M→N) | `Case_Value` (Baixo 70 % / Alto 30 %) | **Não** diretamente; só indiretamente via tempos |
| Mesma atividade com duração diferente: B por papel (Operacional 44 min × Analista 14 min), Q por valor (Baixo 86 × Alto 167 min), reprocesso mais rápido (B ×0,7; Q ×0,6) | `Work_Min`, `Resource_Role`, `Visit` | **Não** diretamente; só pelo intervalo entre eventos |
| Recursos finitos, fila FIFO, gargalo no Especialista (carga 0,83; espera média 1.068 min) | `Ready`/`Start`, `Queue_Len_At_Ready` | **Não** (só o efeito no término) |
| Calendário seg–sex 08–17h (0 inícios fora do expediente) | timestamps | Sim (hora do dia e dia da semana são características) |
| Ramos paralelos sobrepostos (48,8 % dos casos) | ordem dos términos | Sim (a ordem observada) |
| Variantes: 1.179 sequências distintas | — | Sim; 289 do teste nunca apareceram no treino |

## 2. O log foi bom para o algoritmo?

### 2.1 O que favoreceu
- **Dados limpos e consistentes**: sem nulos, duplicatas ou tempos invertidos (seção 5). O algoritmo não tem tratamento para sujeira, então isso era necessário.
- **Volume**: 3.000 casos → 38.904 amostras de treino (o artigo usa 3.804 casos no Helpdesk).
- **Alfabeto pequeno (26)** e casos de 14 a 35 eventos (cabe em `maxlen` = 36).
- **Estrutura rica** (XOR, AND, laços, variantes inéditas), que exercita o que o LSTM promete fazer com histórico.
- **Calendário nítido**, que permite testar se as características de hora/dia da semana ajudam o tempo.

### 2.2 O que limita a conclusão
1. **A acurácia é limitada pela estrutura do log, não pelo modelo.** As decisões XOR são sorteios de probabilidade fixa; o melhor que qualquer preditor faz é escolher a opção mais provável. Linha de base com **apenas atividades, sem tempo, treinada nos mesmos 2.000 casos**:

   | Modelo | Acurácia da próxima atividade |
   |---|---|
   | Markov ordem 1 (última atividade) | 0,648 |
   | Markov ordem 2 | 0,755 |
   | Markov ordem 3 | 0,801 |
   | Markov ordem 4 | **0,815** |
   | **LSTM (atividade + tempo)** | **0,816** |

   O LSTM aprende o que as 4 últimas atividades já dizem (muito acima da ordem 1: ele usa o histórico), mas **não supera** um modelo simples de n-gramas. Não se deve apresentar 81,6 % como "o LSTM capturou o processo" sem essa comparação.
2. **As dependências mais interessantes do gerador estão fora do alcance do algoritmo**: `Case_Value` (que controla R, W e M→N), papel (que controla a duração de B), fila e gargalo. O artigo cita incluir atributos de caso e recursos como trabalho futuro; este código não os usa.
3. **O alvo de tempo é dominado por esperas longas**: o intervalo mediano até o próximo evento é 18 min, mas a média é 3,0 h; **8,3 % dos intervalos passam de 12 h e respondem por 81 % do erro absoluto** (seção 4.7).
4. **O teste não cobra o fim do caso**: o prefixo completo (alvo `!`) não é avaliado. Por isso, em R e Z a acurácia só considera casos que continuam.
5. **Log único e sintético**: um processo, uma semente; a acurácia mais alta que a do artigo reflete a regularidade da simulação.

### 2.3 Veredito
O log serve para (i) verificar que o algoritmo roda e aprende, (ii) mostrar o comportamento de um LSTM em laços, XOR e paralelismo, (iii) evidenciar onde o algoritmo falha (tempos longos, calendário, fila). **Não serve, sozinho, para afirmar ganho do LSTM sobre baselines simples nem para testar as hipóteses do gerador sobre congestionamento**, porque fila e recurso não entram no modelo.

## 3. O que precisou ser alterado

### 3.1 No log (preparação, sem limpeza)
Feito por [psp_preparar_log.py](../../scripts/psp_preparar_log.py):

| Alteração | Motivo |
|---|---|
| Manter só `CaseID`, `Activity`, `End_Timestamp` (8 colunas descartadas) | o algoritmo só lê 3 colunas |
| `Activity` A–Z → inteiros 1–26 | o código faz `unichr(int(ActivityID) + 161)` |
| `End_Timestamp` como instante do evento | o artigo usa o *timestamp* de conclusão |
| Truncar a fração de segundo | `strptime("%Y-%m-%d %H:%M:%S")` não aceita fração |
| Ordem do arquivo mantida | a divisão em folds é por posição |

**Não houve**: remoção de linhas, imputação, filtragem de casos, reamostragem, nem alteração do gerador.
Efeito da truncagem: dos 55.360 intervalos entre eventos, **6 ficam com 0 s** e 71 com menos de 5 s (provavelmente eventos de sistema encadeados; não verificado); nenhum negativo. Sem impacto relevante.

### 3.2 No algoritmo
Somente `eventlog = "log_S3_calendario.csv"` (4 scripts) e `load_model('...model_15-1.09.h5')` (2 scripts). Detalhes e justificativas do ambiente (Python 2.7, TF 1.6, Keras 2.1.6, numpy 1.13.3) estão na parte 2, seções 3 e 6.

## 4. Características desenhadas × resultados

Resultados do fold de teste (1.000 casos). "LSTM" = acurácia da próxima atividade; "Mk1" = a mesma métrica para uma linha de base que só olha a última atividade.

### 4.1 Retrabalho B-C-D-E (15 %)
Após C, o próximo é F (85 %) ou D (15 %). Acurácia do LSTM: **0,857** (Baixo 0,851; Alto 0,871) — idêntica ao Mk1. O modelo **prevê F sempre** e nunca antecipa o retrabalho; é a decisão ótima para um sorteio de 15 %, mas mostra que o histórico não traz sinal para ele.

### 4.2 Repetição de Z (≈6 % dos casos)
Nos 79 prefixos terminados em Z cuja próxima atividade real é outro Z, o LSTM acertou **0 %**. Nos sufixos, **0,1 %** dos preditos têm a mesma atividade em sequência, contra **7,8 %** dos reais. O modelo **nunca prevê repetições**. É a limitação que o artigo descreve (§5.3 e §7), mas no sentido oposto: aqui falta repetição, no artigo sobrava.

### 4.3 Retorno a Q (≈14 %)
Após X: Y (≈80 %) ou volta a Q (≈20 %). LSTM 0,820/0,791 = Mk1 (prevê Y sempre). Casos com retorno a Q têm DLS **0,580** contra **0,715** nos demais; com retrabalho de B, 0,664 contra 0,696; com Z repetido, 0,657 contra 0,694. **Casos com algum laço: 0,635; sem laço: 0,724.**

### 4.4 XOR dependentes de `Case_Value` (R, W, M→N)
| Ponto | Valor | LSTM | Mk1 | Observação |
|---|---|---|---|---|
| Após Q (T × R) | Baixo | 0,705 | 0,705 | prevê T sempre |
| | Alto | 0,899 | 0,899 | prevê T sempre |
| Após T (U × W × V) | Baixo | 0,609 | 0,733 | |
| | Alto | **0,477** | **0,118** | LSTM prevê W (87 % no Alto) |

Interpretação: em Q o valor altera a probabilidade (R 30 % × 10 %), mas T continua mais provável nos dois, então o argmax não muda. Em T o valor muda a decisão (W 16 % × 87 %), e o LSTM **recupera parte da informação**: acerta 47,7 % no Alto contra 11,8 % da linha de base. A hipótese é que ele a inferiu pelo tempo (Q dura o dobro no Alto), pois `Case_Value` não é entrada; **isso não foi testado diretamente**. O custo foi pior no Baixo (0,609 × 0,733); no total do ponto T, 0,562 × 0,512 a favor do LSTM.

### 4.5 Paralelismo (AND)
Em F, G, H, I e L (região paralela) o próximo evento depende da ordem em que os ramos terminam, que é aleatória. Acurácia do LSTM por atividade corrente: F 0,77 · G 0,77 · H 0,76 · I 0,82 · **L 0,44**; Mk1: 0,72 · 0,43 · 0,67 · 0,34 · **0,26**. O LSTM é **muito melhor** que a linha de base aqui porque usa o histórico (quais ramos já foram feitos). O ponto mais fraco por tamanho de prefixo (prefixo 5: 0,458) coincide com o início dessa região.

### 4.6 Finais e variantes inéditas
- DLS por final: **Z 0,785**, **R 0,359**, **S 0,369**. Casos curtos (R/S) são decididos por um sorteio em Q (R 30 %/10 %) e o modelo prediz o caminho longo.
- Variantes inéditas (289 casos): DLS **0,621** × 0,725 nas já vistas.
- `Case_Value`: DLS Alto 0,701 × Baixo 0,686 (diferença pequena).
- O comprimento médio do sufixo predito (9,66) é próximo do real (9,57); o modelo prediz sufixo mais longo que o real em 32,6 % das predições e vazio (prevê fim imediato) em 0,75 %.

### 4.7 Tempo: duração diferente da mesma atividade, fila, gargalo e calendário
**a) Duração diferente da mesma atividade — existe no log, não foi capturada.**
No log: B dura 44,2 min (Operacional) × 14,2 min (Analista); Q dura 167 min (Alto) × 86 min (Baixo); reprocesso reduz B e Q (B visita 2: 23,9 min; Q visita 2: 75,7 min). No resultado, o intervalo até Q é **28,9 h (real) × 12,6 h (predito)** no Alto e **22,7 h × 13,7 h** no Baixo: o modelo prevê valores quase iguais para os dois (e na ordem errada). Após B: real 1,20 h (Operacional) × 0,91 h (Analista); predito 0,37 h nos dois. Duas razões: o algoritmo não enxerga papel nem valor, e a diferença de poucas dezenas de minutos é **ofuscada** pelas esperas de fila (o intervalo até Q é de ~1 dia).

**b) Fila no Especialista e calendário — é onde está o erro.**

| Intervalo real até o próximo evento | n | real (h) | predito (h) | MAE (h) |
|---|---|---|---|---|
| ≤ 1 h | 14.348 | 0,30 | 0,33 | 0,16 |
| 1–12 h | 1.666 | 2,16 | 3,35 | 3,16 |
| 12–48 h | 1.200 | 21,98 | 7,54 | 14,48 |
| > 48 h | 242 | 75,77 | 9,73 | 66,04 |

- 8,3 % dos intervalos (> 12 h) respondem por **81,4 % do erro absoluto**; os demais têm MAE de 0,47 h (1.708 s).
- Atividades do Especialista: até **Q** o intervalo real é 24,6 h (predito 13,4 h; MAE 17,5 h); até **W**, 23,5 h (predito 1,1 h; MAE 22,5 h). Para as demais atividades o MAE é menor que 3,2 h.
- Calendário: quando o último evento foi na **sexta depois das 15 h** (436 prefixos), o intervalo real médio é 12,7 h e o predito 1,4 h. As características de hora e dia da semana existem, mas o modelo não aprendeu o efeito do fim de semana de forma útil.
- O modelo prediz em média 1,24 h contra 3,02 h reais (4.478 s × 10.863 s): ele minimiza o MAE e tende à mediana (a mediana real é 1.101 s). Mesmo assim ordena bem os intervalos (correlação de postos de Spearman 0,66) e **supera** a predição constante da mediana (MAE 8.446 s × 10.240 s).

## 5. Inconsistências: o que foi verificado e como foi tratado

| Verificação | Resultado | Tratamento |
|---|---|---|
| Valores nulos (todas as colunas) | **0** | nenhum necessário |
| Linhas duplicadas / (caso, atividade, visita) duplicados | 0 / 0 | — |
| Casos contíguos no arquivo | sim | — |
| `Start ≥ Ready` e `End ≥ Start` | sempre | — |
| `End` não decrescente dentro do caso | sim, em todos | a ordem do arquivo é a ordem temporal |
| Inícios fora de seg–sex 08–17h (humanos) | 0 | — |
| `Work_Min ≤ 0`; atividade fora de A–Z; `Case_Value` variando no caso | 0; 0; não | — |
| Variante em `casos.csv` = sequência no log | sim | — |
| Intervalos de 0 s após truncar em segundos | 6 de 55.360 | mantidos (sem efeito) |

**Por que está limpo:** foi usado `log_S3_calendario_limpo.csv`, o log sem ruído. As validações do próprio gerador (ordem temporal, precedência, recurso sobreposto, fora de expediente: todas 0) foram reconfirmadas aqui.

**O que o algoritmo faria com sujeira:** nada. `int(row[1])` e `time.strptime(row[2], ...)` falham com células vazias; não há imputação, filtro, nem tratamento de rótulos trocados. O gerador oferece versões ruidosas (`ruido.py`: N10 e N30, com rótulos trocados, atrasos e `Activity`/`End` ausentes) que **não foram usadas**. Para testá-las seria preciso uma etapa de preparação externa (remover ou imputar) e declarar isso como alteração do experimento.

**Outro ponto do algoritmo original:** os divisores de normalização (`divisor`, `divisor2`) são calculados sobre **o log inteiro**, inclusive o fold de teste, antes da divisão. É um vazamento leve de estatística (duas médias), presente no código original e mantido.

## 6. Limitações desta análise
- O efeito de `Case_Value` em T (seção 4.4) é uma **hipótese** não testada por ablação.
- Todas as comparações vêm de **um** treino; não há intervalo de confiança.
- A linha de base Markov usa o mesmo conjunto de treino (2.000 casos) e o mesmo conjunto de prefixos do LSTM, mas **não usa tempo**; ela mede o quanto a sequência sozinha explica.
- "Sexta depois das 15 h" e "fora do expediente" têm poucas amostras (436 e 47); servem como indício, não como prova.

## 7. Versões ruidosas (N10/N30)

As versões ruidosas foram executadas com o mesmo procedimento, com dois tratamentos extras (T1 remoção de eventos ausentes, T2 reordenação por End). A acurácia da próxima atividade caiu de 0,816 (limpo) para 0,595 (N10) e 0,309 (N30), próxima dos baselines de Markov em cada nível (LSTM 3 a 4 pontos acima nos logs ruidosos). A decomposição por tipo de ruído (troca de rótulos, remoção, End atrasado) e o alerta de que a reordenação T2 contribui para a queda estão em [02_ruido.md](02_ruido.md).
