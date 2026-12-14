# Tempo restante — parte 2: o desempenho fraco do LSTM é culpa do log (e do ruído)?

> Continuação de [parte 1: baselines](05a_tempo_restante_baselines.md). Código novo: [baselines_bpi.py](../../experimentos/05_tempo_restante/codigo/baselines_bpi.py); resultado: [baselines_bpi.json](../../experimentos/05_tempo_restante/resultados/baselines_bpi.json).

## 1. Pergunta

Na parte 1, o LSTM só empatou com tabelas simples no log limpo e ficou pior que elas com ruído. Isso acontece porque os nossos logs (e o ruído) são ruins para o LSTM, ou porque o próprio método é fraco?

**Como separar as duas coisas:** rodar o mesmo método num log que **não** foi feito por nós. Se no log real o LSTM vence as tabelas com folga, a culpa é do nosso log. Se também empata ou perde, a culpa é do método.

O log real disponível é o BPI Challenge 2017, já usado como referência (`REAL_ref`: LSTM psp3 treinado nos primeiros 6.000 casos e testado no último 1/3).

## 2. Protocolo

As baselines B0–B3 da parte 1 foram aplicadas ao BPI com **os mesmos casos de treino do LSTM** (os primeiros 6.000) e **a mesma amostra de teste** (800 casos do último 1/3, `default_rng(7)`). O script confere que o número de prefixos é igual ao do `REAL_ref.json` (10.348). B4 não se aplica porque o BPI não tem o "valor do caso" do sintético. Como variação, as baselines também foram treinadas com os 2/3 iniciais (21.006 casos).

## 3. Resultados

### 3.1 Tempo restante no BPI 2017 real (tempo restante médio 14,6 d, mediana 11,8 d)

| Previsor (treino = 6.000 casos) | MAE (d) | Viés (d) | MAE início | MAE meio | MAE fim |
|---|---|---|---|---|---|
| B0 média global | 10,47 | −0,07 | 9,84 | 9,18 | 12,30 |
| B1 média por tamanho do prefixo | 8,79 | +0,04 | 9,71 | 9,35 | 7,54 |
| B2 média por última atividade | 7,64 | −0,05 | 9,60 | 9,01 | 4,79 |
| **B3 sistema de transição (3 últimas)** | **7,44** | −0,07 | 9,52 | 8,85 | 4,47 |
| **LSTM `REAL_ref`** (psp3, 1 semente) | **8,34** | — | — | — | — |

Com 21.006 casos de treino as baselines ficam praticamente iguais (B3: 7,58 d).

### 3.2 Reunindo com o que já existia

| Tarefa | Log sintético limpo (nosso) | BPI 2017 real (não é nosso) |
|---|---|---|
| Próxima atividade: LSTM × melhor Markov | 82,3% × 81,5% (+0,8 pt) | 79,9% × 78,8% (+1,1 pt) |
| Tempo restante: LSTM × melhor tabela | 0,98 × 0,98 d (empate; B4 conhece o valor do caso) | **8,34 × 7,44 d (o LSTM perde, 12% pior)** |

## 4. Conclusões: o que foi provado e o que não foi

**C1. A fraqueza do LSTM no tempo restante NÃO é culpa do nosso log: provado.** No log real ele também perde para um sistema de transição treinado com os mesmos casos. A causa mais provável está no **modo como o tempo restante é calculado**: o modelo prevê a próxima atividade e o tempo até ela, se realimenta com a própria previsão e **soma os tempos passo a passo**. Erros de sequência viram erros de tempo e se acumulam. A parte 1 mostrou o sintoma: viés de −0,9 d no LSTM Keras, contra viés ≈ 0 nas tabelas. Esta explicação da causa ainda é hipótese; quem a testa é a melhoria "prever o tempo restante direto".

**C2. Na próxima atividade, o LSTM empatar com o Markov também NÃO é exclusividade do nosso log.** No real a diferença também é de cerca de 1 ponto. Mas o nosso log **agrava** a situação, por construção: no gerador, cada decisão depende só do ponto atual do processo, do valor do caso e de contadores de laço, nunca da história distante. Um Markov que olha as últimas 3 atividades já tem quase toda a informação. Evidência (diagnóstico de 17/11): Markov com o **histórico completo** = 82,0% contra 81,1% com as 3 últimas. A memória longa, que é a vantagem do LSTM, não tem o que explorar neste log.

**C3. O ruído prejudica todos os previsores, e o LSTM mais que as tabelas no tempo: provado em parte.**
- Atividade: o ruído derruba LSTM e Markov de forma parecida (doc de ruído). Parte da queda é do nosso tratamento T2 (reordenação), não do ruído em si.
- Tempo restante: as tabelas quase não mudam do N00 ao N30 (B0 1,26 → 1,27 d), mas o LSTM vai de 0,98 para 1,41 d. É coerente com C1: com mais ruído o sufixo previsto erra mais e a soma erra junto.
- **Não provado:** quanto disso é ruído no treino e quanto é ruído no teste. Falta a combinação "treino limpo → teste ruidoso", que exige PyTorch.

**C4. O tamanho absoluto do erro (≈ 1 d no sintético) tem uma parte que é do log:** sorteios, filas e expediente tornam o tempo em parte imprevisível. Quanto é essa parte ainda não foi medido; é a parte 3 (teto por re-simulação).

**Resposta curta:** o log e o ruído **não são a causa principal**. O log explica por que nenhum modelo vai muito além das tabelas (processo markoviano por construção e aleatoriedade alta). O ruído amplifica o problema. A fraqueza específica do LSTM no tempo aparece também num log real, então é do método de cálculo do tempo restante.

## 5. Limitações

| Limitação | Efeito |
|---|---|
| `REAL_ref` tem 1 semente, 15 épocas e 6.000 casos (limite de CPU, M13) | Um LSTM treinado por mais tempo poderia melhorar. As baselines usaram os mesmos 6.000 casos, então a comparação é justa quanto aos dados, mas não quanto ao esforço de treino |
| BPI só com `lifecycle = complete` | Decisão da parte de transferência; outras transições não foram testadas |
| Um único log real | Outro log real poderia dar outro resultado. Na literatura, métodos simples também são competitivos no tempo restante (Verenich et al., 2019) |
| C1 identifica *onde* está o problema, não prova o *mecanismo* | O mecanismo (soma do sufixo) é testado pela melhoria "tempo restante direto" |

## 6. Como reproduzir

```bash
# raiz do repositório PM; ambiente da parte 1 (numpy + pandas); ~1 min
../.venv/Scripts/python.exe -X utf8 experimentos/05_tempo_restante/codigo/baselines_bpi.py
```

## Referências

- van der Aalst, W. M. P.; Schonenberg, M. H.; Song, M. Time prediction based on process mining. *Information Systems*, 36(2), 2011.
- Verenich, I.; Dumas, M.; La Rosa, M.; Maggi, F. M.; Teinemaa, I. Survey and cross-benchmark comparison of remaining time prediction methods in business process monitoring. *ACM TIST*, 10(4), 2019.
