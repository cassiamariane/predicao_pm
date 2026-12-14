# Registro de hipóteses do projeto

Este registro reúne as hipóteses levantadas ao longo do projeto, como cada uma foi testada e o que resultou. Ele existe para que **erros, tentativas e resultados negativos** fiquem rastreáveis.

> **Nota de honestidade metodológica:** o projeto é exploratório. A maioria das hipóteses abaixo surgiu **depois** de observar um resultado, e não foi planejada desde o início. O campo "Quando surgiu" registra isso. O que vale é que cada uma tem um teste declarado e um critério do que a refutaria.

**Legenda de situação:** ✅ confirmada · ❌ refutada · 🟡 parcial (parte confirmada, parte não testada) · ⏳ a testar

## Resumo

| # | Hipótese | Situação | Evidência |
|---|---|---|---|
| H1 | O tempo restante de 5,39 d do script original está inflado por erro de escala | ✅ | [execução §5.4](experimentos/01a_lstm_original_limpo_execucao.md), [transferência M10](experimentos/04_transferencia_bpi.md) |
| H2 | O LSTM entrega pouco além do Markov porque o nosso log é "markoviano" | 🟡 | [parte 2 do tempo, C2](experimentos/05b_tempo_restante_culpa_do_log.md) |
| H3 | Parte da queda com ruído vem do nosso tratamento T2, não do ruído em si | ✅ | [ruído](experimentos/02_ruido.md) |
| H4 | A queda com ruído vem mais do teste ruidoso do que do treino ruidoso | 🟡 | [transferência §6.5](experimentos/04_transferencia_bpi.md) |
| H5 | Treinar no log sintético serve para prever um log real | ❌ | [transferência](experimentos/04_transferencia_bpi.md) |
| H6 | O valor do caso melhora a previsão | ✅ | [05a](experimentos/05a_tempo_restante_baselines.md), [03](experimentos/03_valor_do_caso.md), [06](experimentos/06_tempo_restante_direto.md) |
| H7 | A fraqueza do LSTM no tempo restante é culpa do log e do ruído | ❌ (como causa principal) | [parte 2 do tempo](experimentos/05b_tempo_restante_culpa_do_log.md) |
| H8 | A fraqueza do LSTM no tempo vem de somar o sufixo previsto passo a passo | 🟡 | [06](experimentos/06_tempo_restante_direto.md) |
| H9 | Boa parte do erro de tempo no início do caso é aleatoriedade irredutível do processo | ⏳ | — |

---

## H1 — Erro de escala no tempo restante do script original ✅
- **Quando surgiu:** 16/11, ao rodar o algoritmo original no log limpo. O MAE do tempo restante (5,39 d) era maior que a duração média do caso (2,8 d).
- **Hipótese:** o número está inflado por um erro do script, não por um modelo ruim.
- **Por que importa:** sem corrigir, qualquer conclusão sobre tempo restante seria falsa.
- **Como testamos:** leitura do código: o modelo é treinado com `divisor` = 12.506 s, mas o script de sufixo usa `divisor3` = 126.805 s (10,14×). Reescalando as previsões gravadas por `divisor/divisor3`, o MAE cai para 1,02 d. Na reimplementação psp3 a escala foi corrigida no código ([M10]) e o MAE ficou em 0,98–0,99 d.
- **O que a refutaria:** o MAE continuar muito acima da duração do caso depois da correção.
- **Resultado:** confirmada. Os números "oficiais" de 17/11 (5,39 d) não devem ser usados sem essa ressalva.

## H2 — O LSTM ≈ Markov por causa da natureza do nosso log 🟡
- **Quando surgiu:** 17/11, ao ver o LSTM (81,6%) quase empatado com o Markov de ordem 3 (80,1%).
- **Hipótese:** no gerador, cada decisão depende só do ponto atual do processo, do valor do caso e de contadores de laço. Então um Markov curto já tem quase toda a informação, e a memória longa do LSTM não tem o que explorar.
- **Como testamos:** (a) Markov com o histórico completo contra as 3 últimas atividades (diagnóstico de 17/11, `scripts/psp_diagnostico_markov.py`); (b) a mesma comparação LSTM × Markov num log real (BPI 2017).
- **O que a refutaria:** no log real, o LSTM vencer o Markov com folga, ou o histórico completo melhorar muito o Markov.
- **Resultado:** parcial. (a) O histórico completo quase não ajuda (82,0% × 81,1%), o que confirma que o log é "markoviano". (b) No real o LSTM também só ganha +1,1 pt (79,9% × 78,8%). O empate **não é exclusividade do nosso log**: o log agrava, mas não explica sozinho.
- **Análise complementar (08/12):** todos os 3.205 erros do LSTM no log limpo vêm de dois mecanismos do gerador: ordem entre ramos paralelos (58%) e sorteios XOR (42%). Nas transições sem escolha o acerto é de cerca de 100%.

## H3 — Parte da queda com ruído vem do tratamento T2 ✅
- **Quando surgiu:** 16/11, ao preparar os logs ruidosos para o algoritmo.
- **Hipótese:** reordenar os eventos pelo fim (T2), necessário porque o algoritmo não aceita tempo decrescente, troca a ordem das atividades e derruba a acurácia por conta própria.
- **Como testamos:** cada componente do ruído aplicado separadamente, medindo o Markov (`scripts/psp_ablacao_ruido.py`).
- **O que a refutaria:** o T2 sozinho não reduzir a acurácia.
- **Resultado:** confirmada. O T2 sozinho custa cerca de 6 pt no N10 e 17 pt no N30. Ficou sem teste o mesmo efeito **sobre o LSTM**.

## H4 — A queda com ruído vem mais do teste do que do treino 🟡
- **Quando surgiu:** 02/12, com a avaliação dos modelos ruidosos também no log limpo (psp3).
- **Hipótese:** o modelo treinado com ruído aprende quase tão bem quanto o limpo; a acurácia baixa vem sobretudo de o **alvo** de teste estar sujo.
- **Como testamos:** treino N10/N30 → teste no N00 limpo.
- **O que a refutaria:** o modelo treinado com ruído também ir mal no teste limpo.
- **Resultado:** parcial. Treinado no N10, o modelo perde só ~3 pt no limpo (79,2% × 82,3%); no N30 perde ~16 pt. No tempo restante, treinar no ruidoso e testar no limpo também melhora (N30: 1,41 → 1,24 d). **Falta a outra combinação: treino limpo → teste ruidoso** (exige PyTorch).

## H5 — O sintético serve de treino para um log real ❌
- **Quando surgiu:** 02/12.
- **Hipótese:** um modelo treinado só no log sintético consegue prever o BPI 2017.
- **Como testamos:** treino no N00/N10/N30, teste no BPI inteiro. As atividades foram alinhadas pela posição média no caso, com 20 mapeamentos aleatórios como controle.
- **O que a refutaria:** acurácia próxima à de um modelo treinado no próprio BPI (79,9%).
- **Resultado:** refutada. 17–18% de acurácia (abaixo do Markov, 22–24%), e 68–87% dos acertos vêm dos prefixos 2–5, onde o alinhamento força os dois começos a coincidir. O tempo não transfere (Spearman ≤ 0,12). Treinar com ruído não ajudou no real.

## H6 — O valor do caso melhora a previsão ✅
- **Quando surgiu:** 17/11 (diagnóstico do Markov). No gerador, o valor do caso muda as probabilidades de três sorteios (W, M e R).
- **Como testamos:** Markov com e sem o valor (atividade); sistema de transição com e sem o valor (tempo restante, B3 × B4).
- **O que a refutaria:** nenhum ganho com o atributo.
- **Resultado:** confirmada nas tabelas: +2 pt na atividade (81,1% → 83,0%) e −7% no MAE do tempo restante (1,05 → 0,98 d no N00). A primeira tentativa no LSTM (`experimentos/03_valor_do_caso/`) parou na época 2, sem resultado.
- **Teste no LSTM (13/12, [06](experimentos/06_tempo_restante_direto.md)):** o valor do caso entrou como feature no LSTM com previsão direta do tempo restante (3 sementes, N00). O MAE caiu de 0,883 para 0,853 d (−3%, cerca de 1,5 vez o desvio entre sementes), e o modelo ficou 4% à frente do B4 pela mediana, a tabela com a mesma informação. **Confirmada também no LSTM, com efeito pequeno**: menor que nas tabelas (−7%), o que sugere que o LSTM já extraía parte da informação do histórico. Não testado no N30.

## H7 — A fraqueza do LSTM no tempo restante é culpa do log e do ruído ❌
- **Quando surgiu:** 08/12, depois da parte 1 do tempo: o LSTM empatou com tabelas no limpo e perdeu para elas com ruído.
- **Hipótese:** os nossos logs (e o ruído) são ruins para o LSTM; num log "de verdade" ele iria bem.
- **Como testamos:** as mesmas baselines no BPI 2017 real, com os mesmos 6.000 casos de treino e os mesmos 800 casos de teste do LSTM `REAL_ref`.
- **O que a refutaria:** no real, o LSTM também empatar com as tabelas ou perder para elas.
- **Resultado:** refutada como causa principal. No real o LSTM também **perde** para o sistema de transição (8,34 × 7,44 d). O log e o ruído contribuem (H2, H3), mas a fraqueza no tempo é do método. Ressalva: o `REAL_ref` teve só 15 épocas e 1 semente.

## H8 — A causa é somar o sufixo previsto passo a passo 🟡
- **Quando surgiu:** 08/12, como explicação de H7 e do viés de −0,89 d do LSTM (as tabelas têm viés ≈ 0).
- **Hipótese:** o tempo restante do LSTM é a soma dos tempos de cada passo do sufixo que ele mesmo previu. Erros de sequência viram erros de tempo e se acumulam; com ruído, a sequência erra mais e a soma também.
- **Como testar:** treinar o LSTM com uma saída que prevê o **tempo restante diretamente** e comparar com as baselines (B3/B4) e com o LSTM atual, nos mesmos casos.
- **O que a refutaria:** a previsão direta não reduzir o viés nem o MAE.
- **Como testamos (13/12, [06](experimentos/06_tempo_restante_direto.md)):** terceira saída no LSTM, com perda MAE, que prevê o tempo restante diretamente; o mesmo modelo é avaliado das duas formas (direto × soma do sufixo); 3 sementes em N00 e N30. Como a perda MAE leva à mediana, criamos baselines B0, B3 e B4 **pela mediana** para comparar de forma justa.
- **Resultado:** parcial.
  - **Confirmada no sentido estrito:** a previsão direta reduz o MAE em 12% no N00 (1,007 → 0,883 d) e em 28% no N30 (1,401 → 1,011 d), e o viés de −0,84 para −0,55 d no N00.
  - **Contra tabelas pela mediana com a mesma informação, o ganho é pequeno no limpo:** 8% sobre o B3 pela mediana, e empate com o B4 pela mediana, que conhece o valor do caso (0,883 × 0,892). No ruidoso, o direto fica 10% à frente da melhor tabela (1,011 × 1,130).
  - **O viés não chega perto de zero:** −0,55 d, como o das tabelas pela mediana (−0,47 d). É efeito da perda escolhida, não do modo de cálculo.
  - A fragilidade do LSTM ao ruído (H7, [05a](experimentos/05a_tempo_restante_baselines.md)) era quase toda da soma do sufixo.

## H9 — Boa parte do erro no início do caso é aleatoriedade irredutível ⏳
- **Quando surgiu:** 08/12, ao ver que no início e no meio do caso nenhum previsor vai muito além do chute da média.
- **Hipótese:** sorteios de caminho, filas e expediente tornam o tempo restante, no começo do caso, em grande parte imprevisível para qualquer modelo.
- **Como testar:** com o simulador do grupo, re-simular centenas de vezes o restante de casos em andamento e medir a variação. Isso dá o erro de um previsor perfeito (o teto).
- **O que a refutaria:** o teto ficar muito abaixo do erro das baselines no início do caso. Isso indicaria que há informação a explorar.
