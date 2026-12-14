# Experimento 06 — Tempo restante direto (hipótese H8)

> Continuação de [05a](05a_tempo_restante_baselines.md) e [05b](05b_tempo_restante_culpa_do_log.md). Hipóteses: **H8** e **H6** em [HIPOTESES.md](../HIPOTESES.md).
> Código em [experimentos/06_tempo_restante_direto/codigo/](../../experimentos/06_tempo_restante_direto/codigo/). O psp3 ([04](04_transferencia_bpi.md)) **não foi alterado**: o código novo importa dele a leitura do log, as escalas e os blocos do modelo.

## 1. Pergunta

Nos experimentos 05a e 05b, o LSTM perdeu para um sistema de transição simples no tempo restante, tanto no nosso log quanto no BPI real, e subestimou o tempo em quase 1 dia. A hipótese **H8** é que a causa está no **modo de calcular** o tempo restante: o modelo prevê o próximo evento, se realimenta com a própria previsão e **soma os tempos passo a passo**. Erros de sequência viram erros de tempo e se acumulam.

**Teste:** dar ao LSTM uma saída que prevê o tempo restante **diretamente** a partir do prefixo e comparar, **no mesmo modelo treinado**, as duas formas de obter o tempo restante.

**O que refutaria a H8:** a previsão direta não reduzir o viés nem o MAE em relação à soma do sufixo.

## 2. O que muda em relação ao psp3

| ID | Mudança | Motivo |
|---|---|---|
| H8-1 | **Terceira saída:** mais uma LSTM especializada (100 neurônios) + Dense(1) para o tempo restante, ao lado das saídas de atividade e de próximo tempo | Mesmo desenho do artigo (1 LSTM compartilhada + 1 especializada por tarefa) |
| H8-2 | **Alvo:** segundos até o fim do caso ÷ média do tempo restante no treino (escala linear). **Perda MAE**; perda total = CE + MAE(próximo tempo) + MAE(tempo restante), pesos 1:1:1 | A MAE estima a mediana condicional, o que minimiza diretamente o MAE em dias usado na avaliação. A escala é calculada só no treino |
| H8-3 | **Variante "valor":** o valor do caso (Baixo = 0, Alto = 1) entra como feature extra em cada passo | Testa a H6 no LSTM pela primeira vez (o experimento 03 ficou sem resultado) |
| H8-4 | **Avaliação dupla no mesmo modelo:** (a) direta, pela saída nova; (b) soma do sufixo previsto, com a escala corrigida ([M10]) | Isola o efeito do modo de cálculo: mesmo treino, mesmos pesos compartilhados |

Todo o resto é igual ao psp3: tempo em log1p nas entradas, janela de 36 eventos, Nadam lr 0,002, ReduceLROnPlateau, batch 128, até 35 épocas, validação = 20% finais das amostras, treino = casos 1–2000, teste = casos 2001–3000, prefixos k = 2…n−1.

## 3. Bateria

| Modelo | Log de treino | Variante | Sementes | Testes |
|---|---|---|---|---|
| `N00_direto` | N00 (limpo) | direto | 1, 2, 3 | N00 |
| `N30_direto` | N30 | direto | 1, 2, 3 | N30 e N00 (limpo) |
| `N00_valor` | N00 | direto + valor do caso | 1, 2, 3 | N00 |

Métricas: as mesmas do [05a](05a_tempo_restante_baselines.md) (MAE em dias, erro mediano, viés, % dentro de ±0,5 dia, MAE por fase), mais a acurácia da próxima atividade (para ver se a saída nova atrapalha a outra tarefa). A avaliação usa o teste completo (1.000 casos), e não a amostra de 800 do psp3.

Execução: Python 3.13, PyTorch 2.13 CPU (as mesmas versões do experimento 04), 3 treinos em paralelo × 4 threads.

## 4. Resultados

Bateria completa em 13/12 (9 modelos, 3 sementes por configuração). Tabelas completas em [tabelas_h8.md](../../experimentos/06_tempo_restante_direto/resultados/tabelas_h8.md); números brutos nos JSONs de [resultados/](../../experimentos/06_tempo_restante_direto/resultados/). Teste = casos 2001–3000 (fold completo), prefixos k = 2…n−1. LSTM em média ± desvio-padrão das 3 sementes.

### 4.1 Uma régua justa: baselines pela mediana

A saída nova é treinada com **perda MAE**, e o valor que minimiza o erro absoluto é a **mediana** condicional. As baselines do [05a](05a_tempo_restante_baselines.md) preveem a **média** do grupo. Como o tempo restante é assimétrico (no teste do N00, média de 1,56 d e mediana de 1,05 d), a média perde no MAE por construção, e parte da vantagem do LSTM direto seria só "mediana × média".

Por isso criamos [baselines_mediana.py](../../experimentos/06_tempo_restante_direto/codigo/baselines_mediana.py): B0, B3 e B4 iguais aos do 05a (mesmos logs, prefixos, recuos e métricas, importados de `baselines_tempo.py`, que não foi alterado), mas prevendo a mediana do grupo. O script recalcula as versões pela média e confere que batem com o 05a. Só a troca reduz o MAE do B4 de 0,987 para 0,892 d (−10%) e leva o viés de −0,05 para −0,47 d.

### 4.2 N00 (treino e teste limpos)

| Previsor | MAE (d) | Viés (d) | % em ±0,5 d | MAE início | MAE meio | MAE fim | Acurácia próx. ativ. |
|---|---|---|---|---|---|---|---|
| LSTM soma do sufixo | 1,007 ± 0,026 | −0,84 | 51,8% | 1,398 | 1,251 | 0,439 | 82,7% |
| **LSTM direto** | **0,883 ± 0,008** | −0,55 | 55,5% | 1,189 | 1,082 | 0,430 | 82,7% |
| **LSTM direto + valor do caso** | **0,853 ± 0,021** | −0,45 | 53,0% | **1,131** | **1,055** | 0,421 | 83,5% |
| B0 média global | 1,262 | −0,03 | 25,0% | 1,311 | 1,186 | 1,302 | — |
| B4 transição + valor, média | 0,987 | −0,05 | 40,6% | 1,236 | 1,163 | 0,603 | — |
| B3 transição, mediana | 0,962 | −0,54 | 47,0% | 1,297 | 1,198 | 0,447 | — |
| B4 transição + valor, mediana | 0,892 | −0,47 | 49,1% | 1,197 | 1,109 | 0,422 | — |

### 4.3 N30 (treino ruidoso)

| Previsor | Teste N30: MAE (d) | Viés (d) | MAE início | MAE meio | MAE fim | Teste N00 (limpo): MAE (d) |
|---|---|---|---|---|---|---|
| LSTM soma do sufixo | 1,401 ± 0,032 | −1,37 | 1,926 | 1,710 | 0,711 | 1,223 ± 0,036 |
| **LSTM direto** | **1,011 ± 0,009** | −0,53 | **1,274** | **1,195** | **0,635** | **0,947 ± 0,005** |
| B4 transição + valor, média | 1,166 | −0,09 | 1,372 | 1,318 | 0,863 | 1,054 |
| B3 transição, mediana | 1,147 | −0,36 | 1,428 | 1,330 | 0,758 | 0,998 |
| B4 transição + valor, mediana | 1,130 | −0,33 | 1,378 | 1,311 | 0,765 | 0,958 |

Acurácia da próxima atividade: 31,2% no teste N30 e 65,9% no teste limpo (igual nas duas formas de cálculo, porque é o mesmo modelo).

### 4.4 Leitura

1. **H8 confirmada no sentido estrito: somar o sufixo prejudica o tempo restante.** No mesmo modelo, a previsão direta reduz o MAE em 12% no N00 (1,007 → 0,883 d) e em 28% no N30 (1,401 → 1,011 d), e o viés de −0,84 para −0,55 d no N00. A melhora fica no início e no meio do caso; no fim as duas formas empatam. A saída nova não atrapalha a previsão da próxima atividade.
2. **No log limpo, o LSTM direto ganha por pouco da tabela com a mesma informação.** Sem o valor do caso, é 8% melhor que o B3 pela mediana e empata com o B4 pela mediana, que conhece o valor (0,883 × 0,892). Com o valor do caso (H6), fica 4% à frente do B4 pela mediana (0,853 × 0,892), com vantagem no início e no meio e empate no fim.
3. **No log ruidoso, o LSTM direto é o previsor mais robusto.** Treinado e testado em N30, fica 10% à frente da melhor tabela (1,011 × 1,130), nas três fases e sem conhecer o valor do caso. É a única comparação do projeto em que o LSTM vence uma baseline comparável com folga. A fragilidade ao ruído do 05a (1,41 d, pior que o chute da média) vinha quase toda da soma do sufixo: com 31% de acurácia na próxima atividade, o sufixo previsto sai errado, e os tempos somados também. Explicação provável, **não testada**: as tabelas usam as 3 últimas atividades como estado, que é o que o ruído corrompe, enquanto o LSTM também vê os tempos do prefixo, pouco afetados. Testado no limpo, o modelo treinado em N30 volta a empatar com o B4 pela mediana (0,947 × 0,958).
4. **H6 no LSTM: o valor do caso ajuda pouco (3%, 0,883 → 0,853 d)**, cerca de 1,5 vez o desvio entre sementes. Nas tabelas ajuda mais (B3 → B4: −7%), o que sugere que o LSTM já extraía parte dessa informação do histórico.
5. **O viés não fica perto de zero com perda MAE.** Todos os previsores pela mediana (LSTM direto e tabelas) têm viés entre −0,3 e −0,55 d, porque a mediana fica abaixo da média numa distribuição assimétrica. O critério do 05a ("vencer a melhor baseline **e** ter viés perto de zero") pede estimadores diferentes: pela mediana nada passa no viés, e pela média nada vence a mediana no MAE. O critério precisa escolher qual erro importa para o uso.
6. **O ganho sobre o chute está no fim do caso.** No início, o melhor previsor erra 1,13–1,19 d contra 1,31 d do B0 pela média (cerca de 9–14%); no fim, 0,42–0,43 contra 1,30 d (67%). Isso reforça a suspeita da H9 (aleatoriedade no início), que segue sem teste.

**Limitações:** 3 sementes por configuração; até 35 épocas em CPU; baselines pela mediana só para B0, B3 e B4; o N10 não entrou na bateria; o efeito do valor do caso no N30 não foi testado.

## 5. Como reproduzir

```bash
cd experimentos/06_tempo_restante_direto/codigo
bash rodar_h8.sh                                   # 9 treinos + avaliações (PY=python por padrão); pula modelo já avaliado
python baselines_mediana.py                        # baselines pela mediana (segundos; não precisa de torch)
python agregar_h8.py > ../resultados/tabelas_h8.md
```

| Arquivo | Função |
|---|---|
| [h8_core.py](../../experimentos/06_tempo_restante_direto/codigo/h8_core.py) | Dados com alvo de tempo restante, modelo com a terceira saída, treino e avaliação dupla (marcações `[H8-#]`) |
| [treinar_h8.py](../../experimentos/06_tempo_restante_direto/codigo/treinar_h8.py) / [avaliar_h8.py](../../experimentos/06_tempo_restante_direto/codigo/avaliar_h8.py) | Um modelo / seus testes |
| [rodar_h8.sh](../../experimentos/06_tempo_restante_direto/codigo/rodar_h8.sh), [agregar_h8.py](../../experimentos/06_tempo_restante_direto/codigo/agregar_h8.py) | Bateria (modelo com resultado completo é pulado; interrompido é refeito do zero) e tabelas |
| [baselines_mediana.py](../../experimentos/06_tempo_restante_direto/codigo/baselines_mediana.py) | B0, B3 e B4 pela mediana do grupo (§4.1) |
