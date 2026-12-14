# ProcessSequencePrediction — Execução e resultados no log `log_S3_calendario`

> Execução do algoritmo de Tax et al. (2017, [arXiv:1612.02130](https://arxiv.org/abs/1612.02130)) no log limpo e resultados obtidos.
> Interpretação do resultado à luz do log sintético (qualidade do log, o que foi desenhado e o que apareceu, inconsistências): [01b_lstm_original_limpo_interpretacao.md](01b_lstm_original_limpo_interpretacao.md).
> Execução feita em 15–16/11/2026. Pasta do algoritmo: [experimentos/01_lstm_original_limpo/](../../experimentos/01_lstm_original_limpo/).

## 1. Resumo

O algoritmo do artigo (Tax et al., 2017) foi executado **sem alterar a arquitetura, os hiperparâmetros nem a lógica** sobre o log sintético [dados/log_S3_calendario_limpo.csv](../../dados/log_S3_calendario_limpo.csv). Treinou-se um modelo LSTM multi-tarefa (atividade + tempo) com os 2/3 iniciais dos casos e avaliou-se no 1/3 final (1.000 casos nunca vistos).

| Resultado (fold de teste, 1.000 casos, 17.456 prefixos) | Valor |
|---|---|
| Acurácia da próxima atividade | **81,6 %** |
| MAE do tempo até o próximo evento | 8.446 s (**2,35 h**; mediana 0,13 h) |
| Similaridade do sufixo (DLS) | **0,691** |
| MAE do tempo restante (como o script original calcula) | 5,39 dias — ver seção 5.4, esse valor está inflado por uma escala do script |

## 2. Dados de entrada

### 2.1 O log original
[dados/log_S3_calendario_limpo.csv](../../dados/log_S3_calendario_limpo.csv): 58.360 eventos, 3.000 casos, 11 colunas (`CaseID, Activity, Visit, Ready_Timestamp, Start_Timestamp, End_Timestamp, Resource, Resource_Role, Work_Min, Queue_Len_At_Ready, Case_Value`).

| Característica | Valor |
|---|---|
| Atividades distintas | 26 (letras A–Z) |
| Eventos por caso | mín. 14 · média 19,5 · máx. 35 |
| Variantes (sequências distintas) | 1.179 (a mais frequente cobre 60 casos) |
| Ciclo do caso | mín. 0,16 d · média 2,82 d · mediana 2,54 d · máx. 15,17 d |
| Período | 01/10/2026 a 04/10/2028 |
| Ordenação | por `CaseID` crescente e cronológica dentro do caso (verificado) |
| Valores ausentes | nenhum |

### 2.2 Conversão para o formato do algoritmo
O script [psp_preparar_log.py](../../scripts/psp_preparar_log.py) (novo, **fora** do código do algoritmo) gera [data/log_S3_calendario.csv](../../experimentos/01_lstm_original_limpo/data/log_S3_calendario.csv) com as 3 colunas exigidas:

| Coluna de saída | Origem |
|---|---|
| `CaseID` | `CaseID` |
| `ActivityID` | `Activity` mapeada em ordem alfabética: A→1, B→2, …, Z→26 |
| `CompleteTimestamp` | `End_Timestamp` (término da atividade), truncado em segundos (`%Y-%m-%d %H:%M:%S`) |

Decisões a registrar: (i) usa-se o **término** do evento (o artigo trabalha com o *timestamp* de conclusão); (ii) a fração de segundo é descartada (o código só lê segundos); (iii) as demais colunas (recurso, fila, valor do caso…) **não** são usadas pelo algoritmo.

### 2.3 Divisão em folds (feita pelo próprio `train.py`)

| Fold | Casos | Papel |
|---|---|---|
| fold1 + fold2 | `CASE_00001` – `CASE_02000` | treino (80 %) e validação (20 % finais) |
| fold3 | `CASE_02001` – `CASE_03000` | **teste** |

Observação sobre o teste: **289 das 1.000 variantes do teste não existem no treino**, então o modelo é avaliado também em caminhos inéditos.

## 3. Ambiente de execução

### 3.1 Por que não foi um ambiente simples
O código é **Python 2** e usa APIs do Keras de 2017. As versões foram escolhidas para **preservar o algoritmo sem editar o código**:

| Componente | Versão | Motivo |
|---|---|---|
| Sistema | **WSL2 (Ubuntu 24.04)** | o TensorFlow não tem versão para Python 2.7 no Windows (nem no pip nem no conda) |
| Python | 2.7.15 (conda-forge, ambiente `psp27`) | `izip`, `unichr`, `map` etc. |
| numpy | 1.13.3 | `np.set_printoptions(threshold=np.nan)` do `train.py` é recusado pelo numpy ≥ 1.14 |
| TensorFlow | 1.6.0 (CPU) | mais antigo da faixa exigida pelo Keras ≥ 2.1.6 que importa **sem avisos de ABI** com numpy 1.13.3 (1.5.1, 1.7.1, 1.8.0, 1.10 e 1.15 emitiam avisos) |
| Keras | 2.1.6 | `ReduceLROnPlateau(min_delta=…)` só existe a partir daí (≤ 2.1.5 dá `TypeError`) |
| h5py / scikit-learn / matplotlib | 2.10.0 / 0.20.4 / 2.2.5 | dependências das avaliações |
| `distance`, `jellyfish` 0.6.1, `unicodecsv` | — | distâncias Levenshtein/Damerau e leitura CSV (`jellyfish._jellyfish` é o módulo importado pelo script) |
| Hardware | CPU, 12 núcleos, sem GPU | o artigo usou GPU Tesla K80 |

Backend: **TensorFlow**. O Keras ≥ 2.1.x com backend Theano **ignora** o `dropout=0.2`; isso alteraria o modelo, por isso o Theano foi descartado.

### 3.2 Becos sem saída (registrados para não repetir)

| Tentativa | Resultado |
|---|---|
| TF 1.x via pip/conda no Python 2.7 do Windows | nenhuma versão disponível |
| Keras 2.2.4 + Theano (Windows) | treina, mas **sem dropout** (aviso do Keras); abandonado por fidelidade |
| Keras 2.1.6 + Theano (Windows) | mesmo aviso; além disso o compilador g++ do conda falha (*internal compiler error: Segmentation fault*) |
| numpy ≥ 1.14 | `ValueError: threshold must be numeric and non-NAN` no `train.py` |
| TF 1.15 / 1.10 + numpy 1.13 | importa, mas com `RuntimeError: module compiled against API version 0xc` |
| Keras 2.2.4 + TF 1.4.1 | `while_loop() got an unexpected keyword argument 'maximum_iterations'` |
| Keras 2.1.3–2.1.5 + TF 1.4.1 | `ReduceLROnPlateau … unexpected keyword argument 'min_delta'` |
| Keras 2.1.6 + TF 1.4.1 | `softmax() got an unexpected keyword argument 'axis'` |
| **Keras 2.1.6 + TF 1.6.0 + numpy 1.13.3** | **funciona** (combinação final) |

(O `grpcio` precisou ser fixado em 1.30.0, a última versão com *wheel* para Python 2.7.) O ambiente `psp27` criado no Windows (Anaconda) permanece intacto, mas **não é usado**.

### 3.3 Validação antes do treino completo
[psp_validar_ambiente.py](../../scripts/psp_validar_ambiente.py) confirma as versões e que o **dropout está ativo**: com `dropout=0.2`, duas passagens em modo treino sobre a mesma entrada divergem (diferença máxima 0,34); em modo inferência são idênticas; com `dropout=0.0` não há variação. Em seguida o próprio `train.py` foi executado por ~10 minutos como teste (3 épocas completas, `val_loss` 1,44 → 1,22) antes do treino real.

## 4. Passo a passo para reproduzir

Pré-requisito: WSL com Miniconda (`~/miniconda3`) e o ambiente `psp27` descrito acima.

```bash
# 0) (Windows) gerar o log no formato do algoritmo
python scripts/psp_preparar_log.py                       # cria experimentos/01_lstm_original_limpo/data/log_S3_calendario.csv

# 1) (WSL) validar ambiente
export TF_CPP_MIN_LOG_LEVEL=3
PY=~/miniconda3/envs/psp27/bin/python
$PY scripts/psp_validar_ambiente.py

# 2) treino (a partir de code/, caminhos são relativos)
cd experimentos/01_lstm_original_limpo/code
$PY -u train.py > output_files/train_log.txt 2>&1

# 3) escolher o último .h5 gerado e apontá-lo nos dois scripts de avaliação
#    (editar a linha load_model(...) em evaluate_*.py)

# 4) avaliações (matplotlib em modo sem tela)
export MPLBACKEND=Agg
$PY -u evaluate_next_activity_and_time.py
$PY -u evaluate_suffix_and_remaining_time.py
$PY -u calculate_accuracy_on_next_event.py       # ver seção 5.5: devolve 0,0 por defeito do script

# 5) (Windows) métricas corrigidas
python scripts/psp_metricas.py
```

## 5. Resultados

### 5.1 Treinamento
Registro completo em [train_log.txt](../../experimentos/01_lstm_original_limpo/code/output_files/train_log.txt).

| Item | Valor |
|---|---|
| Amostras | 38.904 (31.123 treino · 7.781 validação) |
| Épocas executadas | **57** (parou por `EarlyStopping`, paciência 42) |
| Tempo por época | ≈ 120–175 s (CPU) → ≈ 2 h no total |
| Melhor época | **15** — `val_loss` **1,0887** (atividade 0,3574 · tempo 0,7313) |
| Época 1 | `val_loss` 1,3579 (atividade 0,4610 · tempo 0,8969) |
| Modelo escolhido | model_15-1.09.h5 |
| Checkpoints salvos | 8 (épocas 1, 2, 3, 4, 6, 7, 10, 15) |

Depois da época 15 o `val_loss` oscila em torno de 1,12 sem superar 1,0887. Note que a perda de validação combina uma entropia cruzada e um MAE normalizado, então não é interpretável como acurácia.

### 5.2 Próxima atividade e tempo (1 passo) — `evaluate_next_activity_and_time.py`
Arquivo: [next_activity_and_time_log_S3_calendario.csv](../../experimentos/01_lstm_original_limpo/code/output_files/results/next_activity_and_time_log_S3_calendario.csv) (17.456 linhas).

| Métrica | Valor |
|---|---|
| Acurácia da próxima atividade (global) | **0,8164** |
| Acurácia média por caso | 0,8150 |
| MAE do tempo até o próximo evento | 8.446 s = 2,35 h (mediana 0,13 h) |

Por faixa de tamanho de prefixo:

| Prefixo | Predições | Acurácia | Comentário |
|---|---|---|---|
| 2–3 | 2.000 | 0,928 | início do processo é quase determinístico |
| 4–7 | 4.000 | 0,674 | **ponto mais difícil** (prefixo 5: 0,458) — onde o processo se ramifica |
| 8–14 | 6.931 | 0,839 | |
| 15 ou mais | 4.525 | 0,858 | |

Os prefixos 11 a 13 têm MAE de tempo alto (1,4 h a 7,9 h) apesar de boa acurácia — nesse trecho há esperas longas até o próximo evento (fila/calendário), que a rede subestima.

### 5.3 Sufixo — `evaluate_suffix_and_remaining_time.py`
Arquivo: [suffix_and_remaining_time_log_S3_calendario.csv](../../experimentos/01_lstm_original_limpo/code/output_files/results/suffix_and_remaining_time_log_S3_calendario.csv) (17.456 linhas).

| Métrica | Valor |
|---|---|
| **DLS** médio (Damerau-Levenshtein Similarity) | **0,691** |
| Acurácia do primeiro símbolo do sufixo | 0,8216 |

| Prefixo | DLS médio |
|---|---|
| 2–3 | 0,610 |
| 4–7 | 0,638 |
| 8–14 | 0,676 |
| 15 ou mais | **0,794** |

Como esperado, quanto maior o prefixo, menos eventos faltam prever e maior a similaridade.

### 5.4 Tempo restante e o problema de escala do script
O script de sufixo reporta MAE do tempo restante de **5,39 dias** (mediana 6,79 d). Esse número é incoerente com o log (ciclo médio de 2,8 d, máximo de 15 d) e a causa está no código original: o modelo é treinado com o tempo normalizado por `divisor` = 12.506 s, mas o script de sufixo multiplica a saída por `divisor3` = 126.805 s — **10,14 × maior**. O tempo predito total fica em média **4,3 × o real**.

Como diagnóstico (sem alterar nenhum script, apenas reescalando as predições já gravadas por `divisor / divisor3`):

| | MAE do tempo restante | Predito / real |
|---|---|---|
| Como o script original calcula | 5,39 d | 4,34 × |
| Diagnóstico com a escala do treino | **1,02 d** | 0,43 × |

Interpretação cautelosa: o diagnóstico mostra que a escala explica a maior parte do erro, mas o resultado reescalado ainda **subestima** (0,43 ×; a rede tende a prever tempos curtos, o que é coerente com o MAE de próxima atividade alto nos prefixos 11–13). **Para a defesa, os números "oficiais" do algoritmo são os do script original; o diagnóstico serve para explicar o desvio.** Não foi verificado se o autor adotou `divisor3` de propósito para outros logs (no Helpdesk as duas escalas podem estar mais próximas); isso fica como hipótese.

### 5.5 `calculate_accuracy_on_next_event.py` — resultado inválido
Gerou [accuracy_next_event.txt](../../experimentos/01_lstm_original_limpo/code/output_files/results/accuracy_next_event.txt) com **`total: 0.0`**. Não é um resultado do modelo: o script compara as colunas 1 e 2 do CSV (`Prefix length` e símbolo real), e desde o commit `0c9d6fb` as colunas relevantes são 2 e 3. **Não foi editado** (fidelidade). A acurácia correta (0,8216 sobre o CSV de sufixo; 0,8164 sobre o de próxima atividade) vem de [psp_metricas.py](../../scripts/psp_metricas.py), que replica a mesma lógica com as colunas certas.

### 5.6 Comparação com o artigo (indicativa, não direta)
Os logs são diferentes (o do artigo são Helpdesk, BPI'12 W e *Environmental permit*), portanto os números **não são comparáveis em valor absoluto**; servem para verificar a ordem de grandeza e o comportamento.

| | Artigo (Helpdesk) | Artigo (BPI'12 W) | Este log sintético |
|---|---|---|---|
| Acurácia da próxima atividade (todos os prefixos) | 0,7118 (config. 3-2-100) | 0,7600 (config. 2-1-100) | **0,8164** |
| DLS do sufixo | 0,7669 | 0,3533 | **0,691** |
| Atividades distintas | 9 | 6 | 26 |
| Casos / eventos | 3.804 / 13.710 | — | 3.000 / 58.360 |

A acurácia aqui é maior que a do artigo, o que é plausível para um log sintético gerado por um modelo de simulação (estrutura mais regular que a de logs reais). O DLS de sufixo (0,69) fica entre os valores do artigo, mais próximo do Helpdesk; o log tem muitas variantes (1.179), o que dificulta o sufixo, e os 26 símbolos tornam o espaço de erro maior.

## 6. Fidelidade ao algoritmo original

### 6.1 O que foi alterado no código do algoritmo
Somente configuração de entrada/saída. Nenhuma linha de lógica, arquitetura ou hiperparâmetro foi tocada. Na cópia deste repositório, também foram removidos comentários sem função (código comentado e rótulos de seção), aqui e nas pastas 02 e 03; o código executável é o mesmo:

| Arquivo | Alteração |
|---|---|
| `train.py`, `evaluate_next_activity_and_time.py`, `evaluate_suffix_and_remaining_time.py`, `calculate_accuracy_on_next_event.py` | `eventlog = "helpdesk.csv"` → `eventlog = "log_S3_calendario.csv"` (o próprio `train.py` documenta que esse é o ponto de troca do log) |
| `evaluate_next_activity_and_time.py`, `evaluate_suffix_and_remaining_time.py` | `load_model('output_files/models/model_89-1.50.h5')` → `model_15-1.09.h5` (modelo treinado aqui) |

Também: removido o modelo de exemplo `model_89-1.50.h5` do autor (não é do nosso treino) e os três `.gitignore` de `output_files/` (que ocultariam os resultados do git).

### 6.2 O que foi adicionado (fora do código do algoritmo)

| Arquivo | Função |
|---|---|
| [psp_preparar_log.py](../../scripts/psp_preparar_log.py) | converte o log para o formato do algoritmo |
| [psp_validar_ambiente.py](../../scripts/psp_validar_ambiente.py) | valida versões e dropout |
| [psp_metricas.py](../../scripts/psp_metricas.py) | métricas com colunas corretas |
| `output_files/` | folds, modelos (`.h5`), logs de treino/avaliação e resultados |

### 6.3 Diferenças de ambiente em relação ao artigo
CPU em vez de GPU; Keras 2.1.6 / TensorFlow 1.6 (o artigo não informa versões); nenhuma semente aleatória fixada — **reexecutar o treino dará números próximos, não idênticos**.

## 7. Limitações

1. **Execução única** (sem sementes, sem repetições): os números são de um treino; não há intervalo de confiança.
2. **Log sintético:** a acurácia mais alta que a do artigo não demonstra superioridade do método, e sim a regularidade do log.
3. **Só atividade e tempo:** o algoritmo ignora recurso, papel e valor do caso, que existem no log e podem influenciar o processo (por exemplo, `Case_Value`).
4. **Tempo restante:** usar o valor oficial (5,39 d) com a ressalva da escala (seção 5.4), ou o diagnóstico (1,02 d) claramente rotulado como tal.
5. **Defeito do script de acurácia:** o 0,0 não deve ser citado.
6. **Variantes inéditas:** 28,9 % dos casos de teste seguem caminhos que não aparecem no treino, o que ajuda a explicar os erros de sufixo.
7. **Teste = fold final por posição:** o algoritmo assume que o arquivo está em ordem cronológica de início de caso (verdadeiro neste log).

## 8. Inventário de artefatos

| Caminho | Conteúdo |
|---|---|
| `experimentos/01_lstm_original_limpo/code/output_files/train_log.txt` | log do treino (57 épocas) |
| `.../models/model_*.h5` | 8 checkpoints; usado: `model_15-1.09.h5` |
| `.../folds/fold{1,2,3}.csv` | folds gerados pelo `train.py` |
| `.../eval_next_activity_log.txt`, `eval_suffix_log.txt`, `eval_status.txt` | logs e status das avaliações |
| `.../results/next_activity_and_time_log_S3_calendario.csv` | predições de 1 passo |
| `.../results/suffix_and_remaining_time_log_S3_calendario.csv` | sufixos e tempo restante |
| `.../results/accuracy_next_event.txt` | **inválido** (seção 5.5) |
