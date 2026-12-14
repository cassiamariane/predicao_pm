# Predição do tempo de conclusão de casos: do log sintético ao BPI Challenge 2017

Projeto da disciplina SIN5025 (Mineração de Processos), PPGSI/EACH-USP, 2026/II.
Cássia Mariane Bastos Ribeiro, Luísa Vitória Leite Silva e Marcelo Bindi Leal.

## Organização

```
├── dados/            log sintético S3: limpo, com ruído N10 e N30, casos e métricas
├── gerador/          simulador do processo (atividades A–Z), ruído, validação e testes
├── experimentos/
│   ├── 00_gradient_boosting/        referência com gradient boosting, cenários S1 a S4
│   ├── 01_lstm_original_limpo/      LSTM de Tax et al. (código original), log limpo
│   ├── 02_ruido/                    o mesmo código nos logs N10 e N30
│   ├── 03_valor_do_caso/            LSTM com o valor do caso (treino interrompido, sem resultado)
│   ├── 04_transferencia_bpi/        reimplementação em PyTorch e teste no BPI 2017
│   ├── 05_tempo_restante/           baselines de tempo restante
│   └── 06_tempo_restante_direto/    previsão direta do tempo restante
├── scripts/          preparação dos logs, métricas, Markov e ablação do ruído
├── docs/             documentação de cada experimento e registro de hipóteses
```

Comece por [docs/HIPOTESES.md](docs/HIPOTESES.md), que resume o que foi testado e o que se concluiu.
Os documentos em `docs/experimentos/` têm a mesma numeração das pastas.

## Logs de eventos

- **Sintético:** `dados/log_S3_calendario_limpo.csv` (3.000 casos). Os arquivos `_N10` e `_N30` são as versões com ruído.
- **Real (BPI Challenge 2017):** não incluído pelo tamanho. Baixe em <https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b>,
  salve o arquivo como `../BPI Challenge 2017_1_all/BPI Challenge 2017.xes.gz` (pasta vizinha a este repositório) e rode:

```bash
python scripts/psp_preparar_bpi2017.py
python experimentos/04_transferencia_bpi/codigo/preparar_dados.py
```

## Como executar

Comandos a partir da raiz. Instale com `pip install -r requirements.txt`.

```bash
# gerar o log sintético
python gerador/gerador_bizagi.py --cenario S3_calendario --n 3000 --seed 42 --ruido N10 --saida dados

# testes do gerador e da avaliação (24)
PYTHONPATH=gerador python -m pytest -q gerador experimentos/00_gradient_boosting
#   no PowerShell: $env:PYTHONPATH="gerador"; python -m pytest -q gerador experimentos/00_gradient_boosting

# experimento 00 (grava em saidas/)
python experimentos/00_gradient_boosting/avaliacao.py --seeds 1 2 3 4 5

# experimento 04: treino e avaliação (ver o documento 04, seção 10)
bash experimentos/04_transferencia_bpi/codigo/rodar_experimento.sh

# experimento 05 (baselines_bpi.py exige o BPI preparado)
python experimentos/05_tempo_restante/codigo/baselines_tempo.py
python experimentos/05_tempo_restante/codigo/baselines_bpi.py

# experimento 06
bash experimentos/06_tempo_restante_direto/codigo/rodar_h8.sh
python experimentos/06_tempo_restante_direto/codigo/baselines_mediana.py
```

Os modelos PyTorch já treinados dos experimentos 04 e 06 estão incluídos. Atenção: `rodar_experimento.sh` treina tudo de novo e sobrescreve modelos e resultados; `rodar_h8.sh` pula os modelos que já têm resultado. O treino em CPU é demorado.

**Experimentos 01 a 03:** usam Python 2.7 com Keras 2.1.6 e TensorFlow 1.6, em Linux ou WSL (`requirements-py27.txt`).
Os modelos `.h5` não estão incluídos e são recriados pelo treino.

```bash
PSP_PYTHON=/caminho/do/python2.7 bash experimentos/02_ruido/rodar_experimento.sh N10
```

Para o experimento 01, veja `docs/experimentos/01a_lstm_original_limpo_execucao.md`.

## Limitações

As probabilidades, durações e papéis do gerador são premissas, descritas no relatório e em `gerador/gerador_bizagi.py`, e não foram calibradas com dados reais.
