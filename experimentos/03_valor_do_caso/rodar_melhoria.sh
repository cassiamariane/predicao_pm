#!/bin/bash
# Melhoria 1 (valor do caso): mesmo procedimento do baseline, dentro do WSL (ambiente psp27):
#   train.py -> escolhe o ultimo .h5 salvo (menor val_loss) -> aponta os scripts de avaliacao para ele -> avaliacoes.
# Uso: bash rodar_melhoria.sh   (PSP_PYTHON opcional; padrao: ~/miniconda3/envs/psp27/bin/python)
export TF_CPP_MIN_LOG_LEVEL=3 MPLBACKEND=Agg
PY=${PSP_PYTHON:-$HOME/miniconda3/envs/psp27/bin/python}
cd "$(dirname "$0")/code" || exit 1
mkdir -p output_files/folds output_files/models output_files/results
$PY -u train.py > output_files/train_log.txt 2>&1; echo "train exit $?" > output_files/status.txt
M=$(ls output_files/models | sort -V | tail -1)
echo "modelo escolhido: $M" >> output_files/status.txt
sed -i "s#load_model('output_files/models/[^']*')#load_model('output_files/models/$M')#" evaluate_next_activity_and_time.py evaluate_suffix_and_remaining_time.py
$PY -u evaluate_next_activity_and_time.py > output_files/eval_next_activity_log.txt 2>&1; echo "next exit $?" >> output_files/status.txt
$PY -u evaluate_suffix_and_remaining_time.py > output_files/eval_suffix_log.txt 2>&1; echo "suffix exit $?" >> output_files/status.txt
echo "fim" >> output_files/status.txt
