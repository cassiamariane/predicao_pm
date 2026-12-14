#!/bin/bash
# Roda o MESMO procedimento do log limpo para um nivel de ruido (N10 ou N30), dentro do WSL (ambiente psp27):
#   train.py -> escolhe o ultimo .h5 salvo (menor val_loss) -> aponta os scripts de avaliacao para ele -> avaliacoes.
# Uso: PSP_PYTHON=/caminho/do/python2.7 bash rodar_experimento.sh N10
N=$1
export TF_CPP_MIN_LOG_LEVEL=3 MPLBACKEND=Agg
PY=${PSP_PYTHON:?defina PSP_PYTHON com o python 2.7 do ambiente psp27}
cd "$(dirname "$0")/$N/code" || exit 1
$PY -u train.py > output_files/train_log.txt 2>&1; echo "train exit $?" > output_files/status.txt
M=$(ls output_files/models | sort -V | tail -1)
echo "modelo escolhido: $M" >> output_files/status.txt
sed -i "s#load_model('output_files/models/[^']*')#load_model('output_files/models/$M')#" evaluate_next_activity_and_time.py evaluate_suffix_and_remaining_time.py
$PY -u evaluate_next_activity_and_time.py > output_files/eval_next_activity_log.txt 2>&1; echo "next exit $?" >> output_files/status.txt
$PY -u evaluate_suffix_and_remaining_time.py > output_files/eval_suffix_log.txt 2>&1; echo "suffix exit $?" >> output_files/status.txt
$PY -u calculate_accuracy_on_next_event.py > output_files/results/accuracy_next_event.txt 2>&1; echo "acc exit $?" >> output_files/status.txt
