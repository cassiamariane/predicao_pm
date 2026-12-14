#!/bin/bash
# Bateria completa treino-sintetico / teste-real. 3 jobs em paralelo x 4 threads (12 nucleos).
# Cada job: treina (<=35 epocas, orcamento de CPU) e avalia. Logs em ../resultados/logs/.
# Uso: bash rodar_experimento.sh   (a partir de experimentos/04_transferencia_bpi/codigo)
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p ../resultados/logs ../modelos
EP=35
job() {
  nome="$1"; shift
  ( $PY treinar.py "$@" --nome "$nome" --threads 4 > ../resultados/logs/${nome}_treino.log 2>&1 \
    && $PY avaliar.py --modelo "$nome" --threads 4 --n_sufixo 800 --n_controle 20 --n_casos_controle 1500 \
         > ../resultados/logs/${nome}_aval.log 2>&1 )
}
export -f job; export PY EP
# ordem: primeiro o essencial (seed 1 de cada log + ablacao do tempo + referencia real), depois seeds 2 e 3
printf '%s\n' \
  "N00_log_s1 --log N00 --seed 1 --tempo log --epocas $EP" \
  "N10_log_s1 --log N10 --seed 1 --tempo log --epocas $EP" \
  "N30_log_s1 --log N30 --seed 1 --tempo log --epocas $EP" \
  "N00_linear_s1 --log N00 --seed 1 --tempo linear --epocas $EP" \
  "REAL_ref --log REAL --seed 1 --tempo log --epocas 15 --batch 256 --max_casos 6000" \
  "N00_log_s2 --log N00 --seed 2 --tempo log --epocas $EP" \
  "N10_log_s2 --log N10 --seed 2 --tempo log --epocas $EP" \
  "N30_log_s2 --log N30 --seed 2 --tempo log --epocas $EP" \
  "N00_log_s3 --log N00 --seed 3 --tempo log --epocas $EP" \
  "N10_log_s3 --log N10 --seed 3 --tempo log --epocas $EP" \
  "N30_log_s3 --log N30 --seed 3 --tempo log --epocas $EP" \
| xargs -P 3 -I{} bash -c 'job {}'
echo FIM_DA_BATERIA
