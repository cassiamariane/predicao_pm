#!/bin/bash
# Bateria do experimento 06 (H8): 9 modelos, 3 em paralelo x 4 threads. Cada job treina (35 épocas) e avalia.
# Modelos com resultado completo são pulados; os interrompidos são refeitos do zero.
# Uso (a partir desta pasta): bash rodar_h8.sh      Python: variável PY (padrão: python)
cd "$(dirname "$0")"
export PY=${PY:-python}
mkdir -p ../resultados/logs ../modelos
job() {
  nome="$1"; shift
  # modelo já avaliado por completo (tem o .json de resultados) não é refeito
  if [ -f ../resultados/${nome}.json ]; then echo "PULADO $nome (já completo)"; return; fi
  # sobra de execução interrompida: recomeça do zero
  rm -f ../modelos/${nome}.pt ../modelos/${nome}.pt.hist.json ../resultados/logs/${nome}_*.log
  ( $PY -u treinar_h8.py "$@" --nome "$nome" --threads 4 > ../resultados/logs/${nome}_treino.log 2>&1 \
    && $PY -u avaliar_h8.py --modelo "$nome" --threads 4 > ../resultados/logs/${nome}_aval.log 2>&1 \
    && echo "OK $nome" || echo "FALHOU $nome" )
}
export -f job
printf '%s\n' \
  "N00_direto_s1 --log N00 --variante direto --seed 1" \
  "N00_direto_s2 --log N00 --variante direto --seed 2" \
  "N00_direto_s3 --log N00 --variante direto --seed 3" \
  "N30_direto_s1 --log N30 --variante direto --seed 1" \
  "N30_direto_s2 --log N30 --variante direto --seed 2" \
  "N30_direto_s3 --log N30 --variante direto --seed 3" \
  "N00_valor_s1 --log N00 --variante valor --seed 1" \
  "N00_valor_s2 --log N00 --variante valor --seed 2" \
  "N00_valor_s3 --log N00 --variante valor --seed 3" \
| xargs -P 3 -I{} bash -c 'job {}'
echo FIM_DA_BATERIA
