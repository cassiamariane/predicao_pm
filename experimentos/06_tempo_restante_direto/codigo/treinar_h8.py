# -*- coding: utf-8 -*-
"""Treina um modelo do experimento 06 (H8). Uso:
  python treinar_h8.py --log N00 --variante direto --seed 1 [--epocas 35] [--threads 4] [--max_casos 0]
variante: 'direto' (só a saída nova de tempo restante) | 'valor' (+ valor do caso como entrada, H6).
Treino = casos 1..2000 do log sintético (os mesmos do psp3). Modelo em ../modelos/<log>_<variante>_s<seed>.pt"""
import argparse
import os

import h8_core as H

ap = argparse.ArgumentParser()
ap.add_argument('--log', required=True, choices=['N00', 'N10', 'N30'])
ap.add_argument('--variante', required=True, choices=['direto', 'valor'])
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--epocas', type=int, default=35)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--max_casos', type=int, default=0, help='só para teste rápido')
ap.add_argument('--nome', default=None)
a = ap.parse_args()
tr, _ = H.dividir(H.ler(a.log))
if a.max_casos:
    tr = tr.sub(0, a.max_casos)
nome = a.nome or f'{a.log}_{a.variante}_s{a.seed}'
saida = os.path.join(os.path.dirname(H.AQUI), 'modelos', nome + '.pt')
os.makedirs(os.path.dirname(saida), exist_ok=True)
print(f'{nome}: {len(tr)} casos de treino', flush=True)
H.treinar(tr, H.valores_do_caso() if a.variante == 'valor' else None, a.seed, saida, epocas=a.epocas,
          threads=a.threads, meta_extra={'log': a.log, 'variante': a.variante})
