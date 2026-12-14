# -*- coding: utf-8 -*-
"""Treina o PSP (psp3). Uso: python treinar.py --log N00|N10|N30|REAL --seed 1 --tempo log|linear [--epocas 500]
Treino = primeiros 2/3 dos casos (como o original: fold1+fold2); validacao = 20% finais das amostras.
REAL = BPI 2017 (complete) treinado nele mesmo: referencia (limite superior), NAO e a experiencia principal."""
import argparse
import os

import psp3_core as P

ap = argparse.ArgumentParser()
ap.add_argument('--log', required=True, choices=['N00', 'N10', 'N30', 'REAL'])
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--tempo', default='log', choices=['log', 'linear'])
ap.add_argument('--epocas', type=int, default=500)
ap.add_argument('--paciencia', type=int, default=42)
ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--nome', default=None)
ap.add_argument('--max_casos', type=int, default=0, help='limita casos de treino (so referencia REAL)')
a = ap.parse_args()

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
arq = 'bpi2017_proprio.csv' if a.log == 'REAL' else f'sint_{a.log}.csv'
log = P.ler_log(os.path.join(BASE, 'data', arq))
n_tr = int(round(len(log) / 3)) * 2                       # elems_per_fold*2, igual ao original
treino = log.sub(0, n_tr)
if a.max_casos:
    treino = treino.sub(0, a.max_casos)
nome = a.nome or f'{a.log}_{a.tempo}_s{a.seed}'
saida = os.path.join(BASE, 'modelos', nome + '.pt')
print(f'{nome}: {len(treino)} casos de treino (de {len(log)}), W={P.W}, D={P.D}', flush=True)
P.treinar(treino, a.tempo, a.seed, saida, a.epocas, a.paciencia, a.batch, a.threads)
