# -*- coding: utf-8 -*-
"""Linhas de base de Markov (so atividade, sem tempo) para a experiencia treino-sintetico / teste-real.
Protocolo: prefixos k = 2..n-1 (igual ao original, sem o fim de caso).
Saida: resultados/baselines_markov.json
  - treino sintetico (N00/N10/N30, casos 1-2000) -> teste sintetico fold3, teste real (alinhamento estrutural M12)
    e teste real com mapeamentos aleatorios (controle)
  - referencia: treino real (primeiro 2/3 do BPI) -> teste real (ultimo 1/3), sem alinhamento"""
import json
import os

import numpy as np
import pandas as pd

import psp3_core as P

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda f: os.path.join(BASE, 'data', f)
tab = pd.read_csv(D('mapeamento_atividades.csv'))
mapa = dict(zip(tab.ActivityID_real.tolist(), tab.ActivityID_sint.tolist()))
real_est = P.ler_log(D('bpi2017_proprio.csv'), mapa)
prop = P.ler_log(D('bpi2017_proprio.csv'))
res = {}
rng = np.random.default_rng(2024)
sel = np.sort(rng.choice(len(prop), 1500, replace=False))          # mesma semente/tamanho do controle de avaliar.py
ordens = (1, 2, 3, 4)
for nome in ('N00', 'N10', 'N30'):
    L = P.ler_log(D(f'sint_{nome}.csv'))
    n3 = int(round(len(L) / 3))
    tr, te = L.sub(0, 2 * n3), L.sub(2 * n3, len(L))
    r = {'sint_fold3': P.acc_markov(tr, te, ordens), 'real_estrutural': P.acc_markov(tr, real_est, ordens)}
    alea = []
    for _ in range(20):
        m = rng.permutation(P.NV)[:24]
        Lr = P.Log([m[prop.acts[i]] for i in sel], [prop.ts[i] for i in sel], [prop.ids[i] for i in sel])
        alea.append(P.acc_markov(tr, Lr, ordens))
    r['real_aleatorio_media'] = {k: float(np.mean([a[k] for a in alea])) for k in alea[0]}
    r['real_aleatorio_dp'] = {k: float(np.std([a[k] for a in alea])) for k in alea[0]}
    res[nome] = r
    print(nome, json.dumps(r), flush=True)
cut = int(round(len(prop) / 3)) * 2
res['REAL_ref'] = P.acc_markov(prop.sub(0, cut), prop.sub(cut, len(prop)), ordens)
print('REAL_ref', res['REAL_ref'])
cls = np.bincount(np.concatenate([a[2:] for a in prop.sub(cut, len(prop)).acts]), minlength=P.NV)
res['REAL_majoritaria_teste'] = float(cls.max() / cls.sum())
json.dump(res, open(os.path.join(BASE, 'resultados', 'baselines_markov.json'), 'w'), indent=1)
