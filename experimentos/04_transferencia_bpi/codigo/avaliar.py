# -*- coding: utf-8 -*-
"""Avalia um modelo psp3. Uso: python avaliar.py --modelo N00_log_s1 [--n_sufixo 1500] [--n_controle 20]
Saida: resultados/<modelo>.json
Testes:
  sint_proprio : fold3 (casos 2001-3000) do mesmo log sintetico do treino (reproduz o protocolo original)
  sint_limpo   : fold3 do log sintetico LIMPO (N00) - separa "ruido no teste" de "ruido no treino"
  real         : BPI 2017 (complete) INTEIRO (31.509 casos, nunca visto no treino), alinhamento estrutural [M12]
  real_aleat   : mesmo teste com N mapeamentos ALEATORIOS (controle: o alinhamento estrutural supera o acaso?)
  sufixo       : DLS, 1o simbolo e tempo restante em amostra de casos do teste
Para o modelo REAL (referencia) o teste e o ultimo 1/3 do BPI, sem alinhamento."""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import psp3_core as P

ap = argparse.ArgumentParser()
ap.add_argument('--modelo', required=True)
ap.add_argument('--n_sufixo', type=int, default=1500)
ap.add_argument('--n_controle', type=int, default=20)
ap.add_argument('--n_casos_controle', type=int, default=4000)
ap.add_argument('--threads', type=int, default=8)
a = ap.parse_args()
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda f: os.path.join(BASE, 'data', f)
P.fixar_semente(123, a.threads)
modelo, esc, meta = P.carregar_modelo(os.path.join(BASE, 'modelos', a.modelo + '.pt'))
treino_real = a.modelo.startswith('REAL')
res = {'modelo': a.modelo, 'meta': meta, 'escala': vars(esc)}


def rodar(log, nome, sufixo=True, n_suf=a.n_sufixo):
    t0 = time.time()
    S = P.Amostras(log, esc, kmin=2, incluir_fim=True)
    pa, top3, pt = P.prever_proxima(modelo, S)
    r = P.metricas_proxima(S, pa, top3, pt)
    # linha de base de tempo: constante = mediana do dt do PROPRIO teste (limite favoravel a ela)
    sem = S.ks < S.n[S.ci]
    r['mae_tempo_const_mediana_s'] = float(np.abs(S.dt_seg[sem] - np.median(S.dt_seg[sem])).mean())
    cls = np.bincount(S.ya[sem], minlength=P.NV + 1)
    r['acc_classe_majoritaria'] = float(cls.max() / cls.sum())
    r['por_k'] = {int(k): float((pa == S.ya)[(S.ks == k) & sem].mean()) for k in range(2, 10)}
    if sufixo:
        rng = np.random.default_rng(7)
        sel = np.sort(rng.choice(len(log), min(n_suf, len(log)), replace=False))
        sub = P.Log([log.acts[i] for i in sel], [log.ts[i] for i in sel], [log.ids[i] for i in sel])
        df = P.prever_sufixo(modelo, sub, esc)
        r['sufixo'] = {'n_casos': int(len(sub)), 'n_prefixos': int(len(df)), 'dls': float(df.dls.mean()),
                       'acc_1o_simbolo': float(df.prim_ok.mean()),
                       'len_real_media': float(df.len_real.mean()), 'len_pred_media': float(df.len_pred.mean()),
                       'mae_tempo_restante_s': float((df.resto_real_s - df.resto_pred_s).abs().mean()),
                       'mae_tempo_restante_d': float((df.resto_real_s - df.resto_pred_s).abs().mean() / 86400)}
    r['segundos'] = time.time() - t0
    res[nome] = r
    print(nome, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('por_k', 'sufixo')}, flush=True)
    if sufixo:
        print('   sufixo', {k: round(v, 4) for k, v in r['sufixo'].items()}, flush=True)


if treino_real:
    log = P.ler_log(D('bpi2017_proprio.csv'))
    cut = int(round(len(log) / 3)) * 2
    rodar(log.sub(cut, len(log)), 'real_fold3')
else:
    log_tr = a.modelo.split('_')[0]

    def f3(n):
        L = P.ler_log(D(f'sint_{n}.csv'))
        return L.sub(int(round(len(L) / 3)) * 2, len(L))

    rodar(f3(log_tr), 'sint_proprio')
    if log_tr != 'N00':
        rodar(f3('N00'), 'sint_limpo')
    tab = pd.read_csv(D('mapeamento_atividades.csv'))
    mapa = dict(zip(tab.ActivityID_real.tolist(), tab.ActivityID_sint.tolist()))
    real_est = P.ler_log(D('bpi2017_proprio.csv'), mapa)
    rodar(real_est, 'real')
    # controle: mapeamentos aleatorios (injecao 24 -> 26 ids), em subamostra fixa de casos
    rng = np.random.default_rng(2024)
    sel = np.sort(rng.choice(len(real_est), a.n_casos_controle, replace=False))
    prop = P.ler_log(D('bpi2017_proprio.csv'))
    accs = []
    for _ in range(a.n_controle):
        m = rng.permutation(P.NV)[:24]                       # id real r (0-based) -> sintetico m[r]
        L = P.Log([m[prop.acts[i]] for i in sel], [prop.ts[i] for i in sel], [prop.ids[i] for i in sel])
        S = P.Amostras(L, esc, kmin=2, incluir_fim=True)
        pa, top3, pt = P.prever_proxima(modelo, S)
        accs.append(P.metricas_proxima(S, pa, top3, pt)['acc_sem_fim'])
    Lest = P.Log([real_est.acts[i] for i in sel], [real_est.ts[i] for i in sel], [real_est.ids[i] for i in sel])
    S = P.Amostras(Lest, esc, kmin=2, incluir_fim=True)
    pa, top3, pt = P.prever_proxima(modelo, S)
    est = P.metricas_proxima(S, pa, top3, pt)['acc_sem_fim']
    res['real_aleat'] = {'n_mapeamentos': a.n_controle, 'n_casos': a.n_casos_controle,
                         'acc_sem_fim_media': float(np.mean(accs)), 'acc_sem_fim_dp': float(np.std(accs)),
                         'acc_sem_fim_min': float(np.min(accs)), 'acc_sem_fim_max': float(np.max(accs)),
                         'acc_estrutural_na_mesma_amostra': float(est)}
    print('real_aleat', res['real_aleat'], flush=True)
os.makedirs(os.path.join(BASE, 'resultados'), exist_ok=True)
json.dump(res, open(os.path.join(BASE, 'resultados', a.modelo + '.json'), 'w'), indent=1)
