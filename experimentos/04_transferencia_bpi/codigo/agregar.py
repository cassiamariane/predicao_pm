# -*- coding: utf-8 -*-
"""Agrega resultados/*.json (media e desvio-padrao entre sementes) e imprime tabelas em Markdown.
Uso: python agregar.py > ../resultados/tabelas.md"""
import glob
import json
import os
import re

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = {}
for f in sorted(glob.glob(os.path.join(BASE, 'resultados', '*_s[0-9].json'))) + [os.path.join(BASE, 'resultados', 'REAL_ref.json')]:
    if os.path.exists(f):
        R[os.path.basename(f)[:-5]] = json.load(open(f))
B = json.load(open(os.path.join(BASE, 'resultados', 'baselines_markov.json')))


def grupo(prefixo):
    return [v for k, v in R.items() if k.startswith(prefixo + '_s')]


def ms(vals, fmt='{:.3f}'):
    vals = [v for v in vals if v is not None]
    if not vals:
        return '-'
    if len(vals) == 1:
        return fmt.format(vals[0]) + ' (n=1)'
    return fmt.format(np.mean(vals)) + ' ± ' + fmt.format(np.std(vals)) + f' (n={len(vals)})'


def col(g, teste, chave, sub=None):
    out = []
    for r in g:
        if teste in r:
            x = r[teste][sub] if sub else r[teste]
            out.append(x[chave] if sub is None else x[chave])
    return out


print('### Tabela A - Proxima atividade: treino sintetico -> teste real (BPI 2017, 443.797 prefixos)\n')
print('| Treino | acc (2..n-1) | acc com fim | top-3 | DLS sufixo | 1o simb. sufixo | controle aleatorio | Markov melhor ordem (estrutural) |')
print('|---|---|---|---|---|---|---|---|')
for p in ('N00_log', 'N10_log', 'N30_log', 'N00_linear'):
    g = grupo(p)
    if not g:
        continue
    nome = p.replace('_log', '').replace('_linear', ' (tempo linear, original)')
    mk = B[nome[:3]]['real_estrutural']
    print(f"| {nome} | {ms(col(g, 'real', 'acc_sem_fim'))} | {ms(col(g, 'real', 'acc_com_fim'))} | "
          f"{ms(col(g, 'real', 'top3_sem_fim'))} | {ms([r['real']['sufixo']['dls'] for r in g])} | "
          f"{ms([r['real']['sufixo']['acc_1o_simbolo'] for r in g])} | "
          f"{ms([r['real_aleat']['acc_sem_fim_media'] for r in g])} | {max(mk.values()):.3f} |")

print('\n### Tabela B - Tempo ate o proximo evento no real\n')
print('| Treino | MAE (h) | MAE constante=mediana real (h) | MAE log10(1+s) | Spearman | mediana prevista (s) | mediana real (s) |')
print('|---|---|---|---|---|---|---|')
for p in ('N00_log', 'N10_log', 'N30_log', 'N00_linear'):
    g = grupo(p)
    if not g:
        continue
    print(f"| {p} | {ms(col(g, 'real', 'mae_tempo_h'), '{:.1f}')} | "
          f"{ms([r['real']['mae_tempo_const_mediana_s'] / 3600 for r in g], '{:.1f}')} | "
          f"{ms(col(g, 'real', 'mae_log10_tempo'))} | {ms(col(g, 'real', 'spearman_tempo'))} | "
          f"{ms(col(g, 'real', 'mediana_dt_pred_s'), '{:.0f}')} | {g[0]['real']['mediana_dt_real_s']:.1f} |")

print('\n### Tabela C - Dentro do dominio sintetico (fold3 = casos 2001-3000) - valida o porte\n')
print('| Treino | teste | acc (2..n-1) | acc com fim | DLS | MAE tempo (h) | Spearman |')
print('|---|---|---|---|---|---|---|')
for p in ('N00_log', 'N10_log', 'N30_log', 'N00_linear'):
    g = grupo(p)
    for t in ('sint_proprio', 'sint_limpo'):
        if g and all(t in r for r in g):
            print(f"| {p} | {t} | {ms(col(g, t, 'acc_sem_fim'))} | {ms(col(g, t, 'acc_com_fim'))} | "
                  f"{ms([r[t]['sufixo']['dls'] for r in g])} | {ms(col(g, t, 'mae_tempo_h'), '{:.2f}')} | "
                  f"{ms(col(g, t, 'spearman_tempo'))} |")

if 'REAL_ref' in R:
    x = R['REAL_ref']['real_fold3']
    print('\n### Tabela D - Referencia: treino no proprio BPI (6.000 casos) -> ultimo 1/3 do BPI\n')
    print(f"acc (2..n-1) {x['acc_sem_fim']:.3f} | acc com fim {x['acc_com_fim']:.3f} | top-3 {x['top3_sem_fim']:.3f} | "
          f"DLS {x['sufixo']['dls']:.3f} | MAE tempo {x['mae_tempo_h']:.1f} h (constante: {x['mae_tempo_const_mediana_s'] / 3600:.1f} h) | "
          f"Spearman {x['spearman_tempo']:.3f} | MAE log10 {x['mae_log10_tempo']:.3f} | majoritaria {x['acc_classe_majoritaria']:.3f}")
print('\nMarkov (so atividade): ' + json.dumps({k: (v if not isinstance(v, dict) else {a: round(b, 3) for a, b in v.items()})
                                               for k, v in B.items() if k.startswith('REAL')}))
