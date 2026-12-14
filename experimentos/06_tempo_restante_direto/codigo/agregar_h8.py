# -*- coding: utf-8 -*-
"""Junta os JSONs do experimento 06 numa tabela (média ± desvio das sementes) ao lado das baselines do experimento 05
(fold completo, casos 2001..3000). Uso: python agregar_h8.py > ../resultados/tabelas_h8.md"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(AQUI)
RAIZ = os.path.dirname(os.path.dirname(BASE))
BL = json.load(open(os.path.join(RAIZ, 'experimentos', '05_tempo_restante', 'resultados', 'baselines_tempo.json'),
                    encoding='utf-8'))['resultados']
# baselines pela mediana (baselines_mediana.py): comparação justa com o LSTM direto, treinado com perda MAE
_f_med = os.path.join(BASE, 'resultados', 'baselines_mediana.json')
BL_MED = json.load(open(_f_med, encoding='utf-8'))['resultados'] if os.path.exists(_f_med) else {}
MET = [('mae_d', 'MAE (d)', '{:.3f}'), ('erro_abs_mediano_d', 'Mediana do erro (d)', '{:.3f}'),
       ('vies_d', 'Viés (d)', '{:+.3f}'), ('pct_dentro_tolerancia', '% em ±0,5 d', '{:.1%}'),
       ('mae_inicio_d', 'MAE início', '{:.3f}'), ('mae_meio_d', 'MAE meio', '{:.3f}'), ('mae_fim_d', 'MAE fim', '{:.3f}')]

grupos = defaultdict(list)                      # (log, variante, teste) -> lista de resultados por semente
for f in sorted(glob.glob(os.path.join(BASE, 'resultados', '*_s[0-9].json'))):
    r = json.load(open(f, encoding='utf-8'))
    for teste in ('sint_proprio', 'sint_limpo'):
        if teste in r:
            grupos[(r['meta']['log'], r['meta']['variante'], teste)].append(r[teste])


def fmt(vals, f):
    if len(vals) == 1:
        return f.format(vals[0])
    m, s = np.mean(vals), np.std(vals)
    return f.format(m) + ' ± ' + (f.format(s).lstrip('+') if '%' not in f else f'{s * 100:.1f} pt')


print('# Experimento 06 (H8): tempo restante direto × soma do sufixo\n')
print('Média ± desvio-padrão entre sementes. Teste = casos 2001..3000, prefixos k = 2..n-1. '
      'Baselines do experimento 05 no mesmo conjunto (fold completo).\n')
for (log, var, teste), rs in sorted(grupos.items()):
    log_teste = log if teste == 'sint_proprio' else 'N00'
    print(f'## Treino {log}, variante "{var}", teste {teste} ({log_teste}) — {len(rs)} semente(s)\n')
    print('| Previsor | ' + ' | '.join(m[1] for m in MET) + ' | Acurácia próx. ativ. |')
    print('|' + '---|' * (len(MET) + 2))
    acc = fmt([r['acc_proxima'] for r in rs], '{:.1%}')
    for chave, rot in (('direto', '**LSTM direto [H8]**'), ('soma_sufixo', 'LSTM soma do sufixo')):
        print(f'| {rot} | ' + ' | '.join(fmt([r[chave][m[0]] for r in rs], m[2]) for m in MET) + f' | {acc} |')
    bl = BL.get(f'{log}->{teste}/fold3_completo', {}).get('baselines', {})
    for nome in ('B0 média global', 'B3 sistema de transição (3 últimas)', 'B4 sistema de transição + valor do caso'):
        if nome in bl:
            print(f'| {nome} | ' + ' | '.join(m[2].format(bl[nome][m[0]]) for m in MET) + ' | — |')
    for nome, v in BL_MED.get(f'{log}->{teste}/fold3_completo', {}).get('mediana', {}).items():
        print(f'| {nome} | ' + ' | '.join(m[2].format(v[m[0]]) for m in MET) + ' | — |')
    print()
