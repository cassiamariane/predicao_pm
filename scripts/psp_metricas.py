# -*- coding: utf-8 -*-
"""Metricas a partir dos resultados do ProcessSequencePrediction (nao altera o algoritmo).
Replica a logica de calculate_accuracy_on_next_event.py com os indices de coluna corretos
(o script original le as colunas 1/2 = 'Prefix length'/'Ground truth', desatualizado desde o
commit 0c9d6fb que adicionou CaseID e Prefix length ao CSV).
Uso: python psp_metricas.py [limpo|N10|N30]   (padrao: limpo)"""
import os
import sys
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cenario = sys.argv[1] if len(sys.argv) > 1 else 'limpo'
if cenario == 'limpo':
    pasta = os.path.join(BASE, 'experimentos', '01_lstm_original_limpo', 'code', 'output_files', 'results')
    sufixo = 'log_S3_calendario.csv'
else:
    pasta = os.path.join(BASE, 'experimentos', '02_ruido', cenario, 'code', 'output_files', 'results')
    sufixo = 'log_S3_calendario_%s.csv' % cenario


def acerto(real, previsto):
    real = '' if pd.isna(real) else real
    previsto = '' if pd.isna(previsto) else previsto
    if not real and not previsto:
        return 1
    if not real or not previsto:
        return 0
    return int(real[0] == previsto[0])


print('##### cenario:', cenario)
for nome, prefixo in (('proxima atividade e tempo', 'next_activity_and_time_'),
                      ('sufixo e tempo restante', 'suffix_and_remaining_time_')):
    d = pd.read_csv(os.path.join(pasta, prefixo + sufixo), encoding='utf-8', keep_default_na=False, na_values=[''])
    d['ok'] = [acerto(g, p) for g, p in zip(d['Groud truth'], d['Predicted'])]
    mae = d['MAE'].mean()
    print('== %s: %d predicoes, %d casos' % (nome, len(d), d.CaseID.nunique()))
    print('acuracia da proxima atividade (global): %.4f' % d.ok.mean())
    print('acuracia media por caso: %.4f' % d.groupby('CaseID').ok.mean().mean())
    print('similaridade Damerau-Levenshtein media: %.4f' % d['Damerau'].mean())
    print('MAE do tempo: %.1f s = %.2f h = %.2f dias' % (mae, mae / 3600., mae / 86400))
    print(d.groupby('Prefix length').ok.mean().round(3).head(8).to_dict())
