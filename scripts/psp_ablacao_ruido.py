# -*- coding: utf-8 -*-
"""Ablacao do ruido com baselines de Markov (ordens 1-3), SEM retreinar o LSTM.
Isola o efeito de cada componente do ruido sobre a acuracia da proxima atividade, usando o mesmo
protocolo do algoritmo: treino = 2000 primeiros casos, teste = 1000 ultimos, prefixos 2..n-1.
Variantes (a partir de dados/log_S3_calendario_N10|N30.csv, que guarda Activity_True e as flags):
  limpo      : Activity_True, sem remocao, ordem original
  so_rotulo  : so troca de rotulos (Activity, mas eventos ausentes mantem o rotulo verdadeiro)
  so_ausente : so remocao de eventos ausentes (T1), rotulos verdadeiros
  so_tempo   : so End atrasado + reordenacao por End (T2), rotulos verdadeiros
  completo   : o que o LSTM viu (T1+T2+trocas) - deve reproduzir os baselines do doc
Uso: python -I psp_ablacao_ruido.py"""
import os, collections
import pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def acuracia(seqs, ks, k):
    tr, te = ks[:2000], ks[2000:]
    c = collections.defaultdict(collections.Counter)
    for t in tr:
        s = seqs[t] + ['!']
        for i in range(len(s) - 1):
            c[tuple(s[max(0, i + 1 - k):i + 1])][s[i + 1]] += 1
    ok = tot = 0
    for t in te:
        s = seqs[t] + ['!']
        for i in range(1, len(s) - 2):
            p = c.get(tuple(s[max(0, i + 1 - k):i + 1]))
            if p:
                ok += p.most_common(1)[0][0] == s[i + 1]
            tot += 1
    return ok / float(tot), tot

def montar(d, v):
    d = d.copy()
    d['End'] = pd.to_datetime(d.End_Timestamp)
    d['EndT'] = pd.to_datetime(d.End_True)
    amiss = d.Flag_Act_Missing | d.Flag_End_Missing
    if v == 'limpo':
        d['a'] = d.Activity_True
    elif v == 'so_rotulo':
        d['a'] = d.Activity.where(~d.Flag_Act_Missing, d.Activity_True)
    elif v == 'so_ausente':
        d['a'] = d.Activity_True; d = d[~amiss]
    elif v == 'so_tempo':
        d['a'] = d.Activity_True
        d['End'] = d.End.fillna(d.EndT)
        d = d.sort_values(['CaseID', 'End'], kind='stable')
    elif v == 'completo':
        d['a'] = d.Activity; d = d.dropna(subset=['Activity', 'End'])
        d = d.sort_values(['CaseID', 'End'], kind='stable')
    ks = list(dict.fromkeys(d.CaseID))
    return {k: list(g.a) for k, g in d.groupby('CaseID', sort=False)}, ks

for n in ('N10', 'N30'):
    d = pd.read_csv(os.path.join(BASE, 'dados', 'log_S3_calendario_%s.csv' % n))
    print('== %s: eventos=%d, rotulo trocado=%.1f%%, atividade ausente=%.1f%%, End ausente=%.1f%%, End atrasado=%.1f%%' % (
        n, len(d), 100 * d.Flag_Act_Anom.mean(), 100 * d.Flag_Act_Missing.mean(), 100 * d.Flag_End_Missing.mean(), 100 * d.Flag_Time_Anom.mean()))
    for v in ('limpo', 'so_rotulo', 'so_ausente', 'so_tempo', 'completo'):
        seqs, ks = montar(d, v)
        r = [acuracia(seqs, ks, k)[0] for k in (1, 2, 3)]
        print('  %-11s Markov ordem1/2/3: %.3f / %.3f / %.3f   (melhor %.3f)' % (v, r[0], r[1], r[2], max(r)))
