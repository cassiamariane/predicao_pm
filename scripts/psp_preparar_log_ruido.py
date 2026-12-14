# -*- coding: utf-8 -*-
"""Prepara o log RUIDOSO (N10/N30) para o ProcessSequencePrediction.
Mesma conversao do log limpo (scripts/psp_preparar_log.py) MAIS dois tratamentos adicionais
(necessarios porque o algoritmo nao aceita celulas vazias nem tempo decrescente):
  T1. remove os eventos com Activity ausente (NaN) ou End ausente (NaT);
  T2. reordena os eventos de cada caso por End_Timestamp (ordenacao estavel), pois o ruido de tempo
      atrasa o End e quebra a ordem cronologica (Definicao 1 do artigo: tempo nao decrescente).
Uso: python psp_preparar_log_ruido.py N10"""
import os, sys
import pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nivel = sys.argv[1]
d = pd.read_csv(os.path.join(BASE, 'dados', 'log_S3_calendario_%s.csv' % nivel))
d['End_Timestamp'] = pd.to_datetime(d.End_Timestamp)
n0 = len(d)
d = d.dropna(subset=['Activity', 'End_Timestamp'])                                   # T1
n1 = len(d)
ordem_casos = list(dict.fromkeys(d.CaseID))                                         # mantem a ordem original dos casos
fora = int((d.groupby('CaseID').End_Timestamp.diff().dt.total_seconds() < 0).sum())
d = d.sort_values(['CaseID', 'End_Timestamp'], kind='stable')                       # T2 (estavel)
assert list(dict.fromkeys(d.CaseID)) == ordem_casos
out = pd.DataFrame({'CaseID': d.CaseID,
                    'ActivityID': d.Activity.map(lambda a: ord(a) - 64),             # A..Z -> 1..26, igual ao log limpo
                    'CompleteTimestamp': d.End_Timestamp.dt.strftime('%Y-%m-%d %H:%M:%S')})
dst = os.path.join(BASE, 'experimentos', '02_ruido', nivel, 'data', 'log_S3_calendario_%s.csv' % nivel)
os.makedirs(os.path.dirname(dst), exist_ok=True)
out.to_csv(dst, index=False)
print('%s: %d eventos -> T1 removeu %d (%.1f%%) -> %d | T2 reordenou: %d eventos estavam fora de ordem | %d casos -> %s'
      % (nivel, n0, n0 - n1, 100. * (n0 - n1) / n0, len(out), fora, out.CaseID.nunique(), dst))
