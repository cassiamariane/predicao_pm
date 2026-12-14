# -*- coding: utf-8 -*-
"""Gera o log do ProcessSequencePrediction com uma coluna extra, o valor do caso
(Case_Value: Baixo -> 0, Alto -> 1), para a melhoria 1 (experimentos/03_valor_do_caso).

Formato de saida: CaseID,ActivityID,CompleteTimestamp,CaseValue
As tres primeiras colunas sao identicas as de psp_preparar_log.py (mesmo mapeamento
A..Z -> 1..26, End_Timestamp truncado em segundos, mesma ordem de eventos).
Usa so a biblioteca padrao (roda no Python 3 do Windows)."""
import csv
import os

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = os.path.join(base, 'dados', 'log_S3_calendario_limpo.csv')
dst_dir = os.path.join(base, 'experimentos', '03_valor_do_caso', 'data')
os.makedirs(dst_dir, exist_ok=True)
dst = os.path.join(dst_dir, 'log_S3_calendario_valor.csv')

with open(src, newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

acts = sorted({r['Activity'] for r in rows})
mapping = {a: i + 1 for i, a in enumerate(acts)}
valor = {'Baixo': 0, 'Alto': 1}

with open(dst, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['CaseID', 'ActivityID', 'CompleteTimestamp', 'CaseValue'])
    for r in rows:
        # End_Timestamp vem como "AAAA-MM-DD HH:MM:SS.fffffffff": trunca nos segundos
        w.writerow([r['CaseID'], mapping[r['Activity']], r['End_Timestamp'][:19], valor[r['Case_Value']]])

print(len(rows), 'eventos,', len({r['CaseID'] for r in rows}), 'casos ->', dst)
print('mapeamento:', mapping)
# o valor do caso deve ser constante dentro do caso
por_caso = {}
for r in rows:
    por_caso.setdefault(r['CaseID'], set()).add(r['Case_Value'])
assert all(len(v) == 1 for v in por_caso.values()), 'Case_Value varia dentro de um caso'
print('Alto:', sum(1 for v in por_caso.values() if 'Alto' in v), '| Baixo:', sum(1 for v in por_caso.values() if 'Baixo' in v))
