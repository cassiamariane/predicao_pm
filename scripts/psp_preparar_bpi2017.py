# -*- coding: utf-8 -*-
"""Extrai o BPI Challenge 2017 (.xes.gz) para CSV, SEM alterar o algoritmo.
Le em streaming e grava TODOS os eventos (com lifecycle) em experimentos/04_transferencia_bpi/data/bpi2017_todos.csv.
O filtro de lifecycle e feito depois, em psp3 (preparar_dados.py), para ficar documentado/parametrizavel.
Uso: python psp_preparar_bpi2017.py"""
import gzip, os, csv
import xml.etree.ElementTree as ET

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(BASE), 'BPI Challenge 2017_1_all', 'BPI Challenge 2017.xes.gz')
DST = os.path.join(BASE, 'experimentos', '04_transferencia_bpi', 'data', 'bpi2017_todos.csv')
os.makedirs(os.path.dirname(DST), exist_ok=True)
n_ev = n_tr = 0
with gzip.open(SRC, 'rb') as f, open(DST, 'w', newline='', encoding='utf-8') as out:
    w = csv.writer(out)
    w.writerow(['CaseID', 'Seq', 'Activity', 'Lifecycle', 'Timestamp', 'Resource'])
    for _, el in ET.iterparse(f):
        if not el.tag.endswith('}trace') and el.tag != 'trace':
            continue
        cid = None
        seq = 0
        for ch in el:
            tag = ch.tag.split('}')[-1]
            if tag == 'string' and ch.get('key') == 'concept:name':
                cid = ch.get('value')
            elif tag == 'event':
                d = {a.get('key'): a.get('value') for a in ch}
                w.writerow([cid, seq, d.get('concept:name'), d.get('lifecycle:transition'),
                            d.get('time:timestamp'), d.get('org:resource')])
                seq += 1
                n_ev += 1
        n_tr += 1
        el.clear()
print(n_tr, 'casos,', n_ev, 'eventos ->', DST)
