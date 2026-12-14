# -*- coding: utf-8 -*-
# MELHORIA 1 (valor do caso): copia do script original com UMA mudanca - o Case_Value
# (0=Baixo, 1=Alto) entra como feature extra em cada passo da entrada (num_features + 1).
# Arquitetura e hiperparametros inalterados. Pontos alterados marcados com 'MELHORIA'.
'''
this script takes as input the output of evaluate_suffix_and_remaining_time.py
therefore, the latter needs to be executed first

Author: Niek Tax
'''

from __future__ import division
import unicodecsv

eventlog = "log_S3_calendario_valor.csv"
csvfile = open('output_files/results/suffix_and_remaining_time_%s' % eventlog, 'r')
r = unicodecsv.reader(csvfile ,encoding='utf-8')
r.next() # header
vals = dict()
for row in r:
    l = list()
    if row[0] in vals.keys():
        l = vals.get(row[0])
    if len(row[1])==0 and len(row[2])==0:
        l.append(1)
    elif len(row[1])==0 and len(row[2])>0:
        l.append(0)
    elif len(row[1])>0 and len(row[2])==0:
        l.append(0)
    else:
        l.append(int(row[1][0]==row[2][0]))
    vals[row[0]] = l
    
l2 = list()
for k in vals.keys():
    l2.extend(vals[k])
    res = sum(vals[k])/len(vals[k])
    print('{}: {}'.format(k, res))

print('total: {}'.format(sum(l2)/len(l2)))
