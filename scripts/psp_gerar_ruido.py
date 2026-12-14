# -*- coding: utf-8 -*-
"""Gera as versoes ruidosas (N10, N30) a partir do MESMO log limpo ja usado no experimento,
chamando ruido.injetar_ruido (o mesmo procedimento do gerador: gerador_bizagi.py --ruido N10) com seed=42.
Saida: dados/log_S3_calendario_N10.csv e _N30.csv (colunas do log observavel + Activity_True/End_True + flags)."""
import os, sys
import pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, 'gerador'))   # ruido.py fica em gerador/
from ruido import RUIDOS, injetar_ruido

log = pd.read_csv(os.path.join(BASE, 'dados', 'log_S3_calendario_limpo.csv'))
for c in ('Ready_Timestamp', 'Start_Timestamp', 'End_Timestamp'):
    log[c] = pd.to_datetime(log[c])
for nivel in ('N10', 'N30'):
    obs = injetar_ruido(log, *RUIDOS[nivel], seed=42)
    dst = os.path.join(BASE, 'dados', 'log_S3_calendario_%s.csv' % nivel)
    obs.to_csv(dst, index=False)
    print(nivel, RUIDOS[nivel], len(obs), 'eventos ->', dst)
    print('  rotulo trocado:', int(obs.Flag_Act_Anom.sum()), '| tempo atrasado:', int(obs.Flag_Time_Anom.sum()),
          '| Activity ausente:', int(obs.Flag_Act_Missing.sum()), '| End ausente:', int(obs.Flag_End_Missing.sum()))
