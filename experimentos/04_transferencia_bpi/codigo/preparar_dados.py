# -*- coding: utf-8 -*-
"""Prepara os dados da experiencia treino-sintetico / teste-real (nao altera o algoritmo).

Entradas : saidas dos scripts anteriores (logs sinteticos limpo/N10/N30 ja no formato do original)
           experimentos/04_transferencia_bpi/data/bpi2017_todos.csv (gerado por scripts/psp_preparar_bpi2017.py)
Saidas   : experimentos/04_transferencia_bpi/data/sint_{N00,N10,N30}.csv        copias dos logs sinteticos (ActivityID 1..26)
           experimentos/04_transferencia_bpi/data/bpi2017_proprio.csv           BPI 2017 so com lifecycle=complete, ActivityID 1..24 (ordem alfabetica)
           experimentos/04_transferencia_bpi/data/mapeamento_atividades.csv     alinhamento real -> sintetico  [M12]
           experimentos/04_transferencia_bpi/data/perfil_logs.json              estatisticas dos logs (insumo da documentacao)

[M12] O vocabulario do log sintetico (A..Z do diagrama Bizagi) NAO e o do BPI 2017. Para o modelo treinado no
sintetico receber o real, cada atividade real e associada a um id sintetico. Criterio (declarado, nao validado
semanticamente): posicao relativa media da atividade no caso. Ordena-se as atividades de cada log por
posicao relativa media (idx/(n-1)) e associa-se por posto, esticando 24 postos reais sobre 26 sinteticos:
  sintetico = postos_sinteticos[round(i*(26-1)/(24-1))].
Isto alinha "fase do processo" (inicio/meio/fim), nao significado. Os testes contam tambem com mapeamentos aleatorios
como controle (avaliar.py)."""
import json
import os
import shutil

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # raiz do repositório
DAT = os.path.join(BASE, 'experimentos', '04_transferencia_bpi', 'data')

# 1) logs sinteticos (copias byte a byte dos que ja foram usados nos experimentos anteriores)
orig = {'N00': os.path.join(BASE, 'experimentos', '01_lstm_original_limpo', 'data', 'log_S3_calendario.csv'),
        'N10': os.path.join(BASE, 'experimentos', '02_ruido', 'N10', 'data', 'log_S3_calendario_N10.csv'),
        'N30': os.path.join(BASE, 'experimentos', '02_ruido', 'N30', 'data', 'log_S3_calendario_N30.csv')}
for k, p in orig.items():
    shutil.copyfile(p, os.path.join(DAT, f'sint_{k}.csv'))

# 2) BPI 2017: so lifecycle=complete (unico lifecycle com 1 evento por atividade, como no log sintetico)
d = pd.read_csv(os.path.join(DAT, 'bpi2017_todos.csv'))
c = d[d.Lifecycle == 'complete'].copy()
c['ts'] = pd.to_datetime(c.Timestamp, utc=True)
c = c.sort_values(['CaseID', 'ts', 'Seq'], kind='stable')                 # ordem temporal no caso (empates: ordem do arquivo)
ordem_casos = c.groupby('CaseID', sort=False).ts.first().sort_values(kind='stable').index   # casos por inicio
c['CaseID'] = pd.Categorical(c.CaseID, categories=ordem_casos, ordered=True)
c = c.sort_values(['CaseID', 'ts', 'Seq'], kind='stable')
nomes = sorted(c.Activity.unique())
ids = {n: i + 1 for i, n in enumerate(nomes)}
out = pd.DataFrame({'CaseID': c.CaseID.astype(str), 'ActivityID': c.Activity.map(ids),
                    'CompleteTimestamp': c.ts.dt.strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3]})
out.to_csv(os.path.join(DAT, 'bpi2017_proprio.csv'), index=False)

# 3) alinhamento por posicao relativa media [M12]
def pos_media(df):
    n = df.groupby('CaseID').ActivityID.transform('size')
    i = df.groupby('CaseID').cumcount()
    return (i / (n - 1)).groupby(df.ActivityID).mean().sort_values()
ps = pos_media(pd.read_csv(os.path.join(DAT, 'sint_N00.csv')))
pr = pos_media(out)
R, S = len(pr), len(ps)
mapa = {int(real): int(ps.index[round(i * (S - 1) / (R - 1))]) for i, real in enumerate(pr.index)}
assert len(set(mapa.values())) == R
inv = {v: k for k, v in ids.items()}
tab = pd.DataFrame({'ActivityID_real': list(pr.index), 'Atividade_real': [inv[i] for i in pr.index],
                    'pos_rel_media_real': pr.values, 'ActivityID_sint': [mapa[i] for i in pr.index]})
tab['Letra_sint'] = tab.ActivityID_sint.map(lambda x: chr(64 + x))
tab['pos_rel_media_sint'] = tab.ActivityID_sint.map(ps)
tab.to_csv(os.path.join(DAT, 'mapeamento_atividades.csv'), index=False)
print(tab.to_string(index=False))

# 4) perfil dos logs
def perfil(df):
    n = df.groupby('CaseID').size()
    t = pd.to_datetime(df.CompleteTimestamp)
    dt = t.groupby(df.CaseID).diff().dt.total_seconds().dropna()
    return {'casos': int(df.CaseID.nunique()), 'eventos': int(len(df)), 'atividades': int(df.ActivityID.nunique()),
            'eventos_por_caso': {'min': int(n.min()), 'media': float(n.mean()), 'p95': float(n.quantile(.95)),
                                 'max': int(n.max()), 'maiores_que_36': int((n > 36).sum())},
            'dt_s': {'mediana': float(dt.median()), 'media': float(dt.mean()), 'p90': float(dt.quantile(.9)),
                     'p99': float(dt.quantile(.99)), 'max': float(dt.max()), 'zeros': int((dt == 0).sum())},
            'inicio': str(t.min()), 'fim': str(t.max())}
pf = {k: perfil(pd.read_csv(os.path.join(DAT, f'sint_{k}.csv'))) for k in orig}
pf['bpi2017_complete'] = perfil(out)
json.dump(pf, open(os.path.join(DAT, 'perfil_logs.json'), 'w'), indent=1)
print(json.dumps(pf, indent=1))
