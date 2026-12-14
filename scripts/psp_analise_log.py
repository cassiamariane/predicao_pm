# -*- coding: utf-8 -*-
"""Analise (fora do algoritmo) de como as caracteristicas PROPOSITAIS do log sintetico
aparecem nos resultados do ProcessSequencePrediction. Le o log, casos_S3_calendario.csv e os
CSVs de resultado; nao altera nada. Saida: texto com as tabelas usadas na documentacao."""
import os
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(BASE, 'experimentos', '01_lstm_original_limpo', 'code', 'output_files', 'results')
pd.set_option('display.width', 200)


def letra(c):
    if not isinstance(c, str) or not c:
        return 'FIM'
    return 'FIM' if c[0] == u'!' else chr(ord(c[0]) - 161 + 64)


log = pd.read_csv(os.path.join(BASE, 'dados', 'log_S3_calendario_limpo.csv'))
casos = pd.read_csv(os.path.join(BASE, 'dados', 'casos_S3_calendario.csv')).set_index('CaseID')
for c in ('Ready_Timestamp', 'Start_Timestamp', 'End_Timestamp'):
    log[c] = pd.to_datetime(log[c])

# ---------------------------------------------------------------- 1. consistencia dos dados
print('=== 1. CONSISTENCIA DO LOG ===')
print('valores nulos (total):', int(log.isna().sum().sum()))
print('linhas duplicadas:', int(log.duplicated().sum()), '| duplicadas (caso, atividade, visita):',
      int(log.duplicated(['CaseID', 'Activity', 'Visit']).sum()))
print('casos contiguos no arquivo:', bool(log.CaseID.is_monotonic_increasing))
print('Start >= Ready:', bool((log.Start_Timestamp >= log.Ready_Timestamp).all()),
      '| End >= Start:', bool((log.End_Timestamp >= log.Start_Timestamp).all()))
g = log.groupby('CaseID').End_Timestamp
print('End nao decrescente em todos os casos:', bool(g.apply(lambda s: s.is_monotonic_increasing).all()))
trunc = log.End_Timestamp.dt.floor('s')
prev = trunc.groupby(log.CaseID).shift()
gap = (trunc - prev).dt.total_seconds()
print('intervalos entre eventos (s) apos truncar em segundos: min %.0f | zeros: %d | negativos: %d | < 5 s: %d de %d'
      % (gap.min(), (gap == 0).sum(), (gap < 0).sum(), (gap < 5).sum(), gap.notna().sum()))
print('Work_Min <= 0:', int((log.Work_Min <= 0).sum()), '| Case_Value por caso unico:',
      bool(log.groupby('CaseID').Case_Value.nunique().eq(1).all()))
v = log.groupby('CaseID').Activity.apply(''.join)
print('Variante (casos.csv) == sequencia do log:', bool((v == casos.loc[v.index, 'Variante']).all()))
print('atividade que nao e A-Z:', int((~log.Activity.str.fullmatch('[A-Z]')).sum()))

# ---------------------------------------------------------------- 2. propriedades desenhadas
print('\n=== 2. PROPRIEDADES DESENHADAS (no log) ===')
print('duracao de trabalho (Work_Min) de B por papel:')
print(log[log.Activity == 'B'].groupby('Resource_Role').Work_Min.agg(['count', 'mean', 'std']).round(1).to_string())
print('duracao de Q por Case_Value:')
print(log[log.Activity == 'Q'].groupby('Case_Value').Work_Min.agg(['count', 'mean', 'std']).round(1).to_string())
print('B e Q por visita (efeito do reprocesso):')
print(log[log.Activity.isin(['B', 'Q'])].assign(vis=lambda d: d.Visit.clip(upper=3)).groupby(['Activity', 'vis']).Work_Min.agg(['count', 'mean']).round(1).to_string())
print('inicio fora de seg-sex 08-17h (humanos):',
      int(((log.Resource_Role != 'Sistema') & ((log.Start_Timestamp.dt.weekday > 4) | (log.Start_Timestamp.dt.hour < 8) | (log.Start_Timestamp.dt.hour >= 17))).sum()))
gap_s = (log.Start_Timestamp - log.Ready_Timestamp).dt.total_seconds() / 60
print('espera (Start-Ready, min) por papel:')
print(log.assign(esp=gap_s).groupby('Resource_Role').esp.agg(['mean', 'median']).round(1).to_string())

# ---------------------------------------------------------------- 3. resultados x propriedades
print('\n=== 3. RESULTADOS x PROPRIEDADES ===')
n = pd.read_csv(os.path.join(R, 'next_activity_and_time_log_S3_calendario.csv'), keep_default_na=False)
s = pd.read_csv(os.path.join(R, 'suffix_and_remaining_time_log_S3_calendario.csv'), keep_default_na=False)
n['real'] = n['Groud truth'].map(letra)
n['pred'] = n['Predicted'].map(letra)
n['ok'] = (n.real == n.pred).astype(int)
n['gap'] = pd.to_numeric(n['Ground truth times'], errors='coerce')
n['gap_pred'] = pd.to_numeric(n['Predicted times'], errors='coerce')
n['mae'] = (n.gap - n.gap_pred).abs()
n['var'] = n.CaseID.map(casos.Variante)
n['valor'] = n.CaseID.map(casos.Case_Value)
n['ult'] = [var[k - 1] for var, k in zip(n['var'], n['Prefix length'])]
print('n =', len(n), '| acuracia', round(n.ok.mean(), 4))

# 3.1 linha de base: Markov de ordem k treinado nos 2000 primeiros casos
ordem_ate = log.CaseID.unique()[:2000]
treino = [v[c] + '!' for c in ordem_ate]


def treina(k):
    t = defaultdict(Counter)
    for w in treino:
        for i in range(1, len(w)):
            t[w[max(0, i - k):i]][w[i]] += 1
    return t


mods = {k: treina(k) for k in (1, 2, 3, 4)}


def prev_markov(var, k_pref, k):
    ctx = var[:k_pref]
    for kk in range(k, 0, -1):
        c = ctx[-kk:]
        if c in mods[kk]:
            return mods[kk][c].most_common(1)[0][0]
    return mods[1][ctx[-1:]].most_common(1)[0][0] if ctx[-1:] in mods[1] else '?'


for k in (1, 2, 3, 4):
    n['mk%d' % k] = [prev_markov(var, p, k) for var, p in zip(n['var'], n['Prefix length'])]
    n['mk%d' % k] = n['mk%d' % k].replace('!', 'FIM')
    print('linha de base Markov ordem %d (so atividades, sem tempo): acuracia %.4f' % (k, (n['mk%d' % k] == n.real).mean()))
print('LSTM (atividade + tempo): acuracia %.4f' % n.ok.mean())
n['mk4ok'] = (n.mk4 == n.real).astype(int)
n['mk1ok'] = (n.mk1 == n.real).astype(int)

# 3.2 por decisao (proxima atividade real) e por atividade corrente
print('\n-- por ATIVIDADE CORRENTE (ultima do prefixo): n, LSTM, Markov1')
t = n.groupby('ult').agg(n=('ok', 'size'), lstm=('ok', 'mean'), mk1=('mk1ok', 'mean')).round(3)
print(t.T.to_string())

print('\n-- pontos de decisao (XOR) por Case_Value: n, LSTM, Markov1 | distribuicao do proximo real')
for ponto in 'CLQTXZR':
    d = n[n.ult == ponto]
    for val in ('Baixo', 'Alto'):
        x = d[d.valor == val]
        if len(x):
            dist = x.real.value_counts(normalize=True).round(2).to_dict()
            print('%s %-5s n=%5d LSTM=%.3f Mk1=%.3f  %s' % (ponto, val, len(x), x.ok.mean(), x.mk1ok.mean(), dist))

# 3.3 paralelismo
print('\n-- regiao paralela (L||I||G-H): acuracia por atividade corrente')
par = n[n.ult.isin(list('FLIGHMNOPJK'))]
print(par.groupby('ult').agg(n=('ok', 'size'), lstm=('ok', 'mean'), mk1=('mk1ok', 'mean')).round(3).T.to_string())

# 3.4 tempo e calendario
print('\n-- TEMPO ate o proximo evento')
n['mae_base_med'] = (n.gap - n.gap.median()).abs()
fim = log.copy()
fim['fim_s'] = fim.End_Timestamp.dt.floor('s')
fim['pos'] = fim.groupby('CaseID').cumcount() + 1
chave = fim.set_index(['CaseID', 'pos']).fim_s
n['t_ult'] = [chave.get((c, k)) for c, k in zip(n.CaseID, n['Prefix length'])]
n['t_ult'] = pd.to_datetime(n.t_ult)
n['fora'] = (n.t_ult.dt.weekday > 4) | (n.t_ult.dt.hour >= 17) | (n.t_ult.dt.hour < 8)
n['dia'] = np.where(n.t_ult.dt.weekday == 4, 'sexta', 'seg-qui')
print('MAE medio %.0f s | MAE se predissesse sempre a mediana real (%.0f s): %.0f s' % (n.mae.mean(), n.gap.median(), n.mae_base_med.mean()))
print('intervalo real: mediana %.0f s, media %.0f s; predito medio %.0f s' % (n.gap.median(), n.gap.mean(), n.gap_pred.mean()))
n['cat'] = pd.cut(n.gap / 3600, [-1, 1, 12, 48, 1e9], labels=['<=1h', '1-12h', '12-48h', '>48h'])
print(n.groupby('cat').agg(n=('mae', 'size'), gap_real_h=('gap', lambda x: x.mean() / 3600), pred_h=('gap_pred', lambda x: x.mean() / 3600), mae_h=('mae', lambda x: x.mean() / 3600)).round(2).to_string())
print('-- MAE por atividade corrente (h) | real medio (h) | predito medio (h)')
print(n.groupby('ult').agg(mae_h=('mae', lambda x: x.mean() / 3600), real_h=('gap', lambda x: x.mean() / 3600), pred_h=('gap_pred', lambda x: x.mean() / 3600)).round(2).T.to_string())
print('-- ultimo evento fora do expediente / na sexta apos as 15h: MAE h, real h, pred h')
n['sex_tarde'] = (n.t_ult.dt.weekday == 4) & (n.t_ult.dt.hour >= 15)
for nome in ('fora', 'sex_tarde'):
    print(nome, n.groupby(nome).agg(n=('mae', 'size'), mae_h=('mae', lambda x: x.mean() / 3600), real_h=('gap', lambda x: x.mean() / 3600), pred_h=('gap_pred', lambda x: x.mean() / 3600)).round(2).to_string())

# 3.5 mesma atividade com duracoes diferentes
print('\n-- B por papel e Q por valor: o tempo ate o proximo evento depois delas')
papel = log.set_index(['CaseID', 'Activity', 'Visit']).Resource_Role
b = n[n.ult == 'B'].copy()
b['papel'] = [papel.get((c, 'B', 1)) if k == 2 else None for c, k in zip(b.CaseID, b['Prefix length'])]
bb = b[b.papel.notna()]
print('B (1a visita, prefixo 2): real h / pred h / MAE h por papel')
print(bb.groupby('papel').agg(n=('mae', 'size'), real=('gap', lambda x: x.mean() / 3600), pred=('gap_pred', lambda x: x.mean() / 3600), mae=('mae', lambda x: x.mean() / 3600)).round(2).to_string())
q = n[n.ult == 'Q']
print('Q por valor: real h / pred h / MAE h')
print(q.groupby('valor').agg(n=('mae', 'size'), real=('gap', lambda x: x.mean() / 3600), pred=('gap_pred', lambda x: x.mean() / 3600), mae=('mae', lambda x: x.mean() / 3600)).round(2).to_string())

# 3.6 casos com lacos / repeticao / variante inedita
print('\n-- SUFIXO: DLS por tipo de caso')
s['var'] = s.CaseID.map(casos.Variante)
s['valor'] = s.CaseID.map(casos.Case_Value)
s['final'] = s.CaseID.map(casos.Final)
s['ret_B'] = s['var'].str.count('B') > 1
s['ret_Q'] = s['var'].str.count('Q') > 1
s['ZZ'] = s['var'].str.contains('ZZ')
s['inedita'] = ~s['var'].isin(set(v[c] for c in ordem_ate))
s['alg_laco'] = s.ret_B | s.ret_Q | s.ZZ
for col in ('alg_laco', 'ret_B', 'ret_Q', 'ZZ', 'inedita'):
    print(s.groupby(col).agg(casos=('CaseID', 'nunique'), predicoes=('Damerau', 'size'), dls=('Damerau', 'mean')).round(3).rename_axis(col).to_string())
print(s.groupby('valor').agg(casos=('CaseID', 'nunique'), dls=('Damerau', 'mean')).round(3).to_string())
print(s.groupby('final').agg(casos=('CaseID', 'nunique'), dls=('Damerau', 'mean')).round(3).to_string())
pr = s.Predicted.map(lambda x: len(x)); gr = s['Groud truth'].map(lambda x: len(x))
print('comprimento do sufixo predito / real (media): %.2f / %.2f | predito > real em %.1f%% das predicoes'
      % (pr.mean(), gr.mean(), 100 * (pr > gr).mean()))
rep = s['Predicted'].map(lambda x: any(x[i] == x[i + 1] for i in range(len(x) - 1)))
print('sufixos preditos com a mesma atividade repetida em sequencia: %.1f%% | reais: %.1f%%'
      % (100 * rep.mean(), 100 * s['Groud truth'].map(lambda x: any(x[i] == x[i + 1] for i in range(len(x) - 1))).mean()))

# ---------------------------------------------------------------- 3.7 tempo ate a PROXIMA atividade (onde a duracao/espera aparece)
print('\n-- tempo real x predito ATE cada proxima atividade (h): n, real medio, predito medio, MAE')
print(n.groupby('real').agg(n=('mae', 'size'), real=('gap', lambda x: x.mean() / 3600), pred=('gap_pred', lambda x: x.mean() / 3600), mae=('mae', lambda x: x.mean() / 3600)).round(2).T.to_string())
print('-- ate Q por Case_Value (Q dura 90 min no Baixo e 180 min no Alto):')
print(n[n.real == 'Q'].groupby('valor').agg(n=('mae', 'size'), real=('gap', lambda x: x.mean() / 3600), pred=('gap_pred', lambda x: x.mean() / 3600), mae=('mae', lambda x: x.mean() / 3600)).round(2).to_string())
print('-- ate B (retrabalho; B por Operacional 44 min x Analista 14 min; reprocesso x0,7):')
print(n[n.real == 'B'].agg({'gap': lambda x: x.mean() / 3600, 'gap_pred': lambda x: x.mean() / 3600, 'mae': lambda x: x.mean() / 3600}).round(2).to_dict(), 'n =', int((n.real == 'B').sum()))
print('correlacao de Spearman entre intervalo real e predito: %.3f' % n.gap.rank().corr(n.gap_pred.rank()))
print('previstos como fim imediato (sufixo vazio): next %d (%.2f%%) | sufixo %d' % ((n.Predicted == '').sum(), 100 * (n.Predicted == '').mean(), (s.Predicted == '').sum()))
print('prefixo maximo avaliado = n_eventos-1 em todos os casos; GT nunca e "!"')
