# -*- coding: utf-8 -*-
"""Linhas de base (baselines) para o TEMPO RESTANTE do caso, no mesmo protocolo do psp3.

Objetivo: dar uma régua para os resultados de tempo restante do LSTM. Sem ela não se sabe se um erro de
"1 dia" é bom ou ruim. Documentação: docs/experimentos/05a_tempo_restante_baselines.md

Protocolo (idêntico a experimentos/04_transferencia_bpi/codigo/avaliar.py + psp3_core.prever_sufixo):
  - logs: experimentos/04_transferencia_bpi/data/sint_{N00,N10,N30}.csv (os mesmos do treino do LSTM)
  - treino = casos 1..2000 (round(n/3)*2), teste = casos 2001..3000 (fold3)
  - prefixos k = 2..n-1; tempo restante real = t(último evento do caso) - t(evento k)
  - amostra de 800 casos do teste: np.random.default_rng(7).choice(1000, 800, replace=False), a mesma
    usada pelo psp3 no sufixo; é nela que se compara com o LSTM (JSONs em experimentos/04_transferencia_bpi/resultados/)

Baselines (todas aprendidas SÓ no treino; previsão = MÉDIA do tempo restante no grupo):
  B0  média global
  B1  média por tamanho do prefixo (k)
  B2  média por última atividade
  B3  sistema de transição anotado (van der Aalst et al., 2011), abstração = últimas 3 atividades;
      grupo inexistente no treino -> recua para B2 e depois B0
  B4  B3 + valor do caso (Alto/Baixo); recua para B3
O valor do caso vem de dados/log_S3_calendario_limpo.csv (coluna Case_Value, constante no caso).

Métricas: MAE (dias), erro absoluto mediano, viés (média de previsto - real; negativo = subestima),
% de previsões a no máximo 0,5 dia do real, e MAE por fase do caso (k/n em terços).

Uso (a partir da raiz do repositório PM):
  python experimentos/05_tempo_restante/codigo/baselines_tempo.py
Saídas: experimentos/05_tempo_restante/resultados/baselines_tempo.json e experimentos/05_tempo_restante/resultados/tabelas_baselines.md
"""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # raiz do repositório
DADOS = os.path.join(RAIZ, 'experimentos', '04_transferencia_bpi', 'data')
RES_LSTM = os.path.join(RAIZ, 'experimentos', '04_transferencia_bpi', 'resultados')
SAIDA = os.path.join(RAIZ, 'experimentos', '05_tempo_restante', 'resultados')
DIA = 86400.0
TOLERANCIA_D = 0.5
LOGS = ['N00', 'N10', 'N30']


# leitura (mesma lógica de psp3_core.ler_log: casos contíguos no arquivo, timestamps em segundos)
def ler_log(path):
    d = pd.read_csv(path)
    ts = pd.to_datetime(d['CompleteTimestamp'], format='mixed').astype('datetime64[ns]')
    sec = (ts.astype('int64').to_numpy() / 1e9).astype(np.float64)
    a = d['ActivityID'].to_numpy().astype(int)
    cid = d['CaseID'].to_numpy()
    cortes = np.flatnonzero(cid[1:] != cid[:-1]) + 1
    ini, fim = np.r_[0, cortes], np.r_[cortes, len(d)]
    return [(cid[i], a[i:j], sec[i:j]) for i, j in zip(ini, fim)]


def valor_do_caso():
    d = pd.read_csv(os.path.join(RAIZ, 'dados', 'log_S3_calendario_limpo.csv'), usecols=['CaseID', 'Case_Value'])
    v = d.groupby('CaseID').Case_Value.agg(['first', 'nunique'])
    assert (v['nunique'] == 1).all(), 'Case_Value varia dentro de um caso'
    return v['first'].to_dict()


def prefixos(casos, valor):
    """Uma linha por prefixo (caso, k), k = 2..n-1, como prever_sufixo do psp3."""
    linhas = []
    for c, a, t in casos:
        n = len(a)
        for k in range(2, n):
            linhas.append({'caso': c, 'k': k, 'n': n, 'acts': tuple(a[:k]), 'valor': valor[c],
                           'resto_s': float(t[-1] - t[k - 1])})
    return linhas


# baselines
def media_por(treino, chave):
    g = defaultdict(list)
    for p in treino:
        g[chave(p)].append(p['resto_s'])
    return {k: float(np.mean(v)) for k, v in g.items()}


def ajustar(treino):
    gm = float(np.mean([p['resto_s'] for p in treino]))
    t_k = media_por(treino, lambda p: p['k'])
    t_ult = media_por(treino, lambda p: p['acts'][-1])
    t_3 = media_por(treino, lambda p: p['acts'][-3:])
    t_3v = media_por(treino, lambda p: (p['acts'][-3:], p['valor']))
    b2 = lambda p: t_ult.get(p['acts'][-1], gm)
    b3 = lambda p: t_3.get(p['acts'][-3:], b2(p))
    return {
        'B0 média global': lambda p: gm,
        'B1 média por tamanho do prefixo': lambda p: t_k.get(p['k'], gm),
        'B2 média por última atividade': b2,
        'B3 sistema de transição (3 últimas)': b3,
        'B4 sistema de transição + valor do caso': lambda p: t_3v.get((p['acts'][-3:], p['valor']), b3(p)),
    }


def metricas(pred_s, teste):
    real = np.array([p['resto_s'] for p in teste])
    pred = np.asarray(pred_s, dtype=float)
    err = pred - real
    fase = np.array([p['k'] / p['n'] for p in teste])
    out = {'n_prefixos': int(len(real)),
           'mae_d': float(np.abs(err).mean() / DIA),
           'erro_abs_mediano_d': float(np.median(np.abs(err)) / DIA),
           'vies_d': float(err.mean() / DIA),
           'pct_dentro_tolerancia': float((np.abs(err) <= TOLERANCIA_D * DIA).mean())}
    for nome, a, b in (('inicio', 0, 1 / 3), ('meio', 1 / 3, 2 / 3), ('fim', 2 / 3, 1.01)):
        m = (fase >= a) & (fase < b)
        out[f'mae_{nome}_d'] = float(np.abs(err[m]).mean() / DIA)
    return out


def descrever(teste):
    real = np.array([p['resto_s'] for p in teste]) / DIA
    return {'n_prefixos': int(len(real)), 'n_casos': int(len({p['caso'] for p in teste})),
            'resto_real_medio_d': float(real.mean()), 'resto_real_mediano_d': float(np.median(real))}


def amostra_800(casos_teste):
    """Mesma amostra do psp3 (avaliar.py: rng = default_rng(7); choice(len(log), 800, replace=False))."""
    rng = np.random.default_rng(7)
    sel = set(np.sort(rng.choice(len(casos_teste), min(800, len(casos_teste)), replace=False)).tolist())
    return [c for i, c in enumerate(casos_teste) if i in sel]


def lstm_json(log, teste):
    """MAE do tempo restante do LSTM psp3 (3 sementes), lido dos JSONs da bateria do experimento 04."""
    vals, nprefs = [], set()
    for s in (1, 2, 3):
        f = os.path.join(RES_LSTM, f'{log}_log_s{s}.json')
        if os.path.exists(f):
            r = json.load(open(f, encoding='utf-8')).get(teste)
            if r and 'sufixo' in r:
                vals.append(r['sufixo']['mae_tempo_restante_d'])
                nprefs.add(r['sufixo']['n_prefixos'])
    return vals, nprefs


def main():
    valor = valor_do_caso()
    logs = {n: ler_log(os.path.join(DADOS, f'sint_{n}.csv')) for n in LOGS}
    corte = {n: int(round(len(c) / 3)) * 2 for n, c in logs.items()}
    res = {'protocolo': {'treino': 'casos 1..2000', 'teste': 'casos 2001..3000', 'prefixos': 'k = 2..n-1',
                         'tolerancia_d': TOLERANCIA_D}, 'resultados': {}}
    for n_tr in LOGS:
        treino = prefixos(logs[n_tr][:corte[n_tr]], valor)
        modelos = ajustar(treino)
        testes = [('sint_proprio', n_tr)] + ([('sint_limpo', 'N00')] if n_tr != 'N00' else [])
        for nome_teste, n_te in testes:
            casos_te = logs[n_te][corte[n_te]:]
            for recorte, casos in (('fold3_completo', casos_te), ('amostra800', amostra_800(casos_te))):
                teste = prefixos(casos, valor)
                bloco = {'teste': descrever(teste), 'baselines': {}}
                for nome, f in modelos.items():
                    bloco['baselines'][nome] = metricas([f(p) for p in teste], teste)
                if recorte == 'amostra800':
                    vals, nprefs = lstm_json(n_tr, nome_teste)
                    bloco['lstm_psp3'] = {'mae_d_por_semente': vals,
                                          'mae_d_media': float(np.mean(vals)) if vals else None,
                                          'mae_d_dp': float(np.std(vals)) if vals else None,
                                          'n_prefixos_no_json': sorted(nprefs),
                                          'amostra_confere': nprefs == {len(teste)}}
                res['resultados'][f'{n_tr}->{nome_teste}/{recorte}'] = bloco
                print(f'{n_tr} -> {nome_teste} ({n_te}) / {recorte}: {bloco["teste"]}', flush=True)
    os.makedirs(SAIDA, exist_ok=True)
    json.dump(res, open(os.path.join(SAIDA, 'baselines_tempo.json'), 'w', encoding='utf-8'), indent=1,
              ensure_ascii=False)
    escrever_tabelas(res)


def escrever_tabelas(res):
    L = ['# Tempo restante: baselines × LSTM (gerado por experimentos/05_tempo_restante/codigo/baselines_tempo.py)', '',
         f'Tolerância: ±{TOLERANCIA_D} dia. Viés negativo = subestima o tempo restante. '
         'Fases = fração do caso já percorrida (k/n): início < 1/3, meio < 2/3, fim.', '']
    for chave, b in res['resultados'].items():
        t = b['teste']
        L += [f'## {chave}', '',
              f'{t["n_casos"]} casos, {t["n_prefixos"]} prefixos; tempo restante real: média '
              f'{t["resto_real_medio_d"]:.2f} d, mediana {t["resto_real_mediano_d"]:.2f} d', '',
              '| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | MAE início | MAE meio | MAE fim |',
              '|---|---|---|---|---|---|---|---|']
        for nome, m in b['baselines'].items():
            L.append(f'| {nome} | {m["mae_d"]:.3f} | {m["erro_abs_mediano_d"]:.3f} | {m["vies_d"]:+.3f} | '
                     f'{m["pct_dentro_tolerancia"] * 100:.1f}% | {m["mae_inicio_d"]:.3f} | {m["mae_meio_d"]:.3f} | '
                     f'{m["mae_fim_d"]:.3f} |')
        if 'lstm_psp3' in b and b['lstm_psp3']['mae_d_por_semente']:
            l = b['lstm_psp3']
            L.append(f'| **LSTM psp3** ({len(l["mae_d_por_semente"])} sementes) | {l["mae_d_media"]:.3f} ± '
                     f'{l["mae_d_dp"]:.3f} | — | — | — | — | — | — |')
            if not l['amostra_confere']:
                L.append(f'\n> ⚠️ nº de prefixos do JSON do LSTM ({l["n_prefixos_no_json"]}) difere do desta amostra.')
        L.append('')
    open(os.path.join(SAIDA, 'tabelas_baselines.md'), 'w', encoding='utf-8').write('\n'.join(L))


if __name__ == '__main__':
    main()
