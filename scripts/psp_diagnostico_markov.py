# -*- coding: utf-8 -*-
"""Diagnostico do baseline com tabelas de Markov (SEM rede neural) no log limpo.

Responde: o que, alem das ultimas atividades, ajuda a prever a proxima atividade?
Compara varios "contextos" (quanto da historia e quais atributos a tabela enxerga).

Protocolo (o mesmo do algoritmo ProcessSequencePrediction):
  - treino = 2.000 primeiros casos; teste = 1.000 ultimos (casos 2001-3000);
  - prefixos de tamanho 2 ate n-1 (17.456 previsoes no teste);
  - a previsao e a atividade mais frequente no treino para aquele contexto.
"Recuo": se o contexto exato nao apareceu no treino, tenta um contexto menor
(ordem 3 -> 2 -> 1). E por isso que o "Markov ordem 3" daqui (0,811) difere do
da tabela de docs/experimentos/02_ruido.md (0,801, sem recuo, feito
por psp_ablacao_ruido.py).

Tambem imprime a acuracia por tamanho de prefixo e por atividade REAL do proximo
evento (as que mais erram), para o contexto "M3+valor".

Usa so a biblioteca padrao. Uso: python -I psp_diagnostico_markov.py [log.csv]
"""
import collections
import csv
import os
import sys

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
caminho = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base, 'dados', 'log_S3_calendario_limpo.csv')

# cada caso: lista de (atividade, valor do caso, papel do recurso, recurso)
casos = {}
with open(caminho, encoding='utf-8') as f:
    for r in csv.DictReader(f):
        casos.setdefault(r['CaseID'], []).append((r['Activity'], r['Case_Value'], r['Resource_Role'], r['Resource']))
ids = sorted(casos)
treino, teste = ids[:2000], ids[2000:]


def contextos(seq, i, tipo):
    """Contextos candidatos, do mais especifico ao mais geral (o primeiro que existir no treino vence)."""
    acts = [s[0] for s in seq[:i]]
    valor = seq[0][1]
    ult = lambda k: tuple(acts[-k:])
    contagem = tuple(sorted(collections.Counter(acts).items()))
    if tipo == 'M3':
        return [(ult(3),), (ult(2),), (ult(1),)]
    if tipo == 'M3+valor':
        return [(ult(3), valor), (ult(2), valor), (ult(1), valor), (ult(1),)]
    if tipo == 'M3+papel':
        return [(ult(3), seq[i - 1][2]), (ult(2),), (ult(1),)]
    if tipo == 'M3+recurso':
        return [(ult(3), seq[i - 1][3]), (ult(2),), (ult(1),)]
    if tipo == 'conjunto':  # contagem de tudo que ja ocorreu + ultima atividade
        return [(contagem, acts[-1]), (ult(2),), (ult(1),)]
    if tipo == 'conjunto+valor':
        return [(contagem, acts[-1], valor), (contagem, acts[-1]), (ult(2),), (ult(1),)]
    if tipo == 'caso inteiro':
        return [(tuple(acts),), (ult(3),), (ult(2),), (ult(1),)]
    raise ValueError(tipo)


def rodar(tipo):
    tabelas = [collections.defaultdict(collections.Counter) for _ in range(4)]
    for c in treino:
        s = casos[c]
        for i in range(2, len(s)):
            for nivel, cx in enumerate(contextos(s, i, tipo)):
                tabelas[nivel][cx][s[i][0]] += 1
    acertos = total = 0
    por_prefixo = collections.defaultdict(lambda: [0, 0])
    por_real = collections.defaultdict(lambda: [0, 0])
    for c in teste:
        s = casos[c]
        for i in range(2, len(s)):
            pred = None
            for nivel, cx in enumerate(contextos(s, i, tipo)):
                if cx in tabelas[nivel]:
                    pred = tabelas[nivel][cx].most_common(1)[0][0]
                    break
            ok = pred == s[i][0]
            acertos += ok
            total += 1
            por_prefixo[i][0] += ok
            por_prefixo[i][1] += 1
            por_real[s[i][0]][0] += ok
            por_real[s[i][0]][1] += 1
    print('%-16s acuracia=%.4f (n=%d)' % (tipo, acertos / total, total))
    return por_prefixo, por_real


por_prefixo = por_real = None
for tipo in ['M3', 'M3+valor', 'M3+papel', 'M3+recurso', 'conjunto', 'conjunto+valor', 'caso inteiro']:
    r = rodar(tipo)
    if tipo == 'M3+valor':
        por_prefixo, por_real = r

print('\nM3+valor por tamanho do prefixo:')
print(' '.join('%d:%.2f' % (i, por_prefixo[i][0] / por_prefixo[i][1]) for i in sorted(por_prefixo) if i <= 14))
print('\nM3+valor por atividade REAL do proximo evento (10 piores, n>=300):')
for acc, ativ, n in sorted((v[0] / v[1], k, v[1]) for k, v in por_real.items() if v[1] >= 300)[:10]:
    print('  %s acc=%.2f n=%d' % (ativ, acc, n))
