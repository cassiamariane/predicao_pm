# -*- coding: utf-8 -*-
"""Baselines de tempo restante pela MEDIANA do grupo, para comparar de forma justa com o LSTM direto (H8).

Por quê: o LSTM direto é treinado com perda MAE, e o valor que minimiza o erro absoluto é a MEDIANA condicional.
As baselines do experimento 05 preveem a MÉDIA do grupo (viés ~0, mas MAE maior quando a distribuição é
assimétrica). Sem baselines pela mediana, parte da vantagem do LSTM direto pode ser só "mediana × média".

Tudo igual ao experimento 05 (mesmos logs, treino = casos 1..2000, teste = casos 2001..3000, prefixos k = 2..n-1,
mesmas métricas e mesma hierarquia de recuo B4 -> B3 -> B2 -> B0); só troca média por mediana.
Leitura, prefixos e métricas são importados de experimentos/05_tempo_restante/codigo/baselines_tempo.py,
que NÃO é alterado. As versões pela média são recalculadas aqui só para conferir que batem com o 05.

Uso (a partir da raiz do repositório PM):
  python experimentos/06_tempo_restante_direto/codigo/baselines_mediana.py
Saída: experimentos/06_tempo_restante_direto/resultados/baselines_mediana.json
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(AQUI)))                      # raiz do repositório
sys.path.insert(0, os.path.join(RAIZ, 'experimentos', '05_tempo_restante', 'codigo'))
import baselines_tempo as B  # noqa: E402

SAIDA = os.path.join(os.path.dirname(AQUI), 'resultados', 'baselines_mediana.json')
# os mesmos pares (treino -> teste) avaliados na bateria do H8
PARES = [('N00', 'sint_proprio', 'N00'), ('N30', 'sint_proprio', 'N30'), ('N30', 'sint_limpo', 'N00')]


def agregado_por(treino, chave, agg):
    g = defaultdict(list)
    for p in treino:
        g[chave(p)].append(p['resto_s'])
    return {k: float(agg(v)) for k, v in g.items()}


def ajustar(treino, agg, rot):
    """Mesma estrutura de B.ajustar, com a estatística do grupo como parâmetro (np.mean ou np.median)."""
    g0 = float(agg([p['resto_s'] for p in treino]))
    t_ult = agregado_por(treino, lambda p: p['acts'][-1], agg)
    t_3 = agregado_por(treino, lambda p: p['acts'][-3:], agg)
    t_3v = agregado_por(treino, lambda p: (p['acts'][-3:], p['valor']), agg)
    b2 = lambda p: t_ult.get(p['acts'][-1], g0)
    b3 = lambda p: t_3.get(p['acts'][-3:], b2(p))
    return {
        f'B0 {rot} global': lambda p: g0,
        f'B3 sistema de transição (3 últimas), {rot}': b3,
        f'B4 sistema de transição + valor do caso, {rot}': lambda p: t_3v.get((p['acts'][-3:], p['valor']), b3(p)),
    }


def main():
    valor = B.valor_do_caso()
    logs = {n: B.ler_log(os.path.join(B.DADOS, f'sint_{n}.csv')) for n in ('N00', 'N30')}
    corte = {n: int(round(len(c) / 3)) * 2 for n, c in logs.items()}
    ref05 = json.load(open(os.path.join(B.SAIDA, 'baselines_tempo.json'), encoding='utf-8'))['resultados']
    res = {'protocolo': 'igual ao experimento 05 (fold3_completo); previsão = mediana do grupo', 'resultados': {}}
    for n_tr, nome_teste, n_te in PARES:
        treino = B.prefixos(logs[n_tr][:corte[n_tr]], valor)
        teste = B.prefixos(logs[n_te][corte[n_te]:], valor)
        bloco = {'teste': B.descrever(teste), 'mediana': {}, 'media_conferencia': {}}
        for nome, f in ajustar(treino, np.median, 'mediana').items():
            bloco['mediana'][nome] = B.metricas([f(p) for p in teste], teste)
        # conferência: a versão pela média tem de reproduzir o experimento 05
        ref = ref05[f'{n_tr}->{nome_teste}/fold3_completo']['baselines']
        for (nome, f), nome05 in zip(ajustar(treino, np.mean, 'média').items(),
                                     ('B0 média global', 'B3 sistema de transição (3 últimas)',
                                      'B4 sistema de transição + valor do caso')):
            m = B.metricas([f(p) for p in teste], teste)
            assert abs(m['mae_d'] - ref[nome05]['mae_d']) < 1e-9, f'{nome} não confere com o 05'
            bloco['media_conferencia'][nome05] = m
        chave = f'{n_tr}->{nome_teste}/fold3_completo'
        res['resultados'][chave] = bloco
        print(f'\n{chave} ({bloco["teste"]["n_prefixos"]} prefixos; real: média '
              f'{bloco["teste"]["resto_real_medio_d"]:.2f} d, mediana {bloco["teste"]["resto_real_mediano_d"]:.2f} d)')
        for grupo in ('media_conferencia', 'mediana'):
            for nome, m in bloco[grupo].items():
                print(f'  {nome:<55} MAE {m["mae_d"]:.3f} | viés {m["vies_d"]:+.3f} | ±0,5d {m["pct_dentro_tolerancia"]:.1%}'
                      f' | início {m["mae_inicio_d"]:.3f} meio {m["mae_meio_d"]:.3f} fim {m["mae_fim_d"]:.3f}')
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    json.dump(res, open(SAIDA, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
