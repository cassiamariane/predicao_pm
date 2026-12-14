# -*- coding: utf-8 -*-
"""Baselines de tempo restante no log REAL (BPI Challenge 2017, só lifecycle=complete), para comparar com a
referência REAL_ref do psp3 (LSTM treinado e testado no próprio BPI).

Pergunta que responde: o LSTM empata com tabelas simples só no nosso log sintético (culpa do log) ou também
num log real (limitação do método)? Documentação: docs/experimentos/05b_tempo_restante_culpa_do_log.md

Protocolo (idêntico a treinar.py/avaliar.py do psp3 para o modelo REAL_ref):
  - log: experimentos/04_transferencia_bpi/data/bpi2017_proprio.csv (casos ordenados pelo início)
  - treino do LSTM: primeiros 6.000 casos (--max_casos 6000). Aqui: as baselines com os MESMOS 6.000 casos
    e, como variação, com os 21.006 casos dos 2/3 iniciais
  - teste: último 1/3 (casos 21.007..31.509); amostra de 800 casos com default_rng(7), como no avaliar.py
  - prefixos k = 2..n-1; tempo restante = último evento - evento k
O BPI não tem o "valor do caso" do sintético, então B4 não se aplica.
Uso (raiz do repositório PM): python experimentos/05_tempo_restante/codigo/baselines_bpi.py
Saída: experimentos/05_tempo_restante/resultados/baselines_bpi.json
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_tempo as B  # noqa: E402


def main():
    casos = B.ler_log(os.path.join(B.DADOS, 'bpi2017_proprio.csv'))
    sem_valor = defaultdict(lambda: None)
    corte = int(round(len(casos) / 3)) * 2
    teste_casos = B.amostra_800(casos[corte:])
    teste = B.prefixos(teste_casos, sem_valor)
    ref = json.load(open(os.path.join(B.RES_LSTM, 'REAL_ref.json'), encoding='utf-8'))['real_fold3']['sufixo']
    assert ref['n_prefixos'] == len(teste), f'amostra difere do REAL_ref: {ref["n_prefixos"]} x {len(teste)}'
    res = {'teste': B.descrever(teste), 'LSTM REAL_ref (psp3, 6.000 casos, 1 semente)':
           {'mae_d': ref['mae_tempo_restante_d']}}
    for nome_tr, n in (('6000 casos (igual ao LSTM)', 6000), (f'{corte} casos (2/3 iniciais)', corte)):
        treino = B.prefixos(casos[:n], sem_valor)
        for nome, f in B.ajustar(treino).items():
            if nome.startswith('B4'):
                continue
            res[f'{nome} | treino {nome_tr}'] = B.metricas([f(p) for p in teste], teste)
    os.makedirs(B.SAIDA, exist_ok=True)
    json.dump(res, open(os.path.join(B.SAIDA, 'baselines_bpi.json'), 'w', encoding='utf-8'), indent=1,
              ensure_ascii=False)
    print(res['teste'])
    for nome, m in res.items():
        if nome != 'teste':
            extra = '' if len(m) == 1 else (f' | mediana {m["erro_abs_mediano_d"]:.2f} | viés {m["vies_d"]:+.2f} | '
                                             f'início {m["mae_inicio_d"]:.2f} meio {m["mae_meio_d"]:.2f} fim {m["mae_fim_d"]:.2f}')
            print(f'{nome:70s} MAE {m["mae_d"]:.2f} d{extra}')


if __name__ == '__main__':
    main()
