# -*- coding: utf-8 -*-
"""Avalia um modelo do experimento 06 (H8). Uso: python avaliar_h8.py --modelo N00_direto_s1 [--max_casos 0]
Testes: 'sint_proprio' = casos 2001..3000 do log de treino; 'sint_limpo' = casos 2001..3000 do N00 (modelos N10/N30).
Para cada teste, no MESMO modelo: tempo restante DIRETO (saída nova) × SOMA do sufixo previsto, com as métricas do
experimento 05 (MAE, mediana, viés, % em ±0,5 d, MAE por fase), e a acurácia da próxima atividade.
Saída: ../resultados/<modelo>.json"""
import argparse
import json
import os
import sys
import time

import h8_core as H

sys.path.insert(0, os.path.join(H.RAIZ, 'experimentos', '05_tempo_restante', 'codigo'))
import baselines_tempo as B  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--modelo', required=True)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--max_casos', type=int, default=0, help='só para teste rápido')
a = ap.parse_args()
H.P.fixar_semente(123, a.threads)
BASE = os.path.dirname(H.AQUI)
modelo, esc, esc_r, meta = H.carregar(os.path.join(BASE, 'modelos', a.modelo + '.pt'))
valor = H.valores_do_caso() if meta.get('valor_do_caso') else None
res = {'modelo': a.modelo, 'meta': meta}
testes = [('sint_proprio', meta['log'])] + ([('sint_limpo', 'N00')] if meta['log'] != 'N00' else [])
for nome, log_nome in testes:
    t0 = time.time()
    _, te = H.dividir(H.ler(log_nome))
    if a.max_casos:
        te = te.sub(0, a.max_casos)
    S, direto, soma, prox_ok = H.prever(modelo, te, esc, esc_r, valor)
    linhas = [{'k': int(k), 'n': int(S.n[c]), 'resto_s': float(r)} for c, k, r in zip(S.ci, S.ks, S.resto_s)]
    res[nome] = {'n_casos': len(te), 'n_prefixos': len(S), 'acc_proxima': float(prox_ok.mean()),
                 'direto': B.metricas(direto, linhas), 'soma_sufixo': B.metricas(soma, linhas),
                 'segundos': time.time() - t0}
    r = res[nome]
    print(f"{nome}: acc {r['acc_proxima']:.4f} | MAE direto {r['direto']['mae_d']:.3f} d (viés {r['direto']['vies_d']:+.3f}) "
          f"| MAE soma {r['soma_sufixo']['mae_d']:.3f} d (viés {r['soma_sufixo']['vies_d']:+.3f}) | {r['segundos']:.0f}s", flush=True)
os.makedirs(os.path.join(BASE, 'resultados'), exist_ok=True)
if not a.max_casos:
    json.dump(res, open(os.path.join(BASE, 'resultados', a.modelo + '.json'), 'w', encoding='utf-8'), indent=1)
