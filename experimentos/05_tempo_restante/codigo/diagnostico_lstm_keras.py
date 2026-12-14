# -*- coding: utf-8 -*-
"""Diagnóstico por prefixo do tempo restante do LSTM ORIGINAL (Keras, execução de 17/11), log limpo N00.

Por que existe: os JSONs do psp3 só guardam o MAE médio do tempo restante. Para ver VIÉS e erro POR FASE
do caso é preciso a previsão de cada prefixo, e só a execução original (Keras) gravou isso, em
experimentos/01_lstm_original_limpo/code/output_files/results/suffix_and_remaining_time_log_S3_calendario.csv.

Correção de escala (diagnóstico, não altera o algoritmo): o script original multiplica a saída de tempo por
divisor3 = 126.805 s, mas o modelo foi treinado com divisor = 12.506 s (ver 01a_lstm_original_limpo_execucao.md,
seção 5.4). Aqui as previsões gravadas são multiplicadas por divisor/divisor3, como no diagnóstico daquele doc
(MAE 1,02 d). É o mesmo problema que o psp3 corrigiu em [M10].

Compara com as baselines de baselines_tempo.py no MESMO conjunto (fold3 completo do N00, 17.456 prefixos).
Uso (raiz do repositório PM): python experimentos/05_tempo_restante/codigo/diagnostico_lstm_keras.py
Saída: experimentos/05_tempo_restante/resultados/diagnostico_lstm_keras.json
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_tempo as B  # noqa: E402

DIVISOR, DIVISOR3 = 12506.0, 126805.0          # valores do log N00 (01a_lstm_original_limpo_execucao.md)
ARQ = os.path.join(B.RAIZ, 'experimentos', '01_lstm_original_limpo', 'code', 'output_files', 'results',
                   'suffix_and_remaining_time_log_S3_calendario.csv')


def main():
    valor = B.valor_do_caso()
    casos = B.ler_log(os.path.join(B.DADOS, 'sint_N00.csv'))
    corte = int(round(len(casos) / 3)) * 2
    treino, teste = B.prefixos(casos[:corte], valor), B.prefixos(casos[corte:], valor)
    keras = {}
    with open(ARQ, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            keras[(r['CaseID'], int(r['Prefix length']))] = (float(r['Predicted times']) * DIVISOR / DIVISOR3,
                                                            float(r['Ground truth times']))
    # confere que o tempo real do arquivo do Keras é o mesmo calculado aqui (protocolo idêntico)
    difs = [abs(keras[(p['caso'], p['k'])][1] - p['resto_s']) for p in teste]
    assert len(keras) == len(teste) and max(difs) <= 1.0, 'prefixos/tempos do Keras não batem com o protocolo'
    res = {'teste': B.descrever(teste),
           'LSTM Keras 17/11 (escala corrigida)': B.metricas([keras[(p['caso'], p['k'])][0] for p in teste], teste)}
    for nome, f in B.ajustar(treino).items():
        res[nome] = B.metricas([f(p) for p in teste], teste)
    os.makedirs(B.SAIDA, exist_ok=True)
    json.dump(res, open(os.path.join(B.SAIDA, 'diagnostico_lstm_keras.json'), 'w', encoding='utf-8'), indent=1,
              ensure_ascii=False)
    print('| Previsor | MAE (d) | Erro abs. mediano (d) | Viés (d) | % dentro de ±0,5 d | início | meio | fim |')
    for nome, m in res.items():
        if nome == 'teste':
            continue
        print(f'| {nome} | {m["mae_d"]:.3f} | {m["erro_abs_mediano_d"]:.3f} | {m["vies_d"]:+.3f} | '
              f'{m["pct_dentro_tolerancia"] * 100:.1f}% | {m["mae_inicio_d"]:.3f} | {m["mae_meio_d"]:.3f} | '
              f'{m["mae_fim_d"]:.3f} |')


if __name__ == '__main__':
    main()
