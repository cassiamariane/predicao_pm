# -*- coding: utf-8 -*-
"""Converte dados/log_S3_calendario_limpo.csv para o formato exigido pelo
ProcessSequencePrediction (Tax et al. 2017): CaseID,ActivityID,CompleteTimestamp.
- Activity (A..Z) -> inteiro 1..26 (o algoritmo faz chr(int + 161))
- CompleteTimestamp = End_Timestamp, truncado em segundos ("%Y-%m-%d %H:%M:%S")
- eventos mantidos na ordem original (por caso, cronologica)
Nao altera o algoritmo; so prepara o dado de entrada."""
import pandas as pd, os
base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(base, 'dados', 'log_S3_calendario_limpo.csv'))
acts = sorted(d.Activity.unique())
m = {a: i + 1 for i, a in enumerate(acts)}
out = pd.DataFrame({'CaseID': d.CaseID,
                    'ActivityID': d.Activity.map(m),
                    'CompleteTimestamp': pd.to_datetime(d.End_Timestamp).dt.strftime('%Y-%m-%d %H:%M:%S')})
dst = os.path.join(base, 'experimentos', '01_lstm_original_limpo', 'data', 'log_S3_calendario.csv')
out.to_csv(dst, index=False)
print(len(out), 'eventos,', out.CaseID.nunique(), 'casos ->', dst)
print('mapeamento:', m)
