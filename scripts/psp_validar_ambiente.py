# -*- coding: utf-8 -*-
"""Valida o ambiente (Py2.7 + TF + Keras) antes do treino: versoes, imports usados
pelo train.py e se o dropout das LSTMs esta efetivamente ativo no treino."""
from __future__ import print_function
import sys, numpy as np
import tensorflow as tf, keras
from keras import backend as K
from keras.layers import Input
from keras.layers.recurrent import LSTM
from keras.layers.normalization import BatchNormalization
from keras.optimizers import Nadam
from keras.models import Model
print('python', sys.version.split()[0], '| numpy', np.__version__, '| tf', tf.__version__,
      '| keras', keras.__version__, '| backend', K.backend())
np.set_printoptions(threshold=np.nan)
np.random.seed(0)
x = np.random.rand(4, 10, 31).astype('float32')
def lstm_out(dropout):
    inp = Input(shape=(10, 31))
    out = LSTM(100, implementation=2, kernel_initializer='glorot_uniform',
               return_sequences=False, dropout=dropout)(inp)
    f = K.function([inp, K.learning_phase()], [out])
    return f
for d in (0.0, 0.2):
    f = lstm_out(d)
    train_var = np.abs(f([x, 1])[0] - f([x, 1])[0]).max()
    infer_var = np.abs(f([x, 0])[0] - f([x, 0])[0]).max()
    print('dropout=%.1f  variacao treino=%.6f  variacao inferencia=%.6f' % (d, train_var, infer_var))
    if d == 0.2:
        assert train_var > 0, 'DROPOUT INATIVO'
        assert infer_var == 0
    else:
        assert train_var == 0
print('OK: dropout=0.2 ativo no treino e desligado na inferencia')
