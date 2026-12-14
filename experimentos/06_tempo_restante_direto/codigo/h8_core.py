# -*- coding: utf-8 -*-
"""Experimento 06 (hipótese H8): o LSTM prevê melhor o tempo restante DIRETAMENTE do que somando o sufixo?

Parte do psp3 (experimentos/04_transferencia_bpi/codigo/psp3_core.py), que NÃO é alterado: daqui só se
importam leitura do log, escalas, blocos do modelo e sementes. O que muda está marcado com [H8-x]:

  [H8-1] Terceira saída: uma LSTM especializada (100 neurônios) + Dense(1) que prevê o TEMPO RESTANTE do caso a
         partir do prefixo, no mesmo desenho do artigo (1 LSTM compartilhada + 1 especializada por tarefa).
  [H8-2] Alvo do tempo restante: segundos até o último evento do caso, divididos pela média do tempo restante no
         treino (escala linear). Perda MAE (L1), que estima a mediana condicional e minimiza diretamente o MAE em
         dias usado na avaliação. Perda total = CE(atividade) + MAE(próximo tempo) + MAE(tempo restante), pesos 1:1:1.
  [H8-3] Variante "valor": o valor do caso (Baixo = 0, Alto = 1) entra como feature extra em cada passo (hipótese H6).
  [H8-4] Avaliação das DUAS formas de obter o tempo restante no MESMO modelo: (a) direta, pela saída nova;
         (b) soma do sufixo previsto (realimentação passo a passo, como prever_sufixo do psp3, com a escala corrigida).
Todo o resto (treino, hiperparâmetros, janela W=36, divisão treino/validação/teste) é igual ao psp3.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(AQUI)))                      # raiz do repositório
sys.path.insert(0, os.path.join(RAIZ, 'experimentos', '04_transferencia_bpi', 'codigo'))
import psp3_core as P  # noqa: E402

NV, W, FIM = P.NV, P.W, P.FIM
DADOS = os.path.join(RAIZ, 'experimentos', '04_transferencia_bpi', 'data')


def ler(log_nome: str) -> P.Log:
    return P.ler_log(os.path.join(DADOS, f'sint_{log_nome}.csv'))


def dividir(log: P.Log):
    """Treino = casos 1..2000, teste = 2001..3000 (round(n/3)*2, igual ao psp3 e ao original)."""
    c = int(round(len(log) / 3)) * 2
    return log.sub(0, c), log.sub(c, len(log))


def valores_do_caso() -> dict:
    d = pd.read_csv(os.path.join(RAIZ, 'dados', 'log_S3_calendario_limpo.csv'), usecols=['CaseID', 'Case_Value'])
    v = d.groupby('CaseID').Case_Value.first()
    return {k: (1.0 if x == 'Alto' else 0.0) for k, x in v.items()}


# Dados
class AmostrasH8:
    """Como psp3_core.Amostras, mais o alvo de tempo restante [H8-2] e a feature opcional do valor do caso [H8-3]."""

    def __init__(self, log: P.Log, esc: P.Escala, esc_r: float, kmin: int, incluir_fim: bool, valor: dict | None):
        self.log, self.esc, self.esc_r, self.valor = log, esc, esc_r, valor
        self.extra = 1 if valor is not None else 0
        self.D = P.D + self.extra
        feats = []
        for cid, a, t in zip(log.ids, log.acts, log.ts):
            F = P.feats_caso(a, t, esc)
            if self.extra:
                F = np.concatenate([F, np.full((len(a), 1), valor[cid], dtype=np.float32)], axis=1)
            feats.append(F)
        self.n = np.array([len(a) for a in log.acts])
        self.off = np.r_[0, np.cumsum(self.n)[:-1]]
        self.F = np.concatenate(feats)
        ci, ks = [], []
        for c, n in enumerate(self.n):
            for k in range(kmin, (n if incluir_fim else n - 1) + 1):
                ci.append(c)
                ks.append(k)
        self.ci, self.ks = np.array(ci), np.array(ks)
        m = len(ci)
        self.ya = np.empty(m, dtype=np.int64)
        self.yt = np.zeros(m, dtype=np.float32)
        self.resto_s = np.zeros(m)
        for j, (c, k) in enumerate(zip(self.ci, self.ks)):
            a, t = log.acts[c], log.ts[c]
            self.resto_s[j] = t[-1] - t[k - 1]
            if k == len(a):
                self.ya[j] = FIM
            else:
                self.ya[j] = a[k]
                self.yt[j] = esc.norm_t(t[k] - t[k - 1])
        self.yr = (self.resto_s / esc_r).astype(np.float32)

    def __len__(self):
        return len(self.ci)

    def lote(self, idx):
        c, k = self.ci[idx], self.ks[idx]
        pos = k[:, None] - W + np.arange(W)[None, :]
        ok = pos >= 0
        glob = self.off[c][:, None] + np.where(ok, pos, 0)
        return torch.from_numpy(self.F[glob] * ok[:, :, None])


# Modelo [H8-1]
class PSPR(nn.Module):
    """PSP do psp3 + terceira LSTM especializada para o tempo restante."""

    def __init__(self, d_in: int, h=100, p=0.2):
        super().__init__()
        bn = lambda: nn.BatchNorm1d(h, eps=1e-3, momentum=0.01)  # noqa: E731
        self.d0, self.l1, self.b1 = P.DropTemporal(p), nn.LSTM(d_in, h, batch_first=True), P.BN3(h)
        self.da, self.la, self.ba = P.DropTemporal(p), nn.LSTM(h, h, batch_first=True), bn()
        self.dt_, self.lt, self.bt = P.DropTemporal(p), nn.LSTM(h, h, batch_first=True), bn()
        self.dr, self.lr_, self.br = P.DropTemporal(p), nn.LSTM(h, h, batch_first=True), bn()
        self.oa, self.ot, self.or_ = nn.Linear(h, NV + 1), nn.Linear(h, 1), nn.Linear(h, 1)
        for l in (self.l1, self.la, self.lt, self.lr_):
            P._init_lstm(l)
        for o in (self.oa, self.ot, self.or_):
            nn.init.xavier_uniform_(o.weight)
            nn.init.zeros_(o.bias)

    def forward(self, x):
        s = self.b1(self.l1(self.d0(x))[0])
        ya = self.ba(self.la(self.da(s))[0][:, -1])
        yt = self.bt(self.lt(self.dt_(s))[0][:, -1])
        yr = self.br(self.lr_(self.dr(s))[0][:, -1])
        return self.oa(ya), self.ot(yt).squeeze(-1), self.or_(yr).squeeze(-1)


def salvar(path, modelo, esc, esc_r, d_in, meta):
    torch.save({'estado': modelo.state_dict(), 'escala': vars(esc), 'esc_r': esc_r, 'd_in': d_in, 'meta': meta}, path)


def carregar(path):
    ck = torch.load(path, weights_only=False)
    m = PSPR(ck['d_in'])
    m.load_state_dict(ck['estado'])
    m.eval()
    return m, P.Escala(**ck['escala']), ck['esc_r'], ck['meta']


# Treino (igual a psp3_core.treinar, mais o termo do tempo restante)
def treinar(log_tr: P.Log, valor: dict | None, seed: int, saida: str, epocas=35, paciencia=42, batch=128,
            threads=4, meta_extra=None):
    P.fixar_semente(seed, threads)
    esc = P.ajustar_escala(log_tr, 'log')                                    # [M4][M5] como no psp3 (--tempo log)
    resto = np.concatenate([t[-1] - t for t in log_tr.ts])
    esc_r = float(resto.mean())                                              # [H8-2] escala só do treino
    S = AmostrasH8(log_tr, esc, esc_r, kmin=1, incluir_fim=True, valor=valor)
    n = len(S)
    nval = int(0.2 * n)
    idx_tr, idx_va = np.arange(n - nval), np.arange(n - nval, n)
    modelo = PSPR(S.D)
    opt = torch.optim.NAdam(modelo.parameters(), lr=0.002, betas=(0.9, 0.999), eps=1e-8, momentum_decay=0.004)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10,
                                                       threshold=1e-4, threshold_mode='abs')
    ce, mae = nn.CrossEntropyLoss(), nn.L1Loss()

    def perda(ix):
        pa, pt, pr = modelo(S.lote(ix))
        la = ce(pa, torch.from_numpy(S.ya[ix]))
        lt = mae(pt, torch.from_numpy(S.yt[ix]))
        lr = mae(pr, torch.from_numpy(S.yr[ix]))
        return la + lt + lr, (la.item(), lt.item(), lr.item())

    hist, melhor, sem_melhora, t0 = [], math.inf, 0, time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        perm = np.random.permutation(idx_tr)
        tot = 0.0
        for b in range(0, len(perm), batch):
            ix = perm[b:b + batch]
            if len(ix) < 2:
                continue
            loss, _ = perda(ix)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(modelo.parameters(), 3.0)
            opt.step()
            tot += loss.item() * len(ix)
        modelo.eval()
        vl, partes = 0.0, np.zeros(3)
        with torch.no_grad():
            for b in range(0, len(idx_va), 2048):
                ix = idx_va[b:b + 2048]
                l, p = perda(ix)
                vl += l.item() * len(ix)
                partes += np.array(p) * len(ix)
        vl /= len(idx_va)
        partes /= len(idx_va)
        sched.step(vl)
        hist.append({'epoca': ep, 'loss': tot / len(idx_tr), 'val_loss': vl, 'val_ativ': partes[0],
                     'val_tempo_prox': partes[1], 'val_tempo_resto': partes[2], 'lr': opt.param_groups[0]['lr']})
        if vl < melhor:
            melhor, sem_melhora = vl, 0
            salvar(saida, modelo, esc, esc_r, S.D, dict({'seed': seed, 'melhor_epoca': ep, 'val_loss': vl,
                                                         'n_treino': len(idx_tr), 'n_val': len(idx_va),
                                                         'batch': batch, 'valor_do_caso': valor is not None},
                                                        **(meta_extra or {})))
        else:
            sem_melhora += 1
        print(f'ep {ep:3d} loss {tot / len(idx_tr):.4f} val {vl:.4f} (ativ {partes[0]:.3f} prox {partes[1]:.3f} '
              f'resto {partes[2]:.3f}) lr {opt.param_groups[0]["lr"]:.5f} melhor {melhor:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
        if sem_melhora >= paciencia:
            break
    with open(saida + '.hist.json', 'w') as f:
        json.dump(hist, f)


# Avaliação [H8-4]
def prever(modelo: PSPR, log: P.Log, esc, esc_r, valor, bs=2048):
    """Para cada prefixo k = 2..n-1: tempo restante direto (saída nova) e pela soma do sufixo previsto
    (realimentação como psp3_core.prever_sufixo, até prever '!' ou W passos). Também a próxima atividade."""
    S = AmostrasH8(log, esc, esc_r, kmin=2, incluir_fim=False, valor=valor)
    direto = np.zeros(len(S))
    soma = np.zeros(len(S))
    prox_ok = np.zeros(len(S), dtype=bool)
    for b in range(0, len(S), bs):
        ix = np.arange(b, min(b + bs, len(S)))
        B = len(ix)
        X = S.lote(ix).numpy().copy()
        c, kk = S.ci[ix], S.ks[ix]
        cv = np.array([valor[log.ids[ci]] for ci in c], dtype=np.float32) if valor is not None else None
        t_ult = np.array([log.ts[ci][ki - 1] for ci, ki in zip(c, kk)])
        t_ini = np.array([log.ts[ci][0] for ci in c])
        t_acum, n_ev = t_ult.copy(), kk.copy()
        vivo = np.ones(B, bool)
        for passo in range(W):
            if not vivo.any():
                break
            with torch.no_grad():
                pa, pt, pr = modelo(torch.from_numpy(X))
            ap = pa.argmax(1).numpy()
            if passo == 0:
                direto[ix] = np.maximum(pr.numpy(), 0.0) * esc_r                               # [H8-4a]
                prox_ok[ix] = ap == S.ya[ix]
            dts = esc.seg_t(pt.numpy())
            vivo &= ~(ap == FIM)
            novo = vivo.copy()
            if not novo.any():
                break
            soma[ix[novo]] += dts[novo]                                                         # [H8-4b]
            t_acum = np.where(novo, t_acum + dts, t_acum)
            n_ev = np.where(novo, n_ev + 1, n_ev)
            row = np.zeros((B, S.D), dtype=np.float32)
            row[np.arange(B), np.minimum(ap, NV - 1)] = 1.0
            row[:, NV] = np.minimum(n_ev, W) / W
            row[:, NV + 1] = esc.norm_t(dts)
            row[:, NV + 2] = esc.norm_t2(t_acum - t_ini)
            row[:, NV + 3] = (t_acum % 86400.0) / 86400.0
            row[:, NV + 4] = ((np.floor(t_acum / 86400.0).astype(np.int64) + 3) % 7) / 7.0
            if cv is not None:
                row[:, P.D] = cv
            X[novo] = np.concatenate([X[novo][:, 1:], row[novo][:, None, :]], axis=1)
    return S, direto, soma, prox_ok
