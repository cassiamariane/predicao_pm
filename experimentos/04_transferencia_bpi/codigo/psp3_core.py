# -*- coding: utf-8 -*-
"""Nucleo do ProcessSequencePrediction portado para Python 3 + PyTorch (versao 'psp3').

Baseado em Tax, Verenich, La Rosa, Dumas (CAiSE 2017) e no codigo original
(experimentos/01_lstm_original_limpo/code/train.py e evaluate_*.py). Cada divergencia do original esta
marcada no codigo com o rotulo [M#] e explicada em docs/experimentos/04_transferencia_bpi.md.

Resumo das modificacoes (M#):
  M1  Python 3 + PyTorch (o original e Python 2 + Keras 2.1.6/TF 1.6).
  M2  Leitor aceita fracao de segundo ("%Y-%m-%d %H:%M:%S[.%f]"); o original so aceita segundos.
  M3  Janela deslizante de W eventos (W=36): prefixos mais longos usam os ultimos W eventos.
      O original usava maxlen = maior caso do treino + 1 e quebraria/truncaria em casos maiores.
  M4  Tempo em escala log1p (--tempo log); o original divide pela media (--tempo linear reproduz o original).
  M5  Constantes de normalizacao (escalas) calculadas SO no treino e gravadas no modelo
      (original: calculadas sobre o log inteiro, inclusive o teste).
  M6  Feature de posicao normalizada: min(pos, W)/W (original: pos bruto 1..maxlen).
  M7  Prefixo completo (alvo '!', fim do caso) tambem e avaliado (original: so k = 2..n-1).
  M8  Sementes fixas (numpy/torch) e numero de threads fixo.
  M9  Batch de 128 (original: batch = maxlen = 36) por custo em CPU.
  M10 Sufixo: tempo restante usa a MESMA escala do treino (original usava divisor3, escala errada).
  M11 Acuracia da proxima atividade calculada corretamente (o script original le colunas erradas).
  M12 Alinhamento explicito de vocabulario entre logs (treino sintetico -> teste real): ver preparar_dados.py.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

NV = 26                      # alfabeto de entrada (A..Z do gerador). O real usa 24 desses ids apos o alinhamento.
W = 36                       # [M3] janela = maior caso do treino sintetico (35) + 1
D = NV + 5                   # one-hot + posicao + dt + t_desde_inicio + hora do dia + dia da semana (igual ao original)
FIM = NV                     # indice da classe '!' (fim de caso) na saida


def fixar_semente(seed: int, threads: int = 8):                          # [M8]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


# Dados
@dataclass
class Log:
    acts: list      # por caso: np.ndarray int (0..NV-1)
    ts: list        # por caso: np.ndarray float64 (epoch s, naive tratado como UTC)
    ids: list       # CaseID

    def __len__(self):
        return len(self.acts)

    def sub(self, a, b):
        return Log(self.acts[a:b], self.ts[a:b], self.ids[a:b])


def ler_log(path, mapa: dict | None = None) -> Log:
    """CSV `CaseID,ActivityID,CompleteTimestamp` (formato do original). [M2] aceita fracao de segundo.
    `mapa` (opcional): ActivityID -> id 1..NV do vocabulario do modelo [M12]."""
    d = pd.read_csv(path)
    ts = pd.to_datetime(d["CompleteTimestamp"], format="mixed").astype("datetime64[ns]")
    sec = (ts.astype("int64").to_numpy() / 1e9).astype(np.float64)
    a = d["ActivityID"].to_numpy().astype(int)
    if mapa is not None:
        a = np.array([mapa[x] for x in a])
    a = a - 1
    assert a.min() >= 0 and a.max() < NV
    cid = d["CaseID"].to_numpy()
    cortes = np.flatnonzero(cid[1:] != cid[:-1]) + 1                     # casos contiguos no arquivo (como no original)
    ini = np.r_[0, cortes]
    fim = np.r_[cortes, len(d)]
    return Log([a[i:j] for i, j in zip(ini, fim)], [sec[i:j] for i, j in zip(ini, fim)], [cid[i] for i in ini])


@dataclass
class Escala:
    modo: str          # 'log' [M4] | 'linear' (original)
    t: float           # escala do dt
    t2: float          # escala do tempo desde o inicio do caso

    def norm_t(self, x):
        x = np.maximum(x, 0.0)
        return (np.log1p(x) if self.modo == "log" else x) / self.t

    def norm_t2(self, x):
        x = np.maximum(x, 0.0)
        return (np.log1p(x) if self.modo == "log" else x) / self.t2

    def seg_t(self, y):
        y = np.maximum(y, 0.0) * self.t
        return np.expm1(y) if self.modo == "log" else y


def ajustar_escala(log: Log, modo: str) -> Escala:
    """[M5] escalas so do treino. 'linear' = media do dt e do t2 (como o original); 'log' = media de log1p."""
    dt = np.concatenate([np.r_[0.0, np.diff(t)] for t in log.ts])
    t2 = np.concatenate([t - t[0] for t in log.ts])
    if modo == "log":
        return Escala("log", float(np.log1p(dt).mean()), float(np.log1p(t2).mean()))
    return Escala("linear", float(dt.mean()), float(t2.mean()))


def feats_caso(a, t, esc: Escala):
    """Matriz (n, D) de features por evento. Mesmas 5 features do original [M6: posicao normalizada]."""
    n = len(a)
    F = np.zeros((n, D), dtype=np.float32)
    F[np.arange(n), a] = 1.0
    F[:, NV] = np.minimum(np.arange(1, n + 1), W) / W                                   # [M6]
    F[:, NV + 1] = esc.norm_t(np.r_[0.0, np.diff(t)])
    F[:, NV + 2] = esc.norm_t2(t - t[0])
    F[:, NV + 3] = (t % 86400.0) / 86400.0
    F[:, NV + 4] = ((np.floor(t / 86400.0).astype(np.int64) + 3) % 7) / 7.0              # 1970-01-01 = quinta (3)
    return F


class Amostras:
    """Todos os prefixos (caso, k) de um log. k = tamanho do prefixo (1..n); alvo = evento k (k==n -> '!')."""

    def __init__(self, log: Log, esc: Escala, kmin: int, incluir_fim: bool, kmax_extra: int = 0):
        self.log, self.esc = log, esc
        feats = [feats_caso(a, t, esc) for a, t in zip(log.acts, log.ts)]
        self.n = np.array([len(a) for a in log.acts])
        self.off = np.r_[0, np.cumsum(self.n)[:-1]]
        self.F = np.concatenate(feats)
        # indices de amostras
        ci, ks = [], []
        for c, n in enumerate(self.n):
            kmax = n if incluir_fim else n - 1
            for k in range(kmin, kmax + 1):
                ci.append(c)
                ks.append(k)
        self.ci, self.ks = np.array(ci), np.array(ks)
        # alvo de atividade e de tempo (normalizado, na escala do treino)
        self.ya = np.empty(len(ci), dtype=np.int64)
        self.yt = np.zeros(len(ci), dtype=np.float32)
        self.dt_seg = np.full(len(ci), np.nan)
        for j, (c, k) in enumerate(zip(self.ci, self.ks)):
            a, t = log.acts[c], log.ts[c]
            if k == len(a):
                self.ya[j] = FIM
                self.yt[j] = 0.0                       # como o original: alvo de tempo do '!' = 0
            else:
                self.ya[j] = a[k]
                dt = t[k] - t[k - 1]
                self.dt_seg[j] = dt
                self.yt[j] = esc.norm_t(dt)

    def __len__(self):
        return len(self.ci)

    def lote(self, idx):
        """Monta X (B, W, D) com os ultimos W eventos do prefixo, preenchimento de zeros a esquerda."""
        c, k = self.ci[idx], self.ks[idx]
        pos = k[:, None] - W + np.arange(W)[None, :]                    # indices de evento dentro do caso
        ok = pos >= 0
        glob = self.off[c][:, None] + np.where(ok, pos, 0)
        X = self.F[glob] * ok[:, :, None]
        return torch.from_numpy(X)


# Modelo
class DropTemporal(nn.Module):
    """Dropout do Keras LSTM(dropout=p): mascara de entrada igual em todos os passos de tempo."""

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        m = (torch.rand(x.shape[0], 1, x.shape[2]) >= self.p).float() / (1 - self.p)
        return x * m


class BN3(nn.Module):
    """BatchNormalization do Keras sobre (N, T, C): estatisticas por canal em N e T."""

    def __init__(self, c):
        super().__init__()
        self.bn = nn.BatchNorm1d(c, eps=1e-3, momentum=0.01)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


def _init_lstm(l: nn.LSTM):
    for n, p in l.named_parameters():
        if "weight_ih" in n:
            nn.init.xavier_uniform_(p)
        elif "weight_hh" in n:
            for i in range(4):
                nn.init.orthogonal_(p.data[i * l.hidden_size:(i + 1) * l.hidden_size])
        else:
            nn.init.zeros_(p)
            if "bias_ih" in n:
                p.data[l.hidden_size:2 * l.hidden_size] = 1.0           # unit_forget_bias do Keras


class PSP(nn.Module):
    """Figura 2(c) do artigo: 1 LSTM compartilhada + 1 LSTM especializada por tarefa (100 neuronios)."""

    def __init__(self, h=100, p=0.2):
        super().__init__()
        self.d0, self.l1, self.b1 = DropTemporal(p), nn.LSTM(D, h, batch_first=True), BN3(h)
        self.da, self.la, self.ba = DropTemporal(p), nn.LSTM(h, h, batch_first=True), nn.BatchNorm1d(h, eps=1e-3, momentum=0.01)
        self.dt_, self.lt, self.bt = DropTemporal(p), nn.LSTM(h, h, batch_first=True), nn.BatchNorm1d(h, eps=1e-3, momentum=0.01)
        self.oa, self.ot = nn.Linear(h, NV + 1), nn.Linear(h, 1)
        for l in (self.l1, self.la, self.lt):
            _init_lstm(l)
        for o in (self.oa, self.ot):
            nn.init.xavier_uniform_(o.weight)
            nn.init.zeros_(o.bias)

    def forward(self, x):
        s = self.b1(self.l1(self.d0(x))[0])
        ya = self.ba(self.la(self.da(s))[0][:, -1])
        yt = self.bt(self.lt(self.dt_(s))[0][:, -1])
        return self.oa(ya), self.ot(yt).squeeze(-1)


def salvar_modelo(path, modelo, esc: Escala, meta: dict):
    torch.save({"estado": modelo.state_dict(), "escala": asdict(esc), "W": W, "NV": NV, "meta": meta}, path)


def carregar_modelo(path):
    ck = torch.load(path, weights_only=False)
    m = PSP()
    m.load_state_dict(ck["estado"])
    m.eval()
    return m, Escala(**ck["escala"]), ck["meta"]


# Treino
def treinar(log_treino: Log, modo_tempo: str, seed: int, saida: str, epocas=500, paciencia=42, batch=128,
            threads=8, verbose=True):
    """Treino multi-tarefa (CE + MAE, pesos 1:1), Nadam lr=0.002, clip por valor 3, ReduceLROnPlateau
    (0.5, paciencia 10, delta 1e-4), EarlyStopping (paciencia 42), validacao = 20% finais das amostras
    (cronologica), exatamente como o original, salvo M3-M9."""
    fixar_semente(seed, threads)
    esc = ajustar_escala(log_treino, modo_tempo)                                         # [M5]
    S = Amostras(log_treino, esc, kmin=1, incluir_fim=True)    # original: i>=1, inclui o '!' como alvo
    n = len(S)
    nval = int(0.2 * n)                                        # Keras validation_split: ultimos 20%
    idx_tr, idx_va = np.arange(n - nval), np.arange(n - nval, n)
    modelo = PSP()
    opt = torch.optim.NAdam(modelo.parameters(), lr=0.002, betas=(0.9, 0.999), eps=1e-8, momentum_decay=0.004)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10,
                                                       threshold=1e-4, threshold_mode="abs")
    ce, mae = nn.CrossEntropyLoss(), nn.L1Loss()
    hist, melhor, sem_melhora = [], math.inf, 0
    t0 = time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        perm = np.random.permutation(idx_tr)
        tot = 0.0
        for b in range(0, len(perm), batch):
            ix = perm[b:b + batch]
            if len(ix) < 2:
                continue
            X = S.lote(ix)
            pa, pt = modelo(X)
            loss = ce(pa, torch.from_numpy(S.ya[ix])) + mae(pt, torch.from_numpy(S.yt[ix]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(modelo.parameters(), 3.0)
            opt.step()
            tot += loss.item() * len(ix)
        modelo.eval()
        with torch.no_grad():
            vl = 0.0
            for b in range(0, len(idx_va), 2048):
                ix = idx_va[b:b + 2048]
                pa, pt = modelo(S.lote(ix))
                vl += (ce(pa, torch.from_numpy(S.ya[ix])) + mae(pt, torch.from_numpy(S.yt[ix]))).item() * len(ix)
        vl /= len(idx_va)
        sched.step(vl)
        hist.append({"epoca": ep, "loss": tot / len(idx_tr), "val_loss": vl, "lr": opt.param_groups[0]["lr"]})
        if vl < melhor:
            melhor, sem_melhora = vl, 0
            salvar_modelo(saida, modelo, esc, {"modo_tempo": modo_tempo, "seed": seed, "melhor_epoca": ep,
                                               "val_loss": vl, "n_treino": len(idx_tr), "n_val": len(idx_va),
                                               "batch": batch})
        else:
            sem_melhora += 1
        if verbose:
            print(f"ep {ep:3d} loss {tot / len(idx_tr):.4f} val {vl:.4f} lr {opt.param_groups[0]['lr']:.5f} "
                  f"melhor {melhor:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if sem_melhora >= paciencia:
            break
    with open(saida + ".hist.json", "w") as f:
        json.dump(hist, f)
    return hist


# Avaliacao
def prever_proxima(modelo: PSP, S: Amostras, bs=4096):
    """Passo unico: argmax da atividade + probabilidades top-3 + tempo ate o proximo evento em segundos."""
    pa_all, pt_all, top3 = [], [], []
    with torch.no_grad():
        for b in range(0, len(S), bs):
            ix = np.arange(b, min(b + bs, len(S)))
            pa, pt = modelo(S.lote(ix))
            pa_all.append(pa.argmax(1).numpy())
            top3.append(pa.topk(3, dim=1).indices.numpy())
            pt_all.append(pt.numpy())
    pa_all, pt_all, top3 = np.concatenate(pa_all), np.concatenate(pt_all), np.concatenate(top3)
    return pa_all, top3, S.esc.seg_t(pt_all)


def metricas_proxima(S: Amostras, pa, top3, pt_seg):
    """[M7] mostra os dois cortes: protocolo original (k <= n-1) e com fim de caso (k <= n)."""
    n = S.n[S.ci]
    sem_fim = S.ks < n
    ok = pa == S.ya
    ok3 = (top3 == S.ya[:, None]).any(1)
    out = {
        "n_predicoes": int(len(ok)),
        "acc_sem_fim": float(ok[sem_fim].mean()),            # protocolo do original
        "acc_com_fim": float(ok.mean()),                     # [M7]
        "acc_fim": float(ok[~sem_fim].mean()) if (~sem_fim).any() else None,
        "top3_sem_fim": float(ok3[sem_fim].mean()),
    }
    dt = S.dt_seg[sem_fim]
    pr = pt_seg[sem_fim]
    out.update({"mae_tempo_s": float(np.abs(dt - pr).mean()), "mae_tempo_h": float(np.abs(dt - pr).mean() / 3600),
                "mediana_dt_real_s": float(np.median(dt)), "mediana_dt_pred_s": float(np.median(pr)),
                "mae_log10_tempo": float(np.abs(np.log10(1 + dt) - np.log10(1 + pr)).mean()),
                "spearman_tempo": float(pd.Series(dt).rank().corr(pd.Series(pr).rank()))})  # spearman = Pearson dos postos (sem scipy)
    return out


def dl_sim(a, b):
    """Similaridade de Damerau-Levenshtein (variante OSA): 1 - dist/max(len)."""
    if not a and not b:
        return 1.0
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return 1 - d[la][lb] / max(la, lb)


def prever_sufixo(modelo: PSP, log: Log, esc: Escala, kmin=2, bs=2048):
    """Realimenta o modelo com a propria predicao ate prever '!' ou W passos (como o original: maxlen passos).
    [M10] o tempo restante usa a escala do treino (o original usava divisor3). Retorna DataFrame por prefixo."""
    S = Amostras(log, esc, kmin=kmin, incluir_fim=False)
    linhas = []
    for b in range(0, len(S), bs):
        ix = np.arange(b, min(b + bs, len(S)))
        B = len(ix)
        X = S.lote(ix).numpy().copy()                             # (B, W, D)
        c, kk = S.ci[ix], S.ks[ix]
        t_ult = np.array([log.ts[ci][ki - 1] for ci, ki in zip(c, kk)])
        t_ini = np.array([log.ts[ci][0] for ci in c])
        t_acum = t_ult.copy()
        n_ev = kk.copy()
        vivo = np.ones(B, bool)
        pred = [[] for _ in range(B)]
        tempo_pred = np.zeros(B)
        for _ in range(W):
            if not vivo.any():
                break
            with torch.no_grad():
                pa, pt = modelo(torch.from_numpy(X))
            ap = pa.argmax(1).numpy()
            dts = esc.seg_t(pt.numpy())
            fim = (ap == FIM) & vivo
            vivo &= ~fim
            novo = vivo.copy()
            if not novo.any():
                break
            for j in np.flatnonzero(novo):
                pred[j].append(int(ap[j]))
            tempo_pred[novo] += dts[novo]
            t_acum = np.where(novo, t_acum + dts, t_acum)
            n_ev = np.where(novo, n_ev + 1, n_ev)
            row = np.zeros((B, D), dtype=np.float32)
            row[np.arange(B), np.minimum(ap, NV - 1)] = 1.0
            row[:, NV] = np.minimum(n_ev, W) / W
            row[:, NV + 1] = esc.norm_t(dts)
            row[:, NV + 2] = esc.norm_t2(t_acum - t_ini)
            row[:, NV + 3] = (t_acum % 86400.0) / 86400.0
            row[:, NV + 4] = ((np.floor(t_acum / 86400.0).astype(np.int64) + 3) % 7) / 7.0
            X[novo] = np.concatenate([X[novo][:, 1:], row[novo][:, None, :]], axis=1)
        for j in range(B):
            a, t = log.acts[c[j]], log.ts[c[j]]
            real = [int(x) for x in a[kk[j]:]]
            linhas.append({"caso": c[j], "k": int(kk[j]), "dls": dl_sim(real, pred[j]),
                           "prim_ok": int(len(pred[j]) > 0 and pred[j][0] == real[0]),
                           "len_real": len(real), "len_pred": len(pred[j]),
                           "resto_real_s": float(t[-1] - t[kk[j] - 1]), "resto_pred_s": float(tempo_pred[j])})
    return pd.DataFrame(linhas)


# Linhas de base (sem tempo) - cadeias de Markov com recuo para ordens menores
class Markov:
    def __init__(self, log: Log, ordem: int):
        self.o = ordem
        self.tab = [dict() for _ in range(ordem + 1)]            # tab[m][contexto(m)] -> contagens
        for a in log.acts:
            seq = list(a) + [FIM]
            for i in range(1, len(seq)):
                for m in range(0, ordem + 1):
                    if i - m < 0:
                        break
                    ctx = tuple(seq[i - m:i])
                    d = self.tab[m].setdefault(ctx, np.zeros(NV + 1))
                    d[seq[i]] += 1

    def prever(self, prefixo):
        for m in range(min(self.o, len(prefixo)), -1, -1):
            d = self.tab[m].get(tuple(prefixo[len(prefixo) - m:]) if m else ())
            if d is not None:
                return int(d.argmax())
        return FIM


def acc_markov(log_treino: Log, log_teste: Log, ordens=(1, 2, 3, 4), incluir_fim=False):
    res = {}
    for o in ordens:
        mk = Markov(log_treino, o)
        ok = tot = 0
        for a in log_teste.acts:
            kmax = len(a) if incluir_fim else len(a) - 1
            for k in range(2, kmax + 1):
                alvo = a[k] if k < len(a) else FIM
                ok += mk.prever(list(a[:k])) == alvo
                tot += 1
        res[f"markov{o}"] = ok / tot
    return res
