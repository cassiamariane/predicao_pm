"""Avaliação de predição de tempo (tempo restante e duração total do caso).

Princípios anti-vazamento (todos testados em validacao.py / testes_vazamento):
  1. split TEMPORAL por caso com PURGA: treino só com casos que terminaram antes do início
     da validação; validação só com casos que terminaram antes do início do teste;
  2. warm-up e cauda do sistema descartados (sistema começa/termina vazio);
  3. estatísticas de imputação ajustadas só no treino;
  4. features em t = fim do k-ésimo evento usam apenas informação com timestamp <= t
     (inclusive as de carga do sistema: WIP, fila antes de Q);
  5. alvo vem do log LIMPO (verdade-fundamental), features vêm do log observável (talvez ruidoso).

Alvos:
  * 'restante': tempo restante após cada evento (todos os prefixos) — alvo principal;
  * 'total'   : duração total do caso, prevista na chegada (prefixo k=1).
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gerador"))  # gerador do log

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import gerador_bizagi as gb
from ruido import RUIDOS, injetar_ruido, observavel

warnings.filterwarnings("ignore")
ACTS = gb.ACTIVITIES
UNK = "?"
CAT = ACTS + [UNK]
ACODE = {a: i for i, a in enumerate(CAT)}
NONE_CODE = len(CAT)          # "sem evento anterior"
FEAT_CAT = ["last_act", "prev_act"]
FEAT_NUM = (["k", "elapsed", "since_prev", "cum_dur", "value", "hour", "weekday",
             "wip", "n_pre_Q", "n_post_Q"] + [f"n_{a}" for a in CAT])
FEATURES = FEAT_CAT + FEAT_NUM
FASE = {**{a: "1_Entrada" for a in "ABCDEF"}, **{a: "2_Paralelo" for a in "GHIJKLMNOP"},
        "Q": "3_Gargalo", **{a: "4_Final" for a in "RSTUVWXYZ"}, UNK: "5_Desconhecida"}
T0 = pd.Timestamp(gb.T0)


def _min(ts: pd.Series) -> np.ndarray:
    return ((ts - T0).dt.total_seconds() / 60.0).to_numpy()


# Split temporal com purga
def dividir(casos: pd.DataFrame, frac=(0.6, 0.2, 0.2), warmup=None, cauda=None) -> dict:
    n = len(casos)
    w = warmup if warmup is not None else max(500, int(0.06 * n))
    c = cauda if cauda is not None else max(50, int(0.03 * n))
    usable = np.arange(w, n - c)
    m = len(usable)
    arr = casos["Arrival_min"].to_numpy()
    end = casos["Case_End_min"].to_numpy()
    t_val = arr[usable[int(frac[0] * m)]]
    t_test = arr[usable[int((frac[0] + frac[1]) * m)]]
    ua, ue = arr[usable], end[usable]
    train = usable[(ua < t_val) & (ue <= t_val)]
    val = usable[(ua >= t_val) & (ua < t_test) & (ue <= t_test)]
    test = usable[ua >= t_test]
    return dict(train=train, val=val, test=test, t_val=float(t_val), t_test=float(t_test),
                warmup=w, cauda=c, purgados=int(m - len(train) - len(val) - len(test)))


# Imputação (ajustada só no treino)
class Imputador:
    """Atividade ausente -> '?'; End ausente -> Start + mediana da duração da atividade."""

    def fit(self, obs_train: pd.DataFrame):
        d = obs_train.dropna(subset=["Activity", "End_Timestamp"])
        dur = (d["End_Timestamp"] - d["Start_Timestamp"]).dt.total_seconds() / 60.0
        self.med = dur.groupby(d["Activity"]).median().to_dict()
        self.med_global = float(dur.median())
        self.n_fit_cases = int(obs_train["Case_Index"].nunique())
        return self

    def transform(self, obs: pd.DataFrame) -> pd.DataFrame:
        o = obs.copy()
        act = o["Activity"].astype(object).where(o["Activity"].notna(), UNK)
        o["Activity"] = act
        med = act.map(self.med).fillna(self.med_global).astype(float)
        miss = o["End_Timestamp"].isna()
        o.loc[miss, "End_Timestamp"] = o.loc[miss, "Start_Timestamp"] + pd.to_timedelta(med[miss], unit="m")
        return o


# Features causais por prefixo
def construir(obs_imp: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por evento (prefixo que termina nele). Só usa informação com timestamp <= t."""
    d = obs_imp.copy()
    d["_s"] = _min(d["Start_Timestamp"])
    d["_e"] = _min(d["End_Timestamp"])
    d["_a"] = d["Activity"].map(ACODE).fillna(ACODE[UNK]).astype(int)
    o = np.lexsort((d["_a"].to_numpy(), d["_s"].to_numpy(), d["_e"].to_numpy(), d["Case_Index"].to_numpy()))
    d = d.iloc[o].reset_index(drop=True)
    ci = d["Case_Index"].to_numpy()
    n = len(d)
    t, s, a = d["_e"].to_numpy(), d["_s"].to_numpy(), d["_a"].to_numpy()

    first = np.r_[True, ci[1:] != ci[:-1]]
    start_idx = np.flatnonzero(first)
    grp = np.cumsum(first) - 1
    k = np.arange(n) - start_idx[grp] + 1
    case_ids = ci[start_idx]
    case_start = np.minimum.reduceat(s, start_idx)
    case_end = np.maximum.reduceat(t, start_idx)
    elapsed = t - case_start[grp]
    prev_t = np.r_[np.nan, t[:-1]]
    since_prev = np.where(first, 0.0, t - prev_t)
    prev_a = np.where(first, NONE_CODE, np.r_[NONE_CODE, a[:-1]])
    dur = t - s
    cum_dur = pd.Series(dur).groupby(grp).cumsum().to_numpy()
    M = np.zeros((n, len(CAT)))
    M[np.arange(n), a] = 1
    counts = pd.DataFrame(M).groupby(grp).cumsum().to_numpy()

    # carga do sistema em t (causal; exclui o próprio caso)
    def first_end(code):
        sel = a == ACODE[code]
        ser = pd.Series(t[sel]).groupby(grp[sel]).min()
        out = np.full(len(case_ids), np.nan)
        out[ser.index.to_numpy()] = ser.to_numpy()
        return out

    eP, eK, eQ = first_end("P"), first_end("K"), first_end("Q")
    join = np.fmax(eP, eK)
    join[np.isnan(eP) | np.isnan(eK)] = np.nan
    arr_sorted = np.sort(case_start)
    clo_sorted = np.sort(case_end)
    join_sorted = np.sort(join[~np.isnan(join)])
    q_sorted = np.sort(eQ[~np.isnan(eQ)])
    A = np.searchsorted(arr_sorted, t, "right")
    C = np.searchsorted(clo_sorted, t, "right")
    J = np.searchsorted(join_sorted, t, "right")
    Qd = np.searchsorted(q_sorted, t, "right")
    own_closed = (case_end[grp] <= t).astype(int)
    own_join = (~np.isnan(join[grp]) & (join[grp] <= t)).astype(int)
    own_q = (~np.isnan(eQ[grp]) & (eQ[grp] <= t)).astype(int)
    wip = (A - 1) - (C - own_closed)
    n_pre_q = (J - own_join) - (Qd - own_q)
    n_post_q = (Qd - own_q) - (C - own_closed)

    mday = t % 1440
    X = pd.DataFrame({
        "Case_Index": ci, "EventID": d["EventID"].to_numpy(), "t": t,
        "last_act": a, "prev_act": prev_a, "k": k, "elapsed": elapsed, "since_prev": since_prev,
        "cum_dur": cum_dur, "value": (d["Case_Value"].to_numpy() == "Alto").astype(int),
        "hour": mday / 60.0, "weekday": (gb.T0.weekday() + (t // 1440).astype(int)) % 7,
        "wip": np.clip(wip, 0, None), "n_pre_Q": np.clip(n_pre_q, 0, None), "n_post_Q": np.clip(n_post_q, 0, None),
    })
    for j, name in enumerate(CAT):
        X[f"n_{name}"] = counts[:, j]
    X["fase"] = pd.Series(a).map(lambda c: FASE[CAT[c]] if c < len(CAT) else FASE[UNK]).to_numpy()
    return X


def anexar_alvos(X: pd.DataFrame, log: pd.DataFrame, casos: pd.DataFrame) -> pd.DataFrame:
    """Alvos a partir do log LIMPO (verdade-fundamental)."""
    end_true = log.set_index("EventID")["End_min"]
    X = X.copy()
    X["rem_true"] = X["Case_Index"].map(casos["Case_End_min"]).to_numpy() - X["EventID"].map(end_true).to_numpy()
    X["tot_true"] = X["Case_Index"].map(casos["Duracao_min"]).to_numpy()
    return X


# Baselines e modelo
def metricas(y, p):
    e = np.asarray(p) - np.asarray(y)
    return float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean()))


def baselines(tr: pd.DataFrame, te: pd.DataFrame, alvo: str, tot_medio_treino: float) -> dict:
    y = tr[alvo]
    out = {"B0_media_global": np.full(len(te), y.mean()), "B0_mediana_global": np.full(len(te), y.median())}
    if alvo == "rem_true":
        g1 = y.groupby(tr["last_act"]).mean()
        out["B1_media_por_ultima_atividade"] = te["last_act"].map(g1).fillna(y.mean()).to_numpy()
        g1m = y.groupby(tr["last_act"]).median()
        out["B1_mediana_por_ultima_atividade"] = te["last_act"].map(g1m).fillna(y.median()).to_numpy()
        g2 = y.groupby([tr["last_act"], tr["value"]]).mean()
        key = list(zip(te["last_act"], te["value"]))
        out["B2_media_por_atividade_e_valor"] = np.array([g2.get(kk, y.mean()) for kk in key])
        out["B3_total_medio_menos_decorrido"] = np.clip(tot_medio_treino - te["elapsed"].to_numpy(), 0, None)
    else:
        g = y.groupby(tr["value"]).mean()
        out["B2_media_por_valor"] = te["value"].map(g).fillna(y.mean()).to_numpy()
    return out


CONFIGS = [dict(learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40),
           dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80)]


def _hgb(loss, cfg, seed, max_iter=300):
    return HistGradientBoostingRegressor(loss=loss, max_iter=max_iter, l2_regularization=0.1,
                                         categorical_features=[0, 1], early_stopping=False,
                                         random_state=seed, **cfg)


def ajustar_hgb(tr, va, alvo, loss, seed, feats=FEATURES, max_iter=300, configs=CONFIGS):
    best, best_cfg = None, None
    for cfg in configs:
        m = _hgb(loss, cfg, seed, max_iter).fit(tr[feats], tr[alvo])
        mae, _ = metricas(va[alvo], m.predict(va[feats]))
        if best is None or mae < best:
            best, best_cfg = mae, cfg
    both = pd.concat([tr, va])
    return _hgb(loss, best_cfg, seed, max_iter).fit(both[feats], both[alvo]), best_cfg


# Rodada de um cenário
def indexar(log: pd.DataFrame, casos: pd.DataFrame):
    """Adiciona ao log do gerador as chaves e os instantes (min desde T0) que o harness usa."""
    log = log.copy()
    log["Case_Index"] = log["CaseID"].str[5:].astype(int) - 1
    log["EventID"] = [f"EV_{i+1:07d}" for i in range(len(log))]
    log["End_min"] = _min(log["End_Timestamp"])
    casos = casos.copy()
    casos.index = casos.index.str[5:].astype(int) - 1
    casos["Arrival_min"], casos["Case_End_min"] = _min(casos["Chegada"]), _min(casos["Fim"])
    return log, casos


def preparar(nome, ruido="N00", n=3000, seed=42):
    cen = gb.cenario(nome, n_casos=n, seed=seed)
    log, casos = gb.simular(cen)
    log, casos = indexar(log, casos)
    la, ta = RUIDOS[ruido]
    obs = injetar_ruido(log, la, ta, seed) if (la or ta) else observavel(log)
    obs["Case_Index"], obs["EventID"] = log["Case_Index"].to_numpy(), log["EventID"].to_numpy()
    sp = dividir(casos)
    imp = Imputador().fit(obs[obs["Case_Index"].isin(sp["train"])])
    X = anexar_alvos(construir(imp.transform(obs)), log, casos)
    return dict(cen=cen, log=log, casos=casos, obs=obs, sp=sp, imp=imp, X=X)


def rodar(nome, ruido="N00", n=3000, seed=42, verbose=True):
    return avaliar(preparar(nome, ruido, n, seed), nome, ruido, seed, verbose)


def avaliar(D, nome, ruido, seed, verbose=True):
    t0 = time.time()
    X, sp, casos = D["X"], D["sp"], D["casos"]
    tr, va, te = (X[X["Case_Index"].isin(sp[k])] for k in ("train", "val", "test"))
    dur_train = casos.loc[sp["train"], "Duracao_min"]
    tot_medio = float(dur_train.mean())
    mean_dur_test = float(casos.loc[sp["test"], "Duracao_min"].mean())
    rows, fases = [], []

    def add(alvo_nome, modelo, y, p, extra=None):
        mae, rmse = metricas(y, p)
        rows.append(dict(cenario=nome, ruido=ruido, seed=seed, alvo=alvo_nome, modelo=modelo,
                         MAE_min=mae, RMSE_min=rmse, MAE_pct_duracao_media=100 * mae / mean_dur_test,
                         n_teste=len(y), dur_media_treino_h=tot_medio / 60, dur_media_teste_h=mean_dur_test / 60,
                         **(extra or {})))

    # --- alvo principal: tempo restante (todos os prefixos)
    y = te["rem_true"].to_numpy()
    preds = baselines(tr, te, "rem_true", tot_medio)
    for m, p in preds.items():
        add("restante", m, y, p)
    for loss, nm in (("squared_error", "HGB_MSE"), ("absolute_error", "HGB_MAE")):
        mdl, cfg = ajustar_hgb(tr, va, "rem_true", loss, seed)
        preds[nm] = mdl.predict(te[FEATURES])
        add("restante", nm, y, preds[nm], dict(cfg=json.dumps(cfg)))
    for nm in ("B1_media_por_ultima_atividade", "HGB_MAE"):
        for f, g in te.assign(_p=preds[nm]).groupby("fase"):
            mae, rmse = metricas(g["rem_true"], g["_p"])
            fases.append(dict(cenario=nome, ruido=ruido, seed=seed, modelo=nm, fase=f, MAE_min=mae, RMSE_min=rmse,
                              n=len(g)))

    # --- alvo secundário: duração total prevista na chegada (k = 1)
    t1, v1, e1 = (d[d["k"] == 1] for d in (tr, va, te))
    y1 = e1["tot_true"].to_numpy()
    pb = baselines(t1, e1, "tot_true", tot_medio)
    for m, p in pb.items():
        add("total_na_chegada", m, y1, p)
    for loss, nm in (("squared_error", "HGB_MSE"), ("absolute_error", "HGB_MAE")):
        mdl, cfg = ajustar_hgb(t1, v1, "tot_true", loss, seed, max_iter=150,
                               configs=[dict(learning_rate=0.05, max_depth=3, min_samples_leaf=20)])
        add("total_na_chegada", nm, y1, mdl.predict(e1[FEATURES]))
    if verbose:
        print(f"  [{nome}/{ruido}/seed={seed}] linhas treino={len(tr)} val={len(va)} teste={len(te)} "
              f"casos(tr/va/te)={len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])} purgados={sp['purgados']} "
              f"({time.time()-t0:.0f}s)")
    return pd.DataFrame(rows), pd.DataFrame(fases)


# Testes de vazamento (chamados por test_avaliacao.py)
def testes_vazamento(nome="S3_calendario", n=1500, seed=7):
    res = []
    D = preparar(nome, "N10", n, seed)
    X, sp, casos, obs, imp = D["X"], D["sp"], D["casos"], D["obs"], D["imp"]
    arr, end = casos["Arrival_min"], casos["Case_End_min"]

    # (a) purga temporal
    ok = (end[sp["train"]].max() <= sp["t_val"]) and (end[sp["val"]].max() <= sp["t_test"]) \
        and (arr[sp["val"]].min() >= sp["t_val"]) and (arr[sp["test"]].min() >= sp["t_test"])
    res.append(("split: treino termina antes da validação; validação antes do teste", bool(ok),
                f"max_end_treino={end[sp['train']].max():.0f} <= t_val={sp['t_val']:.0f}; "
                f"max_end_val={end[sp['val']].max():.0f} <= t_test={sp['t_test']:.0f}"))
    # (b) conjuntos disjuntos e sem warm-up/cauda
    s_tr, s_va, s_te = set(sp["train"]), set(sp["val"]), set(sp["test"])
    disj = not (s_tr & s_va or s_tr & s_te or s_va & s_te)
    sem_borda = min(s_tr | s_va | s_te) >= sp["warmup"] and max(s_tr | s_va | s_te) < len(casos) - sp["cauda"]
    res.append(("split: disjunto e sem warm-up/cauda", bool(disj and sem_borda),
                f"warmup={sp['warmup']} cauda={sp['cauda']} purgados={sp['purgados']}"))
    # (c) nomes de features não contêm alvos nem colunas internas do simulador
    proib = ("rem", "tot", "True", "Wait", "Ready", "Work", "Queue", "End_min")
    bad = [f for f in FEATURES if any(p in f for p in proib)]
    res.append(("features: nenhum nome de alvo/coluna interna do simulador", not bad, str(bad)))
    # (d) invariância a perturbações do futuro
    tau = float(np.quantile(X["t"], 0.55))
    o2 = obs.copy()
    rng = np.random.default_rng(0)
    for c in ("Start_Timestamp", "End_Timestamp"):
        m = o2[c] > T0 + pd.to_timedelta(tau, unit="m")
        o2.loc[m, c] = o2.loc[m, c] + pd.to_timedelta(rng.uniform(1e3, 1e5, m.sum()), unit="m")
    X2 = construir(imp.transform(o2))
    a = X[X["t"] <= tau].sort_values(["Case_Index", "t", "last_act", "k"]).reset_index(drop=True)
    b = X2[X2["t"] <= tau].sort_values(["Case_Index", "t", "last_act", "k"]).reset_index(drop=True)
    same = a[FEATURES].shape == b[FEATURES].shape and np.allclose(
        a[FEATURES].to_numpy(float), b[FEATURES].to_numpy(float), equal_nan=True)
    res.append(("features em t<=tau não mudam ao reescrever todo o futuro (>tau)", bool(same),
                f"{len(a)} linhas comparadas; tau={tau:.0f} min"))
    # (e) estatísticas de imputação só do treino
    res.append(("imputador ajustado apenas com casos de treino", imp.n_fit_cases == len(sp["train"]),
                f"casos no fit={imp.n_fit_cases}, treino={len(sp['train'])}"))
    # (f) controle negativo: alvo embaralhado não pode vencer a mediana global
    tr, va, te = (X[X["Case_Index"].isin(sp[k])] for k in ("train", "val", "test"))
    trs = tr.copy()
    trs["rem_true"] = np.random.default_rng(1).permutation(tr["rem_true"].to_numpy())
    mdl = _hgb("absolute_error", CONFIGS[0], 0, 150).fit(trs[FEATURES], trs["rem_true"])
    mae_shuf, _ = metricas(te["rem_true"], mdl.predict(te[FEATURES]))
    mae_med, _ = metricas(te["rem_true"], np.full(len(te), tr["rem_true"].median()))
    res.append(("controle negativo: modelo treinado com alvo embaralhado não supera a mediana global (×0,95)",
                mae_shuf >= 0.95 * mae_med, f"MAE embaralhado={mae_shuf:.0f} vs mediana global={mae_med:.0f}"))
    return res


def _job(t):
    return rodar(*t)


def main():
    ap = argparse.ArgumentParser(description="Avalia predição de tempo nos cenários S1..S4 e níveis de ruído")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--cenarios", nargs="+", default=list(gb.CENARIOS))
    ap.add_argument("--ruidos", nargs="+", default=["N10", "N30"], help="aplicados sobre S3_calendario")
    ap.add_argument("--saida", default="saidas")
    ap.add_argument("--jobs", type=int, default=1, help="processos em paralelo (use OMP_NUM_THREADS=1)")
    a = ap.parse_args()
    out = Path(a.saida)
    out.mkdir(exist_ok=True)
    plano = [(c, "N00") for c in a.cenarios] + [("S3_calendario", r) for r in a.ruidos]
    tarefas = [(c, r, a.n, seed) for seed in a.seeds for c, r in plano]
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            saidas = list(ex.map(_job, tarefas))
    else:
        saidas = [rodar(*t) for t in tarefas]
    res = pd.concat([x[0] for x in saidas], ignore_index=True)
    fas = pd.concat([x[1] for x in saidas], ignore_index=True)
    res.to_csv(out / "resultados_avaliacao.csv", index=False)
    fas.to_csv(out / "resultados_por_fase.csv", index=False)
    print(f"\nescrito: {out/'resultados_avaliacao.csv'} ({len(res)} linhas)")


if __name__ == "__main__":
    main()
