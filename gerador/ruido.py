"""Ruído sobre o log observável (anomalias e ausentes, Nguyen et al. 2019).

O log limpo nunca é alterado: o ruído age numa cópia que mantém Activity_True/End_True e flags
como verdade-fundamental. Quatro fluxos aleatórios independentes (rótulos, tempos, ausentes,
seleção) evitam correlação entre os tipos de ruído.
"""
import numpy as np
import pandas as pd

from gerador_bizagi import ACTIVITIES

RUIDOS = {"N00": (0.0, 0.0), "N10": (0.10, 0.10), "N30": (0.30, 0.30)}  # (nivel_anomalia, taxa_ausente)
OBS_COLS = ["CaseID", "Activity", "Start_Timestamp", "End_Timestamp", "Resource", "Resource_Role", "Case_Value"]


def observavel(log: pd.DataFrame) -> pd.DataFrame:
    """O que um sistema real registraria: sem Ready, Work, fila nem visita."""
    return log[OBS_COLS].copy()


def injetar_ruido(log: pd.DataFrame, nivel_anomalia=0.0, taxa_ausente=0.0, seed=0) -> pd.DataFrame:
    """* nivel/2 dos eventos: rótulo trocado por outro rótulo uniforme;
    * nivel/2 (conjunto disjunto): duração := max(dur, (mu+sigma)*(1+r)), r~U(0,1), mu/sigma por atividade;
    * taxa_ausente dos eventos perde Activity (NaN) ou End (NaT), 50/50."""
    obs = observavel(log)
    n = len(obs)
    obs["Activity_True"], obs["End_True"] = obs["Activity"], obs["End_Timestamp"]
    flags = ("Flag_Act_Anom", "Flag_Time_Anom", "Flag_Act_Missing", "Flag_End_Missing")
    for f in flags:
        obs[f] = False
    rng_a, rng_t, rng_m, rng_s = (np.random.default_rng([seed, k]) for k in (1, 2, 3, 4))
    col = obs.columns.get_loc
    k = int(n * nivel_anomalia / 2)
    perm = rng_s.permutation(n)
    idx_act, idx_time = perm[:k], perm[k:2 * k]

    if k:
        acts = np.array(ACTIVITIES)
        atual = np.searchsorted(acts, obs["Activity"].to_numpy()[idx_act])
        novo = (atual + 1 + rng_a.integers(0, len(acts) - 1, k)) % len(acts)  # sempre diferente do atual
        obs.iloc[idx_act, col("Activity")] = acts[novo]
        obs.iloc[idx_act, col("Flag_Act_Anom")] = True

        dur = (log["End_Timestamp"] - log["Start_Timestamp"]).dt.total_seconds() / 60.0
        est = dur.groupby(log["Activity"]).agg(["mean", "std"]).fillna(0.0)
        a = log["Activity"].to_numpy()[idx_time]
        nova = (est.loc[a, "mean"].to_numpy() + est.loc[a, "std"].to_numpy()) * (1 + rng_t.random(k))
        efetivo = nova > dur.to_numpy()[idx_time]  # só atrasa; a flag marca só o que mudou
        ii = idx_time[efetivo]
        obs.iloc[ii, col("End_Timestamp")] = (
            obs["Start_Timestamp"].iloc[ii].to_numpy() + pd.to_timedelta(nova[efetivo], unit="m").to_numpy())
        obs.iloc[ii, col("Flag_Time_Anom")] = True

    k_m = int(n * taxa_ausente)
    if k_m:
        idx_m = rng_m.choice(n, k_m, replace=False)
        sem_atividade = rng_m.random(k_m) < 0.5
        obs.iloc[idx_m[sem_atividade], col("Activity")] = np.nan
        obs.iloc[idx_m[sem_atividade], col("Flag_Act_Missing")] = True
        obs.iloc[idx_m[~sem_atividade], col("End_Timestamp")] = pd.NaT
        obs.iloc[idx_m[~sem_atividade], col("Flag_End_Missing")] = True
    return obs
