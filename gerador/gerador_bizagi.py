"""Gerador de logs sintéticos do processo Bizagi (atividades A-Z) por simulação de eventos discretos.

O fluxo (AND/XOR/loops) segue o diagrama; o que o Bizagi não define (probabilidades, papéis,
tempos, capacidades, calendário) está em `ACT`, `Premissas` e `Cenario`.

Mecanismos, cada um ligado a um degrau da escada de cenários (`CENARIOS`):
  * filas: recursos humanos com capacidade finita (simpy.Store, FIFO); a espera vem da contenção;
  * calendário: seg-sex 08-17h; a tarefa pausa fora do expediente e mantém o recurso;
  * carga: a taxa de chegada é calibrada para o gargalo (Especialista) atingir `rho_alvo`.

Reprodutibilidade: cada caso tem seu próprio gerador `default_rng([seed, idx])`.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import simpy

ACTIVITIES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
T0 = datetime(2026, 10, 1)  # quinta-feira; tempo interno = minutos desde T0
SISTEMA, OPER, ANAL, ESPEC = "Sistema", "Operacional", "Analista", "Especialista"
ROLES_HUMANOS = (OPER, ANAL, ESPEC)

# código: (papel, média de trabalho em min, cv). Médias = ponto médio das uniformes do código
# original; cv >= 0,20 para humanos. T (ausente do original), M/N/O e os papéis (Diretor ->
# Especialista, Sênior -> Analista, Estagiário -> Operacional) são premissas.
ACT = {
    "A": (SISTEMA, 3.5, 0.10), "C": (ANAL, 25.0, 0.20), "D": (OPER, 15.0, 0.20),
    "E": (OPER, 25.0, 0.23), "F": (SISTEMA, 7.5, 0.10), "G": (OPER, 15.0, 0.20),
    "H": (ANAL, 22.5, 0.20), "I": (OPER, 27.5, 0.26), "J": (SISTEMA, 17.5, 0.10),
    "K": (OPER, 15.0, 0.20), "L": (ANAL, 22.5, 0.20), "M": (ANAL, 32.5, 0.22),
    "N": (ANAL, 32.5, 0.22), "O": (ANAL, 32.5, 0.22), "P": (ANAL, 15.0, 0.20),
    "Q": (ESPEC, None, None),  # tempo por Q_MEDIA; B (papel sorteado) usa B_SPEC e não consta aqui
    "R":(ANAL, 22.5, 0.20), "S": (ANAL, 22.5, 0.20), "T": (ANAL, 20.0, 0.25),
    "U": (ANAL, 22.5, 0.20), "V": (ANAL, 30.0, 0.20), "W": (ESPEC, 67.5, 0.20),
    "X": (ANAL, 15.0, 0.20), "Y": (SISTEMA, 15.0, 0.10), "Z": (ANAL, 10.0, 0.29),
}
B_SPEC = {OPER: (46.8, 0.30), ANAL: (15.0, 0.20)}  # B: papel sorteado por visita -> (média, cv)
Q_MEDIA, Q_CV = {"Baixo": 90.0, "Alto": 180.0}, 0.20  # Q (Especialista): média depende do valor

# calendário útil
ABRE, FECHA = 8 * 60, 17 * 60
DISPONIBILIDADE = 5 * (FECHA - ABRE) / (7 * 1440)  # fração do tempo corrido com expediente


@dataclass
class Premissas:
    """Probabilidades de decisão; o BPMN não as define."""
    p_alto: float = 0.30
    p_rework1: float = 0.15       # após C: D -> E -> volta a B
    p_return_q: float = 0.20      # após X: volta a Q
    p_repeat_z: float = 0.08      # após Z: repete Z (assumida)
    p_r: dict = field(default_factory=lambda: {"Baixo": 0.30, "Alto": 0.10})  # após Q: R (encerra) vs T (assumida)
    p_s_given_r: float = 0.50     # após R: S vs fim (assumida)
    p_w: dict = field(default_factory=lambda: {"Baixo": 0.15, "Alto": 0.90})  # após T: W vs (U || V)
    p_mn: dict = field(default_factory=lambda: {"Baixo": 0.40, "Alto": 0.70})  # após L: M -> N vs O (assumida)
    p_b_oper: float = 0.60        # B é feita por Operacional (senão Analista)
    repeat_factor: dict = field(default_factory=lambda: {"B": 0.70, "Q": 0.60})  # reprocesso é mais rápido (assumida)
    max_loops: int = 5            # teto de repetições de cada laço


@dataclass
class Cenario:
    nome: str = "S3_calendario"
    n_casos: int = 3000
    seed: int = 42
    capacidades: dict = field(default_factory=lambda: {OPER: 2, ANAL: 4, ESPEC: 2})
    filas: bool = True            # False: recursos sem limite de capacidade
    calendario: bool = True
    rho_alvo: float = 0.80        # carga ofertada ao gargalo (Especialista) em fração da sua capacidade
    premissas: Premissas = field(default_factory=Premissas)


# Escada de complexidade: cada degrau acrescenta um mecanismo ao anterior.
CENARIOS = {
    "S1_estrutural": dict(filas=False, calendario=False),
    "S2_filas": dict(filas=True, calendario=False),
    "S3_calendario": dict(filas=True, calendario=True),
    "S4_gargalo": dict(filas=True, calendario=True, rho_alvo=0.90),
}


def cenario(nome: str, **over) -> Cenario:
    return Cenario(nome=nome, **{**CENARIOS[nome], **over})


# Calendário
def _dia_util(d: int) -> bool:
    return (T0.weekday() + d) % 7 < 5


def proximo_expediente(t: float) -> float:
    """Menor instante >= t dentro do expediente."""
    d, m = int(t // 1440), t % 1440
    if _dia_util(d) and ABRE <= m < FECHA:
        return t
    if _dia_util(d) and m < ABRE:
        return d * 1440 + ABRE
    d += 1
    while not _dia_util(d):
        d += 1
    return d * 1440 + ABRE


def terminar_trabalho(t: float, w: float) -> float:
    """Instante em que `w` min de trabalho iniciados em `t` (em expediente) terminam, pausando fora dele."""
    while True:
        d = int(t // 1440)
        resta = d * 1440 + FECHA - t
        if w <= resta:
            return t + w
        w -= resta
        t = proximo_expediente((d + 1) * 1440)


# Calibração da chegada: só o gargalo, em forma fechada
def carga_especialista(P: Premissas) -> float:
    """Minutos esperados do Especialista por caso (Q e W)."""
    total = 0.0
    for valor, pi in (("Alto", P.p_alto), ("Baixo", 1 - P.p_alto)):
        pr = P.p_r[valor]
        visitas_q = 1 / (1 - (1 - pr) * P.p_return_q)
        q = Q_MEDIA[valor] * (1 + P.repeat_factor["Q"] * (visitas_q - 1))
        w = visitas_q * (1 - pr) * P.p_w[valor] * ACT["W"][1]
        total += pi * (q + w)
    return total


def taxa_chegada(cen: Cenario) -> float:
    """Chegadas por minuto corrido que levam o Especialista a `rho_alvo`."""
    disp = DISPONIBILIDADE if cen.calendario else 1.0
    return cen.rho_alvo * cen.capacidades[ESPEC] * disp / carga_especialista(cen.premissas)


# Simulação
class Simulacao:
    def __init__(self, cen: Cenario):
        self.cen, self.P = cen, cen.premissas
        self.env = simpy.Environment()
        self.eventos = []
        self.pools = {}
        if cen.filas:
            for papel in ROLES_HUMANOS:
                self.pools[papel] = simpy.Store(self.env)
                for k in range(cen.capacidades[papel]):
                    self.pools[papel].put(f"{papel}_{k + 1:02d}")

    def _tempo(self, cod, papel, valor, visita):
        if cod == "B":
            media, cv = B_SPEC[papel]
        elif cod == "Q":
            media, cv = Q_MEDIA[valor], Q_CV
        else:
            _, media, cv = ACT[cod]
        return media * (self.P.repeat_factor.get(cod, 1.0) if visita else 1.0), cv

    def executar(self, caso, cod, visita=0, papel=None):
        """Uma atividade: espera pelo recurso, espera pelo expediente, trabalho (com pausas)."""
        env = self.env
        papel = papel or ACT[cod][0]
        media, cv = self._tempo(cod, papel, caso.valor, visita)
        s2 = math.log(1 + cv * cv)  # lognormal com média `media` e coeficiente de variação `cv`
        trabalho = caso.rng.lognormal(math.log(media) - s2 / 2, math.sqrt(s2))
        pronto, pool = env.now, self.pools.get(papel)
        fila = len(pool.get_queue) if pool else 0
        if pool:
            recurso = yield pool.get()
        else:
            recurso = SISTEMA if papel == SISTEMA else f"{papel}_ilimitado"
        inicio = env.now
        if self.cen.calendario and papel != SISTEMA:
            inicio = proximo_expediente(inicio)
            fim = terminar_trabalho(inicio, trabalho)
        else:
            fim = inicio + trabalho
        yield env.timeout(fim - env.now)
        if pool:
            pool.put(recurso)
        self.eventos.append((caso.idx, cod, visita + 1, pronto, inicio, env.now, recurso, papel,
                             trabalho, fila, caso.valor))

    def processo_caso(self, idx, chegada):
        P, env = self.P, self.env
        yield env.timeout(chegada)
        rng = np.random.default_rng([self.cen.seed, idx])
        caso = SimpleNamespace(idx=idx, rng=rng, valor="Alto" if rng.random() < P.p_alto else "Baixo")
        run = lambda cod, v=0, papel=None: self.executar(caso, cod, v, papel)
        sorteio = lambda p: rng.random() < p
        em_paralelo = lambda *gens: env.all_of([env.process(g) for g in gens])

        yield from run("A")
        v = 0  # laço B -> C -> (D -> E -> B)
        while True:
            yield from run("B", v, OPER if sorteio(P.p_b_oper) else ANAL)
            yield from run("C", v)
            if v >= P.max_loops or not sorteio(P.p_rework1):
                break
            yield from run("D", v)
            yield from run("E", v)
            v += 1
        yield from run("F")

        def ramo_L():  # L -> XOR(M -> N | O) -> P
            yield from run("L")
            if sorteio(P.p_mn[caso.valor]):
                yield from run("M")
                yield from run("N")
            else:
                yield from run("O")
            yield from run("P")

        def ramo_G_H():
            yield from run("G")
            yield from run("H")

        def ramo_IGH_J_K():  # AND(I, G -> H) -> J -> K
            yield em_paralelo(run("I"), ramo_G_H())
            yield from run("J")
            yield from run("K")

        yield em_paralelo(ramo_L(), ramo_IGH_J_K())

        v = 0  # laço Q -> XOR(R -> XOR(S | fim) | T -> XOR(W | AND(U, V)) -> X -> XOR(volta a Q | Y))
        while True:
            yield from run("Q", v)
            if sorteio(P.p_r[caso.valor]):
                yield from run("R", v)
                if sorteio(P.p_s_given_r):
                    yield from run("S", v)
                return
            yield from run("T", v)
            if sorteio(P.p_w[caso.valor]):
                yield from run("W", v)
            else:
                yield em_paralelo(run("U", v), run("V", v))
            yield from run("X", v)
            if v >= P.max_loops or not sorteio(P.p_return_q):
                break
            v += 1
        yield from run("Y")
        v = 0  # laço Z
        while True:
            yield from run("Z", v)
            if v >= P.max_loops or not sorteio(P.p_repeat_z):
                break
            v += 1


COLUNAS_LOG = ["CaseID", "Activity", "Visit", "Ready_Timestamp", "Start_Timestamp", "End_Timestamp",
               "Resource", "Resource_Role", "Work_Min", "Queue_Len_At_Ready", "Case_Value"]


def simular(cen: Cenario):
    """Retorna (log, casos). `log`: um evento por atividade executada, em ordem de conclusão por caso."""
    sim = Simulacao(cen)
    rng = np.random.default_rng([cen.seed, 999_999])
    chegadas = np.cumsum(rng.exponential(1 / taxa_chegada(cen), cen.n_casos))
    for i, t in enumerate(chegadas):
        sim.env.process(sim.processo_caso(i, float(t)))
    sim.env.run()

    log = pd.DataFrame(sim.eventos, columns=["Idx", "Activity", "Visit", "Ready", "Start", "End", "Resource",
                                             "Resource_Role", "Work_Min", "Queue_Len_At_Ready", "Case_Value"])
    log.insert(0, "CaseID", log.pop("Idx").map(lambda i: f"CASE_{i + 1:05d}"))
    for c in ("Ready", "Start", "End"):
        log[f"{c}_Timestamp"] = pd.Timestamp(T0) + pd.to_timedelta(log.pop(c), unit="m")
    log = log[COLUNAS_LOG].sort_values(["CaseID", "End_Timestamp"], kind="stable").reset_index(drop=True)

    g = log.groupby("CaseID", sort=False)
    casos = pd.DataFrame({
        "Case_Value": g["Case_Value"].first(),
        "Chegada": g["Ready_Timestamp"].min(),
        "Fim": g["End_Timestamp"].max(),
        "N_Eventos": g.size(),
        "Variante": g["Activity"].agg("".join),
        "Final": g["Activity"].last(),
    })
    casos["Duracao_min"] = (casos["Fim"] - casos["Chegada"]).dt.total_seconds() / 60
    return log, casos


def main():
    from ruido import RUIDOS, injetar_ruido
    from validacao import metricas

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cenario", default="S3_calendario", choices=list(CENARIOS))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ruido", default="N00", choices=list(RUIDOS))
    ap.add_argument("--saida", default="dados")
    ap.add_argument("--conformidade", action="store_true", help="inclui conformidade (requer pm4py)")
    a = ap.parse_args()
    cen = cenario(a.cenario, n_casos=a.n, seed=a.seed)
    log, casos = simular(cen)
    out = Path(a.saida)
    out.mkdir(parents=True, exist_ok=True)
    log.to_csv(out / f"log_{a.cenario}_limpo.csv", index=False)
    casos.to_csv(out / f"casos_{a.cenario}.csv")
    if a.ruido != "N00":
        injetar_ruido(log, *RUIDOS[a.ruido], seed=a.seed).to_csv(out / f"log_{a.cenario}_{a.ruido}.csv", index=False)
    m = metricas(log, casos, cen, conformidade=a.conformidade)
    pd.Series(m, dtype=object).to_json(out / f"metricas_{a.cenario}.json", indent=2, force_ascii=False)
    print(f"{a.cenario}: {len(log)} eventos, {len(casos)} casos -> {out}/ (métricas em metricas_{a.cenario}.json)")


if __name__ == "__main__":
    main()
