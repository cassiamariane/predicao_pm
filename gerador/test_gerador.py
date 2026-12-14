"""Testes do gerador: cobertura do processo, consistência temporal, calibração, reprodutibilidade e ruído.

Rodar: python -m pytest -q   (o teste de conformidade exige pm4py)
"""
import pandas as pd
import pytest

import gerador_bizagi as g
from ruido import RUIDOS, injetar_ruido
from validacao import metricas

N = 2000


@pytest.fixture(scope="module")
def sim():
    """{cenário: (cenario, log, casos, metricas)} para os quatro degraus da escada."""
    out = {}
    for nome in g.CENARIOS:
        cen = g.cenario(nome, n_casos=N)
        log, casos = g.simular(cen)
        out[nome] = (cen, log, casos, metricas(log, casos, cen))
    return out


def test_calendario():
    sexta_1730 = 1 * 1440 + 17.5 * 60
    segunda_0800 = 4 * 1440 + 8 * 60
    assert g.proximo_expediente(0) == 8 * 60                      # quinta 00:00 -> 08:00
    assert g.proximo_expediente(9 * 60) == 9 * 60                 # já em expediente
    assert g.proximo_expediente(sexta_1730) == segunda_0800       # fim de semana pulado
    assert g.terminar_trabalho(1 * 1440 + 16 * 60, 120) == segunda_0800 + 60  # pausa 17h -> seg 08h


def test_reprodutivel():
    a, _ = g.simular(g.cenario("S3_calendario", n_casos=200, seed=7))
    b, _ = g.simular(g.cenario("S3_calendario", n_casos=200, seed=7))
    c, _ = g.simular(g.cenario("S3_calendario", n_casos=200, seed=8))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


@pytest.mark.parametrize("nome", list(g.CENARIOS))
def test_consistencia_temporal(sim, nome):
    """Ready <= Start <= End, junções AND respeitadas, recurso sem sobreposição, tudo dentro do expediente."""
    v = sim[nome][3]["violacoes"]
    assert all(n == 0 for n in v.values()), v
    assert ("fora_expediente" in v) == sim[nome][0].calendario


@pytest.mark.parametrize("nome", list(g.CENARIOS))
def test_cobertura_do_processo(sim, nome):
    """Todas as atividades e todos os caminhos (loops, XORs, finais) aparecem nos casos."""
    m = sim[nome][3]
    assert m["atividades_ausentes"] == []
    assert all(f > 0 for f in m["cobertura_caminhos"].values()), m["cobertura_caminhos"]


def test_paralelismo(sim):
    """Sem filas, os dois ramos do AND-split sempre se sobrepõem; com filas ainda ocorrem."""
    assert sim["S1_estrutural"][3]["casos_com_ramos_paralelos_sobrepostos"] > 0.95
    assert sim["S3_calendario"][3]["casos_com_ramos_paralelos_sobrepostos"] > 0.2


@pytest.mark.parametrize("nome", list(g.CENARIOS))
def test_calibracao_do_gargalo(sim, nome):
    cen, _, _, m = sim[nome]
    esperado, medido = m["carga_especialista_esperada_min_por_caso"], m["carga_especialista_medida_min_por_caso"]
    assert medido == pytest.approx(esperado, rel=0.05)           # fórmula fechada vs simulação
    assert m["carga_ofertada"]["Especialista"] == pytest.approx(cen.rho_alvo, rel=0.10)
    assert max(m["carga_ofertada"].values()) == m["carga_ofertada"]["Especialista"]  # é o gargalo


def test_escada_de_complexidade(sim):
    """Cada degrau acrescenta um mecanismo: filas, calendário, carga."""
    espera = {n: sim[n][3]["espera_media_min"] for n in sim}
    assert all(e == 0 for e in espera["S1_estrutural"].values())
    assert espera["S2_filas"]["Especialista"] > 0
    assert espera["S4_gargalo"]["Especialista"] > espera["S3_calendario"]["Especialista"]
    mediana = [sim[n][3]["duracao_caso_min"][0.5] for n in sim]
    assert mediana == sorted(mediana) and len(set(mediana)) == 4


def test_conformidade_pm4py(sim):
    """Token replay no Bizagi (rede de Petri): 100% dos casos limpos; casos sem F não conformam."""
    from validacao import casos_conformes  # importa pm4py; falha alto se ele não carregar

    log = sim["S3_calendario"][1]
    assert casos_conformes(log).all()
    sem_f = log[~((log.CaseID == "CASE_00001") & (log.Activity == "F"))]
    conforme = casos_conformes(sem_f)
    assert not conforme["CASE_00001"] and conforme.drop("CASE_00001").all()


def test_ruido(sim):
    log = sim["S3_calendario"][1]
    copia = log.copy()
    obs = injetar_ruido(log, *RUIDOS["N30"], seed=1)
    pd.testing.assert_frame_equal(log, copia)                     # log limpo intocado
    n = len(log)
    assert obs.Flag_Act_Anom.sum() == int(n * 0.15)
    assert obs.Flag_Act_Missing.sum() + obs.Flag_End_Missing.sum() == int(n * 0.30)
    assert (obs.Activity_True == log.Activity).all()
    assert (obs.loc[obs.Flag_Act_Anom, "Activity"] != obs.loc[obs.Flag_Act_Anom, "Activity_True"]).all()
    atrasado = obs[obs.Flag_Time_Anom & ~obs.Flag_End_Missing]   # um evento pode ter perdido o End depois
    assert (atrasado.End_Timestamp > atrasado.End_True).all()
    # ausência independe da anomalia (o código original coincidia em 100%)
    ausente = obs.Flag_Act_Missing | obs.Flag_End_Missing
    assert ausente[obs.Flag_Act_Anom].mean() == pytest.approx(0.30, abs=0.05)
