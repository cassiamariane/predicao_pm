"""Validação do log gerado: conformidade com o Bizagi (PM4Py) e métricas de cobertura/consistência."""
import pandas as pd

from gerador_bizagi import ABRE, ACTIVITIES, DISPONIBILIDADE, FECHA, ROLES_HUMANOS, SISTEMA, carga_especialista

# Bizagi como rede de Petri: (rótulo | None = silenciosa, lugares de entrada, lugares de saída).
# Rótulos visíveis únicos, como o token replay do PM4Py exige.
BIZAGI = [
    ("A", ["inicio"], ["m_B"]),
    ("B", ["m_B"], ["b"]), ("C", ["b"], ["c"]),
    ("D", ["c"], ["d"]), ("E", ["d"], ["m_B"]),                      # XOR após C: retrabalho
    ("F", ["c"], ["f_L", "f_I", "f_G"]),                              # AND-split
    ("L", ["f_L"], ["l"]), ("M", ["l"], ["m"]), ("N", ["m"], ["mn"]), ("O", ["l"], ["mn"]), ("P", ["mn"], ["p"]),
    ("I", ["f_I"], ["i"]), ("G", ["f_G"], ["g"]), ("H", ["g"], ["h"]),
    ("J", ["i", "h"], ["j"]), ("K", ["j"], ["k"]),                    # AND-join (I, H) antes de J
    (None, ["p", "k"], ["m_Q"]),                                      # AND-join (P, K)
    ("Q", ["m_Q"], ["q"]),
    ("R", ["q"], ["r"]), ("S", ["r"], ["fim"]), (None, ["r"], ["fim"]),  # R encerra, com ou sem S
    ("T", ["q"], ["t"]),
    ("W", ["t"], ["w"]),                                              # XOR: W ...
    (None, ["t"], ["t_U", "t_V"]), ("U", ["t_U"], ["u"]), ("V", ["t_V"], ["v"]), (None, ["u", "v"], ["w"]),  # ... ou AND(U, V)
    ("X", ["w"], ["x"]),
    (None, ["x"], ["m_Q"]),                                           # XOR após X: volta a Q
    ("Y", ["x"], ["y"]),                                              # ... ou segue
    ("Z", ["y"], ["z"]), (None, ["z"], ["y"]), (None, ["z"], ["fim"]),   # loop em Z
]


def modelo_bizagi():
    """(rede, marcação inicial, marcação final) via PM4Py."""
    from pm4py.objects.petri_net.obj import Marking, PetriNet
    from pm4py.objects.petri_net.utils import petri_utils

    net = PetriNet("bizagi")
    lugares = {n: PetriNet.Place(n) for t in BIZAGI for n in t[1] + t[2]}
    net.places.update(lugares.values())
    for k, (rotulo, entradas, saidas) in enumerate(BIZAGI):
        t = PetriNet.Transition(f"t{k}", rotulo)
        net.transitions.add(t)
        for p in entradas:
            petri_utils.add_arc_from_to(lugares[p], t, net)
        for p in saidas:
            petri_utils.add_arc_from_to(t, lugares[p], net)
    return net, Marking({lugares["inicio"]: 1}), Marking({lugares["fim"]: 1})


def casos_conformes(log: pd.DataFrame) -> pd.Series:
    """Por caso: o trace é reproduzível no Bizagi? (token replay do PM4Py, eventos por conclusão)."""
    import pm4py

    net, im, fm = modelo_bizagi()
    log = log.sort_values(["CaseID", "End_Timestamp"], kind="stable")
    res = pm4py.conformance_diagnostics_token_based_replay(
        log, net, im, fm, activity_key="Activity", case_id_key="CaseID", timestamp_key="End_Timestamp")
    ordem = log["CaseID"].drop_duplicates()  # o PM4Py devolve os traces na ordem de aparição
    return pd.Series([r["trace_is_fit"] for r in res], index=ordem.to_numpy())


# Antecessores incondicionais (1 execução por caso): sucessor não pode iniciar antes do fim deles.
PRECEDENCIA = {"L": "F", "I": "F", "G": "F", "H": "G", "J": "IH", "K": "J", "M": "L", "N": "M", "O": "L",
               "P": "NO", "Q": "PK", "Y": "X"}
EPS = pd.Timedelta(microseconds=1)


def _violacoes(log, cen):
    ini = log.pivot_table(index="CaseID", columns="Activity", values="Start_Timestamp", aggfunc="min")
    fim = log.pivot_table(index="CaseID", columns="Activity", values="End_Timestamp", aggfunc="max")
    v = {"ordem_temporal": int(((log.Start_Timestamp < log.Ready_Timestamp - EPS)
                                | (log.End_Timestamp < log.Start_Timestamp - EPS)).sum())}
    v["precedencia"] = sum(int((ini[s] < fim[list(ps)].max(axis=1) - EPS).sum())
                           for s, ps in PRECEDENCIA.items() if s in ini and all(p in fim for p in ps))
    humano = log[log.Resource_Role.isin(ROLES_HUMANOS)]
    if cen.filas:  # um recurso nomeado faz uma tarefa por vez
        x = humano.sort_values(["Resource", "Start_Timestamp"])
        anterior = x.groupby("Resource")["End_Timestamp"].shift()
        v["recurso_sobreposto"] = int((x.Start_Timestamp < anterior - EPS).sum())
    if cen.calendario:
        def minuto(ts):
            return (ts - ts.dt.normalize()).dt.total_seconds() / 60
        ini_m, fim_m, tol = minuto(humano.Start_Timestamp), minuto(humano.End_Timestamp), 1e-6
        v["fora_expediente"] = int(((humano.Start_Timestamp.dt.weekday >= 5) | (humano.End_Timestamp.dt.weekday >= 5)
                                    | (ini_m < ABRE - tol) | (ini_m >= FECHA) | (fim_m <= ABRE) | (fim_m > FECHA + tol)).sum())
    return v


def metricas(log: pd.DataFrame, casos: pd.DataFrame, cen, conformidade=False) -> dict:
    var = casos["Variante"]
    cobertura = {  # fração de casos que exercitam cada comportamento do Bizagi
        "retrabalho_B_C_D_E": var.str.contains("D").mean(),
        "retorno_a_Q": (var.str.count("Q") > 1).mean(),
        "repeticao_Z": (var.str.count("Z") > 1).mean(),
        "ramo_M_N": var.str.contains("M").mean(), "ramo_O": var.str.contains("O").mean(),
        "ramo_W": var.str.contains("W").mean(), "ramo_U_V": var.str.contains("U").mean(),
        "final_R": (casos.Final == "R").mean(), "final_S": (casos.Final == "S").mean(),
        "final_Z": (casos.Final == "Z").mean(),
    }
    ini = log.pivot_table(index="CaseID", columns="Activity", values="Start_Timestamp", aggfunc="min")
    fim = log.pivot_table(index="CaseID", columns="Activity", values="End_Timestamp", aggfunc="max")
    paralelo = ((ini["L"] < fim["I"]) & (ini["I"] < fim["L"])).mean()  # ramos do AND-split se sobrepõem

    janela = (casos.Chegada.max() - casos.Chegada.min()).total_seconds() / 60
    disp = DISPONIBILIDADE if cen.calendario else 1.0
    trabalho = log.groupby("Resource_Role")["Work_Min"].sum()
    carga = {r: trabalho[r] / (cen.capacidades[r] * disp * janela) for r in ROLES_HUMANOS}
    espera = (log.Start_Timestamp - log.Ready_Timestamp).dt.total_seconds() / 60
    m = {
        "casos": len(casos), "eventos": len(log), "variantes": int(var.nunique()),
        "atividades_ausentes": sorted(set(ACTIVITIES) - set(log.Activity)),
        "cobertura_caminhos": cobertura,
        "casos_com_ramos_paralelos_sobrepostos": paralelo,
        "carga_ofertada": carga,  # ΣWork / (capacidade × tempo com expediente); alvo: rho_alvo no Especialista
        "carga_especialista_esperada_min_por_caso": carga_especialista(cen.premissas),
        "carga_especialista_medida_min_por_caso": trabalho["Especialista"] / len(casos),
        "espera_media_min": espera.groupby(log.Resource_Role).mean().to_dict(),
        "duracao_caso_min": casos.Duracao_min.quantile([.5, .9]).to_dict(),
        "violacoes": _violacoes(log, cen),
    }
    if conformidade:
        m["conformidade_pm4py"] = float(casos_conformes(log).mean())
    return m
