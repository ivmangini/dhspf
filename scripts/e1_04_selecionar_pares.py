"""
e1_04_selecionar_pares.py — Etapa E1b, passo 3 (aplicar a regra e conferir pela rede).

REGRA (decidida pelo usuário em 2026-11-07, opção B)
  - estação a até 10 km do posto, erro de área de drenagem até ±10%;
  - pelo menos 50 amostras de nitrato dentro do período da série de vazão
    (o corte definitivo de amostras fica para a E6);
  - estações em rio sob maré (site_type_code = ST-TS) excluídas;
  - pares a até 1 km: aceitos direto;
  - pares entre 1 e 10 km: conferidos pela rede de rios (NLDI do USGS). A partir do
    COMID do posto (NHDPlus V2, atributo do IWAND), navega rio acima com afluentes
    (UT) e rio abaixo pelo curso principal (DM) até DIST_REDE_KM e lista as estações
    do USGS no caminho. Se a estação pareada está na lista, o par é confirmado.
    Se não está, confere se a estação fica no MESMO COMID do posto (a navegação pode
    omitir estações do próprio trecho). Se nada confirma, tenta a próxima candidata.
  - ordem das candidatas (decisão do usuário, 2026-11-07): primeiro as a até 1 km,
    depois as de 1 a 10 km; dentro de cada grupo, menor erro de área.
  Também aplica o mínimo de amostras aos 270 postos com vazão no próprio local (E1a).

  MODO_TESTE = True  -> confere só os 3 primeiros postos que precisam de rede; não grava.

ENTRADA  e1_01_usgs_mesmo_posto.csv, e1_03_pares_candidatos.csv; internet (NLDI).
SAÍDA    dados/00_brutos/nldi/<posto>_<UT|DM>.csv        respostas cruas do NLDI (cache)
         dados/01_intermediarios/e1_vazao/e1_04_conferencia_rede.csv   cada par conferido
         dados/01_intermediarios/e1_vazao/e1_04_lista_vazao.csv         lista final p/ E1c
         docs/logs/e1_04_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_04_selecionar_pares.py
"""
import re
import time
from datetime import datetime

import pandas as pd

import config

# ---------------------------------------------------------------------------
# OPÇÕES
# ---------------------------------------------------------------------------
MODO_TESTE = False         # teste com 4 postos rodado e conferido em 2026-11-07
N_TESTE = 3
DIST_MAX_KM = 10
TOL_AREA = 0.10
MIN_AMOSTRAS = 50
DIST_DIRETO_KM = 1.0       # até aqui, aceita sem conferir a rede
DIST_REDE_KM = 30          # quanto navegar pela rede (km ao longo do rio)
EXCLUIR_TIPOS = {"ST-TS"}
PAUSA_S = 0.5
TENTATIVAS = 3
# ---------------------------------------------------------------------------

linhas_log = []
DIR_NLDI = config.BRUTOS / "nldi"


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def nome_arquivo(gid, modo):
    return DIR_NLDI / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', gid)}_{modo}.csv"


def ler_cache(arq):
    """Lê um CSV do cache; arquivo vazio (resposta sem nenhuma estação) = tabela vazia."""
    try:
        return pd.read_csv(arq, dtype=str)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["identifier"])


def estacoes_na_rede(nldi, gid, comid, modo):
    """IDs das estações do USGS rio acima (UT) ou abaixo (DM) do COMID. Usa cache em disco."""
    arq = nome_arquivo(gid, modo)
    if arq.exists():
        df = ler_cache(arq)
        return set(df["identifier"]) if "identifier" in df.columns else set()
    for t in range(1, TENTATIVAS + 1):
        try:
            gdf = nldi.get_features(comid=int(comid), navigation_mode=modo,
                                    data_source="nwissite", distance=DIST_REDE_KM)
            df = pd.DataFrame(gdf).drop(columns=["geometry"], errors="ignore")
            if "identifier" not in df.columns:   # resposta sem estações: grava ao menos o cabeçalho
                df = pd.DataFrame(columns=["identifier"])
            break
        except Exception as e:
            texto = str(e)
            # sem nenhuma estação no caminho o serviço pode responder "vazio"/404
            if "404" in texto or "No features" in texto or "empty" in texto.lower():
                df = pd.DataFrame(columns=["identifier"])
                break
            msg(f"    {gid} {modo}: tentativa {t}/{TENTATIVAS} falhou ({type(e).__name__}: {texto[:120]})")
            time.sleep(5 * t)
    else:
        return None  # falhou de verdade
    if not MODO_TESTE:
        DIR_NLDI.mkdir(parents=True, exist_ok=True)
        df.to_csv(arq, index=False)
    time.sleep(PAUSA_S)
    return set(df["identifier"]) if "identifier" in df.columns else set()


def comid_da_estacao(nldi, est):
    """COMID (NHDPlus V2) em que o NLDI indexa a estação do USGS. Usa cache em disco."""
    arq = DIR_NLDI / f"estacao_{re.sub(r'[^A-Za-z0-9_.-]', '_', est)}.csv"
    if arq.exists():
        df = ler_cache(arq)
    else:
        try:
            gdf = nldi.get_features(feature_source="nwissite", feature_id=est)
            df = pd.DataFrame(gdf).drop(columns=["geometry"], errors="ignore").astype(str)
        except Exception as e:
            msg(f"    {est}: consulta do COMID falhou ({type(e).__name__}: {str(e)[:100]})")
            return None
        if not MODO_TESTE:
            DIR_NLDI.mkdir(parents=True, exist_ok=True)
            df.to_csv(arq, index=False)
        time.sleep(PAUSA_S)
    col = next((c for c in df.columns if c.lower() == "comid"), None)
    if col is None or df.empty:
        return None
    try:
        return int(float(df[col].iloc[0]))
    except ValueError:
        return None


def main():
    from dataretrieval import nldi
    msg(f"e1_04_selecionar_pares.py — {datetime.now():%Y-%m-%d %H:%M:%S} | MODO_TESTE={MODO_TESTE}")
    msg(f"Regra: ≤ {DIST_MAX_KM} km, área ±{int(TOL_AREA * 100)}%, ≥ {MIN_AMOSTRAS} amostras, "
        f"sem {sorted(EXCLUIR_TIPOS)}; ≤ {DIST_DIRETO_KM} km aceito direto; acima, rede NLDI "
        f"(UT + DM, {DIST_REDE_KM} km)")
    E1 = config.INTERMEDIARIOS / "e1_vazao"

    # ---------------- 1. E1a: vazão no próprio posto ----------------
    e1a = pd.read_csv(E1 / "e1_01_usgs_mesmo_posto.csv", dtype={"Gauge-ID": str})
    e1a = e1a[e1a["tem_vazao_diaria"].astype(str) == "True"]
    proprio = e1a[e1a["no3_com_vazao"] >= MIN_AMOSTRAS]
    msg(f"\n[1] Vazão no próprio posto (E1a): {len(e1a)} postos; com ≥ {MIN_AMOSTRAS} amostras: {len(proprio)}")

    # ---------------- 2. candidatos pela regra ----------------
    P = pd.read_csv(E1 / "e1_03_pares_candidatos.csv", dtype={"Gauge-ID": str, "estacao": str})
    ok = P[(P["dist_km"] <= DIST_MAX_KM) & (P["erro_area"] <= TOL_AREA)
           & (P["no3_no_periodo"] >= MIN_AMOSTRAS) & (~P["site_type_code"].isin(EXCLUIR_TIPOS))]
    # Ordem das candidatas (decisão do usuário, 2026-11-07): primeiro as estações a
    # até 1 km (por menor erro de área); só depois as de 1 a 10 km (por menor erro de área).
    ok = ok.assign(_longe=(ok["dist_km"] > DIST_DIRETO_KM).astype(int))
    ok = (ok.sort_values(["Gauge-ID", "_longe", "erro_area", "dist_km"])
            .drop(columns="_longe").reset_index(drop=True))
    msg(f"\n[2] Postos com ao menos uma candidata pela regra: {ok['Gauge-ID'].nunique()} "
        f"({len(ok)} pares candidatos)")

    # ---------------- 3. escolha por posto, com conferência de rede ----------------
    registros = []
    postos = ok["Gauge-ID"].unique().tolist()
    precisa_rede = [g for g in postos if ok.loc[ok["Gauge-ID"] == g, "dist_km"].iloc[0] > DIST_DIRETO_KM]
    msg(f"  melhor candidata a ≤ {DIST_DIRETO_KM} km (aceita direto): {len(postos) - len(precisa_rede)} postos")
    msg(f"  melhor candidata a > {DIST_DIRETO_KM} km (conferir rede): {len(precisa_rede)} postos "
        f"(~{2 * len(precisa_rede)} consultas ao NLDI)")
    if MODO_TESTE:
        # os 3 primeiros que precisam de rede + o posto em que a ordem antiga falhou
        postos = precisa_rede[:N_TESTE]
        if "21DELAWQ_WQX-109251" in set(ok["Gauge-ID"]) and "21DELAWQ_WQX-109251" not in postos:
            postos.append("21DELAWQ_WQX-109251")
        msg(f"  MODO_TESTE: conferindo só {postos}")

    for k, g in enumerate(postos, 1):
        cand = ok[ok["Gauge-ID"] == g]
        escolhido = None
        for _, c in cand.iterrows():
            reg = c.to_dict()
            if c["dist_km"] <= DIST_DIRETO_KM:
                reg["conferencia"] = "aceito direto (≤ 1 km)"
                escolhido = reg
                registros.append(reg)
                break
            up = estacoes_na_rede(nldi, g, c["COMID"], "UT")
            dn = estacoes_na_rede(nldi, g, c["COMID"], "DM")
            if up is None or dn is None:
                reg["conferencia"] = "erro na consulta NLDI"
            elif c["estacao"] in up:
                reg["conferencia"] = "rede: confirmada rio acima"
                escolhido = reg
            elif c["estacao"] in dn:
                reg["conferencia"] = "rede: confirmada rio abaixo"
                escolhido = reg
            else:
                # A navegação pode omitir estações no MESMO trecho do posto (visto no teste
                # de 2026-11-07); confere o COMID da própria estação.
                ce = comid_da_estacao(nldi, c["estacao"])
                reg["comid_estacao"] = ce
                if ce is not None and ce == int(c["COMID"]):
                    reg["conferencia"] = "rede: confirmada no mesmo trecho (COMID)"
                    escolhido = reg
                else:
                    reg["conferencia"] = "rede: NÃO encontrada (outro rio ou fora do alcance)"
            reg["n_estacoes_UT"] = None if up is None else len(up)
            reg["n_estacoes_DM"] = None if dn is None else len(dn)
            registros.append(reg)
            if escolhido is not None:
                break
        if MODO_TESTE:
            msg(f"\n  posto {g} (COMID {cand['COMID'].iloc[0]}):")
            for r in [r for r in registros if r["Gauge-ID"] == g]:
                msg(f"    {r['estacao']:<16} {r['dist_km']:>6.2f} km  área {100 * r['erro_area']:4.1f}%  "
                    f"UT={r.get('n_estacoes_UT')} DM={r.get('n_estacoes_DM')} "
                    f"COMID_est={r.get('comid_estacao')}  → {r['conferencia']}")
        elif k % 25 == 0 or k == len(postos):
            print(f"\r  postos conferidos: {k}/{len(postos)}", end="", flush=True)
    print()

    R = pd.DataFrame(registros)
    if MODO_TESTE:
        msg("\nTeste concluído. Nada foi gravado. Cole esta saída para conferência.")
        return

    # ---------------- 4. resumo e lista final ----------------
    msg("\n[3] RESULTADO DA CONFERÊNCIA (todos os pares avaliados)")
    msg(R["conferencia"].value_counts().to_string())
    sel = R[R["conferencia"].str.startswith(("aceito", "rede: confirmada"))].drop_duplicates("Gauge-ID")
    sem = sorted(set(ok["Gauge-ID"]) - set(sel["Gauge-ID"]))
    msg(f"\n  postos pareados: {len(sel)} | postos que perderam todas as candidatas: {len(sem)}")
    msg("  pareados por Group: " + ", ".join(
        f"{k}={v}" for k, v in sel["Group"].value_counts().sort_index().items()))
    comp = sel["estacao"].value_counts()
    msg(f"  estações usadas: {len(comp)} | servem a mais de um posto: {int((comp > 1).sum())} "
        f"(atendendo {int(comp[comp > 1].sum())} postos)")

    lista = pd.concat([
        pd.DataFrame({"Gauge-ID": proprio["Gauge-ID"], "estacao": proprio["Gauge-ID"],
                      "fonte": "mesmo posto (E1a)", "dist_km": 0.0, "erro_area": float("nan"),
                      "no3_no_periodo": proprio["no3_com_vazao"]}),
        pd.DataFrame({"Gauge-ID": sel["Gauge-ID"], "estacao": sel["estacao"],
                      "fonte": "pareado (E1b): " + sel["conferencia"], "dist_km": sel["dist_km"],
                      "erro_area": sel["erro_area"], "no3_no_periodo": sel["no3_no_periodo"]}),
    ], ignore_index=True)
    msg(f"\n[4] LISTA FINAL PARA A E1c: {len(lista)} postos de nitrato com vazão "
        f"({len(proprio)} no próprio posto + {len(sel)} pareados) | "
        f"{lista['estacao'].nunique()} séries de vazão a baixar")

    R.to_csv(E1 / "e1_04_conferencia_rede.csv", index=False)
    lista.to_csv(E1 / "e1_04_lista_vazao.csv", index=False)
    msg(f"\nConferência: {E1 / 'e1_04_conferencia_rede.csv'}")
    msg(f"Lista: {E1 / 'e1_04_lista_vazao.csv'}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_04_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
