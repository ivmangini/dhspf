"""Gera a figura-resumo do pipeline de dados (E0 + teste E1a) em SVG e PNG."""
from html import escape

W, H = 1500, 1090
F = "DejaVu Sans, Arial, sans-serif"
VERDE, VERDE_F = "#2e7d4f", "#eef7f1"
AMBAR, AMBAR_F = "#b7791f", "#fdf6e7"
CINZA, CINZA_F = "#8a8f98", "#f4f5f7"
AZUL, AZUL_F = "#2b5d8a", "#eef3f9"
TXT, TXT2 = "#1d2329", "#4a525c"

out = []


def rect(x, y, w, h, cor, fundo, tracejado=False, r=8):
    d = ' stroke-dasharray="7 5"' if tracejado else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fundo}" '
               f'stroke="{cor}" stroke-width="1.8"{d}/>')


def texto(x, y, s, tam=13, peso="normal", cor=TXT, ancora="start", mono=False):
    fam = "DejaVu Sans Mono, monospace" if mono else F
    out.append(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{tam}" font-weight="{peso}" '
               f'fill="{cor}" text-anchor="{ancora}">{escape(s)}</text>')


def linhas(x, y, itens, tam=12.5, passo=18, cor=TXT2):
    for i, s in enumerate(itens):
        rec = 14 if s.startswith("   ") else 0
        texto(x + rec, y + i * passo, s.strip(), tam=tam, cor=cor)
    return y + len(itens) * passo


def caixa(x, y, w, h, titulo, script, itens, cor, fundo, tracejado=False, selo=None):
    rect(x, y, w, h, cor, fundo, tracejado)
    texto(x + 14, y + 24, titulo, tam=15, peso="bold", cor=cor)
    if selo:
        tw = 9 + 7.2 * len(selo)
        out.append(f'<rect x="{x + w - tw - 12}" y="{y + 9}" width="{tw}" height="20" rx="10" fill="{cor}"/>')
        texto(x + w - 12 - tw / 2, y + 23, selo, tam=11, peso="bold", cor="#ffffff", ancora="middle")
    yy = y + 44
    if script:
        texto(x + 14, yy, script, tam=12, cor=TXT2, mono=True)
        yy += 22
    linhas(x + 14, yy, itens)


def seta(x, y1, y2, cor="#9aa1aa"):
    out.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2 - 7}" stroke="{cor}" stroke-width="2"/>')
    out.append(f'<polygon points="{x - 6},{y2 - 9} {x + 6},{y2 - 9} {x},{y2}" fill="{cor}"/>')


# ------------------------------------------------------------------ cabeçalho
out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
texto(30, 42, "dHSPF — pipeline de dados: o que foi feito (E0 e teste da E1a)", tam=22, peso="bold")
texto(30, 66, "IWAND-Nitrogen → arquivos do dMG  |  situação em 2026-11-06  |  "
              "todos os números vêm dos logs das execuções no computador do usuário", tam=13, cor=TXT2)
# legenda
lx = 1010
for i, (c, f, t, tr) in enumerate([(VERDE, VERDE_F, "concluído", False), (AMBAR, AMBAR_F, "teste", False),
                                     (CINZA, CINZA_F, "pendente", True)]):
    rect(lx + i * 160, 30, 26, 18, c, f, tr, r=4)
    texto(lx + i * 160 + 34, 44, t, tam=12.5, cor=TXT2)

# ------------------------------------------------------------------ coluna esquerda: fluxo
X, LW, cx = 30, 900, 480
y = 90
caixa(X, y, LW, 112, "Dados brutos (Zenodo e GitHub)  →  dados\\00_brutos\\iwand\\", None, [
    "IWAND-Nitrogen-CSV.zip: 1,17 GB · MD5 e1a7ddafee9062834a118284653472a0 (comparar com o Zenodo: pendente)",
    "IWAND-Nitrogen-NETCDF.zip: 43,3 GB · mantido compactado (grades de 250 m não usadas em E1–E8)",
    "GitHub_IWAND-Nitrogen-main.zip (código dos autores) · README.pdf · Fig2.png",
], VERDE, VERDE_F, selo="E0")
seta(cx, y + 112, y + 134)

y = 224
caixa(X, y, LW, 104, "Extração conferida", "e0_00_extrair_iwand.py", [
    "3.759 arquivos · 2,92 GB · teste de integridade (CRC) OK · extração sem sobrescrever",
    "attributes 2 · climate_forcings 1.877 · in_situ_data 2 · nitrogen_forcings 1.877 · watershed_boundary 1",
], VERDE, VERDE_F, selo="E0.00")
seta(cx, y + 104, y + 126)

# inventário com 4 sub-caixas
y = 350
rect(X, y, LW, 286, VERDE, VERDE_F)
texto(X + 14, y + 24, "Inventário (somente leitura)", tam=15, peso="bold", cor=VERDE)
out.append(f'<rect x="{X + LW - 72}" y="{y + 9}" width="60" height="20" rx="10" fill="{VERDE}"/>')
texto(X + LW - 42, y + 23, "E0.01", tam=11, peso="bold", cor="#fff", ancora="middle")
texto(X + 14, y + 46, "e0_01_inventario.py", tam=12, cor=TXT2, mono=True)
texto(X + 14, y + 70, "Mesmos 1.877 Gauge-ID nas 6 fontes: resumo, nitrato, atributos, clima, N e limites (.gpkg)",
      tam=13, peso="bold")
sw, sh, sy = 212, 184, y + 88
subs = [
    ("Clima (diário)", ["1.877 arquivos", "16.071 dias cada", "1980-01-01 a 2023-12-31", "0 dias faltando",
                        "0 datas repetidas", "0 NaN", "11 variáveis"]),
    ("Forçantes de N (anual)", ["1.877 arquivos", "44 anos (1980–2023)", "0 NaN", "13 arquivos com",
                                "algum valor negativo", "→ checar na E3"]),
    ("Nitrato (alvo)", ["574.767 registros", "1980-01-02 a 2023-08-07", "0 duplicatas, 0 NaN",
                        "21 negativos, 22 zeros", "p50 0,21 · p99 6,64", "máx 216,96 mg-N/L", "→ decidir na E4"]),
    ("Atributos", ["1.877 × 94 colunas", "faltantes: só Name (209)", "COMID compartilhado:",
                   "272 postos / 127 COMIDs", "49 agências; USGS 381", "área da bacia:", "WSHDBDSqKM (não AreaSqKM)"]),
]
for i, (t, its) in enumerate(subs):
    sx = X + 14 + i * (sw + 7)
    rect(sx, sy, sw, sh, "#a9d3b9", "#ffffff", r=6)
    texto(sx + 10, sy + 20, t, tam=13, peso="bold", cor=VERDE)
    linhas(sx + 10, sy + 42, its, tam=12, passo=19)
seta(cx, y + 286, y + 308)

y = 658
caixa(X, y, LW, 104, "Ambiente Python do pipeline", "ambiente\\environment.yml  ·  e0_02_verificar_ambiente.py", [
    "dhspf-dados: Python 3.12.16 · numpy 2.5.4 (igual ao dmgb_cuda → pickle compatível; testar na E8)",
    "pandas 3.1.1 · geopandas 1.2.0 · pyarrow 26.0.1 · dataretrieval 1.4.0 (módulo waterdata OK) · sem torch",
], VERDE, VERDE_F, selo="E0.02")
seta(cx, y + 104, y + 126)

y = 784
caixa(X, y, LW, 122, "Vazão nos postos USGS- — teste com 3 postos (metadados, sem baixar séries)",
      "e1_01_postos_usgs_vazao.py  (MODO_TESTE)", [
          "API aceita o ID do WQP direto; média diária = statistic_id 00003 / Daily / ft³/s; sem chave de API",
          "USGS-01111500: média diária 1940–2026  ·  USGS-01111230: só instantânea (2008–2009)",
          "USGS-01112900: série diária cadastrada, mas sem período → não conta como vazão",
      ], AMBAR, AMBAR_F, selo="E1a teste")
seta(cx, y + 122, y + 144, cor=CINZA)

y = 928
caixa(X, y, LW, 64, "E1a completo: 381 postos USGS-  →  quantos têm vazão diária e quantas amostras cobrem",
      None, [], CINZA, CINZA_F, tracejado=True, selo="próximo")
y = 1006
pend = ["E1b parear", "E1c baixar/QC", "E2 clima", "E3 N", "E4 nitrato", "E5 atributos",
        "E6 seleção", "E7 pickle/yaml", "E8 verificação"]
bw = (LW - 8 * 6) / 9
for i, p in enumerate(pend):
    bx = X + i * (bw + 6)
    rect(bx, y, bw, 40, CINZA, CINZA_F, True, r=6)
    texto(bx + bw / 2, y + 25, p, tam=11, cor=TXT2, ancora="middle")
texto(X, y + 64, "Raiz local: C:\\Users\\Ivan\\Desktop\\HSPF  ·  log completo: docs\\log_pipeline.md e "
                 "claude/dhspf_pipeline_dados.md (projeto)", tam=11.5, cor=TXT2)

# ------------------------------------------------------------------ coluna direita
RX, RW = 960, 510
y = 90
rect(RX, y, RW, 238, AZUL, AZUL_F)
texto(RX + 14, y + 24, "Decisões tomadas", tam=15, peso="bold", cor=AZUL)
linhas(RX + 14, y + 50, [
    "• Estrutura de pastas, Opção B: IWAND em 00_brutos\\iwand",
    "• Dado bruto nunca é editado; cada etapa grava na seguinte",
    "• NETCDF fica compactado (não usado em E1–E8)",
    "• Ambiente de dados separado (dhspf-dados), sem torch",
    "• numpy alinhado ao ambiente do modelo (2.5.4)",
    "• Vazão pela API nova do USGS (waterdata);",
    "   o módulo nwis está obsoleto",
    "• Critérios de pareamento, filtros e desagregação:",
    "   decisão do usuário, com efeito no nº de bacias",
    "• CAMELS não substitui o USGS (671 bacias, até 2014)",
], tam=12.5, passo=18.5)

y = 346
rect(RX, y, RW, 196, AZUL, AZUL_F)
texto(RX + 14, y + 24, "Coluna Group = método de delimitação da bacia", tam=15, peso="bold", cor=AZUL)
texto(RX + 14, y + 44, "(Chang et al. 2026, Scientific Data, seção Watershed boundaries)", tam=11.5, cor=TXT2)
grupos = [("I", "188", "nome → GAGES-II"), ("II", "45", "nome → WaterTrends"),
          ("III", "249", "COMID → GAGES-II"), ("IV", "303", "COMID → WaterTrends"),
          ("V", "1.092", "algoritmo automático (NHDPlus)")]
for i, (g, n, d) in enumerate(grupos):
    yy = y + 70 + i * 22
    destaque = g in ("I", "III")
    texto(RX + 22, yy, g, tam=13, peso="bold", cor=AZUL)
    texto(RX + 112, yy, n, tam=13, peso="bold" if destaque else "normal", cor=TXT, ancora="end")
    texto(RX + 128, yy, d, tam=12.5, peso="bold" if destaque else "normal", cor=TXT if destaque else TXT2)
texto(RX + 14, y + 184, "I + III = 437 postos ligados a estação do GAGES-II → base da E1b",
      tam=12, peso="bold", cor=AMBAR)

y = 560
rect(RX, y, RW, 196, AZUL, AZUL_F)
texto(RX + 14, y + 24, "Achados no código do dMG (para a E7)", tam=15, peso="bold", cor=AZUL)
linhas(RX + 14, y + 50, [
    "• pickle = (forcings, target, attributes);",
    "   forcings/target [bacia, tempo, var]; attributes [bacia, var]",
    "• supported_data é lista fixa → loader próprio p/ IWAND",
    "• flow_conversion converte só streamflow/runoff/flow_sim",
    "• norm. da vazão usa fator ft³/s fixo (hydro_loader, l. 612)",
    "• split espacial faz int(ID) → Gauge-ID alfanumérico quebra:",
    "   criar índice numérico + tabela índice ↔ Gauge-ID",
], tam=12.5, passo=18.5)

y = 774
rect(RX, y, RW, 218, CINZA, CINZA_F, True)
texto(RX + 14, y + 24, "Em aberto / a verificar", tam=15, peso="bold", cor=TXT2)
linhas(RX + 14, y + 50, [
    "• MD5 do CSV.zip vs. página do Zenodo",
    "• Nitrato: 21 negativos, 22 zeros, máx 216,96 (E4)",
    "• N: qual variável tem os valores negativos (E3)",
    "• Período da série ≠ cobertura: lacunas só após download",
    "• Ponto de orvalho a derivar de SPFH + PRES (E2)",
    "• Desagregação anual → diária do N: opções (E3)",
    "• dmgb_cuda sem dmg/hydrodl2/hydra (chat do modelo)",
    "• Limite da API sem chave (~600 req/h, doc. do R)",
], tam=12.5, passo=19)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
       + "\n".join(out) + "\n</svg>\n")
open("/mnt/user-data/outputs/figuras/dhspf_pipeline_resumo_E0_E1a.svg", "w", encoding="utf-8").write(svg)
print("ok")
