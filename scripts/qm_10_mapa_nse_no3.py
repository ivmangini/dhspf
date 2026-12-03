r"""
qm_10_mapa_nse_no3.py — Projeto dHSPF, frente D34 (mapa do NSE de NO3)
2026-11-29

Mapa dos EUA (CONUS) com as bacias como pontos (local do posto NO3, Lat/Lon do IWAND),
coloridas pelo NSE de NO3 por bacia no teste 2008–2017, nos MESMOS pares qm × vo_07 (qm_09):
  painel 1: NSE qm (vazão δHBV2.0)
  painel 2: NSE vo_07 (vazão observada preenchida)
  painel 3: ΔNSE = qm − vo_07
Forma do marcador: círculo = 733 bacias com vazão MHPI; triângulo = 178 só LSTM.

Cores: divergente azul (melhor) ↔ vermelho (pior), cinza neutro no zero (paleta de referência
do skill dataviz: rampa azul #86b6ef/#2a78d6/#104281; vermelho #e34948 e passos). NSE recortado
em [−1, 1] e ΔNSE em [−0,5; 0,5] (setas na barra de cores indicam valores além).
Pontos com |valor| maior são desenhados por cima.

Entradas (só leitura):
  modelo/saidas/n_vazao_mhpi/qm_09_comparacao_no3/qm_09_por_bacia.csv
  modelo/saidas/n_vazao_mhpi/qm_02_inventario_merit/qm_02_trecho_merit_por_bacia.csv (Lat, Lon)
  dados/00_brutos/census/cb_2018_us_state_20m.zip (contorno dos estados; US Census Bureau)
Saídas (docs/figuras/, recusa sobrescrever): qm_10_mapa_nse_no3.png e .svg

Rodar (env dhspf-dados):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_10_mapa_nse_no3.py
"""

import os
import sys

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi")
# Par de experimentos (2026-11-30): EXP por variável de ambiente; padrão = M3 (figura original)
EXP = os.environ.get("EXP", "M3")
SUF = "" if EXP == "M3" else f"_{EXP}"
# METRICA (2026-11-30): "conc" (padrão; qm_09) ou "carga" (NSE da carga diária; qm_12)
METRICA = os.environ.get("METRICA", "conc")
if METRICA == "carga":
    TAB09 = os.path.join(QM, f"qm_12_carga_{EXP}", "qm_12_por_bacia.csv")
    SUF = f"_carga_{EXP}"
else:
    TAB09 = os.path.join(QM, f"qm_09_comparacao_no3{SUF}", "qm_09_por_bacia.csv")
GRANDEZA = "da carga de NO₃" if METRICA == "carga" else "de NO₃"
TAB02 = os.path.join(QM, "qm_02_inventario_merit", "qm_02_trecho_merit_por_bacia.csv")
ESTADOS = os.path.join(RAIZ, "dados", "00_brutos", "census", "cb_2018_us_state_20m.zip")
SAIDA_BASE = os.path.join(RAIZ, "docs", "figuras", f"qm_10_mapa_nse_no3{SUF}")
CRS = "EPSG:5070"
FORA_CONUS = {"AK", "HI", "PR"}
# Paleta (referência dataviz): divergente vermelho ← cinza → azul
DIVERGENTE = ["#8a2321", "#e34948", "#f2a09c", "#f0efec", "#86b6ef", "#2a78d6", "#104281"]
SUPERFICIE, TINTA, TINTA2, CONTORNO = "#fcfcfb", "#0b0b0b", "#52514e", "#c3c2b7"
# ---------------------------------------------------------


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for ext in (".png", ".svg"):
        if os.path.exists(SAIDA_BASE + ext):
            sys.exit(f"ERRO: {SAIDA_BASE + ext} já existe. Nada foi sobrescrito.")
    import pyproj
    os.environ.setdefault("PROJ_LIB", pyproj.datadir.get_data_dir())
    os.environ.setdefault("PROJ_DATA", pyproj.datadir.get_data_dir())
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    b = pd.read_csv(TAB09).merge(pd.read_csv(TAB02)[["idx", "Lat", "Lon"]], on="idx")
    est = gpd.read_file(f"zip://{ESTADOS}")
    est = est[~est["STUSPS"].isin(FORA_CONUS)].to_crs(CRS)
    pts = gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b["Lon"], b["Lat"]), crs="EPSG:4326").to_crs(CRS)
    conus = est.union_all()
    dentro = pts.geometry.within(conus.buffer(20_000))
    print(f"bacias: {len(pts)}; fora do CONUS (+20 km): {int((~dentro).sum())}")
    pts = pts[dentro]

    cmap = LinearSegmentedColormap.from_list("div", DIVERGENTE)
    paineis = [
        ("NSE_qm", f"NSE {GRANDEZA} — qm {EXP} (vazão δHBV2.0 como entrada)", (-1, 1), "NSE"),
        ("NSE_vo", f"NSE {GRANDEZA} — vo_07 {EXP} (vazão observada preenchida)", (-1, 1), "NSE"),
        ("dNSE", f"ΔNSE {GRANDEZA} = qm − vo_07, {EXP} (azul: qm melhor; vermelho: qm pior)", (-0.5, 0.5), "ΔNSE"),
    ]
    plt.rcParams.update({"font.size": 10, "text.color": TINTA, "axes.labelcolor": TINTA2,
                         "xtick.color": TINTA2, "ytick.color": TINTA2})
    fig, axs = plt.subplots(3, 1, figsize=(10, 19), facecolor=SUPERFICIE)
    xmin, ymin, xmax, ymax = est.total_bounds
    for ax, (col, titulo, (vmin, vmax), rot) in zip(axs, paineis):
        ax.set_facecolor(SUPERFICIE)
        est.plot(ax=ax, facecolor=SUPERFICIE, edgecolor=CONTORNO, linewidth=0.6)
        s = pts[pts[col].notna()].copy()
        s["ordem"] = s[col].abs()
        s = s.sort_values("ordem")
        norm = Normalize(vmin, vmax)
        for marc, sel, tam in (("o", s["grupo"] == "733_MHPI", 34), ("^", s["grupo"] == "178_LSTM", 40)):
            g = s[sel]
            ax.scatter(g.geometry.x, g.geometry.y, c=np.clip(g[col], vmin, vmax), cmap=cmap, norm=norm,
                       s=tam, marker=marc, edgecolors=TINTA2, linewidths=0.35, zorder=3)
        v = s[col]
        mm = s.loc[s["grupo"] == "733_MHPI", col]
        ax.set_title(titulo, loc="left", fontsize=12, color=TINTA, pad=8)
        ax.text(0.01, 0.02,
                f"n = {len(s)} bacias (≥ 20 pares)  ·  mediana {v.median():+.3f}  ·  "
                f"mediana nas 733 MHPI {mm.median():+.3f}  ·  > 0: {np.mean(v > 0):.0%}",
                transform=ax.transAxes, fontsize=9, color=TINTA2)
        ax.set_xlim(xmin - 50_000, xmax + 50_000)
        ax.set_ylim(ymin - 50_000, ymax + 50_000)
        ax.set_axis_off()
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, aspect=45,
                          extend="both" if col == "dNSE" else "min")
        cb.set_label(f"{rot} (recortado em [{vmin:g}; {vmax:g}])", color=TINTA2)
        cb.outline.set_visible(False)

    leg = [Line2D([], [], marker="o", ls="", mfc="#f0efec", mec=TINTA2, ms=7,
                  label="733 bacias com vazão MHPI (UH 680 + MERIT 53)"),
           Line2D([], [], marker="^", ls="", mfc="#f0efec", mec=TINTA2, ms=7,
                  label="178 bacias só com vazão LSTM")]
    rotulo = {"M3": "HspfQobs M3 (RmseCombLoss)",
              "A2_nse": "HspfQobs A2 + NseBatchLoss"}.get(EXP, f"HspfQobs {EXP}")
    tit = ("NSE da CARGA diária de NO₃-N" if METRICA == "carga" else "NSE de NO₃-N")
    pares = "" if METRICA == "carga" else " (mesmos pares qm × vo_07)"
    fig.suptitle(f"{rotulo} — {tit} por bacia, teste 2008–2017{pares}",
                 x=0.02, y=0.995, ha="left", fontsize=13, color=TINTA)
    if METRICA == "carga":
        fig.text(0.02, 0.9755, "kg-N/ha/dia · simulada = NO₃ simulado × vazão de entrada · observada = "
                 "NO₃ medido × vazão medida · mesmos pares qm × vo_07",
                 ha="left", fontsize=9, color=TINTA2)
    topo = 0.965 if METRICA == "carga" else 0.975
    fig.tight_layout(rect=(0, 0, 1, topo))
    # Legenda dos marcadores no topo (fora dos mapas, sem cobrir a linha de estatísticas)
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.02, topo + 0.007), ncol=2,
               frameon=False, fontsize=9)
    os.makedirs(os.path.dirname(SAIDA_BASE), exist_ok=True)
    for ext, dpi in ((".png", 160), (".svg", None)):
        fig.savefig(SAIDA_BASE + ext, dpi=dpi, facecolor=SUPERFICIE)
        print(f"gravado: {SAIDA_BASE + ext} ({os.path.getsize(SAIDA_BASE + ext):,} B)")


if __name__ == "__main__":
    main()
