r"""
qm_13_figura_conc_carga.py — Projeto dHSPF, frente D34 (figura-resumo)
2026-12-01

Figura única 2 × 3 (mapas CONUS), par EXP (padrão A2_nse), teste 2008–2017, mesmos pares:
  linha 1: NSE da CONCENTRAÇÃO de NO3 (qm_09)   — qm | vo_07 | ΔNSE = qm − vo_07
  linha 2: NSE da CARGA diária de NO3 (qm_12)   — qm | vo_07 | ΔNSE
Pontos = local do posto NO3; círculo = 733 bacias com vazão MHPI, triângulo = 178 só LSTM.
Paleta divergente (referência dataviz) igual à do qm_10: NSE recortado em [−1, 1], ΔNSE em
[−0,5; 0,5]. Cada painel traz n, mediana nas 733 MHPI e % de bacias com valor > 0.

Entradas (só leitura):
  modelo/saidas/n_vazao_mhpi/qm_09_comparacao_no3_<EXP>/qm_09_por_bacia.csv
  modelo/saidas/n_vazao_mhpi/qm_12_carga_<EXP>/qm_12_por_bacia.csv
  modelo/saidas/n_vazao_mhpi/qm_02_inventario_merit/qm_02_trecho_merit_por_bacia.csv (Lat, Lon)
  dados/00_brutos/census/cb_2018_us_state_20m.zip
Saída (recusa sobrescrever): docs/figuras/qm_13_figura_conc_carga_<EXP>.png e .svg

Rodar (Anaconda Prompt, env dhspf-dados ativado):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_13_figura_conc_carga.py
"""

import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.environ.get("EXP", "A2_nse")
QM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi")
SUF = "" if EXP == "M3" else f"_{EXP}"
TAB_CONC = os.path.join(QM, f"qm_09_comparacao_no3{SUF}", "qm_09_por_bacia.csv")
TAB_CARGA = os.path.join(QM, f"qm_12_carga_{EXP}", "qm_12_por_bacia.csv")
TAB02 = os.path.join(QM, "qm_02_inventario_merit", "qm_02_trecho_merit_por_bacia.csv")
ESTADOS = os.path.join(RAIZ, "dados", "00_brutos", "census", "cb_2018_us_state_20m.zip")
SAIDA_BASE = os.path.join(RAIZ, "docs", "figuras", f"qm_13_figura_conc_carga_{EXP}")
CRS = "EPSG:5070"
FORA_CONUS = {"AK", "HI", "PR"}
DIVERGENTE = ["#8a2321", "#e34948", "#f2a09c", "#f0efec", "#86b6ef", "#2a78d6", "#104281"]
SUPERFICIE, TINTA, TINTA2, CONTORNO = "#fcfcfb", "#0b0b0b", "#52514e", "#c3c2b7"
ROTULO = {"M3": "HspfQobs M3 (RmseCombLoss)", "A2_nse": "HspfQobs A2 + NseBatchLoss"}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for ext in (".png", ".svg"):
        if os.path.exists(SAIDA_BASE + ext):
            sys.exit(f"ERRO: {SAIDA_BASE + ext} já existe. Nada foi sobrescrito.")
    for p in (TAB_CONC, TAB_CARGA, TAB02, ESTADOS):
        if not os.path.exists(p):
            sys.exit(f"ERRO: não encontrado: {p}")
    import pyproj
    os.environ.setdefault("PROJ_LIB", pyproj.datadir.get_data_dir())
    os.environ.setdefault("PROJ_DATA", pyproj.datadir.get_data_dir())
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    ll = pd.read_csv(TAB02)[["idx", "Lat", "Lon"]]
    est = gpd.read_file(f"zip://{ESTADOS}")
    est = est[~est["STUSPS"].isin(FORA_CONUS)].to_crs(CRS)
    xmin, ymin, xmax, ymax = est.total_bounds

    def pontos(tab):
        b = pd.read_csv(tab).merge(ll, on="idx")
        return gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b["Lon"], b["Lat"]),
                                crs="EPSG:4326").to_crs(CRS)

    dados = {"conc": pontos(TAB_CONC), "carga": pontos(TAB_CARGA)}
    cmap = LinearSegmentedColormap.from_list("div", DIVERGENTE)
    linhas = [("conc", "Concentração de NO₃"), ("carga", "Carga diária de NO₃")]
    colunas = [("NSE_qm", "qm — vazão δHBV2.0", (-1, 1)),
               ("NSE_vo", "vo_07 — vazão observada", (-1, 1)),
               ("dNSE", "ΔNSE = qm − vo_07", (-0.5, 0.5))]

    plt.rcParams.update({"font.size": 9, "text.color": TINTA, "axes.labelcolor": TINTA2,
                         "xtick.color": TINTA2, "ytick.color": TINTA2})
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.2), facecolor=SUPERFICIE)
    # Layout fixo antes de desenhar; barras de cores em eixos próprios (não roubam espaço dos mapas)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.895, bottom=0.12, wspace=0.03, hspace=0.12)
    for i, (met, nome_lin) in enumerate(linhas):
        g = dados[met]
        for j, (col, nome_col, (vmin, vmax)) in enumerate(colunas):
            ax = axs[i, j]
            ax.set_facecolor(SUPERFICIE)
            est.plot(ax=ax, facecolor=SUPERFICIE, edgecolor=CONTORNO, linewidth=0.5)
            s = g[g[col].notna()].copy()
            s = s.assign(o=s[col].abs()).sort_values("o")
            norm = Normalize(vmin, vmax)
            for marc, sel, tam in (("o", s["grupo"] == "733_MHPI", 16), ("^", s["grupo"] == "178_LSTM", 20)):
                h = s[sel]
                ax.scatter(h.geometry.x, h.geometry.y, c=np.clip(h[col], vmin, vmax), cmap=cmap,
                           norm=norm, s=tam, marker=marc, edgecolors=TINTA2, linewidths=0.25, zorder=3)
            mm = s.loc[s["grupo"] == "733_MHPI", col]
            ax.set_title(f"{nome_lin} · {nome_col}", loc="left", fontsize=10.5, color=TINTA, pad=4)
            ax.text(0.01, 0.01, f"n = {len(s)}  ·  mediana 733 MHPI {mm.median():+.3f}  ·  > 0: {np.mean(s[col] > 0):.0%}",
                    transform=ax.transAxes, fontsize=8, color=TINTA2)
            ax.set_xlim(xmin - 50_000, xmax + 50_000)
            ax.set_ylim(ymin - 50_000, ymax + 50_000)
            ax.set_axis_off()
            if i == 1:   # uma barra de cores por coluna, embaixo
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                pos = axs[1, j].get_position()
                cax = fig.add_axes([pos.x0 + 0.12 * pos.width, 0.065, 0.76 * pos.width, 0.014])
                cb = fig.colorbar(sm, cax=cax, orientation="horizontal",
                                  extend="both" if col == "dNSE" else "min")
                cb.set_label(("ΔNSE" if col == "dNSE" else "NSE") + f" (recortado em [{vmin:g}; {vmax:g}])",
                             color=TINTA2)
                cb.outline.set_visible(False)

    fig.suptitle(f"{ROTULO.get(EXP, EXP)} — NSE de NO₃-N por bacia, teste 2008–2017, mesmos pares qm × vo_07",
                 x=0.01, y=0.99, ha="left", fontsize=13, color=TINTA)
    fig.text(0.01, 0.955, "Carga: kg-N/ha/dia; simulada = NO₃ simulado × vazão de entrada; observada = NO₃ medido "
             "× vazão medida (só dias com vazão medida). Azul no ΔNSE = qm melhor; vermelho = qm pior.",
             ha="left", fontsize=9, color=TINTA2)
    leg = [Line2D([], [], marker="o", ls="", mfc="#f0efec", mec=TINTA2, ms=6,
                  label="733 bacias com vazão MHPI (UH 680 + MERIT 53)"),
           Line2D([], [], marker="^", ls="", mfc="#f0efec", mec=TINTA2, ms=6,
                  label="178 bacias só com vazão LSTM")]
    fig.legend(handles=leg, loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=1,
               frameon=False, fontsize=8.5)
    os.makedirs(os.path.dirname(SAIDA_BASE), exist_ok=True)
    for ext, dpi in ((".png", 170), (".svg", None)):
        fig.savefig(SAIDA_BASE + ext, dpi=dpi, facecolor=SUPERFICIE)
        print(f"gravado: {SAIDA_BASE + ext} ({os.path.getsize(SAIDA_BASE + ext):,} B)")


if __name__ == "__main__":
    main()
