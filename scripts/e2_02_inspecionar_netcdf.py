"""
e2_02_inspecionar_netcdf.py — Etapa E2 (clima), passo 2 (decisão D1-B; não altera nada nos brutos).

O QUE FAZ
  Responde a uma pergunta: o pacote NetCDF do IWAND guarda a umidade específica (SPFH)
  com precisão completa, ao contrário do CSV (3 casas decimais, ver e2_01)?
    1. Lê só o ÍNDICE do zip de 43 GB (rápido; nada é extraído): quantos arquivos,
       pastas, tamanhos, extensões. Grava a lista completa num CSV.
    2. Procura arquivos de clima. Extrai UM arquivo pequeno (o do posto de teste, se
       existir; senão o primeiro) para uma pasta intermediária — o zip não é alterado.
    3. Abre esse arquivo e mostra dimensões, variáveis, tipo numérico e atributos;
       para SPFH (ou nome parecido): número de valores distintos e se são múltiplos
       de 0,001. Compara com o CSV do mesmo posto, se houver.

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-NETCDF.zip
         dados/00_brutos/iwand/IWAND-Nitrogen-CSV/climate_forcings/Climate_<ID>.csv
SAÍDA    dados/01_intermediarios/e2_clima/e2_02_conteudo_zip_netcdf.csv
         dados/01_intermediarios/e2_clima/e2_02_amostra_netcdf/<arquivo extraído>
         docs/logs/e2_02_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e2_02_inspecionar_netcdf.py
"""
import zipfile
from datetime import datetime
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

import config

ZIP_NC = config.BRUTOS_IWAND / "IWAND-Nitrogen-NETCDF.zip"
POSTO_TESTE = "1119USBR_WQX-AFE123"
LIMITE_EXTRACAO_MB = 500      # não extrai arquivo maior que isso
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def mb(b):
    return b / 1024 ** 2


def main():
    msg(f"e2_02_inspecionar_netcdf.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    if not ZIP_NC.exists():
        raise SystemExit(f"Não achei {ZIP_NC}")
    saida = config.INTERMEDIARIOS / "e2_clima"
    saida.mkdir(parents=True, exist_ok=True)

    # 1. índice do zip
    with zipfile.ZipFile(ZIP_NC) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    L = pd.DataFrame({
        "arquivo": [i.filename for i in infos],
        "pasta": [str(PurePosixPath(i.filename).parent) for i in infos],
        "extensao": [PurePosixPath(i.filename).suffix.lower() for i in infos],
        "mb": [mb(i.file_size) for i in infos],
        "mb_compactado": [mb(i.compress_size) for i in infos],
    })
    L.to_csv(saida / "e2_02_conteudo_zip_netcdf.csv", index=False)
    msg(f"\n[1] ÍNDICE DO ZIP ({mb(ZIP_NC.stat().st_size) / 1024:.1f} GB compactado)")
    msg(f"  arquivos: {len(L)}; tamanho descompactado: {L['mb'].sum() / 1024:.1f} GB")
    msg("  por pasta (nº de arquivos, GB, maior arquivo em MB):")
    g = L.groupby("pasta").agg(n=("arquivo", "size"), gb=("mb", lambda s: s.sum() / 1024),
                               maior_mb=("mb", "max")).sort_values("gb", ascending=False)
    msg(g.to_string(float_format=lambda x: f"{x:.2f}"))
    msg(f"  extensões: {L['extensao'].value_counts().to_dict()}")
    msg("  exemplos de nomes:")
    for a in L["arquivo"].head(8):
        msg(f"    {a}")

    # 2. arquivo de clima
    nc = L[L["extensao"].isin([".nc", ".nc4", ".netcdf"])]
    clima = nc[nc["arquivo"].str.contains("lima", case=False)]
    msg(f"\n[2] ARQUIVOS NetCDF: {len(nc)}; com 'clima'/'climate' no nome: {len(clima)}")
    if clima.empty:
        msg("  Nenhum arquivo de clima identificado pelo nome. Veja o CSV do índice e me mande")
        msg("  as primeiras linhas da tabela por pasta; ajusto o filtro.")
        fechar(saida)
        return
    alvo = clima[clima["arquivo"].str.contains(POSTO_TESTE, regex=False)]
    alvo = alvo.iloc[0] if not alvo.empty else clima.sort_values("mb").iloc[0]
    msg(f"  escolhido: {alvo['arquivo']} ({alvo['mb']:.1f} MB)")
    if alvo["mb"] > LIMITE_EXTRACAO_MB:
        msg(f"  > {LIMITE_EXTRACAO_MB} MB: não extraio sem sua autorização.")
        fechar(saida)
        return
    destino = saida / "e2_02_amostra_netcdf"
    destino.mkdir(exist_ok=True)
    arq = destino / PurePosixPath(alvo["arquivo"]).name
    if arq.exists():
        msg(f"  já extraído antes: {arq}")
    else:
        with zipfile.ZipFile(ZIP_NC) as z, z.open(alvo["arquivo"]) as src, open(arq, "xb") as dst:
            while bloco := src.read(16 * 1024 ** 2):
                dst.write(bloco)
        msg(f"  extraído para: {arq}")

    # 3. conteúdo
    import xarray as xr
    try:
        ds = xr.open_dataset(arq, mask_and_scale=False)   # valores como gravados
    except Exception as e:
        msg(f"  não consegui abrir com xarray: {type(e).__name__}: {e}")
        fechar(saida)
        return
    msg("\n[3] CONTEÚDO DO ARQUIVO")
    msg(f"  dimensões: {dict(ds.sizes)}")
    for v in ds.variables:
        a = ds[v]
        extra = {k: a.attrs[k] for k in ("units", "scale_factor", "add_offset", "long_name") if k in a.attrs}
        msg(f"  {v}: dims={a.dims} dtype={a.dtype} {extra}")
    nomes = [v for v in ds.data_vars if "spfh" in v.lower() or "humid" in v.lower()]
    if not nomes:
        msg("  Nenhuma variável com 'SPFH'/'humid' no nome.")
        fechar(saida)
        return
    ds2 = xr.open_dataset(arq)                         # valores já com escala aplicada
    for v in nomes:
        x = np.asarray(ds2[v].values, dtype=float).ravel()
        x = x[np.isfinite(x)]
        mult = np.allclose(x * 1000, np.round(x * 1000), atol=1e-6)
        msg(f"\n  {v}: n={x.size}, min={x.min():.6g}, max={x.max():.6g}, "
            f"valores distintos={np.unique(x).size}, múltiplos de 0,001? {'SIM' if mult else 'NÃO'}")
        msg(f"  primeiros valores: {np.round(x[:10], 8).tolist()}")
        csv = config.IWAND_CSV / "climate_forcings" / f"Climate_{POSTO_TESTE}.csv"
        if POSTO_TESTE in alvo["arquivo"] and csv.exists():
            c = pd.read_csv(csv)["SPFH"].to_numpy(float)
            msg(f"  CSV do mesmo posto: valores distintos={np.unique(c).size}; primeiros: {c[:10].tolist()}")
    fechar(saida)


def fechar(saida):
    msg(f"\nÍndice do zip: {saida / 'e2_02_conteudo_zip_netcdf.csv'}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e2_02_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
