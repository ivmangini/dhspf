"""
e0_00_extrair_iwand.py — Etapa E0 (inventário e ambiente), passo 0.

O QUE FAZ
  Extrai os zips originais do IWAND-Nitrogen (baixados do Zenodo) para
  dados/00_brutos/iwand/, de forma reproduzível e conferida:
    1. confere se cada zip existe e mostra o tamanho;
    2. calcula o MD5 do zip (para comparar com o MD5 publicado no Zenodo);
    3. testa a integridade interna do zip (CRC de cada arquivo);
    4. confere se há espaço livre em disco para a extração;
    5. extrai SEM sobrescrever nada que já exista;
    6. conta arquivos por subpasta e grava um log em docs/logs/.

ENTRADA
  dados/00_brutos/iwand/IWAND-Nitrogen-CSV.zip      (obrigatório)
  dados/00_brutos/iwand/IWAND-Nitrogen-NETCDF.zip   (só se EXTRAIR_NETCDF = True)

SAÍDA
  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/...      (arquivos extraídos)
  docs/logs/e0_00_extracao_<data-hora>.txt          (log do que foi feito)

COMO RODAR (Anaconda Prompt)
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e0_00_extrair_iwand.py

  Pode rodar de novo sem risco: arquivos já extraídos são pulados.
  Só a biblioteca padrão do Python é usada (funciona no ambiente base).
"""
import hashlib
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import config

# ---------------------------------------------------------------------------
# OPÇÕES (mude aqui)
# ---------------------------------------------------------------------------
EXTRAIR_CSV = True
EXTRAIR_NETCDF = False   # 43 GB compactado; não é necessário nas etapas E1–E8
CALCULAR_MD5 = True      # no NETCDF, o MD5 leva vários minutos
TESTAR_CRC = True        # lê o zip inteiro uma vez; detecta arquivo corrompido
MARGEM_DISCO = 1.10      # exige 10% de folga além do tamanho descompactado
# ---------------------------------------------------------------------------

linhas_log = []


def msg(texto=""):
    """Imprime na tela e guarda para o log."""
    print(texto, flush=True)
    linhas_log.append(texto)


def gb(n_bytes):
    return f"{n_bytes / 1e9:.2f} GB"


def md5_do_arquivo(caminho, bloco=8 * 1024 * 1024):
    h = hashlib.md5()
    total = caminho.stat().st_size
    lido = 0
    with open(caminho, "rb") as f:
        while True:
            dados = f.read(bloco)
            if not dados:
                break
            h.update(dados)
            lido += len(dados)
            print(f"\r    MD5: {100 * lido / total:5.1f}%", end="", flush=True)
    print()
    return h.hexdigest()


def membros_validos(zf):
    """Ignora pastas e lixo de macOS (__MACOSX, ._arquivo)."""
    saida = []
    for info in zf.infolist():
        nome = info.filename
        if info.is_dir():
            continue
        partes = Path(nome).parts
        if "__MACOSX" in partes or Path(nome).name.startswith("._"):
            continue
        saida.append(info)
    return saida


def destino_da_extracao(zip_path, membros):
    """Se todos os arquivos já estão numa pasta-raiz única dentro do zip,
    extrai direto em BRUTOS_IWAND; senão, cria uma pasta com o nome do zip."""
    raizes = {Path(m.filename).parts[0] for m in membros}
    if len(raizes) == 1 and all(len(Path(m.filename).parts) > 1 for m in membros):
        return config.BRUTOS_IWAND, raizes.pop()
    return config.BRUTOS_IWAND / zip_path.stem, zip_path.stem


def extrair(zip_path):
    msg("=" * 70)
    msg(f"ZIP: {zip_path.name}")
    if not zip_path.exists():
        msg(f"  ERRO: arquivo não encontrado em {zip_path}")
        return False
    msg(f"  tamanho compactado: {gb(zip_path.stat().st_size)}")

    if CALCULAR_MD5:
        msg("  calculando MD5 (compare com o valor da página do Zenodo)...")
        msg(f"  MD5 = {md5_do_arquivo(zip_path)}")

    with zipfile.ZipFile(zip_path) as zf:
        membros = membros_validos(zf)
        tam_desc = sum(m.file_size for m in membros)
        msg(f"  arquivos dentro do zip: {len(membros)}")
        msg(f"  tamanho descompactado: {gb(tam_desc)}")

        if TESTAR_CRC:
            msg("  testando integridade (CRC)... pode levar alguns minutos")
            ruim = zf.testzip()
            if ruim is not None:
                msg(f"  ERRO: arquivo corrompido dentro do zip: {ruim}")
                return False
            msg("  integridade OK")

        destino, pasta_raiz = destino_da_extracao(zip_path, membros)
        msg(f"  pasta-raiz resultante: {config.BRUTOS_IWAND / pasta_raiz}")

        # quanto falta extrair (pula o que já existe)
        pendentes = [m for m in membros if not (destino / m.filename).exists()]
        tam_pend = sum(m.file_size for m in pendentes)
        livre = shutil.disk_usage(config.BRUTOS_IWAND).free
        msg(f"  já extraídos (serão pulados): {len(membros) - len(pendentes)}")
        msg(f"  a extrair: {len(pendentes)} arquivos, {gb(tam_pend)}")
        msg(f"  espaço livre no disco: {gb(livre)}")
        if tam_pend * MARGEM_DISCO > livre:
            msg("  ERRO: espaço em disco insuficiente. Nada foi extraído.")
            return False

        destino_res = destino.resolve()
        for i, m in enumerate(pendentes, 1):
            alvo = (destino / m.filename).resolve()
            # segurança: não deixa o zip gravar fora da pasta de destino
            if destino_res not in alvo.parents:
                msg(f"  AVISO: caminho suspeito ignorado: {m.filename}")
                continue
            alvo.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as origem, open(alvo, "xb") as saida:  # 'x' = nunca sobrescreve
                shutil.copyfileobj(origem, saida, 8 * 1024 * 1024)
            if i % 200 == 0 or i == len(pendentes):
                print(f"\r  extraindo: {i}/{len(pendentes)}", end="", flush=True)
        if pendentes:
            print()

    # contagem final por subpasta
    raiz = config.BRUTOS_IWAND / pasta_raiz
    msg(f"  conteúdo de {raiz.name}:")
    for sub in sorted(p for p in raiz.iterdir() if p.is_dir()):
        arqs = [p for p in sub.rglob("*") if p.is_file()]
        msg(f"    {sub.name:<22} {len(arqs):>6} arquivos  {gb(sum(p.stat().st_size for p in arqs))}")
    soltos = [p for p in raiz.iterdir() if p.is_file()]
    if soltos:
        msg(f"    (arquivos soltos na raiz: {', '.join(p.name for p in soltos)})")
    return True


def main():
    msg(f"e0_00_extrair_iwand.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    msg(f"Python {sys.version.split()[0]}")
    msg(f"Pasta dos brutos: {config.BRUTOS_IWAND}")
    if not config.BRUTOS_IWAND.exists():
        msg("ERRO: a pasta dos brutos não existe. Rode antes os comandos mkdir/move.")
        sys.exit(1)

    zips = []
    if EXTRAIR_CSV:
        zips.append(config.BRUTOS_IWAND / "IWAND-Nitrogen-CSV.zip")
    if EXTRAIR_NETCDF:
        zips.append(config.BRUTOS_IWAND / "IWAND-Nitrogen-NETCDF.zip")

    ok = all([extrair(z) for z in zips])

    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e0_00_extracao_{datetime.now():%Y%m%d_%H%M%S}.txt"
    msg("=" * 70)
    msg("RESULTADO: " + ("concluído sem erros" if ok else "houve ERRO — veja acima"))
    msg(f"log gravado em: {arq_log}")
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")


if __name__ == "__main__":
    main()
