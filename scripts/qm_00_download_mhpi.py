#!/usr/bin/env python3
"""
qm_00_download_mhpi.py

Frente D34 (vazão MHPI como entrada) — ponto 1 do pedido: DOWNLOAD SEM EDITAR.

Baixa para dados/00_brutos/mhpi/:
  (a) Do Zenodo (Song et al. 2025, conceito 10.5281/zenodo.13774373, record v7):
        Readme.docx
        dhbv2_dataset_download.ipynb
  (b) Do S3 público do MHPI (sem credencial), cópia integral do store Zarr:
        1980-2020_daily_streamflow_gages/
      (GAGEID, Time, Observations, dHBV2.0UH_simulation, dHBV2.0dMC_simulation)

Registra versão, data de acesso, tamanho, MD5 e SHA256 de cada arquivo em:
  dados/00_brutos/mhpi/qm_00_manifesto_<AAAAMMDD>.csv
  dados/00_brutos/mhpi/qm_00_registro_<AAAAMMDD>.json
Log da execução em docs/logs/qm_00_download_mhpi_<AAAAMMDD_HHMMSS>.log

Regras de segurança:
  - NUNCA sobrescreve. Se o arquivo já existe com o mesmo tamanho/checksum
    esperado, é pulado; se existe e difere, o script PARA com erro
    (não apaga nem substitui nada).
  - Cada download vai para "<nome>.parcial" e só é renomeado após conferência.
  - Não altera nenhum arquivo do produto (cópia byte a byte).

Uso (env conda dhspf-dados):
  python qm_00_download_mhpi.py --listar     # só consulta Zenodo/S3, não grava nada
  python qm_00_download_mhpi.py              # baixa tudo (~822 MB do S3 + ~1,6 MB do Zenodo)

Dependências: requests, s3fs, zarr (<3)   (verificado: zarr 2.18.7, s3fs 2026.9.0)

Autor: Ivan / Claude (assistência)
Data:  2026-11-27
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

# ══════════════════════════════════════════════════════════════
# CONFIGURAÇÃO  (ajustar caminhos se necessário)
# ══════════════════════════════════════════════════════════════
RAIZ        = Path(r"C:\Users\Ivan\Desktop\HSPF")
DIR_DESTINO = RAIZ / "dados" / "00_brutos" / "mhpi"
DIR_LOGS    = RAIZ / "docs" / "logs"

# Zenodo — record da v7 (último em 2026-11-27, relations.version.is_last = true)
ZENODO_RECORD   = "18217417"
ZENODO_API      = f"https://zenodo.org/api/records/{ZENODO_RECORD}"
ZENODO_ARQUIVOS = ["Readme.docx", "dhbv2_dataset_download.ipynb"]

# S3 público MHPI — prefixo conferido por listagem em 2026-11-27
S3_BUCKET_PREFIXO = "psu-diff-water-models/dhbv2.0_40yr_dataset"
S3_ZARR_GAGES     = "1980-2020_daily_streamflow_gages"

# O bucket também tem um notebook tutorial próprio (diferente do do Zenodo).
# Não foi pedido; deixe True se quiser guardá-lo também.
BAIXAR_TUTORIAL_S3 = False
S3_TUTORIAL        = "dhbv2.0_dataset_tutorial.ipynb"

TIMEOUT_HTTP = 120          # s
BLOCO        = 1 << 20      # 1 MiB para leitura/escrita e hash


# ══════════════════════════════════════════════════════════════
# LOG (terminal + arquivo)
# ══════════════════════════════════════════════════════════════
class Tee:
    def __init__(self, caminho: Path):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        self.arq = open(caminho, "w", encoding="utf-8")
        self.term = sys.stdout

    def write(self, s):
        self.term.write(s)
        self.arq.write(s)

    def flush(self):
        self.term.flush()
        self.arq.flush()


def secao(titulo: str):
    print(f"\n{'─' * 64}\n{titulo}\n{'─' * 64}")


# ══════════════════════════════════════════════════════════════
# HASH
# ══════════════════════════════════════════════════════════════
def hashes(caminho: Path) -> tuple[str, str]:
    """Retorna (md5, sha256) do arquivo local."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(caminho, "rb") as f:
        while bloco := f.read(BLOCO):
            md5.update(bloco)
            sha.update(bloco)
    return md5.hexdigest(), sha.hexdigest()


def finalizar(parcial: Path, final: Path):
    """Renomeia .parcial → final sem sobrescrever."""
    if final.exists():
        raise FileExistsError(f"Destino apareceu durante o download: {final}")
    parcial.rename(final)


# ══════════════════════════════════════════════════════════════
# ZENODO
# ══════════════════════════════════════════════════════════════
def metadados_zenodo() -> dict:
    r = requests.get(ZENODO_API, timeout=TIMEOUT_HTTP)
    r.raise_for_status()
    rec = r.json()
    versao = rec.get("metadata", {}).get("relations", {}).get("version", [{}])[0]
    return {
        "record_id": str(rec["id"]),
        "doi_versao": rec.get("doi"),
        "doi_conceito": rec.get("conceptdoi"),
        "titulo": rec.get("metadata", {}).get("title"),
        "versao_indice_0": versao.get("index"),       # 0-based → v = index + 1
        "versao_numero": (versao.get("index") + 1) if versao.get("index") is not None else None,
        "eh_ultima_versao": versao.get("is_last"),
        "modificado": rec.get("modified"),
        "criado": rec.get("created"),
        "licenca": rec.get("metadata", {}).get("license", {}).get("id"),
        "arquivos": {
            f["key"]: {
                "tamanho": f["size"],
                "checksum": f["checksum"],          # formato "md5:<hex>"
                "url": f["links"]["self"],
            }
            for f in rec.get("files", [])
        },
    }


def baixar_zenodo(nome: str, info: dict, destino: Path, listar: bool) -> dict:
    final = destino / nome
    md5_esp = info["checksum"].split(":", 1)[1]
    linha = {"arquivo": nome, "origem": info["url"], "tamanho_esperado": info["tamanho"],
             "md5_esperado": md5_esp}

    if listar:
        print(f"  [listar] {nome}  {info['tamanho']:,} B  md5 {md5_esp}")
        return {**linha, "situacao": "listado"}

    if final.exists():
        md5, sha = hashes(final)
        if md5 != md5_esp:
            raise RuntimeError(
                f"{final} já existe e o MD5 difere do Zenodo ({md5} ≠ {md5_esp}). "
                "Nada foi sobrescrito. Verifique manualmente.")
        print(f"  já existe e confere: {nome}")
        return {**linha, "tamanho": final.stat().st_size, "md5": md5, "sha256": sha,
                "situacao": "ja_existia_ok"}

    parcial = final.with_name(final.name + ".parcial")
    if parcial.exists():
        parcial.unlink()   # resto de execução interrompida deste script
    print(f"  baixando {nome} ...")
    with requests.get(info["url"], stream=True, timeout=TIMEOUT_HTTP) as r:
        r.raise_for_status()
        with open(parcial, "wb") as f:
            for bloco in r.iter_content(BLOCO):
                f.write(bloco)

    md5, sha = hashes(parcial)
    tam = parcial.stat().st_size
    if md5 != md5_esp or tam != info["tamanho"]:
        raise RuntimeError(f"{nome}: MD5/tamanho não conferem ({md5}, {tam} B). "
                           f"Arquivo mantido como {parcial.name} para inspeção.")
    finalizar(parcial, final)
    print(f"  ok  {nome}  {tam:,} B  sha256 {sha}")
    return {**linha, "tamanho": tam, "md5": md5, "sha256": sha, "situacao": "baixado"}


# ══════════════════════════════════════════════════════════════
# S3
# ══════════════════════════════════════════════════════════════
def etag_md5(info: dict) -> str | None:
    """ETag do S3 é o MD5 do objeto quando não houve upload multipart (sem '-')."""
    et = str(info.get("ETag", "")).strip('"')
    return et if et and "-" not in et else None


def baixar_objeto_s3(fs, chave: str, rel: str, info: dict, destino: Path, listar: bool) -> dict:
    final = destino / rel
    tam_esp = int(info["size"])
    md5_esp = etag_md5(info)
    linha = {"arquivo": rel, "origem": f"s3://{chave}", "tamanho_esperado": tam_esp,
             "md5_esperado": md5_esp or ""}

    if listar:
        return {**linha, "situacao": "listado"}

    if final.exists():
        md5, sha = hashes(final)
        tam = final.stat().st_size
        if tam != tam_esp or (md5_esp and md5 != md5_esp):
            raise RuntimeError(
                f"{final} já existe e difere do S3 (tamanho {tam} vs {tam_esp}). "
                "Nada foi sobrescrito. Verifique manualmente.")
        return {**linha, "tamanho": tam, "md5": md5, "sha256": sha, "situacao": "ja_existia_ok"}

    final.parent.mkdir(parents=True, exist_ok=True)
    parcial = final.with_name(final.name + ".parcial")
    if parcial.exists():
        parcial.unlink()
    fs.get_file(chave, str(parcial))

    md5, sha = hashes(parcial)
    tam = parcial.stat().st_size
    if tam != tam_esp or (md5_esp and md5 != md5_esp):
        raise RuntimeError(f"{rel}: tamanho/MD5 não conferem com o S3 ({tam} B, {md5}). "
                           f"Mantido como {parcial.name} para inspeção.")
    finalizar(parcial, final)
    return {**linha, "tamanho": tam, "md5": md5, "sha256": sha, "situacao": "baixado"}


def listar_s3(fs, prefixo: str) -> dict:
    """Lista recursiva com tamanho e ETag: {chave_completa: info}."""
    return fs.find(prefixo, detail=True)


def resumo_zarr(caminho: str, storage_options: dict | None = None) -> dict:
    """Formato dos arrays e atributos-chave (sem ler os dados)."""
    import zarr
    g = zarr.open_group(caminho, mode="r", storage_options=storage_options)
    arrays = {k: {"shape": list(a.shape), "dtype": str(a.dtype), "chunks": list(a.chunks),
                  "units": a.attrs.get("units")}
              for k, a in g.arrays()}
    attrs = {k: g.attrs.get(k) for k in
             ["Version", "DateCreated", "StartTime", "EndTime", "Forcings",
              "UseLeakance", "UseReservoirs", "CRS"]}
    attrs["n_DrainageArea_km2"] = len(g.attrs.get("DrainageArea_km2", []))
    return {"arrays": arrays, "attrs": attrs}


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--listar", action="store_true",
                    help="só consulta Zenodo e S3 e mostra o que seria baixado; não grava nada")
    args = ap.parse_args()

    # Console do Windows (cp1252) não imprime "─", "δ", "≠": força UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    agora = datetime.now(timezone.utc).astimezone()
    carimbo = agora.strftime("%Y%m%d_%H%M%S")
    dia = agora.strftime("%Y%m%d")

    if not args.listar:
        sys.stdout = Tee(DIR_LOGS / f"qm_00_download_mhpi_{carimbo}.log")
        DIR_DESTINO.mkdir(parents=True, exist_ok=True)

    print(f"qm_00_download_mhpi.py  —  {agora.isoformat(timespec='seconds')}")
    print(f"Modo: {'LISTAR (nada será gravado)' if args.listar else 'DOWNLOAD'}")
    print(f"Destino: {DIR_DESTINO}")

    manifesto: list[dict] = []

    # ── 1. Zenodo ──
    secao("1. Zenodo — metadados e arquivos")
    meta = metadados_zenodo()
    print(f"  Record {meta['record_id']}  |  DOI versão {meta['doi_versao']}  |  "
          f"conceito {meta['doi_conceito']}")
    print(f"  Versão v{meta['versao_numero']}  (última: {meta['eh_ultima_versao']})  |  "
          f"modificado {meta['modificado']}  |  licença {meta['licenca']}")
    if not meta["eh_ultima_versao"]:
        print("  AVISO: este record NÃO é mais a última versão no Zenodo. "
              "Conferir antes de usar.")
    for nome in ZENODO_ARQUIVOS:
        if nome not in meta["arquivos"]:
            raise KeyError(f"{nome} não está no record {ZENODO_RECORD}. "
                           f"Arquivos: {list(meta['arquivos'])}")
        manifesto.append(baixar_zenodo(nome, meta["arquivos"][nome], DIR_DESTINO, args.listar))

    # ── 2. S3 ──
    secao("2. S3 público MHPI — store Zarr de postos")
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    prefixo = f"{S3_BUCKET_PREFIXO}/{S3_ZARR_GAGES}"
    print(f"  Conteúdo de s3://{S3_BUCKET_PREFIXO}/:")
    for item in fs.ls(S3_BUCKET_PREFIXO):
        print(f"    {item}")

    objetos = listar_s3(fs, prefixo)
    total = sum(int(v["size"]) for v in objetos.values())
    print(f"  s3://{prefixo}: {len(objetos)} objetos, {total / 1e6:,.1f} MB")

    zarr_remoto = resumo_zarr(f"s3://{prefixo}", {"anon": True})
    for k, a in zarr_remoto["arrays"].items():
        print(f"    {k:24s} {str(a['shape']):16s} {a['dtype']:16s} units={a['units']}")
    for k, v in zarr_remoto["attrs"].items():
        print(f"    attr {k}: {v}")

    if args.listar:
        for chave, info in sorted(objetos.items()):
            print(f"    {chave[len(prefixo):]:40s} {int(info['size']):>12,} B")
    else:
        print(f"  Baixando {len(objetos)} objetos ...")
    for i, (chave, info) in enumerate(sorted(objetos.items()), 1):
        rel = f"{S3_ZARR_GAGES}/{chave[len(prefixo):].lstrip('/')}"
        manifesto.append(baixar_objeto_s3(fs, chave, rel, info, DIR_DESTINO, args.listar))
        if not args.listar:
            print(f"    [{i:2d}/{len(objetos)}] {manifesto[-1]['situacao']:14s} "
                  f"{rel}  {manifesto[-1]['tamanho']:,} B")

    if BAIXAR_TUTORIAL_S3:
        chave = f"{S3_BUCKET_PREFIXO}/{S3_TUTORIAL}"
        manifesto.append(baixar_objeto_s3(fs, chave, S3_TUTORIAL, fs.info(chave),
                                          DIR_DESTINO, args.listar))

    if args.listar:
        secao("FIM (modo listar) — nada foi gravado")
        return

    # ── 3. Conferência do Zarr local ──
    secao("3. Conferência: Zarr local × remoto")
    zarr_local = resumo_zarr(str(DIR_DESTINO / S3_ZARR_GAGES))
    iguais = zarr_local == zarr_remoto
    print(f"  Arrays e atributos idênticos ao remoto: {iguais}")
    if not iguais:
        print("  AVISO: diferença entre cópia local e remoto — ver registro JSON.")

    # ── 4. Manifesto e registro ──
    secao("4. Manifesto e registro")
    import csv
    def nome_livre(arq: Path) -> Path:
        """Se já existe (2ª execução no dia), usa sufixo de hora — nunca sobrescreve."""
        return arq if not arq.exists() else arq.with_name(f"{arq.stem}_{carimbo[9:]}{arq.suffix}")

    arq_man = nome_livre(DIR_DESTINO / f"qm_00_manifesto_{dia}.csv")
    arq_reg = nome_livre(DIR_DESTINO / f"qm_00_registro_{dia}.json")

    campos = ["arquivo", "origem", "tamanho", "tamanho_esperado", "md5", "md5_esperado",
              "sha256", "situacao"]
    with open(arq_man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(manifesto)

    # SHA256 agregado do store Zarr (hash da lista "caminho sha256" ordenada)
    linhas_zarr = sorted(f"{m['arquivo']} {m['sha256']}" for m in manifesto
                         if m["arquivo"].startswith(S3_ZARR_GAGES + "/"))
    sha_zarr = hashlib.sha256("\n".join(linhas_zarr).encode()).hexdigest()

    registro = {
        "script": "qm_00_download_mhpi.py",
        "data_acesso": agora.isoformat(timespec="seconds"),
        "destino": str(DIR_DESTINO),
        "zenodo": {k: v for k, v in meta.items() if k != "arquivos"},
        "s3": {
            "uri": f"s3://{prefixo}",
            "n_objetos": len(objetos),
            "bytes_total": total,
            "sha256_agregado_store": sha_zarr,
            "zarr": zarr_remoto,
        },
        "zarr_local_igual_remoto": iguais,
        "arquivos": {m["arquivo"]: {"tamanho": m["tamanho"], "md5": m["md5"],
                                    "sha256": m["sha256"]}
                     for m in manifesto if not m["arquivo"].startswith(S3_ZARR_GAGES + "/")},
        "citacao": "Song et al. 2025, δHBV2.0. Zenodo 10.5281/zenodo.13774373",
        "licencas": "Zenodo: CC BY 4.0; dados/código: Penn State Non-Commercial "
                    "Software License Agreement (arquivo LICENSE no store)",
    }
    with open(arq_reg, "w", encoding="utf-8") as f:
        json.dump(registro, f, ensure_ascii=False, indent=2)

    n_baix = sum(m["situacao"] == "baixado" for m in manifesto)
    n_ok = sum(m["situacao"] == "ja_existia_ok" for m in manifesto)
    print(f"  Manifesto: {arq_man}  ({arq_man.stat().st_size:,} B)")
    print(f"  Registro:  {arq_reg}  ({arq_reg.stat().st_size:,} B)")
    print(f"  Baixados: {n_baix}  |  já existiam e conferem: {n_ok}  |  total: {len(manifesto)}")
    print(f"  SHA256 agregado do store: {sha_zarr}")

    secao("FIM")


if __name__ == "__main__":
    main()
