r"""
qm_00b_download_merit_basins.py — Projeto dHSPF, frente D34 (ponto 5, conferência de área)
2026-11-27

Baixa, SEM EDITAR, as tabelas de atributos (.dbf) dos trechos MERIT-Basins das zonas CONUS,
na mesma versão usada pelo produto δHBV2.0 (MERIT_Hydro_v07_Basin:v1.0_bugfix1):
  riv_pfaf_{71,72,73,74,75,77,78}_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf   (~102 MB)
Campos de interesse: COMID, uparea (área de drenagem a montante, km²).
Só o .dbf: as geometrias já vêm no próprio produto MHPI.

Fonte: reachhydro.org → MERIT-Basins → "v0.7/v1.0_bugfix1" → Google Drive
  pasta MERIT-Hydro_v07_Basins_v01_bugfix1/pfaf_level_02 (id 1owkvZQBMZbvRv3V4Ff3xQPEgmAC48vJo)
  IDs dos arquivos listados em 2026-11-27 pela visualização embutida da pasta.
Licença: CC BY-NC-SA 4.0. Citar Lin et al. 2019 (10.1029/2019WR025287) e
  Yamazaki et al. 2019 (10.1029/2019WR024873).

O Google Drive não publica checksum: confere-se o tamanho (Content-Length) e grava-se
MD5/SHA256 locais. Nunca sobrescreve (arquivo existente: confere tamanho e pula).

Saída: dados/00_brutos/merit_basins/ + qm_00b_registro_<AAAAMMDD>.json
Rodar (env dhspf-dados):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_00b_download_merit_basins.py
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import requests

# ---------------- configuração ----------------
RAIZ = Path(r"C:\Users\Ivan\Desktop\HSPF")
DESTINO = RAIZ / "dados" / "00_brutos" / "merit_basins"
URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
PASTA_DRIVE = "https://drive.google.com/drive/folders/1owkvZQBMZbvRv3V4Ff3xQPEgmAC48vJo"
ARQUIVOS = {
    "riv_pfaf_71_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf": "1oBvORnFa6WnsjiIHMMckNvYL8bC5ScQO",
    "riv_pfaf_72_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf": "1tw0yp6tXWprL1ldotnVCviskIHsx59e0",
    "riv_pfaf_73_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf": "1uplARMXXRQn61I90AKcc6_AFsCDHw3BM",
    "riv_pfaf_74_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf": "1KkjjWYeHU5KnY00soePUmPtTubK9pe0u",
    "riv_pfaf_75_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf": "1CQZd-fRdIpKBgh8xvVGwpM1CKYuWhEHu",
    "riv_pfaf_77_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf": "1nODz6qwkGWuryLpBiZ3pn2toxNp4qs54",
    "riv_pfaf_78_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf": "1K4xFEaFgnaNp5NLHh1xQLdKimdoItzc-",
}
BLOCO = 1 << 20
# ----------------------------------------------


def hashes(p):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(BLOCO):
            m.update(b)
            s.update(b)
    return m.hexdigest(), s.hexdigest()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    DESTINO.mkdir(parents=True, exist_ok=True)
    agora = datetime.now().astimezone()
    reg = {"script": "qm_00b_download_merit_basins.py", "data_acesso": agora.isoformat(timespec="seconds"),
           "fonte": PASTA_DRIVE, "versao": "MERIT-Hydro v0.7 / MERIT-Basins v1.0_bugfix1",
           "licenca": "CC BY-NC-SA 4.0", "arquivos": {}}

    for nome, fid in ARQUIVOS.items():
        final = DESTINO / nome
        url = URL.format(id=fid)
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            esperado = int(r.headers.get("Content-Length", -1))
            if "text/html" in r.headers.get("Content-Type", ""):
                sys.exit(f"ERRO: {nome} retornou HTML (aviso do Drive?), não o arquivo.")
            if final.exists():
                if final.stat().st_size != esperado:
                    sys.exit(f"ERRO: {final} existe com tamanho diferente. Nada sobrescrito.")
                situacao = "ja_existia_ok"
            else:
                parcial = final.with_name(nome + ".parcial")
                with open(parcial, "wb") as f:
                    for b in r.iter_content(BLOCO):
                        f.write(b)
                if parcial.stat().st_size != esperado:
                    sys.exit(f"ERRO: {nome} incompleto ({parcial.stat().st_size} de {esperado} B). "
                             f"Mantido como {parcial.name}.")
                parcial.rename(final)
                situacao = "baixado"
        md5, sha = hashes(final)
        reg["arquivos"][nome] = {"drive_id": fid, "bytes": final.stat().st_size, "md5": md5,
                                 "sha256": sha, "situacao": situacao}
        print(f"  {situacao:13s} {nome}  {final.stat().st_size:,} B  sha256 {sha[:16]}…")

    arq = DESTINO / f"qm_00b_registro_{agora:%Y%m%d}.json"
    if arq.exists():
        arq = arq.with_name(f"{arq.stem}_{agora:%H%M%S}.json")
    arq.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  registro: {arq} ({arq.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
