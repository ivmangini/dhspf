"""
config.py — caminhos do pipeline de dados do dHSPF (um só lugar).

Todos os scripts importam daqui. Se a pasta HSPF mudar de lugar, altere só RAIZ.
Nenhum script grava dentro de BRUTOS_IWAND, exceto a extração inicial
(e0_00_extrair_iwand.py), que nunca sobrescreve arquivo existente.
"""
from pathlib import Path

# Raiz do projeto no computador do usuário
RAIZ = Path(r"C:\Users\Ivan\Desktop\HSPF")

# Dados
DADOS = RAIZ / "dados"
BRUTOS = DADOS / "00_brutos"
BRUTOS_IWAND = BRUTOS / "iwand"          # zips originais do Zenodo + extração
BRUTOS_NWIS = BRUTOS / "nwis"            # downloads de vazão (E1), sem edição
INTERMEDIARIOS = DADOS / "01_intermediarios"
MODELO = DADOS / "02_modelo" / "iwand_nitrogen"

# Pastas do IWAND extraído (conteúdo do IWAND-Nitrogen-CSV.zip)
IWAND_CSV = BRUTOS_IWAND / "IWAND-Nitrogen-CSV"
IWAND_NETCDF = BRUTOS_IWAND / "IWAND-Nitrogen-NETCDF"

# Documentação e logs
DOCS = RAIZ / "docs"
LOGS = DOCS / "logs"
