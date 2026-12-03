# dHSPF — etapas 1–2: PERLND SNOW + PWATER diferenciáveis

## Conteúdo
- `src/dhspf/models/hspf/pwater.py`: conversão para PyTorch de `_pwater_` e `proute`
  (HSPsquared `src/hsp2/hsp2/PWATER.py`). Equações: Manual do HSPF, seção 4.2(1).3.
  Os ramos são exatos (`torch.where`), sem suavização. CSNOFG = 0.
- `src/dhspf/models/hspf/snow.py`: conversão de `_atemp_` (ATEMP.py) e `_snow_` / `vapor`
  (SNOW.py), com balanço de energia (SNOPFG = 0) e grau-dia (SNOPFG = 1), além de ICEFG.
  Opção `partition_tau` (> 0) para suavizar a partição chuva/neve; padrão 0 = exato.
- `pwater.py`: acoplamento CSNOFG = 1 (`pwater_supply`): SUPY, PETADJ e INFFAC pelo gelo.
- `src/dhspf/models/hspf/hspf.py`: classe `Hspf(BasePhysicsModel)` (contrato do hydrodl2,
  modelada em `hydrodl2/models/hbv/hbv.py`): PWATER diário, `nmul` componentes,
  roteamento por hidrograma unitário gama (`uh_gamma`/`uh_conv`).
- `tests/`: equivalência com o HSP2, balanço de massa, gradientes e contrato do hydrodl2.
- `tests/reference/hsp2_pwater_ref.py`: executa o `_pwater_` **original** do HSP2 como
  Python puro (o `@njit` vira identidade) para gerar a referência.

## Rodar os testes
```bash
git clone https://github.com/respec/HSPsquared   # só para a referência
pip install -e ".[test]"                          # torch, pytest, hydrodl2
export HSP2_SRC=/caminho/HSPsquared/src
pytest -q
```
Sem `HSP2_SRC`, os testes de equivalência são pulados. Sem `hydrodl2`, `test_hspf_model.py` é pulado.

## Uso com hydrodl2/dMG
`hydrodl2.load_model` carrega o arquivo do modelo isolado (`spec_from_file_location`).
Por isso `hspf.py` importa `dhspf` de forma absoluta. Para o dMG encontrar a classe,
copie ou crie um link de `hspf.py` em `hydrodl2/models/hspf/hspf.py` ou em
`dmg/models/phy_models/hspf.py`, com o pacote `dhspf` instalado.
O YAML do dMG (`config_dhspf.yaml`) ainda **não** foi escrito; ele depende de conferir
o esquema real em `conf.zip`.

Chave de configuração própria (opcional):
```python
config['variables'] = ['prcp', 'pet', 'tmean']          # + dewpoint, wind, srad se SNOPFG=0
config['hspf'] = {
    'snow': {'SNOPFG': 1, 'ICEFG': 0, 'partition_tau': 0.0},   # omitir = sem neve
    'flags': {'UZFG': 0, 'RTOPFG': 0, 'newton_maxiter': 100, 'cache_lzfrac': False},
    'fixed_params': {'KVARY': 0.0, 'LSUR': 400.0, 'SLSUR': 0.001, 'MELEV': 0.0},
    'parameter_bounds': {'INTFW': [0.0, 10.0]},
}
```

Unidades das forçantes no `Hspf`: prcp e pet em mm/dia; tmean e dewpoint em °C;
wind em m/s; srad em W/m² (média diária). Com SNOPFG = 0, `x_dict['summer']`
(bool [tempo]) define a curva de albedo (abr–set, como SEASONS do HSP2).
