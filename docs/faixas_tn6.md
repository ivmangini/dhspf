# dHSPF — Faixas de parâmetros do primeiro treino no IWAND (BASINS TN6)

Registro: 2026-11-17. Decisões do usuário (recomendação do chat Fase 0), complementam a D26:
- **3A** — faixas da coluna "POSSIBLE" do BASINS Technical Note 6 (EPA-823-R00-012, julho de 2000), em vez dos Min/Max do manual do HSPF (limites aceitos pelo programa, não faixas realistas).
- **4b** — só o LZETP dinâmico (`dynamic_params: {Hspf: [LZETP]}`); demais estáticos. Base: PWAT-PARM1 do manual (VLEFG permite LZETP mensal); análogo ao parBETAET do δHBV; evita agravar a equifinalidade da partição (INTFW/IRC dinâmicos).

Fonte conferida no PDF original (`HSPF\HSPF model manual\2000_08_14_basins_tecnote6.pdf`): tabelas "HSPF ATEMP AND SNOW PARAMETERS AND VALUE RANGES" (p. 29 de 32) e "HSPF HYDROLOGY PARAMETERS AND VALUE RANGES" (p. 30 de 32). Unidades inglesas, como no `hspf.py`.

| Parâmetro | Tabela | Unid. | Atual `hspf.py` (manual) | TN6 típica | **Adotada (TN6 possível)** | Obs. |
|---|---|---|---|---|---|---|
| LZSN | PWAT-PARM2 | in | 0,01–100 | 3,0–8,0 | **2,0–15,0** | |
| INFILT | PWAT-PARM2 | in/hr | 0,0001–100 | 0,01–0,25 | **0,001–0,50** | passo diário pode exigir mais (diluição da intensidade) |
| AGWRC | PWAT-PARM2 | — | 0,001–0,999 | 0,92–0,99 | **0,85–0,999** | fecha a recessão subterrânea rápida usada nos treinos de 11/11 |
| FOREST | PWAT-PARM2 | — | 0–1 | 0,0–0,50 | **0,0–0,95** | só com neve |
| INFEXP | PWAT-PARM3 | — | 0–10 | 2,0–2,0 | **1,0–3,0** | |
| INFILD | PWAT-PARM3 | — | 1–2 | 2,0–2,0 | **1,0–2,0** | TN6 vai a 3,0; mantido o máximo do manual (2,0) |
| DEEPFR | PWAT-PARM3 | — | 0–1 | 0,0–0,20 | **0,0–0,50** | |
| BASETP | PWAT-PARM3 | — | 0–1 | 0,0–0,05 | **0,0–0,20** | |
| AGWETP | PWAT-PARM3 | — | 0–1 | 0,0–0,05 | **0,0–0,20** | |
| CEPSC | PWAT-PARM4 | in | 0–10 | 0,03–0,20 | **0,01–0,40** | |
| UZSN | PWAT-PARM4 | in | 0,01–10 | 0,10–1,0 | **0,05–2,0** | |
| NSUR | PWAT-PARM4 | — | 0,001–1 | 0,15–0,35 | **0,05–0,50** | fecha o NSUR = 1 dos treinos de 11/11 |
| INTFW | PWAT-PARM4 | — | 0–10 (prov.) | 1,0–3,0 | **1,0–10,0** | |
| IRC | PWAT-PARM4 | — | 1e-30–0,999 | 0,5–0,7 | **0,3–0,85** | |
| LZETP | PWAT-PARM4 | — | 0–0,999 | 0,2–0,7 | **0,1–0,9** | dinâmico (4b) |
| SNOWCF | SNOW-PARM1 | — | 1–1,5 (prov.) | 1,1–1,5 | **1,0–2,0** | |
| COVIND | SNOW-PARM1 | in | 0,01–10 (prov.) | 1,0–3,0 | **0,1–10,0** | |
| TSNOW | SNOW-PARM2 | °F | 30–40 | 31,0–33,0 | **30,0–40,0** | sem gradiente sem suavização |
| MWATER | SNOW-PARM2 | in/in | 0–1 | 0,01–0,05 | **0,005–0,2** | |
| MGMELT | SNOW-PARM2 | in/day | 0–1 | 0,01–0,03 | **0,0–0,1** | |
| KMELT, TBASE | — | — | provisórias | ausentes do TN6 | **provisórias (sem mudança)** | grau-dia (D26) |

Não usados no 1º treino: SHADE, RDCSN, SNOEVP, CCFACT (balanço de energia; D26 = grau-dia); RETSC/NSUR_IMP (IMPLND desligada); parâmetros PQUAL (só vazão).

Implementação prevista: chave `hspf.parameter_bounds` do config (mecanismo existente no `Hspf`, que também retira o aviso "provisional"), sem alterar o código do modelo.

Ressalvas: o TN6 compila aplicações do HSPF em passo horário; em passo diário alguns parâmetros (sobretudo INFILT) podem precisar sair da faixa — parâmetros presos nas bordas no treino serão diagnóstico. Fonte de valores do TN6: banco HSPFParm de aplicações na América do Norte (US EPA 1999, citado no TN6).
