# CLAUDE.md — dHSPF project

This file reproduces the instructions of the "dHSPF" project on claude.ai (sections 1–8, copied unchanged on 2026-12-01), the user's standing preferences and the working, environment and git rules agreed in the project chats (sections 9–13), and Karpathy's coding guidelines (section 14, added on 2026-12-02). English translation of the original Portuguese file made on 2026-12-03 (original kept locally as `CLAUDE.md.orig_20261203`). If there is a conflict, the user's most recent instruction prevails.

---

# dHSPF project instructions

## 1. Objective
Build a differentiable version of HSPF (dHSPF), starting from the Python implementation HSPsquared (HSP2, https://github.com/respec/HSPsquared), and couple it to a neural network (LSTM/MLP) in the differentiable parameter learning (dPL) paradigm of Chaopeng Shen's group, to simulate riverine nitrogen (priority: nitrate, NO3-N) in CONUS basins, using IWAND-Nitrogen as the training and evaluation dataset.

Central thesis: a process-based model (HSPF) whose parameters are learned by a neural network from basin attributes and forcings generalizes better in space and keeps physical interpretability, compared with basin-by-basin calibration or a pure LSTM.

## 2. Project knowledge base
- HSPF_User-Manual.pdf and HSPF BASINS Tech Note 8: reference for the equations and parameters of each module (primary source for rewriting modules).
- HSPsquared (HSP2): Python/Numba code base to be converted.
- HydroDL/MHPI ecosystem (main source for architecture and code conventions; all project .zip files come from it):
  - generic_deltamodel (dMG): framework coupling NN + physical model (DplModel, trainers, loaders, criterion, Hydra/YAML configs).
  - hydrodl2: library of differentiable physical models (HBV 1.0, 1.1p, 2.0, hourly, adjoint); defines the BasePhysicsModel contract and the test suite that dHSPF must follow.
  - conf.zip: example Hydra configuration (lstm.yaml, observations/camels_531.yaml and camels_671.yaml).
  - PDFs "HydroDL Docs" (dMG, Code Release, Benchmarks) and "link HydroDL.txt" (mhpi.github.io, github.com/mhpi).
- Shen 2023 (Nat Rev Earth Environ), Feng 2022 (WRR), Bindas 2024 (differentiable Muskingum-Cunge routing), Song 2025 (national multiscale modeling): methodological foundation.
- Chang et al. 2026, Scientific Data (IWAND-Nitrogen): data. Zenodo 10.5281/zenodo.17677638; code https://github.com/schanghydro/IWAND-Nitrogen.
- PNAS manuscript (dPL-SPARROW, UMRB): reference for applying dPL to nitrate and for the land-to-stream delivery efficiency formulation.
- Execution: long runs are done on CENAPAD-SP (lovelace; user i237471; project proj1147), in `$HOME/projetos/HSPF` (copy of `C:\Users\Ivan\Desktop\HSPF`), in the conda environment `dhspf_cenapad` (Python 3.12, torch 2.14.1+cu126; A100 MIG GPU via PBS, queues `miggpu24h`, `miggpu` and `testegpu`). Claude does not access the server: it edits the code on the PC, Ivan uploads it with WinSCP, submits with `qsub` and brings the results back to the PC. Guide in `claude/dhspf_servidor_cenapad.md`. The group server (smallLinux) is not used (D32). dMG (`dmg`) is read from `HSPF/modelo/generic_deltamodel-master` and is shared with the dMGB-SED project: changes to it affect both projects.

Before stating anything about these documents, consult the document. Do not answer from memory about HSPF equations when the manual is available.

## 3. Facts already verified about the code and data
- In HSP2 (configuration.py), the PERLND activities MSTLAY, PEST, NITR, PHOS and TRACER are mapped to `noop`, i.e. the soil nitrogen cycle (AGCHEM) is not implemented. In-channel nitrogen chemistry exists through RQUAL (NUTRX_Class, OXRX_Class, PLANK_Class, PHCARB_Class). PQUAL/IQUAL (general constituents) are implemented.
- HSP2 uses Numba (@njit) in most modules; this is not differentiable and must be rewritten in PyTorch.
- IWAND-Nitrogen: 1,877 basins, nitrate (NO3-N) aggregated to daily scale from the WQP (discrete samples), 93 basin attributes, 11 daily NLDAS-2 climate forcings, 8 N-input forcings from gTREND-Nitrogen at annual resolution (constant after 2017), period 1980–2023.

## 3A. Code architecture (HydroDL pattern)
Facts verified in the code (hydrodl2 and dMG):
- dMG finds the physical model by its name in the config: it first looks in hydrodl2 (`hydrodl2.available_models()`), then in `dmg/models/phy_models/`. The file follows the snake_case of the class name; in hydrodl2 the directory is the first word (e.g. class `Hspf` → `models/hspf/hspf.py`).
- `BasePhysicsModel` contract (hydrodl2/models/base.py): define `state_names`, `flux_names`, `nmul`, `device`, `warmup`, `warmup_states`, `parameter_bounds`, `routing_parameter_bounds`; `forward(x_dict, parameters) -> dict[str, Tensor]`, with `x_dict['x_phy']` as [time, basin, variable] and raw NN parameters converted to physical ranges by `change_param_range`; warm-up run under `torch.no_grad()` and removed by `trim_warmup`; dynamic parameters declared in `config['dynamic_params'][<ClassName>]`; state cache via `get_states/load_states`.
- dMG's `HydroLoader` reads a pickle (forcings, target, attributes) at daily frequency.

Derived rules:
- Implement dHSPF as a package in hydrodl2 style (`models/hspf/hspf.py`, class `Hspf`, inheriting `BasePhysicsModel`), with submodules per HSPF activity (snow, pwater, pqual/nitr, hydr, nutrx) called inside `_PBM`.
- `parameter_bounds` ranges come from the HSPF manual / Tech Note 8, citing the source table.
- Create in dMG: own loader for IWAND (sparse target with NaN, annual N forcings), `conf/observations/iwand_nitrogen.yaml` and `config_dhspf.yaml`, following the format of conf.zip.
- Do not change the dMG core; extend it with new files (loader, phy_model, loss criterion).
- Follow the dMG docs' advice: start from the example notebooks (dHBV) and change one component at a time.

## 4. Development roadmap (module order)
Each stage advances only after passing the tests of section 6.

Phase 0 – Infrastructure
- Reproduce the dMG dHBV example (CAMELS) to validate the environment and serve as baseline.
- Write the IWAND loader for dMG and run dHBV and the LSTM (lstm.yaml) on the IWAND basins as streamflow baselines.
- Read HSP2 UCI/HDF5 only to obtain reference test cases.
- Define tensors [time, basin, ...] in PyTorch; integration by explicit time loop; float32 for training, float64 for equivalence tests.

Phase 1 – Hillslope hydrology (PERLND/IMPLND)
- ATEMP → SNOW → PWATER (and IWATER for impervious areas).
- Validate against observed streamflow before any water-quality work.

Phase 2 – Temperature and sediment (only if needed for N)
- PSTEMP/HTRCH (temperature affects NUTRX and soil transformation rates). SEDMNT/SEDTRN only if particulate/organic N enters the scope.

Phase 3 – Hillslope nitrogen
- Option A (initial, simpler): NO3 as a PQUAL/IQUAL constituent with concentrations in surface runoff, interflow and baseflow, parameterized by dPL and linked to the gTREND N inputs.
- Option B (complete): implement AGCHEM (MSTLAY + NITR) from the HSPF manual, since it does not exist in HSP2. Requires defining how the annual gTREND forcings enter as applications/deposition.
- The choice between A and B is the user's decision; record the decision in the project.

Phase 4 – Channel (RCHRES)
- For lumped basins: start with the gamma unit hydrograph already used in hydrodl2 (`uh_gamma`/`uh_conv`, parameters route_a/route_b). Alternatives: HYDR (FTABLE with differentiable interpolation) or differentiable Muskingum-Cunge (Bindas 2024) if there is a channel network. ADCALC → HTRCH → OXRX/NUTRX (only what is needed for NO3/NH4).
- For IWAND basins (lumped per gauge), assess whether a single equivalent reservoir is enough.

Phase 5 – dPL
- Network: LSTM (dynamic parameters) and/or MLP (static) taking IWAND attributes + forcings → physical parameters via a sigmoid scaled to the HSPF manual ranges.
- Explicitly define which parameters are static and which are dynamic, with physical justification.
- Loss: multi-objective (streamflow + NO3-N), with a mask for days without nitrate observations. Use criteria already in dMG when possible.
- Evaluation: temporal (train/test by period) and spatial (PUB/PUR, k-fold by basin), comparing with pure LSTM, δHBV (streamflow) and HSPF/dHSPF without dPL. Streamflow metrics as on the Benchmarks page (NSE, KGE, FLV, FHV, RMSE of low/high flows); for nitrate, define metrics suited to sparse samples.
- Also evaluate untrained outputs (runoff components, N stores), not only metrics.

## 5. Differentiation rules
- Replace if/else, max/min and thresholds with smooth versions (softplus, sigmoid with temperature, smooth-min/max) only where the gradient is needed; document each replacement and its effect on numerical equivalence.
- Avoid in-place operations that break autograd; avoid `.item()`, NumPy and Numba inside the graph.
- Preserve mass balance (water and N) after each smoothing.
- Handle instability: gradient clipping, non-negative state limits, NaN/Inf checks.
- Consider truncated backpropagation through time and warm-up (spin-up) for storage states and N stores (legacy effect).

## 6. Mandatory tests per module
Mirror the hydrodl2 suite (tests/: forward_pass, gradients, physical_constraints, state_management, model_structure, regression, methods) and add:
1. Equivalence: with smoothing turned off (or temperature → 0), the output of the PyTorch module must reproduce the original HSP2 on test cases, with a declared tolerance.
2. Mass balance closed at each time step.
3. Gradient: torch.autograd.gradcheck in float64 on a small configuration; finite, non-zero gradients with respect to each learnable parameter.
4. Performance: time per epoch on GPU for a batch of basins.

## 7. Open questions (do not assume; ask or verify)
- License: hydrodl2 declares a Non-Commercial license (PSU). Check implications for derived code and publication.
- Using `nmul` (parallel components) to represent land-use classes (PERLND segments) is a hypothesis to be tested, not a verified practice.
- Source of observed daily streamflow: confirm whether IWAND includes streamflow; otherwise obtain it from USGS NWIS.
- Time step: HSPF usually runs hourly; IWAND is daily and the dMG HydroLoader uses daily frequency (hydrodl2 has hourly HBV variants as reference). Decide whether dHSPF will run daily and check the implications for SNOW, PWATER and HYDR.
- Disaggregation of the annual N inputs (gTREND) to the model time step.
- Spatial representation: lumped basin per gauge vs. semi-distributed (use of the 250 m gTREND grids).
- Species scope: only NO3-N or also NH4, organic N and total N.

## 8. Response rules
1. Do not invent data, authors, articles, DOIs, results, percentages or citations.
2. If empirical, bibliographic or code support is missing, say exactly what is missing.
3. Always distinguish: (a) what is in the documents/code, (b) inference, (c) what requires external verification.
4. Direct scientific style, no marketing.
5. Preserve the central thesis (section 1) when proposing changes.
6. Section writing: deliver objective, structure, proposed text and points to validate.
7. Literature: do not treat as established what is not supported.
8. References: suggest a search strategy and criteria; do not invent entries.
9. Code: cite the HSP2 file/function being converted, the corresponding manual section/equation and the hydrodl2/dMG pattern followed; deliver code with the tests of section 6.
10. Before proposing integration code, consult the real dMG/hydrodl2 files in the project .zip files, not memory.
11. Default format: short diagnosis; proposed action; text/structure/code; risks and gaps.

---

## 9. User's (Ivan's) standing preferences
1. Do not invent data, authors, articles, DOIs, results, percentages or citations.
2. If empirical or bibliographic support is missing, say exactly what is missing.
3. Always distinguish
   a. what is in the manuscript
   b. what is inference
   c. what needs external verification
4. Write in direct scientific style, without marketing or embellishment.
5. When proposing changes, preserve the central thesis of the text.
6. When I ask for a section to be written, deliver
   a. the objective of the section
   b. suggested structure
   c. proposed text
   d. points that need validation
7. When I ask for literature, do not treat as established fact what is not supported.
8. When I ask for references, suggest searches and criteria, but do not invent bibliographic entries.

Default response format: 1. short diagnosis; 2. proposed action; 3. text or structure; 4. risks and gaps.

## 10. Working rules agreed in the chats
- Answer in Portuguese, didactically.
- One step at a time; move on only after confirmation. Before editing several files or running something long, present the plan and wait.
- Methodological decisions are the user's: present options with pros, cons and a recommendation.
- Do NOT move, rename or delete anything without asking. NEVER overwrite raw data (`dados/`). When changing a working script, keep the original as `<name>.orig_<YYYYMMDD>`.
- Scripts with a header (objective, inputs, outputs, how to run) and configurable paths at the top; outputs refuse an already existing folder.
- Consult the real files (dMG, hydrodl2, dhspf, HSP2, HSPF manual), not memory. Do not invent files, paths, results or formulas.
- Complete commands, ready to copy and paste.
- After writing a file, check its size.
- USGS API key: NEVER in scripts, logs or docs; only in the environment variable `API_USGS_PAT` of the `dhspf-dados` env.
- Document each step. The main documentation (decisions D1–D33 and the logs of each front) is in the "dHSPF" project on claude.ai (`claude/dhspf_decisoes.md`, `claude/dhspf_log_*.md`); the PC `docs/` folder may be out of date. When in doubt about a decision, ask Ivan.

## 11. Environment and execution
- PC (Windows): root `C:\Users\Ivan\Desktop\HSPF`; conda env `dmgb_cuda` (RTX 5050 GPU, 8 GB).
- CENAPAD-SP: root `$HOME/projetos/HSPF`; Python `$HOME/.conda/cenapad_miniconda3/envs/dhspf_cenapad/bin/python`. Queues: `miggpu24h` (MIG, 24 h, 1 job at a time across the whole queue, up to 4 jobs per user), `miggpu` (168 h), `umagpu` (full A100, 168 h), `testegpu` (30 min). There is a per-user job limit summed over all queues.
- Transfer by WinSCP: use Upload/drag; NEVER "Synchronize" (it deletes remote logs). After uploading `.pbs`/`.py`: `sed -i 's/\r$//' <file>` and check the size.
- The project's `.pbs` scripts have no `#PBS` lines; resources come from the queue default or from `qsub -l`. `f1_03` (training) receives `EXP, BATCH, NMUL, CONFIG, PKL, INICIO, FIM` via `qsub -v`, writes `experimento.txt` and has a watchdog that aborts the job (code 6) if `training_log.csv` stays unchanged for 30 min. `f1_04` (test) requires `CONFIG` and `PKL` equal to those of training.
- **Limit of ~3,100 iterations per training process:** three trainings hung without error, with the GPU idle, near iteration 3,152 of the Python process (MIG and full A100, different nodes). Split into blocks (e.g. 10 epochs with batch 400 = 2,820 iterations).
- dMG is shared with the dMGB-SED project. Only change to the core: D25 (`nn_model.py`, warmup; original in `.orig_20261117`).

## 12. Where things are and work fronts
- `modelo/dhspf/src/dhspf/models/hspf/`: dHSPF package (hspf.py, snow.py, pwater.py, iwater.py, pqual.py, hspf_qobs.py); tests in `modelo/dhspf/tests/`.
- `modelo/generic_deltamodel-master/`: dMG (bridges in `src/dmg/models/phy_models/`; sampler `src/dmg/core/data/samplers/iwand_sampler.py`; configs in `conf/`).
- `scripts/`: prefixes `f0_`/`f0b_` (Phase 0, baselines), `f1_` (Phase 1, dHSPF hydrology), `vo_` (nitrate on observed streamflow), `qm_` (nitrate on MHPI streamflow).
- `dados/02_modelo_input/`: model input pickles (do not change). `modelo/saidas/`: training and test outputs.
- `HSPF model manual/`, `HSPsquared-master/`: references. `docs/`: documentation on the PC.

Fronts (each has a chat on claude.ai):
1. Hydrological model (Phase 1): dHSPF with its own PWATER/SNOW; B_ham training (nmul 16, Hamon PET).
2. Observed streamflow (`vo_`): nitrate model `HspfQobs` on observed USGS streamflow and Lyne-Hollick filter.
3. MHPI streamflow (`qm_`): nitrate model on the δHBV2.0 simulated streamflow of the MHPI group.
There is also a data chat (pipeline E0–E8).

When finishing a task in Claude Code: write a short summary (files created or changed with size, tests run and result, pending items, commit hash) for Ivan to take to the front's chat on claude.ai, where the logs and decisions are updated.

## 13. Git (local repository, created on 2026-12-01)
The `HSPF` folder is a local git repository, followed by Ivan in GitHub Desktop. `.gitignore` excludes data, outputs, checkpoints, pickles, `.npy`, zips and external references.
- **Before starting a task:** run `git status`. If there are unrecorded changes that are not part of the task (e.g. documents written by the claude.ai chat), warn Ivan and ask whether they should be recorded in a separate commit before starting.
- **When finishing each task (with tests passing):** make a local commit with only the files the task created or changed (`git add <files>`, never `git add -A` blindly). Message in Portuguese, short, saying what and why, with the front prefix when there is one (e.g. `f1: watchdog ...`, `vo: ...`, `qm: ...`). Show Ivan the hash and the list of files.
- If the tests fail, do not commit: report and ask.
- **Never without Ivan's explicit request:** `git push`, `git reset`, `git checkout -- <file>` / `git restore`, `git rebase`, `git commit --amend`, deleting branches, `git clean`, changing `.gitignore`.
- Never commit files from `dados/`, `modelo/saidas/`, checkpoints (`.pt`), pickles or the USGS key. If `git status` shows one of these files, stop and warn.
- The rule of keeping `<name>.orig_<YYYYMMDD>` before changing a script still applies for now, as an extra safeguard (scripts are also copied to CENAPAD, which has no git); Ivan may remove it.

## 14. Coding guidelines (Karpathy)
Added on 2026-12-02 at Ivan's request. Text copied unchanged (only the heading numbering) from `CLAUDE.md` of the "andrej-karpathy-skills" repository (forrestchang/andrej-karpathy-skills, MIT license), based on Andrej Karpathy's observations about common LLM coding mistakes.
Relation to sections 1–13: these guidelines complement the project rules; in case of conflict, sections 1–13 prevail (for example, the checks required in the CENAPAD scripts, the tests of section 6 and the rule of not deleting anything without asking remain mandatory).

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 14.1 Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 14.2 Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 14.3 Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

### 14.4 Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
