# G3 — Diff de regeneração (gerado vs TCC publicado)

Cada diferença: ESPERADA (corrige erro conhecido / ruído de permutação / arredondamento) ou INESPERADA (bug novo). Fonte publicada: `overleaf_original`.

**ESPERADAS: 70 · INESPERADAS: 0**


## tab:cohort  →  gerada `tab:cohort`
_Esperado_: Tabela 1 inteira regenerada da coorte real (linhas por site, GU→UM_2, USM 0→23 TD, FD-total 0.078→0.082). Errata §B/D.

- `caltech` col2: publicado **19.0** → gerado **18.0**  [ESPERADA]
- `caltech` col3: publicado **38.0** → gerado **37.0**  [ESPERADA]
- `caltech` col4: publicado **0.091** → gerado **0.07**  [ESPERADA]
- linha `cmudagger` só na GERADA (nova/renomeada)
- linha `cmudaggerddagger` só na PUBLICADA (removida/renomeada)
- linha `gu` só na GERADA (nova/renomeada)
- `kki` col1: publicado **20.0** → gerado **12.0**  [ESPERADA]
- `kki` col2: publicado **28.0** → gerado **27.0**  [ESPERADA]
- `kki` col3: publicado **48.0** → gerado **39.0**  [ESPERADA]
- `kki` col4: publicado **0.059** → gerado **0.101**  [ESPERADA]
- `leuven` col2: publicado **34.0** → gerado **15.0**  [ESPERADA]
- `leuven` col3: publicado **48.0** → gerado **29.0**  [ESPERADA]
- `leuven` col4: publicado **0.062** → gerado **0.079**  [ESPERADA]
- `maxmun` col1: publicado **14.0** → gerado **18.0**  [ESPERADA]
- `maxmun` col2: publicado **33.0** → gerado **24.0**  [ESPERADA]
- `maxmun` col3: publicado **47.0** → gerado **42.0**  [ESPERADA]
- `maxmun` col4: publicado **0.066** → gerado **0.079**  [ESPERADA]
- `nyu` col4: publicado **0.071** → gerado **0.064**  [ESPERADA]
- `ohsu` col1: publicado **13.0** → gerado **12.0**  [ESPERADA]
- `ohsu` col2: publicado **15.0** → gerado **11.0**  [ESPERADA]
- `ohsu` col3: publicado **28.0** → gerado **23.0**  [ESPERADA]
- `ohsu` col4: publicado **0.083** → gerado **0.076**  [ESPERADA]
- `olin` col1: publicado **16.0** → gerado **14.0**  [ESPERADA]
- `olin` col2: publicado **13.0** → gerado **11.0**  [ESPERADA]
- `olin` col3: publicado **29.0** → gerado **25.0**  [ESPERADA]
- `olin` col4: publicado **0.101** → gerado **0.109**  [ESPERADA]
- `pitt` col1: publicado **27.0** → gerado **22.0**  [ESPERADA]
- `pitt` col2: publicado **27.0** → gerado **23.0**  [ESPERADA]
- `pitt` col3: publicado **54.0** → gerado **45.0**  [ESPERADA]
- `pitt` col4: publicado **0.088** → gerado **0.112**  [ESPERADA]
- `sbl` col1: publicado **15.0** → gerado **14.0**  [ESPERADA]
- `sbl` col2: publicado **15.0** → gerado **12.0**  [ESPERADA]
- `sbl` col3: publicado **30.0** → gerado **26.0**  [ESPERADA]
- `sbl` col4: publicado **0.069** → gerado **0.139**  [ESPERADA]
- `sdsu` col1: publicado **14.0** → gerado **12.0**  [ESPERADA]
- `sdsu` col2: publicado **22.0** → gerado **21.0**  [ESPERADA]
- `sdsu` col3: publicado **36.0** → gerado **33.0**  [ESPERADA]
- `sdsu` col4: publicado **0.075** → gerado **0.063**  [ESPERADA]
- `stanford` col1: publicado **20.0** → gerado **17.0**  [ESPERADA]
- `stanford` col2: publicado **20.0** → gerado **19.0**  [ESPERADA]
- `stanford` col3: publicado **40.0** → gerado **36.0**  [ESPERADA]
- `stanford` col4: publicado **0.084** → gerado **0.088**  [ESPERADA]
- `textbftotal` col4: publicado **0.078** → gerado **0.082**  [ESPERADA]
- `trinity` col1: publicado **19.0** → gerado **21.0**  [ESPERADA]
- `trinity` col2: publicado **25.0** → gerado **23.0**  [ESPERADA]
- `trinity` col4: publicado **0.058** → gerado **0.083**  [ESPERADA]
- `ucla` col2: publicado **33.0** → gerado **27.0**  [ESPERADA]
- `ucla` col3: publicado **61.0** → gerado **55.0**  [ESPERADA]
- `ucla` col4: publicado **0.079** → gerado **0.073**  [ESPERADA]
- `ucladagger` col1: publicado **2.0** → gerado **8.0**  [ESPERADA]
- `ucladagger` col2: publicado **16.0** → gerado **12.0**  [ESPERADA]
- `ucladagger` col3: publicado **18.0** → gerado **20.0**  [ESPERADA]
- `ucladagger` col4: publicado **0.071** → gerado **0.094**  [ESPERADA]
- `um` col1: publicado **53.0** → gerado **12.0**  [ESPERADA]
- `um` col2: publicado **43.0** → gerado **19.0**  [ESPERADA]
- `um` col3: publicado **96.0** → gerado **31.0**  [ESPERADA]
- `um` col4: publicado **0.082** → gerado **0.065**  [ESPERADA]
- `usm` col1: publicado **43.0** → gerado **38.0**  [ESPERADA]
- `usm` col2: publicado **0.0** → gerado **23.0**  [ESPERADA]
- `usm` col3: publicado **43.0** → gerado **61.0**  [ESPERADA]
- `usm` col4: publicado **0.096** → gerado **0.097**  [ESPERADA]
- `yale` col1: publicado **28.0** → gerado **22.0**  [ESPERADA]
- `yale` col2: publicado **28.0** → gerado **26.0**  [ESPERADA]
- `yale` col3: publicado **56.0** → gerado **48.0**  [ESPERADA]
- `yale` col4: publicado **0.077** → gerado **0.086**  [ESPERADA]

## tab:primary  →  gerada `tab:primary`
_Esperado_: Tabela 2: Z do DMN −0.88→−0.92 (baseline). p/q de pares no piso podem variar por ruído de permutação (re-execução) e por arredondamento central. Errata §C.

- `defaultmodedefaultmode` col1: publicado **-0.88** → gerado **-0.92**  [ESPERADA]
- `saliencecentralexecutive` col4: publicado **0.014** → gerado **0.016**  [ESPERADA]
- `saliencesalience` col4: publicado **0.026** → gerado **0.027**  [ESPERADA]

## tab:motion→fdcorr  →  gerada `tab:fdcorr`
_Esperado_: Tabela 3: 4 de 7 células corrigidas (Subcort×Subcort, Subcort×CEN, Sal×Sal, Sal×CEN +0.117). Errata §A/B.

- `saliencecentralexecutive` col1: publicado **-0.019** → gerado **0.117**  [ESPERADA]
- `saliencesalience` col1: publicado **-0.044** → gerado **-0.0**  [ESPERADA]
- `subcortical/cerebellarcent` col1: publicado **-0.028** → gerado **-0.026**  [ESPERADA]
- `subcortical/cerebellarsubc` col1: publicado **-0.031** → gerado **-0.013**  [ESPERADA]

## tab:gnn_summary  →  gerada `tab:gnn_summary`
_Esperado_: Tabela 4: valores conferiam; mudanças só de precisão/formatação central.

- `agreementwithlinearrtextli` col2: publicado **0.23** → gerado **0.227**  [ESPERADA]