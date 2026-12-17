# T4 — Suspeitos prioritários S1–S7 (recomputados na coorte canônica)

Coorte canônica: `load_roiseries` + QC (mean FD < 0,2 mm, ≥16 frames) → **884** (408 ASD, 476 TD),
20 sites, Stouffer **K=19**. Recomputações por `build_numbers_registry.py`
(`sigma/outputs/audit/thesis_numbers.json`).

---

## S1 — Tabela 3 vs Figura 6 (PRIORIDADE MÁXIMA) — **Tabela 3 ERRADA, Figura 6 CERTA**

r(FD, conectividade média do par) recomputado na coorte de 884:

| Par | Tabela 3 | Figura 6 | **Recomputado** | Veredito |
|---|---|---|---|---|
| Somatomotor–Somatomotor | +0,012 | +0,012 | **+0,012** | ok |
| Subcort/Cereb–Somatomotor | +0,010 | +0,010 | **+0,010** | ok |
| Subcort/Cereb–Subcort/Cereb | −0,031 | −0,013 | **−0,013** | **Tab 3 errada** |
| Subcort/Cereb–Central-Executive | −0,028 | −0,026 | **−0,026** | **Tab 3 errada** |
| Salience–Salience | −0,044 | 0,000 | **−0,000** | **Tab 3 errada** |
| Default-Mode–Default-Mode | −0,053 | −0,053 | **−0,053** | ok |
| Salience–Central-Executive | **−0,019** | **+0,117** | **+0,117** | **Tab 3 errada** |

**Veredito:** a **Figura 6 está correta** (bate com o recompute); a **Tabela 3 está errada em 4 de 7
células**. O par Salience–CEN tem r=**+0,117** (não −0,019) — uma ordem de grandeza acima dos demais.
**A afirmação do texto precisa ser QUALIFICADA:** "correlações próximas de zero para os efeitos mais
fortes" sobrevive (os 4 mais fortes têm |r|≤0,026), mas o par mais fraco (Salience–CEN) tem
correlação não-desprezível com movimento (+0,117). A legenda da Figura 6 já reconhece isso; o corpo
de texto (§4.3.3, §5.5) e a Tabela 3 não. A conclusão "evidência convergente de que o movimento não
explica a assinatura" deve ser reescrita com a ressalva do Salience–CEN.

## S2 — Z do Default-Mode — **MISMATCH (Tabela 2 usa o valor errado)**

DMN–DMN: baseline Z=**−0,919**, motion-rm Z=−0,876. A Tabela 2 mostra **−0,88** (= valor motion-rm),
mas os outros 6 pares da Tabela 2 usam o Z **baseline**. **Veredito:** inconsistência interna; para
casar a coluna (Z baseline dos demais), DMN–DMN deve ser **−0,92**. A afirmação sobrevive
(direção e significância inalteradas), mas o número está errado.

## S3 — K=20 vs K=19 — **texto errado, Z corretos**

O código (`_stouffer_Z`) exclui sites com <3 por grupo → **CMU sai → K=19**. Como
$Z=\sum t_k/\sqrt{K}$, o K entra no valor. Os Z publicados **já correspondem a K=19** (foram gerados
pelo código). **Veredito:** os Z estão certos; o texto "K=20" (§4.2.1) está **errado** → 19.

## S4 — Marcações † da Figura 2 — **Figura embutida está DESATUALIZADA**

Na coorte real, apenas **2 sites** têm n<10 por grupo: UCLA_2 (min 8) e CMU (min 2). USM tem 23 TD
(min 23) — **não** deve ser marcado. A figura `fig_A` atual (fonte) marca corretamente 2. Porém a
**figura embutida no TCC difere da fonte atual** (md5 diferente) e foi gerada da coorte antiga (onde
USM tinha 0 TD → USM entrava como pequeno), marcando **3**. **Veredito:** §4.3.2 ("dois") está certo;
a **Figura 2 embutida precisa ser regerada** da coorte corrigida (a fonte `fig_A_cohort_per_site.pdf`
já está correta).

## S5 — Descritivos da §4.1 — **stats de FD certos; dois números errados**

Recomputado: FD_ASD=**0,089**, FD_TD=**0,076**, ΔFD=**0,013**, Welch t=**4,49**, p=**8×10⁻⁶** —
**todos batem** com o texto. Erros: (a) FD médio da coorte (Tabela 1, total) = **0,082**, não 0,078;
(b) "minimum per-group n ranges from 2 (CMU, **UCLA_2**)" — UCLA_2 tem min 8, então é só "2 (CMU)".
Mediana do min-por-grupo = 15,5 (texto "15", ok). **Veredito:** sobrevive; corrigir 0,078→0,082 e
remover UCLA_2 do "2".

## S6 — Estabilidade split-half — **os dois números existem e são distintos**

Artefato `confirm_structure_*.json`: r fixo (10/10)=**0,6717**; bootstrap mediana=**0,6897**,
IC95%=**[−0,0185, 0,9206]** (2000 partições). O texto usa r=0,67 (partição fixa, §4.4.4) e
0,69 [−0,02, 0,92] (bootstrap, Tabela 4) — **cada um no lugar certo**. **Veredito:** sobrevive; são
quantidades diferentes (estimativa pontual vs mediana do bootstrap), usadas corretamente. Atenção só
para não trocar "0,67" por "0,69" ao reescrever.

## S7 — Nomenclatura Yeo — **cosmético, precisa de nota**

Pipeline rotula `VentralAttn(Sal)` e `Control(CEN)`; o texto escreve "Salience" e
"Central-Executive". Não é erro numérico. **Veredito:** sobrevive; adicionar uma nota de mapeamento
(Salience ≡ Ventral Attention; Central-Executive ≡ Control) na primeira menção.
