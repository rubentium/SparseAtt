# Review

## 1. Summary

The paper studies whether exposure to randomly sparse attention during training changes the relationship between inference-time attention budget and language-model quality. Its strongest evidence is a 365M-parameter comparison with five Dense and five Mixed training runs. At 8k, Mixed is worse under full attention but better at the tightest budgets across three corpora; related behavior appears at extrapolated lengths. The paper also reports single- or two-seed results at 1.2B and 3B, throughput measurements, annealing and fixed-mask controls, retrieval evaluations, and an exact whole-run permutation test aggregating endpoint interactions across three corpora and four lengths.

The defensible result is a descriptive treatment-specific crossover at 365M. The paper does not establish that sparsity, rather than stochastic attention corruption or another consequence of the training intervention, is the causal mechanism.

## 2. Overall score: 4/10 — borderline reject

There is a real and potentially useful empirical finding here, and the paper is unusually candid about negative results, weak replication, prior analysis errors, and the missing control. However, the headline inferential framing is not acceptable as confirmatory evidence. The “single global test” was evidently formulated after extensive examination of related outcomes and after an earlier per-cell analysis; neither the global estimand nor its aggregation appears prospectively fixed. Thus the reported exact p-value is exact conditional on a selected statistic, not calibrated for the research process that produced it. Moreover, the central sparsity-specific attribution is left unresolved by the acknowledged missing non-sparse corruption control. A preregistered replicated control experiment could substantially change my assessment.

## 3. Confidence: 5/5

The paper gives enough methodological and numerical detail to assess its main claims, including unusually explicit disclosure of analysis evolution and limitations.

## 4. Strengths

1. **The crossover question is useful and better posed than a single-budget comparison.** Sections 1, 5.1, and 6.1 correctly emphasize that deployment quality is a curve and that arm rankings can reverse with budget.
2. **The cleanest experiment has genuine training replication.** The 365M study uses five independently trained runs per arm and evaluates the same checkpoints at 8k and 16k (Sections 3.4, 4.1, and 5.1). The endpoint contrast avoids selecting an argmin.
3. **The paper distinguishes descriptive from replicated evidence.** Sections 3.4, 5.4, 5.7–5.10, and 7 repeatedly identify n=1 and n=2 evidence rather than laundering it into confirmatory evidence.
4. **Negative and scope-limiting results are reported prominently.** FineWeb reverses at 3× length; 30k minima are boundary minima; M→D20 fails badly in some settings; retrieval has null tasks; full-budget behavior changes with scale (Sections 5.2, 5.4, 5.6, and 5.9).
5. **The matched-budget throughput result is practically informative.** Section 5.5 establishes that training arm changes quality without materially changing inference throughput at fixed architecture, context, and budget, while also making clear that the 8k speedup ceiling is modest.
6. **The limitations section is unusually honest.** Section 7 explicitly identifies the missing non-sparse corruption control, narrow training-seed replication, selected minima, pathological extrapolation baseline, and provenance problems. These disclosures increase confidence in the reported observations, even though some limitations undermine the headline interpretation.

## 5. Weaknesses, ordered by severity

### 1. **Fatal to the claimed confirmatory inference: the global test is post-selection**

Section 3.4 says the paper now uses a global test that “replaces v7’s per-cell Bonferroni argument.” This is direct evidence that the inferential unit and multiplicity strategy changed after seeing results. The paper also examined many budgets, lengths, corpora, selectors, arm-relative ratios, minima, retrieval metrics, and scale comparisons before declaring one average endpoint interaction to be the single scientific test. Hardcoding endpoints prevents within-ladder argmin selection, but it does not address selection of the endpoints, included lengths, corpora, operator family, equal-weight aggregation, or global estimand.

**Fix:** preregister the global estimand, included corpora/lengths, weighting, exclusion rules, and test before collecting a fresh set of independently trained runs, then report that replication as the confirmatory test. The current p-value should be labeled exploratory.

### 2. **Fatal to a sparsity-specific causal claim; major for the paper overall: the key control is missing**

As Section 7 acknowledges, Dense versus Mixed changes both attention density and stochastic corruption. Generic regularization, attention dropout, altered optimization noise, or reduced opportunity to rely on particular edges could produce the same crossover, variance reduction, and Resampled-over-Fixed ordering. Fixed versus Resampled cannot distinguish these accounts because both treatments remain sparse and have one seed.

**Fix:** run the proposed five-seed dense attention/key-dropout control, ideally matching both corruption rate and optimization/validation-loss effects, and include it in the same preregistered endpoint test. Until then, title and claims should refer to the specific Mixed training intervention, not a sparsity-specific mechanism.

### 3. **Major: “exact permutation test” is insufficiently justified as exact randomization inference**

Enumerating all 252 labels is computationally exact, but inferential exactness additionally requires a valid random assignment mechanism or exchangeability of whole-run summaries under the null. The paper states that runs are independent, but does not explain arm assignment, whether common seed numbers induce shared initialization/data-order randomness, or why heteroskedastic arm distributions remain exchangeable. A difference in variance alone can compromise an unstudentized permutation test’s interpretation outside a sharp randomization null.

**Fix:** specify the treatment-assignment protocol and seed coupling precisely. If arm labels were randomized over runs, state the randomization scheme. Otherwise justify exchangeability, provide a studentized/randomization-robust analysis, and show paired sensitivity if common random numbers were meaningfully shared.

### 4. **Major: the global estimand is arbitrary and masks substantial heterogeneity**

The mean over 12 equally weighted corpus-by-length cells has no deployment-population interpretation. Lengths and corpora are weighted equally despite being correlated repeated evaluations of the same ten models, and FineWeb reverses at 3×. A significant average interaction does not establish a universal crossover, a monotone dose response, or reliable benefit in any specified deployment distribution.

**Fix:** define the target population and weighting before data collection, report a confidence interval for the aggregate effect, and make the primary claim explicitly about that estimand. A hierarchical model or prespecified multivariate test could quantify heterogeneity rather than average it away.

### 5. **Major: larger-scale and retrieval claims lack training-run replication**

The 3B evidence, retrieval results, and most mechanism controls have one training run per arm (Sections 3.3, 5.4, 5.8, and 5.9). Counting wins over budgets, corpora, selectors, examples, or needle depths does not replace replication at the treatment-assignment unit. Statements such as cross-scale recurrence and retrieval dissociation are therefore fragile.

**Fix:** replicate at least the key 3B full/tight endpoint and retrieval comparisons across training seeds. Until then, present them only as case studies without win-count rhetoric suggesting independent replication.

### 6. **Major: uncertainty is too narrow**

The primary test treats training runs as the sole random unit and fixed evaluation windows as exhaustive. Section 7 admits that window-resampling uncertainty is not propagated, while Section 5.3 reports sensitivity larger than the in-span basin effects. No confidence interval is given for mean \(C\), and corpus generalization rests on only three datasets.

**Fix:** use nested resampling or a hierarchical analysis over training runs and evaluation windows/documents, and report effect-size intervals. Distinguish inference over training randomness from inference over text samples and deployment domains.

### 7. **Minor: multiplicity discussion is rhetorically misleading**

The claim that adding confirmatory cells would mechanically turn “pass” into “fail” under Bonferroni diagnoses an ill-chosen expanding family, not a general defect of per-cell correction. A confirmatory family should be fixed in advance. Recasting the work as one test after seeing the family grow does not erase multiplicity or researcher degrees of freedom.

**Fix:** remove the “confirmatory data turns pass into fail” argument and describe both the per-cell and global analyses as exploratory unless prospectively specified.

### 8. **Minor: several practical quantities are overinterpreted**

The “3–6× cheaper in perplexity” ratio in Section 5.5 is unstable when both numerator and denominator are small and has no uncertainty. The “6.3× margin” for the p-value similarly sounds stronger than warranted by a floor-limited test with ten runs.

**Fix:** emphasize absolute perplexity and throughput changes with uncertainty; remove these ratio-based rhetorical summaries.

## 6. Soundness of the statistics

The whole-run permutation is the correct level at which to preserve dependence among repeated corpus/length evaluations. If the global statistic and experiment had been prospectively specified and whole-run labels were exchangeable, \(2/252=0.00794\) would be a valid two-sided permutation p-value for the chosen aggregate sharp-null test. It means that only the observed allocation and its reverse are at least as extreme among the 252 allocations. It does **not** mean a 0.794% probability that the null is true, a 99.2% probability of replication, or precise estimation of the effect.

The paper mostly avoids those direct misinterpretations, but “certifies perfect arm separation” and “6.3× margin” overstate what is learned. Perfect ordering of the ten run-level aggregate slopes may explain the floor, but it does not certify separation in every corpus/length cell or generalize beyond these runs.

The decisive problem is selection. The manuscript documents a previous per-cell testing framework, subsequent expansion of evaluated lengths, extensive budget-wise inspection, and a later global reframing. Therefore the nominal p-value does not account for the set of plausible analyses that could have become primary. Inclusion of the weakening 3× cells is commendable but does not cure earlier selection of the question and statistic.

Multiplicity remains inadequately handled at the study level. Calling budget marginals “descriptive” is appropriate, but the paper still uses their signs, minima, win counts, selector aggregates, dose-response shape, retrieval metrics, and cross-scale comparisons to construct the narrative. These are exploratory findings and should be presented as such. The exact-test floor is a limitation of n=5, not a reason to replace a family of claims with a post hoc omnibus claim.

Finally, no effect-size interval accompanies mean \(C\), and evaluation-sample uncertainty is omitted. Statistical significance of the selected aggregate is not sufficient evidence for the breadth or practical stability of the claimed phenomenon.

## 7. Identification / causal attribution

The experiment can plausibly identify the effect of the **entire Mixed training recipe** relative to Dense at 365M, assuming all other training choices were held fixed. It does not isolate sparse attention as the active ingredient. Dense attention dropout, key dropout, stochastic edge corruption, altered gradient noise, effective regularization, or optimization differences could predict the same budget crossover. Resampled beating Fixed is also predicted by a generic corruption-diversity account.

Other limitations constrain generalization rather than internal identification: architecture family is fixed, training data are FineWeb-only, sparse masks come from a particular distribution, and the 3B comparison is single-seed. The 30k results additionally compare arms against a pathological full-attention extrapolation regime, so they identify rescue relative to that failure mode, not a generally efficient sparse operating point.

The paper acknowledges most of this correctly, but the title and several contribution statements remain more causal and sparsity-specific than the evidence permits.

## 8. Questions for the authors

1. When, relative to observing the 8k/16k and 12k/24k results, was the 12-cell global statistic specified?
2. What other global summaries, endpoint choices, corpus sets, length sets, transformations, or weighting schemes were examined?
3. Were training-arm assignments randomized? What exactly is shared when Dense and Mixed runs use the same seed number?
4. Can you show the ten per-run aggregate slope values that yield the permutation floor?
5. How sensitive is the global result to leave-one-corpus-out and leave-one-length-out analyses?
6. Why is equal weighting over corpora and lengths the scientifically relevant estimand?
7. What confidence interval do you obtain for mean \(C\) when both run and evaluation-window uncertainty are propagated?
8. Does a dense attention-dropout control reproduce the crossover when matched by corruption rate, wall-clock/FLOPs, or validation-loss deficit?
9. Which claims would the authors retain if all n=1 and n=2 training comparisons were removed?
10. Are the raw data and analysis code available at submission time, given the provenance and prior compilation issues described in Section 7?

## 9. What single change would most increase my score?

Run a **preregistered five-seed replication including Dense, Mixed, and a compute- and corruption-matched dense attention/key-dropout control**, with the 12-cell global estimand and analysis fixed before training. This would simultaneously address the two largest problems: post-selection inference and sparsity-specific causal identification.
