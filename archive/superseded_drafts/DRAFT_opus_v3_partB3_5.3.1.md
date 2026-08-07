## 5.3.1 The 1.2B tier and the anneal-direction asymmetry

The 1.2B tier carries the widest arm matrix in the study and is where both ablations live. Beyond `Dense` and `Mixed` it contains `Fixed`, `Fixed50`, `Resampled`, `Resampled50`, `Resampled65`, `MoBA`, `MoBA-m`, `Pool10`, `R→D`, and — critically — **`D→M10` and `D→M20`, the reverse anneal**: dense for the majority of training, then a terminal *sparse* phase. The reverse anneal is the control the 3B campaign lacked, and it is what converts the anneal story from an assertion into a testable asymmetry. **Every 1.2B arm is n = 1 training seed except Mixed (n = 2); all statements here are descriptive.** Train-8k and train-30k models are kept in separate tables throughout (§5.3.4, §5.2.8), and for train-30k models a 30k evaluation is in span and says nothing about extrapolation.

**The statistic.** For each annealed arm we report the recovery fraction

$$\rho = \frac{\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{arm}}}{\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{Mixed}}}$$

so that $\rho = 1$ means the arm captured the entire Dense→Mixed robustness gap and $\rho = 0$ means it captured none of it.

**We exclude budget = 120 and budget = dense from every recovery-fraction statistic**, and the reason is arithmetic rather than presentational: at those loose settings the denominator $\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{Mixed}}$ collapses toward zero or reverses sign, so $\rho$ becomes unbounded or inverted and carries no information about recovery. Ratios with a vanishing denominator are excluded on sight, in both directions.

**The result.** Over the interpretable budgets, the M→D arms recover **0.87–0.94** of the Dense→Mixed gap in **7 of 9 budgets**, sitting essentially on top of Mixed at eval 8k and 16k. The reverse anneal D→M recovers only **0.03–0.61**, and does not reach the M→D level at any budget.

**The asymmetry is the finding.** Twenty per cent of the opposite regime at the *end* of training costs an M→D model roughly **5–10%** of its robustness, but buys a D→M model only **40–60%** of what it lacks. Robustness therefore tracks the **majority of training, not the final phase**, and the map from training schedule to deployment robustness is asymmetric in a way no "last phase wins" account predicts.

**This narrows the 3B claim substantially, and we adopt the narrower version.** The terminal dense anneal is destructive **specifically and only at far-out-of-span full-attention deployment** — the regime of the FineWeb far-tail bin in §5.2.4. At in-span budgets, and at sparsified deployment generally, the anneal costs very little. "A terminal dense anneal throws away sparse-training robustness" is too strong and is retracted.

**No dose-response is claimed.** M→D10 versus M→D20 flips sign between 365M and 1.2B; anneal length between 10% and 20% has no consistent effect in our data.
