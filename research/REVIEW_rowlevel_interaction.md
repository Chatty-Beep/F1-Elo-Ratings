**DO NOT BUILD the proposed row-level interaction test.** It relocates the driver-season confound; it does not resolve it. Repeated observations can identify persistent departures from a restricted mean model, but cannot attribute those departures to driver × team-season compatibility when driver-season effects are also allowed.

This verdict concerns the proposed identification and confirmation rescue. It does not say that all random-effects models are useless, or that persistent deviations cannot be estimated under explicit restrictions.

Review date: 2026-09-23. I inspected scripts 124 and 129 and the pre-registration. I accept the supplied topology, leverage, and power calculations as inputs. I ran no analysis on the rebuilding data and wrote no implementation.

The decisive facts from the actual estimators are:

- [Script 124](/C:/chaitanya/F1-Quant-signal/scripts/124_kss_leave_out_decomposition.py:93) fits driver, team-season, and event fixed effects. Its quadratic forms cover driver variance, car variance, their covariance, and globally centered driver variance. It contains no interaction-variance estimator.
- [Its leave-out routine](/C:/chaitanya/F1-Quant-signal/scripts/124_kss_leave_out_decomposition.py:172) corrects quadratic forms in coefficients of that specified design. The reported maximum leverage and n/p apply to that design.
- [Script 129](/C:/chaitanya/F1-Quant-signal/scripts/129_cycle_closure_test.py:531) already uses the full pair-season lack-of-fit statistic as primary: 68 historical directions, partitioned into 46 repeated-pair heterogeneity directions and 22 pooled-pair closure directions. It does not discard everything except T22.
- [Its interaction simulation](/C:/chaitanya/F1-Quant-signal/scripts/129_cycle_closure_test.py:473) already draws driver × team-season effects and differences them between teammates. The proposal is therefore not introducing an alternative absent from the existing power study.
- Script 124's observations are individual-driver fractional gaps to pole; script 129's approximately 1,676 observations are teammate pair-event gaps in seconds. Their observation counts and leverage diagnostics are not interchangeable.

Write the proposed row-level model as

\[
y_{dse}=\gamma_e+\alpha_d+\psi_{c(d,s),s}
       +u_{ds}+h_{d,c(d,s),s}+v_{c(d,s),s,e}
       +\varepsilon_{dse}.
\]

Here u is driver-season form, h is persistent driver × team-season compatibility, v is within-season car development or a shared team-event shock, and epsilon is transient individual noise. A simple random-effects interpretation defines

\[
E[h\mid\text{design}]=0,\qquad
\operatorname{Cov}(h\mid\text{design})=\sigma_I^2 I.
\]

That definition includes substantive assumptions: independent, exchangeable cell effects, zero conditional mean given assignments, and a specified relationship to the other random effects. It is not a model-free variance of intrinsic compatibility across unobserved driver–car combinations.

For a driver who stays with one team during a season, the indicator for (driver, season) is exactly the indicator for (driver, team, season). If Z_D and Z_I are the corresponding incidence matrices, then on the no-switch design

\[
Z_D=Z_I
\]

up to column ordering.

With unrestricted fixed effects, replacing u_ds by u_ds+a_ds and h_dcs by h_dcs-a_ds leaves every observation unchanged. With independent Gaussian random effects,

\[
\Sigma
=(\sigma_D^2+\sigma_I^2)ZZ^\top+R.
\]

Only the sum is identified. Indeed, every distribution under an alternative with sigma_I^2>0 can be reproduced under sigma_I^2=0 by increasing sigma_D^2. No uniformly valid test can distinguish those observationally identical cases, regardless of the number of repeated events.

Rare within-season switches break some column equalities, but do not turn all stayers into crossover observations. Separation then depends on those switches and the covariance assumptions used to extrapolate from them. Sequential switches additionally require restrictions on time-varying form, car development, and selection. I have not assumed that their number or arrangement supplies adequate identification.

The three competing explanations require different treatment:

| Competitor | What repeated observations can separate | Restriction needed |
|---|---|---|
| Driver-season form | Nothing from an iid team-season compatibility effect on no-switch rows | Exclude form, fix its variance externally, or impose a distinguishable temporal covariance model |
| Team-dependent heteroskedastic noise | Persistent covariance across events versus event-specific variance | Noise must be independent across events, or have a sufficiently restricted serial covariance |
| Within-season car changes | Shared car changes versus driver-specific changes | Shared changes can be eliminated by matched same-event teammate differences; driver-specific upgrades or responses require further assumptions |

For example, under independent transient noise, covariance between two different events in the same driver-car-season cell identifies persistence. It identifies sigma_D^2+sigma_I^2, not the two pieces separately. Allow unrestricted within-cell serial covariance and even that persistence can be absorbed into the noise model.

A shared car-event term cancels from

\[
g_{abse}
=(\alpha_a-\alpha_b)+(u_{as}-u_{bs})
 +(h_{acs}-h_{bcs})
 +(\varepsilon_{ase}-\varepsilon_{bse}).
\]

This is a genuine advantage of the existing same-event gap design. A driver-specific upgrade, setup trajectory, or response does not cancel; its classification as compatibility, form, or noise needs an explicit definition.

There are ways to buy identification, but none is supplied merely by using rows:

- Assume driver-season form is absent after prespecified covariates, and restrict transient dependence. The resulting variance is identifiable under that model, but calling it compatibility relies directly on the disputed exclusion.
- Specify distinct covariance kernels, such as a prespecified smooth driver process plus independent cell effects. Separation is possible only if the residualized kernels are linearly independent. Adding an unrestricted iid driver-season innovation recreates the alias. Kernel choice is substantive identification, not harmless regularization.
- Obtain informative crossover comparisons with defensible temporal controls, or external driver-form measurements. This dataset's rare switches could support a narrow estimand if demonstrated separately; they do not establish a grid-wide interaction variance.

The algebraic minimum is a nonzero interaction covariance direction that cannot be reproduced by nuisance covariance directions after removing fixed effects. If K_I is the residualized interaction kernel and K_j are nuisance kernels, one needs

\[
K_I\notin\operatorname{span}\{K_j\},
\]

with enough information in the remaining direction to estimate it. Equal driver-season and interaction kernels fail this condition exactly.

The null must therefore be stated before choosing a reference distribution.

If driver-season heterogeneity remains unrestricted, H0: sigma_I^2=0 is not separately testable on the aliased design. There is no useful boundary reference distribution that repairs this. In the identical-kernel case, the likelihoods under null and alternative have the same attainable covariance models.

If restrictions genuinely identify a single extra nonnegative variance component, the familiar likelihood-ratio limit is

\[
\tfrac12\chi_0^2+\tfrac12\chi_1^2,
\]

but only under the relevant regularity and increasing-information conditions, with otherwise regular identifiable nuisance parameters. It is not an automatic finite-sample law for this network. [Self and Liang](https://doi.org/10.1080/01621459.1987.10478472)

For linear mixed models, finite-sample likelihood-ratio distributions can depend on design eigenvalues, and the usual mixture approximation can be poor. A specified Gaussian model allows spectral simulation of an appropriate restricted likelihood-ratio statistic; a more elaborate identifiable covariance model requires null-imposed simulation or bootstrap that preserves its dependence and repeats nuisance fitting. [Crainiceanu and Ruppert](https://people.orie.cornell.edu/davidr/papers/asymptoticpaper2.pdf)

A score formulation makes both the reference and the information limit explicit. Whiten by a known null covariance R_0 and remove the fixed-effect columns X. Let N have orthonormal columns perpendicular to R_0^{-1/2}X, and define

\[
z=N^\top R_0^{-1/2}y,\qquad
K=N^\top R_0^{-1/2}Z_I Z_I^\top R_0^{-1/2}N.
\]

Under the Gaussian null, z is standard normal. Thus

\[
Q=z^\top Kz
\ \overset{H_0}{\sim}\
\sum_j\lambda_j\chi_{1,j}^2,
\qquad
U=\tfrac12(Q-\operatorname{tr}K)
\]

is the variance-component score, where lambda_j are K's eigenvalues. This weighted chi-square statement is exact conditional on the specified known covariance; it is not the likelihood-ratio mixture above. Estimated nuisance covariances require additional calibration. If the interaction kernel duplicates a freely varying nuisance kernel, its efficient score after nuisance adjustment has zero information.

Script 124 does not provide an unbiased estimator of this newly proposed sigma_I^2.

KSS targets an estimable quadratic form beta' A beta under its specified mean and error assumptions. Its independent-cluster extension also requires the target to remain estimable when the relevant cluster is deleted. [Kline, Saggio and Sølvsten](https://eml.berkeley.edu/~pkline/papers/KSS2020.pdf)

Three distinctions matter:

- Leaving the additive design unchanged does not create an interaction parameter. Persistent omitted effects can enter both the fitted effects and the error structure; observation-level correction need not remain unbiased.
- Augmenting with identifiable cell-mean contrasts could yield a noise-corrected measure of departure from the restricted additive mean. It would measure projected form-plus-compatibility discrepancies unless those sources were separately identified. A finite-sample quadratic form in realized effects is also not automatically a superpopulation variance parameter.
- Treating whole cells as arbitrary dependent-noise clusters while estimating unrestricted cell means creates a new leave-out failure. In a model spanning all cell indicators, the fitted-space projection reproduces each cell indicator exactly. The corresponding whole-cell leverage block has eigenvalue one; deleting the entire cell removes its mean. The original maximum row leverage of 0.53 does not prevent this.

Conditional on persistent cell effects as fixed coefficients, leave-one-event-out estimation can still be valid if the remaining transient errors satisfy the required independence assumptions and the target remains estimable. But that estimates cell discrepancies. It does not separate their causes.

The power claim fails at the level of sufficient statistics.

On the teammate-gap scale, let Z repeat each of K pair-season means across its observed events, and A be the K-by-V oriented driver incidence matrix. Consider the favorable model

\[
y=Z(A\theta+b)+\varepsilon,
\]

where b is a persistent pair-season deviation and epsilon has known covariance R. Gaussian inference about theta and b depends on the rows through

\[
\widehat g
=(Z^\top R^{-1}Z)^{-1}Z^\top R^{-1}y,
\qquad
\operatorname{Var}(\widehat g)
=(Z^\top R^{-1}Z)^{-1}.
\]

The remaining within-edge contrasts have no theta or b signal. With iid equal-variance errors within an edge, these sufficient statistics are exactly its mean and its measurement variance.

Thus compression to an appropriately weighted edge mean does not discard thousands of independent observations about a constant interaction. It retains their contribution through precision. With unknown covariance, within-edge observations also estimate noise; script 129 already uses them for variance moderation, serial diagnostics, and bootstrap construction. A richer row model might improve those nuisance estimates or weighting, but cannot turn them into new crossover contrasts.

Since Z has full column rank,

\[
\operatorname{rank}[ZA,Z]-\operatorname{rank}(ZA)
=K-\operatorname{rank}(A)
=K-V+C.
\]

Using the supplied designs, that is 68 historically and 70 after extension. These are the full lack-of-fit directions already represented by script 129's primary statistic. Restricting attention to pooled distinct-pair closure gives P-V+C: 22 historically and 23 after extension.

A cell-level interaction induces correlations among pair-season deviations sharing a driver-car cell. Modeling that covariance may change optimal weighting and power. It still occupies a subspace of these pair-season directions; it cannot manufacture row-count degrees of freedom.

The general raw-row counterpart is

\[
r_I=\operatorname{rank}(M_X Z_I)
=\operatorname{rank}[X,Z_I]-\operatorname{rank}(X).
\]

For M observed driver-car-season cells, the driver and car-season columns already lie in the cell-indicator span. Consequently,

\[
r_I\le M-\operatorname{rank}[D,C_{\rm car}],
\]

with event effects potentially removing further directions. This is a cell-graph constraint, not an n-minus-p count of interaction observations. Raw rows with different eligibility or additional comparisons can change the design, but any extra information must be attributed to those comparisons and assumptions, not to repetition itself.

An explicit moment-matched effective-df measure for the nonzero positive kernel above is

\[
\nu_{\rm eff}
=\frac{(\operatorname{tr}K)^2}{\operatorname{tr}(K^2)}
\le\operatorname{rank}K.
\]

It can be substantially below the rank when a few directions dominate. More repeated events can increase the eigenvalues relative to noise, improving power without increasing rank. Additional covariance nuisance parameters reduce usable information; the displayed expression is not a license to ignore them.

Allow unrestricted driver-season means and, on the no-switch part, Z_I lies in the nuisance mean space. Those interaction directions disappear altogether. Consistently, the pre-registration reports that the fresh 2026 teammate graph is a forest: free driver-season effects can fit every edge mean, leaving no contemporaneous cycle restriction to distinguish compatibility.

The distinctions are therefore:

| Target | Relevant information |
|---|---|
| Transient noise properties | Many within-cell repetitions |
| Persistent departures from stable driver ratings | At most the existing pair-season lack-of-fit space, roughly 68–70 directions here |
| Pooled distinct-pair closure | Roughly 22–23 directions here |
| Compatibility separate from unrestricted driver-season form | Zero information on exactly aliased cells; any separation rests on crossover structure or added restrictions |

A scalar variance parameter does not mean one independent observation suffices to estimate it precisely. Nor do many residual rows mean many independent realizations of that variance.

I would not claim every row-level implementation must have exactly the same power as T22. A covariance-targeted statistic can be more efficient for a prespecified alternative; repeated measurements genuinely improve precision. The fatal point is that the proposed increase from roughly 22 directions to roughly 1,676 independent interaction observations does not exist. Using 68–70 directions changes the tested restriction set, and attributing all their heterogeneity to compatibility imposes the exclusion we are supposed to investigate.

**The build decision is DO NOT BUILD.** There is no identified structural interaction target, no applicable inherited KSS guarantee, and no demonstrated new information source. A descriptive persistent-deviation model would be a different task, and script 129 already addresses much of that task. I do not recommend commissioning a duplicate under the name of confirmation.

For the terminal position, retain the exploratory provenance of the historical rejection and stop carrying this reformulation as a pending escape route. The operational publication statement I support is:

> The observed comparison network rejects the fitted season-invariant additive representation in exploratory analysis. The present design does not separately identify driver–car interaction from unrestricted driver-season variation, and no adequately powered confirmatory design for that structural attribution has been established on the project's planning horizon.

Two qualifications keep that conclusion honest. First, the pre-registration's waiting-time calculations are conditional planning projections for the specified effect model, noise levels, and accumulation rule; they are not an impossibility theorem covering every future design. Second, 80% power is a planning criterion, not a condition for a correctly calibrated rejection to be valid. Low power alone does not determine the probability that a rejection is a fluke. Neither qualification rescues this proposal.

The original analysis remains exploratory as a matter of provenance even if a genuinely independent, appropriately identified study eventually corroborates it. The present decision needs no promise that such a study is coming.

