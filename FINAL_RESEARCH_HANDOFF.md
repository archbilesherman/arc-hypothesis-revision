# ARC Hypothesis Revision — Final Research Handoff

**Project:** Learning to Revise Task Hypotheses from ARC Demonstrations  
**Course:** Georgia Tech CS 4644 Deep Learning  
**Authors:** Archible Sherman IV and Ivan Yakubovich  
**Status:** Implementation and final experiment queue completed; final report drafting remains.  
**Repository:** https://github.com/archbilesherman/arc-hypothesis-revision (`research/playground` is the development branch; confirm the final commit before citing it.)

## Purpose of this document

This is a technical briefing for writing the final report, not the report itself. It assumes familiarity with our midpoint report and explains the work completed afterward. It provides the research narrative, implemented architecture, controlled experiments, measured results, interpretations, limitations, and source locations. Use the raw exports to verify tables and figures. Do not invent experiments, citations, statistical significance, or implementation details to fill gaps. Keep our original research question; the conclusions became more nuanced, but the underlying task and objectives stayed fixed.

**Division of work:** Archible handled the coding, implementation, experiment execution and technical analysis; Ivan is responsible for drafting the final report. Archible will review and revise the draft for technical accuracy, interpretation, and writing quality before submission. Any authorship/contribution statement should reflect actual contributions and course requirements.

## 1. Executive summary — what the final report should establish

Our question is whether explicitly supervising intermediate hypothesis beliefs improves sequential reasoning from ARC-style demonstrations. At the midpoint, the candidate-specific GRU (004) showed a large improvement from revision supervision (5.90% to 26.95%) but still performed poorly in absolute terms. We investigated whether the limiting factor was interpreting demonstration evidence rather than updating beliefs. We developed structured candidate compatibility representations, then performed controlled representation, persistence, and robustness ablations without redesigning the task.

The main findings are:

- The factorized evidence model (009) reached 98.55% final-only accuracy and 99.90% revision-aware accuracy. Its separate compatibility diagnostic reached 99.75% binary accuracy; a cross-grid attention alternative remained at chance.
- Intermediate supervision matters even near the accuracy ceiling: 009's mean KL divergence from the target version-space distribution fell from 0.9772 to 0.0233 nats; premature commitment fell from 36.40% to 0.033% of eligible steps.
- Historical evidence integration matters. The factorized revision-trained stateless model (014) reached only 35.10%; additive accumulation (015) reached 99.70%; persistent GRU (009) reached 99.90%.
- With the weaker original representation, revision-aware stateless, additive, and persistent mechanisms reached 5.35%, 16.80%, and 26.95%, respectively. Learned recurrence offers an observed additional benefit here, not a universal advantage.
- Candidate-specific memory is the dominant recurrent pathway in these experiments. Resetting it during inference drops revision-model accuracy from 26.95% to 10.50% (004) and 99.90% to 36.95% (009).
- The color-correspondence branch is the principal useful structured evidence component in our dataset. The color-branch-only model reaches 99.95%, but its matrices are still geometrically aligned; this does NOT show that geometry is unnecessary.
- Revision-aware 009 is resilient to partial feature masking: at 75% structured-feature masking, baseline/revision accuracy is 92.78%/98.14%. Removing all structured evidence reduces both to near chance. This is robustness to internal feature loss, not to arbitrary noisy ARC grids.

**Central conclusion:** Explicit intermediate supervision improves the quality of learned belief trajectories and often final inference. Integrating prior evidence is important, but the incremental value of learned recurrent state transitions over additive accumulation depends on the representation and task. All claims are limited to our fixed, synthetic, closed-world setting and single-seed final training comparisons.

## 2. Original task and methodology (largely unchanged from midpoint)

### 2.1 Research question and scope

Original question: Does explicitly supervising how a neural model revises hypotheses after each demonstration improve its reasoning from sequential examples?

ARC ordinarily requires discovering a transformation from examples and producing an output for a novel input grid. Our controlled task provides a finite set of executable candidate programs, including the true program. This is **candidate hypothesis selection and revision**, not unrestricted program synthesis, hypothesis generation, or a solver for the real ARC benchmark. We originally considered Compositional-ARC and chose synthetic generation to obtain exact intermediate consistency targets.

### 2.2 Episode construction

- 5 × 5 input/output grids, ARC colors 0–9.
- An episode has T = 2–5 ordered demonstrations, an episode-specific set of K = 2^(T+1) candidates (8, 16, 32 or 64), a separate query input, and the generating program.
- Candidate programs combine one of two sampled geometric transformations (from the eight square symmetries) and one of two possible replacement colors for each of T marker colors. Candidate order is shuffled. Each generated candidate has a defined executable semantics.
- Ambiguous episodes reveal one new marker-color mapping per demonstration; the first demonstration also disambiguates the geometric transformation in accepted episodes. The cumulative valid-space size contracts from 2^(T-1) after the first demonstration to 1 after the final one. In unambiguous episodes, the first demonstration reveals all marker mappings; later examples can contain subsets.
- Generation checks consistency by executing candidate programs. The complete demonstration sequence uniquely identifies the true program; the query output also uniquely distinguishes it within the supplied candidate set.
- Fixed `data/generated/v1` snapshot: 20,000 train, 2,000 validation, 2,000 test. Each split is generated separately; 60% initially ambiguous. Test contains 1,200 ambiguous and 800 unambiguous episodes, 500 episodes at each T, including 300 ambiguous at each T. Variable-length demos, programs and candidate lists are padded with masks.

For example, when T=3, the 16 candidates represent two geometry choices and 2^3 color choices. The accepted ambiguous sequence has 4, 2, 1 surviving candidates after its three demonstrations. The midpoint report Figure 1 illustrates this exact progression and the query stage. Reuse or redraw that figure rather than change the task definition.

### 2.3 What the network actually sees and predicts (important)

At each step, the learned model sees input/output demonstrations and encoded candidate programs. It predicts a score for each candidate, not a grid of output pixels. For persistent and additive models, the scores depend on accumulated demonstration information. The candidate mask identifies real vs padded candidates; it does not identify which real candidates are consistent.

After the final demonstration, select the highest-scoring candidate and execute that program on the new query input grid. Compare the resulting grid to the held-out query output. The query input/output are not used by the neural forward pass or as a pixel-level training loss. The neural model is trained to identify the correct transformation and (for revision training) match intermediate consistency distributions; it is not trained as a separate image-to-image query generator. The true query output is used only in dataset generation/verification and evaluation, not provided as inference evidence. Program accuracy and query exact match coincide by dataset construction. Do not present these as two independent accomplishments.

### 2.4 Formal problem and training objectives

Let D_t = (x_t, y_t) be demonstration t, H_E be the supplied candidate set, h* the generating program, and p_t(h) the predicted distribution obtained by masked softmax over candidate logits.

$$
V_t=\{h\in H_E : h(x_i)=y_i\ \forall i\le t\},\qquad
q_t(h)=\frac{\mathbf{1}[h\in V_t]}{|V_t|}.
$$

The target q_t is uniform over surviving candidates. It is an explicitly chosen consistency/uncertainty target, not a claim that we recovered a calibrated real-world Bayesian posterior. In this deterministic problem V_t is monotonically nonincreasing, and V_T is a singleton.

Final-only baseline:

$$
\mathcal{L}_{\mathrm{final}}=-\log p_T(h^*).
$$

Revision-aware objective (per-episode conceptual expression as in midpoint):

$$
\mathcal{L}=\mathcal{L}_{\mathrm{final}}+\frac{\lambda}{T}\sum_{t=1}^{T}\operatorname{CE}(q_t,p_t),\qquad
\operatorname{CE}(q,p)=-\sum_h q(h)\log p(h).
$$

Baseline uses lambda = 0; revision-aware uses lambda = 0.5. The revision term includes the final step in the stated formulation. Padding is excluded. Verify the exact batch reduction against `src/arc_revision/training/losses.py` before giving implementation-level averaging details. Within each architecture the paired training objectives differ in supervision, not model configuration. Both can produce intermediate predictions at inference; only the revision-trained model is explicitly supervised at intermediate steps.

Neither final-only training nor revision-aware inference receives the ground-truth valid masks as input features; they are targets/evaluation references. Exception: Experiment 007 explicitly computes exact compatibility from demonstrations and candidate programs as a privileged structured feature, described below. This is legal evidence at inference but effectively solves the local compatibility subproblem.

### 2.5 Training protocol

PyTorch; Adam; learning rate 0.001; batch size 32; 15 epochs per final full-model configuration; seed 42 for the final paired comparisons. Best checkpoint selected using validation final-step loss, not test accuracy. All 16 clean models in the final comparison and all 284 diagnostic conditions use the identical test SHA-256:

```text
2f3b598bd5b6c8e163baba017368f1d25fd785248328dcfadb998f0f92f854fc
```

The final queue preflight compared reference training manifests to the fixed snapshot and validated configurations. All four reference accuracies reproduced. Earlier runs (especially 001) used different epoch/seed protocols; do not imply the entire historical trajectory is a matched multi-seed experiment.

## 3. Architecture evolution — why we changed what we changed

### 3.1 Midpoint architecture: original CNN and candidate-specific GRU (004)

The shared CNN encodes input and output grids using the same grid encoder (two convolutional layers, 32/64 channels); combines them into a 128-dimensional demonstration embedding d_t. A global task GRU processes the demo sequence to produce task state g_t. A separate ordered program encoder represents each candidate program using its operations and parameters, yielding z_h. Earlier architecture scored candidates by comparing their embeddings with a projected global task state. In 004, we introduced a separate 128-dimensional hidden belief state per candidate, with one shared GRUCell applied to all candidates. Its initial state is a learned transformation of the candidate embedding. Its update uses the demonstration embedding, global task state and candidate embedding, and later variants also accept candidate-specific evidence e_(t,h).

$$
 g_t=\operatorname{GRU}_{\mathrm{task}}(d_t,g_{t-1}),\qquad b_{0,h}=\tanh(W_0z_h+c_0),
$$
$$
 b_{t,h}=\operatorname{GRUCell}([d_t;g_t;z_h;e_{t,h}],b_{t-1,h}),\qquad s_t(h)=w^\top b_{t,h}+c.
$$

In 004 the separate e term is absent. The output is one logit per candidate per demonstration; padded candidates are excluded from softmax and padded demonstrations do not contribute to loss. The term “belief state” refers to a learned hidden vector; p_t is the explicit distribution over candidates, not the hidden vector itself.

### 3.2 Why the midpoint results were not enough

004 revision training improved final accuracy by 21.05 percentage points, but final-only accuracy was effectively chance. We suspected a representational bottleneck: separately encoded grids and candidate programs might not expose the specific spatial and color relationships needed for compatibility. We could not know whether weak performance was caused by poor evidence learning, the state-update architecture, optimization, or a combination. Before adding more revision machinery, we tested the evidence pathway itself.

Intermediate R&D included a joint input/output CNN (005), which processes the two grids together rather than independently; its ordinary validation accuracy peaked around 17.7% in the development run. A tiny 32-example overfit diagnostic achieved 100% training accuracy but poor held-out accuracy. Relational attention / candidate compatibility diagnostics (006 development stage) were near chance. These motivated testing representations directly. The exact 005/006 archived logs are not included in this handoff's verified exports, so describe them qualitatively or retrieve them before quoting detailed values or assigning formal experiment numbers.

### 3.3 Three alternative evidence mechanisms (007–009)

All retain the candidate belief architecture and the baseline/revision objective comparison. The new mechanisms supply a candidate-specific evidence embedding to the existing belief GRU. The joint CNN and full program encoder remain additional pathways.

**A. Symbolic compatibility (007), a positive control.** Execute each supplied program on each demonstration input and compare its predicted grid with the observed output. Compute exact agreement and other match/color statistics, then project these to learned evidence features. This explicitly supplies local compatibility information. A separate exact symbolic reference filters candidates by intersecting their consistency masks across demonstrations, with no learned model. This reference achieved 100% program/query accuracy, a unique final candidate in every episode, and zero disagreements with stored version-space labels. Both trained 007 variants also achieved 100%. This confirms that the constructed task is solvable and the recurrent pipeline can exploit near-oracle evidence. It is not evidence of novel learned ARC reasoning, and it is a ceiling condition for revision benefits.

**B. Cross-grid attention (008), a learned but unsuccessful alternative.** Represent all 25 × 25 input/output cell pairings with color one-hot features, coordinates, relative displacement and equality. Project the pair features and use candidate-conditioned attention to produce relational evidence. No exact candidate execution is supplied by this mechanism. The binary compatibility diagnostic remained at chance, and full model accuracy remained near uniform random selection. More general relational capacity did not translate into learnable compatibility in the tested design/training regime. Do not claim attention is fundamentally incapable of this task.

**C. Factorized compatibility (009), the successful representation.** Separate geometric and color relationships. Construct a 10 × 10 input/output color co-occurrence histogram for each of the eight possible D4 grid alignments. Extract the candidate's geometry from its program and select the corresponding alignment. The geometry branch encodes purity/conflict statistics across alignments, selected-alignment statistics and candidate geometry identity. The color branch encodes normalized global and row-wise color correspondence histograms and a separate embedding of the candidate's color operations. Both branches produce 64-dimensional features under the default configuration. Their concatenation and elementwise product are fused by a learned network into a 64-dimensional candidate-specific evidence embedding. This is provided alongside the existing demonstration and full program embeddings to the candidate GRU.

Important distinction: 009 does not explicitly execute each candidate's color instructions and provide an exact match flag like 007. It does provide strong hand-designed structural information, including exact geometric alignment. The learned network can use these features to infer whether a candidate's color mappings match the demonstration. Thus it is a structured/hybrid neural approach, not a fully unstructured end-to-end pixel learner. Given the constrained deterministic DSL, these features make compatibility much easier. Do not imply the model independently discovered geometric transforms or the DSL from pixels.

```mermaid
flowchart TD
    D[Demonstration input-output pair] --> CNN[Joint CNN]
    D --> H[Eight aligned color histograms]
    P[Candidate program] --> PE[Full program encoder]
    P --> G[Extract candidate geometry]
    P --> C[Encode color operations]
    H --> GS[Geometry statistics branch]
    G --> GS
    G --> CS[Aligned color correspondence branch]
    H --> CS
    C --> CS
    GS --> F[Learned feature fusion]
    CS --> F
    CNN --> TG[Global task GRU]
    CNN --> B[Candidate-specific GRUCell]
    TG --> B
    PE --> B
    F --> B
    PREV[Previous candidate state] --> B
    B --> L[Candidate logits]
    L --> S[Masked softmax over candidates]
    S --> NEXT[Belief distribution at this step]
    L --> ARG[Final argmax program]
    ARG --> EXEC[Execute on held-out query input]
    EXEC --> OUT[Predicted query grid]
```

The final paper should show the distinction between the two recurrent states and the candidate-conditioned evidence pathway. The target distributions are supervision/loss inputs, not forward model features. The diagram is schematic: argmax and query execution happen only after the last step.

### 3.4 Standalone evidence learnability diagnostic

We tested binary compatibility separately from sequential inference to localize the representational problem. The diagnostic receives one demonstration and a candidate program and predicts whether they are compatible. It uses a separate balanced synthetic dataset with 8,000 training, 1,200 validation and 1,200 test examples (50% positive); B and C use the same diagnostic split checksums. Its task is not the full episode task. The diagnostic model is a separate training run, not a reported pretraining stage for the full models. Its simplified candidate programs contain geometry and at most a single color replacement, so the result does not establish general compatibility over arbitrary DSL programs.

| Diagnostic | Train accuracy | Val accuracy | Test accuracy | Test paired ranking | Test BCE |
|---|---:|---:|---:|---:|---:|
| Cross-grid | 50.00% | 50.00% | 50.00% | 49.83% | 0.69315 |
| Factorized | 100.00% | 99.83% | 99.75% | 100.00% | 0.01362 |

Paired ranking measures whether the compatible candidate receives a higher score than its paired incompatible candidate. Cross-grid test recall was 0%, specificity 100% (predicting negative at the binary threshold); factorized recall was 100%, specificity 99.50%. These support an evidence-learnability explanation, rather than attributing all failed runs to the GRU. They do not establish the unique cause of optimization failure.

## 4. Historical experimental results

The midpoint report (Table 1, page 4) is the source for 001, 003 and 004. The later symbolic, cross-grid and factorized evaluations are from the first completed December queue. Avoid relabeling 001/003/004 or silently treating historical training budgets as identical.

| Experiment | Model | Epochs | Final-only accuracy | Revision-aware accuracy | Delta |
|---|---|---:|---:|---:|---:|
| 001 | Original GRU | 5 | 14.7 ± 1.7% | 7.9 ± 3.3% | -6.8 pp |
| 003 | Original GRU, extended training | 15 | 13.45% | 17.50% | +4.05 pp |
| 004 | Original candidate GRU | 15 | 5.90% | 26.95% | +21.05 pp |
| 007 | Symbolic evidence | 15 | 100.00% | 100.00% | 0.00 pp |
| 008 | Cross-grid attention | 15 | 6.35% | 6.15% | -0.20 pp |
| 009 | Factorized evidence | 15 | 98.55% | 99.90% | +1.35 pp |

001 reports mean ± standard deviation across three seeds; the other rows are single-run results. 002, 005 and 006 were intermediate development/diagnostic runs; check their original logs before including them as formal experiments. The separately evaluated exact symbolic filter is a nonlearned reference (100%); distinguish it from the trained symbolic models in 007.

Uniform random candidate selection has expected accuracy (1/8 + 1/16 + 1/32 + 1/64)/4 = 5.859375%. This is the proper overall chance reference, not 6.25% or 50% (the latter applies only to the binary diagnostic). At 26.95%, 004 revision is above chance but still fails most episodes. At 99.90%, 009 revision has little remaining headroom for absolute improvement: the gain of 1.35 pp is a net 93.10% relative reduction in errors (29 baseline errors vs 2 revision errors), not proof that 27 particular baseline failures were corrected.

## 5. Final experimental design (010–015)

The question after 009 was no longer how to maximize accuracy. We used two informative reference architectures: 004 (weak representation with large supervision gain) and 009 (strong representation with small absolute gain). 007 and 008 remain useful positive and negative controls but were not subjected to the final ablation sweep. We deliberately did not change the dataset, introduce noisy grids, shuffle demonstration order as an experiment, or expand the DSL, because those changes would introduce new research variables.

### Avenue I: representation ablations

010 and 011 use 009's architecture and training protocol, but zero out one of the learned evidence branches immediately before fusion. 010 keeps geometry features; 011 keeps the aligned color features. Fusion dimensions and parameter layout are retained, and the inactive branch cannot contribute information or gradients through fusion. The global CNN, full candidate program encoder and recurrent mechanisms remain. 011 still uses the selected candidate geometry to align its color correspondence histogram. Therefore the labels “geometry-only” and “color-only” refer to structured feature branches, not the complete removal of color or geometric information from the network.

### Avenue II: controlled robustness diagnostics

For the four existing 004/009 checkpoints, apply inference-time zero masking via forward hooks. No retraining or change to the stored grids, targets, weights, or candidate programs. The four intervention types are:

- `demo_features`: independently mask individual dimensions of a CNN demonstration embedding.
- `demo_vectors`: mask an entire CNN embedding for a selected demonstration.
- `evidence_features`: mask individual structured evidence dimensions (009 only).
- `evidence_vectors`: mask an entire structured evidence vector for a selected demonstration (009 only).

Candidate-specific masks are shared across candidates for a demonstration to avoid selectively favoring a candidate. Masks use Bernoulli sampling, not exact fixed-size feature subsets; retained values are not rescaled. For each stochastic masking rate (10, 30, 50, 75%), use seeds 42–46, identical random-mask patterns for corresponding baseline/revision models at a given architecture/mode/rate, and nested masks across rates with fixed seeds. Zero and complete masking are deterministic (one evaluation each). These are **masking seeds**, not independent training seeds. Masking internal embeddings does not constitute testing noisy or missing actual observations; other input pathways can remain intact.

### Avenue III: isolate historical integration and recurrence

For both original and factorized representations, compare three mechanisms, retaining the model parameter layout and existing encoders:

- **Persistent GRU:** existing global and candidate-specific recurrent states carry information across demonstrations.
- **Stateless:** reset both global and candidate states for every demonstration; the existing GRU layers function as local scoring networks, not sequential memory. Candidate initial state remains program-conditioned.
- **Additive:** compute local scores exactly as in the stateless architecture, then accumulate logits across demonstrations. Both recurrent pathways are reset as in stateless. Use the cumulative score for the softmax. Ignore padded demos/candidates in the sum.

$$
s_t^{\mathrm{stateless}}(h)=f_\theta(D_t,h),\qquad s_t^{\mathrm{additive}}(h)=\sum_{i=1}^t f_\theta(D_i,h),\qquad p_t(h)=\operatorname{softmax}_h(s_t(h)).
$$

This matches parameter count within a representation; the computation and accessible history differ deliberately. The additive model does not accumulate probabilities or calibrated likelihoods; it sums learned logits. The stateless model cannot reconstruct cumulative ambiguous targets from one demonstration alone, by design. Both are trained separately under both objectives rather than only evaluated with reset states. The original vs factorized families are not identical parameter-count architectures, and their representations differ beyond one isolated feature.

In addition, we independently reset the existing persistent checkpoints' global task memory, candidate memory, or both at inference without retraining. This localizes memory dependence but creates a distribution shift. The separately trained stateless/additive models are the more appropriate controls for comparing architecture performance.

## 6. Final results — primary table


| Exp. | Architecture | Baseline | Revision | Delta | Correct (B / R, out of 2,000) |
| --- | --- | --- | --- | --- | --- |
| 004 | Original candidate GRU | 5.90% | 26.95% | +21.05 pp | 118 / 539 |
| 009 | Full factorized GRU | 98.55% | 99.90% | +1.35 pp | 1971 / 1998 |
| 010 | Geometry-branch only | 11.50% | 12.45% | +0.95 pp | 230 / 249 |
| 011 | Color-branch only | 99.25% | 99.95% | +0.70 pp | 1985 / 1999 |
| 012 | Original stateless | 5.45% | 5.35% | -0.10 pp | 109 / 107 |
| 013 | Original additive | 5.75% | 16.80% | +11.05 pp | 115 / 336 |
| 014 | Factorized stateless | 34.25% | 35.10% | +0.85 pp | 685 / 702 |
| 015 | Factorized additive | 98.40% | 99.70% | +1.30 pp | 1968 / 1994 |


Each row is a pair of training objectives, not an independent experiment per test episode. Six new numbered experiments (010–015), 12 new training runs, 180 epochs, 3.6 million training episode exposures. The final queue also evaluated 284 diagnostic conditions (568,000 episode evaluations including repeat clean evaluations) and 12 standard test evaluations. The 284 are 16 memory conditions, 12 new clean conditions and 256 robustness conditions, including four clean controls. The console log records total elapsed time 2 h 50 min 00 s. All runs completed; this is machine-specific runtime, not a hardware-independent efficiency benchmark.

### 6.1 Representation findings

009 → 010: removal of the color branch drops revision accuracy to 12.45%. 009 → 011: removal of the explicit geometry-statistics branch leaves performance near saturation (99.95% revision, 1,999/2,000). The likely explanation is that the color correspondences expose the marker mappings needed to distinguish the exponentially growing candidate set; geometry alone distinguishes far fewer choices. However, 011 retains geometric alignment and full program encoding. The 0.05 pp difference from 009 is one episode and is not evidence of a statistically reliable improvement. The intended intermediate-capacity ablations instead found one near-ceiling and one poor-performing branch configuration, so do not claim we established a smooth or inverted-U curve between representation quality and revision benefit.

### 6.2 Persistence findings (the main factorial comparison)


**Original shared-CNN representation**

| Mechanism | Baseline | Revision | Delta |
| --- | --- | --- | --- |
| Stateless | 5.45% | 5.35% | -0.10 pp |
| Additive | 5.75% | 16.80% | +11.05 pp |
| Persistent | 5.90% | 26.95% | +21.05 pp |


**Factorized representation**

| Mechanism | Baseline | Revision | Delta |
| --- | --- | --- | --- |
| Stateless | 34.25% | 35.10% | +0.85 pp |
| Additive | 98.40% | 99.70% | +1.30 pp |
| Persistent | 98.55% | 99.90% | +1.35 pp |


With original representations, recurrent revision beats additive revision by 10.15 pp and stateless revision by 21.60 pp. All final-only original variants remain near chance. Revision-aware supervision helps both memory-bearing mechanisms, more so for learned recurrent updates in these runs. This is evidence of a representation/supervision/memory interaction, not proof that recurrence alone caused all improvements or that the baseline could never learn with different optimization settings.

With factorized evidence, both additive and persistent models are near ceiling. The revision-aware GRU exceeds additive by only 0.20 pp (four net correct episodes). The additive revision model is 64.60 pp above stateless revision. Historical integration is critical; complex recurrent transitions are not demonstrably necessary to achieve high performance with this structured evidence. A single seed and lack of paired predictions mean we cannot establish statistical superiority or equivalence of 009 and 015.

## 7. Memory-reset results

Accuracy (percentage of the same 2,000 test episodes):


| Model | Clean | Reset global | Reset candidate | Reset both |
| --- | --- | --- | --- | --- |
| 004 baseline | 5.90% | 5.75% | 5.75% | 5.65% |
| 004 revision | 26.95% | 24.95% | 10.50% | 9.65% |
| 009 baseline | 98.55% | 98.55% | 34.60% | 34.60% |
| 009 revision | 99.90% | 99.90% | 36.95% | 36.95% |


Mean KL divergence (nats; lower is better):


| Model | Clean | Reset global | Reset candidate | Reset both |
| --- | --- | --- | --- | --- |
| 004 baseline | 2.7736 | 2.7736 | 2.7740 | 2.7742 |
| 004 revision | 2.0164 | 2.1030 | 2.8700 | 2.9706 |
| 009 baseline | 0.9772 | 0.9788 | 2.6172 | 2.6146 |
| 009 revision | 0.0233 | 0.0233 | 0.9543 | 0.9544 |


The candidate state dominates observed memory dependence. 004 revision loses 16.45 pp when candidate memory is reset (61.0% relative accuracy loss); 009 revision loses 62.95 pp (63.0% relative accuracy loss). Resetting only the global task GRU loses 2.00 pp for 004 revision and leaves 009's final accuracy unchanged. 009 revision KL rises approximately 41-fold when candidate memory is reset. 004 revision also loses its KL advantage over clean 004 baseline. This is evidence that learned candidate states contain task-relevant history, not just extra parameters; it does not by itself prove the optimality of learned recurrence. Note that identical aggregate accuracy does not imply identical internal states/predictions.

## 8. Expanded belief metrics — crucial to the research question

Final accuracy cannot distinguish overconfidence, underconfidence and correct selective reasoning. The final diagnostic implementation reports the following for every real step and subgroup.

- Valid-space mass: M_t = sum of p_t(h) over h in V_t. Higher is better, but mass 1 does not ensure appropriate uncertainty among surviving candidates.
- KL divergence: D_KL(q_t || p_t) = sum q_t(h) log(q_t(h)/p_t(h)), using natural logs (nats). Lower means closer to the defined uniform consistency target. Note the direction of the KL, and that this is directly related to the intermediate CE training term (CE = H(q) + KL).
- Shannon entropy: H(p_t) = -sum p_t(h) log p_t(h). Ideal target entropy H(q_t) = log |V_t|. Neither universally high nor low entropy is desirable; we want uncertainty justified by the evidence.
- Entropy absolute error: |H(p_t) - H(q_t)|, averaged per eligible step (not the absolute difference of averaged entropies).
- Preferred hypothesis validity: whether the top-ranked candidate belongs to V_t.
- Premature commitment: probability of the highest-ranked candidate exceeds 0.90 while |V_t| > 1. Threshold is a diagnostic choice. A poor uniformly uncertain model can score zero here; interpret jointly with KL and mass.
- Disconfirmation recovery: conditional on the preceding top-ranked candidate being valid then being invalidated by new evidence, whether the current top-ranked candidate survives. Eligibility is model-dependent; ties use argmax tie-breaking. Report denominators, not paired significance or psychological claims.
- Invalid resurgence: fraction of eligible transitions in which total mass on previously invalidated candidates increases by more than 0.01 (one percentage point). Also report mean signed change in that mass. This is not an actual symbolic resurrection of eliminated candidates; it is a change in soft probability mass on a fixed invalid subset.

Overall means are pooled over 7,000 valid demonstration steps across 2,000 episodes, not per-episode unweighted means. Premature commitment has 3,000 eligible ambiguous steps; resurgence has 5,000 transitions in the reported clean runs. Recovery uses variable event counts. Step-level results are stored with denominators and null means for ineligible metrics. Avoid confusing counts with independently sampled data points; steps are nested within episodes.

### 8.1 Main belief-distribution comparison


| Exp. | KL B | KL R | Valid mass B | Valid mass R | Entropy error B | Entropy error R | Premature B | Premature R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 004 | 2.7736 | 2.0164 | 9.42% | 22.84% | 2.7701 | 1.7602 | 0.00% | 0.00% |
| 009 | 0.9772 | 0.0233 | 98.20% | 99.08% | 0.3460 | 0.0224 | 36.40% | 0.03% |
| 010 | 2.0802 | 2.0800 | 18.79% | 18.81% | 2.0797 | 2.0789 | 0.00% | 0.00% |
| 011 | 1.2208 | 0.0073 | 99.31% | 99.49% | 0.3423 | 0.0116 | 40.17% | 0.03% |
| 012 | 2.7734 | 2.7729 | 9.40% | 9.40% | 2.7723 | 2.7725 | 0.00% | 0.00% |
| 013 | 2.7729 | 2.2946 | 9.40% | 17.14% | 2.7725 | 2.1949 | 0.00% | 0.00% |
| 014 | 1.3192 | 1.0070 | 50.14% | 53.62% | 0.9826 | 0.9634 | 1.13% | 0.07% |
| 015 | 0.8347 | 0.0313 | 97.43% | 99.09% | 0.2924 | 0.0250 | 30.10% | 0.73% |


The 009 improvement in KL is 97.62%, while 015 improves by 96.25%. 009's premature commitment goes from 1,092/3,000 eligible steps to 1/3,000. 015 goes from 903/3,000 to 22/3,000. These results show that a high-accuracy final-only model can select an arbitrary survivor with excessive confidence even though its top-ranked candidate remains consistent. Supervision substantially improves the intermediate distributions on held-out examples. This is a direct intended effect of the training target, not independent proof of a human-like reasoning mechanism.

### 8.2 Recovery and resurgence


| Exp. | Recovery B (successes/events) | Recovery R (successes/events) | Resurgence B | Resurgence R |
| --- | --- | --- | --- | --- |
| 004 | 7.84% (20/255) | 38.62% (207/536) | 0.58% | 29.44% |
| 009 | 98.18% (1455/1482) | 99.93% (1457/1458) | 4.82% | 2.00% |
| 010 | 3.23% (15/464) | 0.24% (1/423) | 0.00% | 0.00% |
| 011 | 99.04% (1449/1463) | 99.86% (1478/1480) | 1.66% | 1.42% |
| 012 | 0.41% (1/246) | 0.00% (0/224) | 0.00% | 0.00% |
| 013 | 0.00% (0/225) | 25.32% (117/462) | 0.00% | 22.44% |
| 014 | 38.79% (358/923) | 38.50% (338/878) | 76.32% | 80.60% |
| 015 | 98.07% (1420/1448) | 99.93% (1519/1520) | 4.02% | 2.20% |


004's revision model recovers in 207/536 disconfirmation events vs baseline 20/255, while its resurgence rate increases (0.58% → 29.44%). Its mean signed change in previously invalid mass is -0.02038 vs baseline +0.0000079. This is a useful negative finding: revision makes beliefs more responsive and reduces previously invalid mass on average, but its updates are not reliably monotonic. Baseline's almost uniform, unchanging predictions explain why its resurgence and premature-commitment rates look superficially favorable. For 009, recovery is 1,455/1,482 vs 1,457/1,458; resurgence improves from 4.82% to 2.00%. For 015, recovery is 1,420/1,448 vs 1,519/1,520; resurgence improves from 4.02% to 2.20%. These are conditional rates, not paired comparisons of identical events. Do not overinterpret minor differences between 009 and 015.

### 8.3 Fixed-cohort belief evolution (recommended report figure)

Use the 500 episodes with exactly five demonstrations (64 candidates, 300 ambiguous/200 unambiguous). This keeps the evaluated population constant across steps. The aggregate target entropy is identical across models: 60% of the cohort has log(16), log(8), log(4), log(2), log(1) entropy and 40% has zero at all observed steps. The resulting target is not the entropy of a single mixed distribution; it is the mean of individual target entropies.

Mean Shannon entropy in nats:


| Model | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
| --- | --- | --- | --- | --- | --- |
| 004 baseline | 4.1563 | 4.1567 | 4.1568 | 4.1569 | 4.1568 |
| 004 revision | 3.5399 | 3.2302 | 2.9530 | 2.7342 | 2.5276 |
| 009 baseline | 0.9825 | 0.5597 | 0.3253 | 0.1856 | 0.1005 |
| 009 revision | 1.6806 | 1.2802 | 0.8895 | 0.4788 | 0.0079 |
| 015 baseline | 1.1610 | 0.6392 | 0.3420 | 0.1811 | 0.0679 |
| 015 revision | 1.6772 | 1.2634 | 0.8350 | 0.4127 | 0.0431 |
| Target | 1.6636 | 1.2477 | 0.8318 | 0.4159 | 0.0000 |


**Valid probability mass (%) — same fixed cohort**


| Model | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
| --- | --- | --- | --- | --- | --- |
| 004 baseline | 15.63 | 8.14 | 4.38 | 2.50 | 1.56 |
| 004 revision | 24.08 | 18.37 | 15.11 | 13.08 | 12.73 |
| 009 baseline | 97.56 | 96.29 | 96.37 | 95.48 | 93.68 |
| 009 revision | 98.94 | 98.18 | 97.21 | 97.01 | 99.39 |
| 015 baseline | 94.15 | 94.51 | 94.40 | 94.97 | 94.45 |
| 015 revision | 98.83 | 97.95 | 97.94 | 98.10 | 97.87 |


**KL divergence (nats) — same fixed cohort**


| Model | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
| --- | --- | --- | --- | --- | --- |
| 004 baseline | 2.4966 | 2.9121 | 3.3285 | 3.7436 | 4.1602 |
| 004 revision | 2.1357 | 2.4202 | 2.6910 | 2.8488 | 2.6397 |
| 009 baseline | 1.7719 | 2.2909 | 2.1509 | 1.4462 | 0.1408 |
| 009 revision | 0.0354 | 0.0498 | 0.0660 | 0.0776 | 0.0427 |
| 015 baseline | 1.2974 | 1.9075 | 2.0110 | 1.4575 | 0.2239 |
| 015 revision | 0.0353 | 0.0656 | 0.0847 | 0.0934 | 0.0419 |


Interpretation: the 004 baseline retains almost the entropy of a uniform 64-candidate distribution (ln 64 = 4.159) even after five demonstrations. Revision supervision reduces uncertainty but insufficient compatibility learning leaves many invalid hypotheses with mass. The 009 and 015 baselines instead become overconfident too early; revision-trained variants closely track the target entropy and keep nearly all probability on surviving candidates. 009 and 015 have almost identical overall valid mass, but 009 revision has 99.39% valid mass after five demonstrations vs 97.87% for 015. This suggests a possible late-sequence advantage for recurrent updates; the additive model nevertheless tracks entropy very closely and its final-step KL is marginally lower for this cohort. Do not present either as universally better across belief metrics.

### 8.4 Complexity and ambiguity

Program accuracy by demonstration count and candidate count (500 examples per length):


| Model | T=2 (8) | T=3 (16) | T=4 (32) | T=5 (64) |
| --- | --- | --- | --- | --- |
| 004 baseline | 13.00% | 6.60% | 2.20% | 1.80% |
| 004 revision | 39.80% | 28.80% | 22.20% | 17.00% |
| 009 baseline | 100.00% | 99.40% | 99.20% | 95.60% |
| 009 revision | 100.00% | 100.00% | 100.00% | 99.60% |
| 015 baseline | 100.00% | 99.80% | 98.80% | 95.00% |
| 015 revision | 100.00% | 100.00% | 99.80% | 99.00% |
| Uniform chance | 12.50% | 6.25% | 3.125% | 1.5625% |


| Model | Ambiguous (1,200) | Unambiguous (800) |
| --- | --- | --- |
| 004 baseline | 5.75% | 6.12% |
| 004 revision | 30.83% | 21.12% |
| 009 baseline | 98.17% | 99.12% |
| 009 revision | 99.92% | 99.88% |
| 015 baseline | 98.33% | 98.50% |
| 015 revision | 99.83% | 99.50% |


Both 009 and 015 have +4.00 pp revision gains at T=5, larger than their overall gains. 004 revision achieves 17.00% at 64 candidates, about 10.88 times uniform chance, despite low absolute accuracy. Its ambiguous gains are larger than unambiguous gains. T and K vary together by construction, so we cannot independently attribute changes to the number of demonstrations versus size of hypothesis space. Subgroup analyses are descriptive, not independent experiments.

## 9. Robustness results

Use these tables to plot mean program accuracy versus feature masking rate. For each stochastic rate, values are mean ± **sample standard deviation across five masking seeds**, in percentage points; endpoints are deterministic and have no sample SD. These are not training-run uncertainty or confidence intervals.


**004 — CNN feature masking**

| Mask rate | Baseline accuracy (%) | Revision accuracy (%) | Delta (pp) |
| --- | --- | --- | --- |
| 0% | 5.90 | 26.95 | +21.05 |
| 10% | 5.76 ± 0.09 | 26.63 ± 0.38 | +20.87 |
| 30% | 5.81 ± 0.37 | 20.13 ± 0.75 | +14.32 |
| 50% | 5.79 ± 0.32 | 14.48 ± 0.08 | +8.69 |
| 75% | 5.91 ± 0.17 | 9.76 ± 0.59 | +3.85 |
| 100% | 6.65 | 5.55 | -1.10 |


**004 — whole CNN embedding masking**

| Mask rate | Baseline accuracy (%) | Revision accuracy (%) | Delta (pp) |
| --- | --- | --- | --- |
| 0% | 5.90 | 26.95 | +21.05 |
| 10% | 5.86 ± 0.19 | 23.63 ± 0.40 | +17.77 |
| 30% | 6.13 ± 0.21 | 17.92 ± 0.59 | +11.79 |
| 50% | 6.17 ± 0.39 | 13.84 ± 0.51 | +7.67 |
| 75% | 6.31 ± 0.19 | 9.44 ± 0.47 | +3.13 |
| 100% | 6.65 | 5.55 | -1.10 |


**009 — structured feature masking**

| Mask rate | Baseline accuracy (%) | Revision accuracy (%) | Delta (pp) |
| --- | --- | --- | --- |
| 0% | 98.55 | 99.90 | +1.35 |
| 10% | 98.50 ± 0.04 | 99.90 ± 0.00 | +1.40 |
| 30% | 98.27 ± 0.08 | 99.87 ± 0.03 | +1.60 |
| 50% | 97.55 ± 0.05 | 99.83 ± 0.06 | +2.28 |
| 75% | 92.78 ± 0.20 | 98.14 ± 0.44 | +5.36 |
| 100% | 6.15 | 6.65 | +0.50 |


**009 — whole structured evidence vector masking**

| Mask rate | Baseline accuracy (%) | Revision accuracy (%) | Delta (pp) |
| --- | --- | --- | --- |
| 0% | 98.55 | 99.90 | +1.35 |
| 10% | 87.56 ± 0.47 | 89.35 ± 0.67 | +1.79 |
| 30% | 68.80 ± 0.80 | 70.59 ± 0.50 | +1.79 |
| 50% | 52.24 ± 1.16 | 53.93 ± 0.69 | +1.69 |
| 75% | 30.65 ± 0.75 | 31.55 ± 0.69 | +0.90 |
| 100% | 6.15 | 6.65 | +0.50 |


004's revision advantage declines as CNN information is removed; baseline remains near chance. Its apparently flat baseline curve is not strong robustness because there is almost no learned accuracy to lose. For 009, partial structured-feature degradation increases the absolute supervision advantage, reaching +5.36 pp at 75% masking; the revision model retains 98.14% accuracy. Whole-vector loss is far more damaging because an entire demonstration's candidate-specific evidence is unavailable. At full structured masking, both models fall near chance (6.15% and 6.65%).

In contrast, 009 achieves exactly 98.55% baseline and 99.90% revision final accuracy at **every** CNN feature/vector masking rate, including complete CNN masking. This shows that the structured branch is sufficient for the observed final accuracy in the trained network under this intervention. It does not prove CNN weights are identically zero, that the CNN has no effect on all belief metrics, or that training without the CNN would necessarily give the same result.

Robustness conclusions are specific to the two persistent reference architectures; additive models were not evaluated under the corruption sweep. Do not claim learned recurrence is more robust than additive accumulation. We did not inject noise into raw grids, change valid hypothesis targets, test adversarial perturbations, or investigate contradictory evidence.

## 10. Research claims and interpretation

| Claim | Appropriate assessment |
|---|---|
| Explicit intermediate supervision improves final inference | Supported descriptively in seven of eight final architecture pairs; magnitude varies; single-run comparisons. |
| Revision supervision improves agreement with intermediate consistency targets | Strong observed support, especially factorized/additive models; KL is directly related to the supervised objective. |
| Accumulating historical evidence improves inference | Supported by separately trained stateless vs additive/persistent comparisons on the fixed task. |
| Candidate-specific memory contributes more than global memory | Supported for the two tested persistent reference checkpoints by inference-time resets. |
| Learned recurrence is always better than additive accumulation | Not established; original representation shows observed benefit, factorized representation near tie. |
| Structured features are important for compatibility | Supported by diagnostics, branch ablations and masking. |
| Revision supervision improves robustness | Supported for particular feature-loss conditions and tested checkpoints; not general noise robustness. |
| Models learn unrestricted ARC or discover new hypotheses | Not tested; supplied finite candidate set. |
| Representation quality and absolute revision benefit follow a specific curve | Not established; suggestive conditions only, not a controlled continuous measure. |

Suggested discussion structure: evidence interpretation is a prerequisite for meaningful belief revision; intermediate supervision can teach more appropriate uncertainty even when final accuracy is near ceiling; maintaining history matters; whether a learned recurrent update is needed beyond simple accumulation is conditional. In a deterministic task with a fixed candidate set and independent local compatibility evidence, adding learned logits is a plausible simple solution. More complex evidence dependencies or changing hypotheses may require richer mechanisms, but that is future work, not an experimental result.

Do not conflate our original question (the benefit of explicit supervision) with the stronger secondary question (whether a learned GRU transition is necessary). The project supports the former in tested settings and qualifies the latter. The negative and ceiling results are scientifically useful: they show why representation and supervision must be studied separately.

## 11. Limitations and uncompleted midpoint objectives

- **Single training seed:** Final architecture pairs use one training seed. Only the early 001 midpoint experiment has reported three-seed statistics. Five masking seeds are not five independently trained models. No significance tests, confidence intervals across training runs, or universal superiority claims. Paired episode predictions were not exported in the consolidated data; do not infer McNemar results from aggregate accuracies. Steps within an episode are dependent.
- **Missing hard-target intermediate supervision control:** The midpoint proposed comparing q_t with training the final true program at every step. That was NOT implemented in the final queue. We cannot separate the benefit of ambiguity-aware target distributions from the benefit of additional supervision/gradient signals or altered effective loss weighting. This matters particularly for 004's final-only optimization failure.
- **Closed-world and deterministic task:** Candidates are supplied, the true candidate is guaranteed present and uniquely identifiable, and version spaces shrink monotonically. We do not generate new hypotheses, revise the candidate set, handle contradictory demonstrations, or learn unknown transformations from unrestricted ARC.
- **Strong inductive bias:** The factorized representation extracts candidate geometry and aligned color histograms designed for the generator. It makes the problem substantially easier. The 007 exact compatibility control essentially solves local compatibility. Report these honestly rather than present high accuracy as general ARC capability.
- **Dataset structure and generalization:** Fixed generated train/validation/test splits establish held-out performance within the generator, not systematic generalization to new rule families, larger grids, unseen compositions or real ARC. No additional overlap audit or out-of-distribution test is established by the supplied final exports. Candidate count and sequence length covary. Predictable evidence order and generator selection conditions could be exploitable.
- **Ablation scope:** Geometry/color branches are not the same as fully removing those information types. 004 vs 009 changes multiple architectural components; within-family ablations are cleaner. Resetting/masking trained models induces a distribution shift. Additive vs persistent robustness was not tested.
- **Metrics:** KL evaluates the target directly encouraged by the objective; entropy alone is inadequate. Recovery and resurgence have explicit event definitions and thresholds; recovery eligibility differs across models. No direct measurement proves preservation of individual symbolic components or human-like reasoning.
- **Deferred work:** independent training seeds, hard final-label intermediate supervision, independent variation of candidate count and sequence length, randomized/redundant demonstrations, noisy evidence with redefined targets, unseen composition generalization and real ARC evaluation.

No further architecture development is required for the report. If any of these limitations are discussed as possible extensions, clearly mark them as such. Do not describe them in past tense as experiments that were run.

## 12. Recommended final report organization

The midpoint is a useful base, but the final report must describe the completed work rather than merely append the latest accuracy.

| Section | Writing guidance |
|---|---|
| Abstract | Write last. State constrained task, original research question, 004 gain, structured representation finding, persistence/additive result and belief-quality finding. Avoid claims of solving ARC. |
| Introduction | Reuse midpoint motivation, ambiguity example, and clear distinction between final inference and belief revision. |
| Related work | Start with midpoint references. Verify actual papers and citation details; no invented citations. Distinguish our contribution from their findings. |
| Problem formulation and dataset | Retain existing version-space math, exact generator design, query execution and scope. Explicitly explain no query-pixel training. |
| Architecture | Describe midpoint global/candidate GRUs, representation bottleneck and three evidence alternatives; show factorized path and state mechanisms. |
| Experimental methodology | Describe shared snapshot, objectives, validation selection, diagnostic compatibility, three avenues and controlled variables. |
| Results | Historical table; final comparison; belief metrics and fixed-cohort entropy figure; memory reset; robustness plot. |
| Discussion | Explain negative and ceiling controls, conditional recurrence advantage, evidence dependency, and why high final accuracy alone is insufficient. |
| Limitations and conclusion | Explicitly discuss missing hard-label control and single training seed, and distinguish in-distribution candidate selection from unrestricted ARC. |

Recommended figures/tables if space is limited:

1. Task/example figure from midpoint (or adapt) and factorized architecture diagram.
2. Historical representation comparison and standalone compatibility diagnostic (can combine as a compact table, with distinct denominators).
3. Main factorial table for stateless/additive/persistent × original/factorized × supervision, plus 010/011 branch ablations in a small adjacent table or subsection.
4. Fixed 500-episode five-demo entropy trajectories: plot target, baseline and revision for 004 and 009; include 015 if space permits. Consider separate panels because 004 and 009 have different entropy ranges. Report KL or valid mass in addition to entropy.
5. Memory-reset accuracy table and structured feature masking plot (009), with mean ± sample SD error bars across masking seeds. Include 004 masking and 009 whole-vector masking if space permits.

Do not include every metric and plot just because we have them. Prioritize the research question over a chronological implementation diary. Use the final report rubric/page limit (not supplied here) to determine depth; do not assume a specific limit.

## 13. Repository navigation and evidence files

The current development implementation is on `research/playground`; local results are stored outside tracked source unless explicitly archived. Confirm the final Git commit and actual file presence before promising reproducibility. The numbered experiment folders were flattened from the earlier timestamped queue.

| Path | Purpose |
|---|---|
| `src/arc_revision/data/generator.py` | Synthetic episode construction, exact consistency targets, snapshot generation |
| `src/arc_revision/data/dataset.py` | Snapshot loading, batching and masks |
| `src/arc_revision/data/encoding.py` | DSL operation and parameter encoding |
| `src/arc_revision/models/recurrent.py` | Global task GRU, candidate belief head, belief modes and memory-reset flags |
| `src/arc_revision/models/evidence.py` | Symbolic, cross-grid and factorized evidence; evidence branch ablations |
| `src/arc_revision/models/compatibility.py` | Standalone compatibility classifiers |
| `src/arc_revision/training/losses.py` | Final-only and revision-aware objectives |
| `src/arc_revision/evaluation/metrics.py` | Accuracy/consistency and expanded belief metrics |
| `scripts/train.py` | Full model training, config validation, checkpoint selection |
| `scripts/evaluate.py` | Standard program/query evaluation |
| `scripts/evaluate_symbolic.py` | Exact symbolic filtering reference |
| `scripts/diagnostics/relational_compatibility.py` | Standalone binary compatibility training/evaluation |
| `scripts/diagnostics/revision_robustness.py` | Inference-time reset and masking diagnostics, stepwise metrics |
| `configs/` | Model/objective-specific YAMLs |
| `experiments/EXPERIMENTS.MD` | Historical experiment log (verify current numbering) |
| `data/generated/v1/manifest.json` | Snapshot provenance/checksums |

Example of configuration naming: `baseline_factorized.yaml`, `revision_factorized.yaml`, `baseline_geometry_only.yaml`, `revision_color_only.yaml`, `revision_stateless_original.yaml`, `revision_additive_factorized.yaml`. The final experiment folders 010–015 each contain baseline/revision subdirectories with `best.pt`, `last.pt`, `config.yaml`, `metadata.json`, `metrics.jsonl` and standard `test_metrics_best.json`. Older directories may differ. The local `scripts/run_final_experiments.ps1` orchestrated the full run and was intentionally ignored by Git; reproducible commands and results should eventually be documented rather than assuming partners already have the local script.

Illustrative reproduction commands from repository root (requires environment, saved snapshot, and available checkpoints; output paths must not already exist):

```powershell
python -m pytest tests/ -q
python scripts/train.py --config configs/revision_additive_factorized.yaml --device cuda --output-dir experiments/reproduce-015/revision
python -m scripts.evaluate --checkpoint experiments/reproduce-015/revision/best.pt --device cuda --output experiments/reproduce-015/revision/test_metrics_best.json
python -m scripts.diagnostics.revision_robustness --checkpoint experiments/009-factorized/revision/best.pt --device cuda --suite memory --output experiments/diagnostics/reproduce-009-memory.json
```

The test suite passed locally before the final queue. This handoff does not claim a fresh clean checkout reproduction or that all artifacts are already pushed.

### 13.1 Results to share with the report writer

Send this handoff, the midpoint report and the actual results below. The final queue directory is `experiments/diagnostics/final-queue-20261202-204405/`.

| File | Use |
|---|---|
| `clean_comparison.csv` | 16 clean model rows; authoritative final comparison and aggregate belief metrics |
| `all_results.csv` | 284 conditions; group by experiment, objective, condition and mask rate for curves and seed SDs; filter duplicate clean rows appropriately |
| `console.log` and `job_times.txt` | Completion and timing; exact elapsed total from console log |
| `004-candidate-belief-updates-baseline-memory.json` and `004-candidate-belief-updates-revision-memory.json` | Original representation step-level, length and ambiguity metrics; memory resets |
| `009-factorized-baseline-memory.json` and `009-factorized-revision-memory.json` | Factorized persistent step-level, length and ambiguity metrics; memory resets |
| `015-additive-factorized-baseline-clean.json` and `015-additive-factorized-revision-clean.json` | Factorized additive step-level, length and ambiguity metrics |
| `experiments/007-symbolic/{baseline,revision}/test_metrics_best.json`, `008-cross-grid/...`, `009-factorized/...` | Earlier full model accuracy/query results; verify filenames locally |
| `experiments/diagnostics/{cross-grid,factorized,symbolic_reference}/` | Standalone compatibility and exact symbolic results (earlier queue, moved during cleanup) |

For fixed-cohort figures, select `results` entry with `condition == "clean"`, then `by_num_demos["5"]["by_step"][step][metric]["mean"]`. Do NOT use `overall.by_step` when claiming all steps are drawn from the same 500 examples. For robustness, select suite `robustness`, one condition type and rate, and compute sample SD over seeds. Use clean control only once per model for the rate-zero endpoint. For recovery, always keep `count` with `mean`.

### 13.2 Source audit for this handoff

- Problem definition, early architecture, prior findings, and originally proposed next steps: `DeepLearning_Project_Midpoint.pdf`, especially pp. 2–5.
- Historical December evaluation exports: `test_metrics(20261203-002152).json` (exact symbolic); `...002200` (factorized diagnostic); `...002210` (cross-grid diagnostic); `...002216`/`...002220` (009 revision/baseline); `...002228`/`...002235` (008 revision/baseline); `...002242`/`...002250` (007 revision/baseline). These are upload filenames, not necessarily their canonical repository names.
- All final tables, robustness means/sample SDs, event counts and step trajectories were recomputed directly from the provided CSV/JSON exports. Runtime verified from `console.log`.
- Architecture descriptions are based on the implemented design and previously inspected source interfaces; the final local unpushed code was not independently re-audited for this document. Check final source/configs for exact dimensions, loss reduction and names when finalizing technical prose. Earlier 005/006 intermediate-run values are not independently verified by the provided raw files; do not use them as formal results without retrieval.

## 14. Final draft accuracy checklist

- [ ] Clearly distinguish supplied candidates from unrestricted ARC program synthesis.
- [ ] Explain that the query grid is produced by executing the final selected program, not neural pixel prediction.
- [ ] Distinguish exact symbolic filtering, symbolic evidence features and learned factorized evidence.
- [ ] Use the correct 004/009/010–015 experiment identifiers and values; distinguish percentage points from percentages.
- [ ] Keep final-only and revision-aware objectives distinct from stateless/additive/persistent mechanisms.
- [ ] State that both global and candidate recurrent states reset in the stateless/additive variants.
- [ ] Explain that color-only retains geometric alignment; 011's 0.05 pp lead is not established superiority.
- [ ] Define KL direction, target entropy and conditional recovery counts; use the fixed cohort for trajectory figures.
- [ ] Do not mislabel masking-seed variation as independent training variance, or masking features as corrupting original grids.
- [ ] Do not claim statistical significance, independent variation of T and K, or equivalence of near-ceiling models.
- [ ] Do not report deferred controls as completed; prominently disclose missing hard-label supervision control and single-seed final training.
- [ ] Verify every citation, equation, metric, figure axis/denominator, configuration and repository path against actual sources before submission.

## 15. After drafting: repository and documentation cleanup

Freeze the experiment-producing implementation until the report is reviewed. Preserve source commit, snapshot manifest, key configs, model results and experiment logs. Review existing documentation before adding new files: README should explain purpose and reproduction quick start; architecture/dataset docs should describe the actual final model and constrained task; experiment log should preserve negative and ceiling controls; results documentation should contain the authoritative final tables and limitations. Avoid deleting old architectures or checkpoints required to reproduce comparisons. Do not undertake broad refactors before the deadline. After the report is correct, audit tracked/ignored artifacts, update docs, run tests, review the merge to main and tag the reproducible report state.
