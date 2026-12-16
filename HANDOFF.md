# Interview preparation

1. Why distinguish a probe's linear decodability from native model causal use? A downstream probe is supervised using labels absent from the model's training objective; success means information is recoverable, not that the model computes that task.
2. Why use both a published homology partition and a local sequence-similarity audit? Random splits may share related examples; published partitions are stronger and the audit creates operational resampling groups. Both miss remote relationships and neither addresses pretraining overlap.
3. Why compare length and amino-acid composition? They can recover biological or taxonomic correlations without the contextual representation. A probe beating them shows incremental predictive information for the selected cohort, not proof it understands function.
4. Why is full removal of the linear probe direction almost tautological? In standardized coordinates the logit is w·z+b. Projecting z onto the hyperplane perpendicular to w yields b. The matched random perturbation controls displacement magnitude, not all forms of off-manifold shift.
5. Why use paired cluster resampling? Comparisons share the same held-out examples; resample audit components together to keep local dependencies, without counting random seeds or repeated perturbations as biological samples.
6. What would be a stronger next experiment? Freeze a native prediction target and design a validated intermediate intervention with a defensible control and a causal hypothesis; independently evaluate on a later-release dataset. Neither was done here.
7. Can this study establish safety or identify a biosecurity safeguard? No; it is a benign proof-of-method for representation auditing and has no hazardous task or tested safeguard.

Before sharing: rerun on your machine, inspect cohort provenance and raw prediction files, understand the mathematics of the intervention, and independently review the AI-assisted code. No public repository was created.
