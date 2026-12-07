# Pukara: Engineering Asymmetry in Data Extraction

*Research seed — December 6, 2026*

## Motivation

Conventional data security emphasizes preventing unauthorized access. Pukara begins with a different assumption: the underlying data repository is untrusted, and its complete contents may eventually be compromised.

Acquiring data, however, is not equivalent to acquiring actionable information.

Can we increase the cost of converting compromised data into useful information without substantially increasing the cost of legitimate operations?

## Central hypothesis

Inexpensive, installation-specific representation transformations can disproportionately increase adversarial information extraction costs while preserving legitimate computational utility.

Furthermore, compositions of these transformations may provide greater protection than their individual contributions suggest, and installation-specific diversity may reduce an adversary's ability to amortize extraction costs across compromises.

## Design principle

Preserve the mathematical properties necessary for legitimate computation while minimizing the information exposed by their representation.

Encryption is one mechanism for achieving this objective, but it is not the only one.

## Initial experiment

Generate synthetic relational datasets containing realistic personal information, statistical distributions, and inter-field relationships.

Construct equivalent repositories using progressively transformed representations:

- **T0:** Conventional labelled plaintext.
- **T1:** Opaque field and table identifiers.
- **T2:** Installation-specific identifiers.
- **T3:** Installation-specific column permutations.
- **T4:** Installation-specific value bijections preserving required comparison properties.
- **T5:** Selective field encryption.

Evaluate both individual transformations and selected compositions to distinguish their contributions and interactions.

Generate multiple independently transformed installations of the same application, using separate but statistically comparable datasets.

## Adversarial model

Assume the adversary has obtained the entire repository, including schemas, indexes, constraints, and stored values.

The adversary knows the transformation algorithms and application domain but does not possess installation-specific mappings or cryptographic keys.

Use AI-based adversaries with controlled resource budgets to attempt semantic reconstruction and actionable information recovery.

Evaluate both independent compromises and sequential compromises in which the adversary retains knowledge acquired from previous installations.

## Measurement instrument

Develop reusable metrics for:

| Dimension | Measurement |
|---|---|
| Semantic recovery | Correct identification of field meanings |
| Value recovery | Correct reconstruction of original values |
| Associative recovery | Correct reconstruction of meaningful relationships |
| Effective extraction | Correctly recovered, semantically meaningful information |
| Adversarial expenditure | Compute, tokens, elapsed time, monetary cost |
| Attack amortization | Reduction in extraction cost across installations |
| Legitimate utility | Query correctness and supported operations |
| Defensive expenditure | Runtime, storage, and administrative overhead |

Measure information recovery as a function of adversarial expenditure, rather than exclusively measuring final recovery accuracy.

Measure incorrect inferences separately. Information that is confidently misinterpreted should not count as successful extraction.

## Evaluation

The principal objective is to identify transformations offering favourable marginal asymmetry:

**Additional adversarial extraction cost / additional legitimate operational cost**

Avoid prematurely collapsing all costs and benefits into a single scalar. Identify the Pareto frontier across protection, performance, and query expressiveness.

Preregister the hypotheses, resource budgets, scoring methodology, and stopping conditions before executing the extraction experiments.

Preserve experimental artifacts and results using Tessera.

## Scope

The initial experiment does not require homomorphic encryption, production deployment, or changes to existing database engines.

It should be small enough to design, execute, and document within several days.

The measurement instrument should subsequently accommodate searchable encryption, homomorphic encryption, access-pattern protection, stronger adversaries, and additional representation transformations.

## Value of a negative result

If contemporary AI systems reconstruct transformed repositories at negligible incremental cost, the experiment establishes limitations of inexpensive semantic obfuscation.

If extraction costs increase substantially while legitimate utility remains largely unchanged, the experiment identifies useful asymmetric defensive mechanisms.

Either outcome produces a reusable instrument for investigating the economics of data protection.

## Guiding question

Given a fixed legitimate-use overhead budget, how much can we reduce the economic value of compromising a data repository?

The objective is not to make information inaccessible.

It is to make legitimate information retrieval economically advantageous relative to illegitimate information extraction.

