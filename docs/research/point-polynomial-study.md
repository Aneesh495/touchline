# Exact synthetic point-vector polynomial study

This standalone finite combinatorics exercise works on integer labels, not
teams or real schedules. Its factors encode formal pair interactions with
three outcome terms and bounded integer multiplicities. It does not estimate
probabilities, predict winners, use real events, or advise on wagers.

For pair i,j, default contributions are (3,0), (1,1), and (0,3). Its formal
polynomial is the sum of the corresponding monomials, with supplied
nonnegative integer weights. Multiplying the factors counts each resulting
point vector, preserving coefficients exactly. Arbitrary canonical subsets of
the complete pair graph are supported for two through six labels. Distinct
integer weights count multiplicities rather than measured frequencies.

The native Python recurrence aggregates equal exponent vectors after every
factor; independent literal enumeration checks every coefficient over all
64 four-label pair subgraphs under three scoring laws, and a full five-label
graph of 59,049 labelled terms. Work means previous states times enabled
terms. An exhausted bound yields explicit unknown with no partial
coefficients. The empty product is the unique zero vector with coefficient 1.

The remaining sections describe the order spectrum, detached verification,
and isolated offline interface.

## Exact order and tied-rank intervals

The rank spectrum assigns each formal label a one-based interval from one
plus the number of strictly larger coordinates to the number of greater-or-
equal coordinates. It does not fabricate an ordering among tied labels.
For each pair it separately counts less, equal and greater mass. An optional
condition restricts the exact total point sum; an unattainable condition
has zero mass, whereas an incomplete polynomial is rejected.

The independent literal-vector oracle sorts each small point vector and
obtains tie endpoints by first and last index, rather than the producer's
comparisons. Five-label full-graph symmetry preserves every label's
rank-interval spectrum and pair-order reversal. No predicted future
outcomes or probabilities are implied.

## Detached coefficient-chain certificates

The certificate records the canonical initial monomial and all coefficient
rows after each factor, including the transition count. A separate verifier
reconstructs each next stage from explicit translated terms, checks all
rows for strict order and positive integral mass, and rejects missing,
duplicate, spurious or altered coefficients. Its result is the verified
terminal polynomial; exhaustion of a work limit never exposes partial
mass as exact. On the full five-label graph the verifier checks 52,557
transitions and 21,978 terminal coefficients with total formal mass 59,049.
The certificate is a mathematical witness for its declared synthetic
instance, not an empirical outcome or a claim about real events.

## Offline source archive and CLI

The isolated source archive includes only this mathematical study, its
tests and licensing information. No full project dependencies or external
data are needed. From the repository root:

    python scripts/package_point_study.py point-study.zip

Extract the archive in a separate directory. The same package script and
source files reproduce identical archive bytes. Write this canonical
one-line instance to `instance.json` with a trailing newline:

    {"factors":[{"left":0,"right":1,"weights":[1,1,1]}],"labels":2,"points":[3,1,0]}

Run from the extracted directory:

    PYTHONPATH=src python -m touchline.analysis.point_cli proof instance.json > proof.json
    PYTHONPATH=src python -m touchline.analysis.point_cli verify proof.json
    PYTHONPATH=src python -m unittest discover -s tests -p 'test_point_*.py'

The verifier prints the coefficient count, exact mass, tied-rank intervals,
pair-order marginals and transition count. An optional `--total` conditions
only the rank summary. Canonical JSON is sorted, compact UTF-8 with a
trailing newline; malformed or noncanonical documents, mismatched chain
steps, and exhausted bounds yield explicit nonzero status without partial
standard output. The input/output document cap is 32 MiB. This is an
offline integer-label finite polynomial study, not software for real-world
event prediction, data ingestion or wagering.
