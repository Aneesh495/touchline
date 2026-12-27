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

Remaining scope: exact tied-rank intervals and pair-order marginals,
independent detached transition verification, and an isolated reproducible
offline package. This first milestone is not a claim those are complete.
