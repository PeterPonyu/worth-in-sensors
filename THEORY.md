# Two results behind the measurements

## 1. Evidence grows with cost

Readings y₁, y₂, … arrive one after the other. The truth is **any** distribution p of the readings with finite variances and a density. The law is a Gaussian model q with mean zero.
Before reading i

- the law predicts mᵢ and expects the squared error vᵢ (fixed by the covariance of q);
- its real mean squared error is eᵢ = E(yᵢ − mᵢ)²;
- tᵢ is the smallest mean squared error of any *linear* prediction from the readings before.

**Theorem.** For every number of readings n

  E log [ p(y₁…yₙ) / q(y₁…yₙ) ]  ≥  ½ Σᵢ log(eᵢ / tᵢ).

The left side is the expected log evidence for the truth over the law. The right side is the cost of the law so far: how much larger its error was than the smallest one possible, on a log
scale, added up. The bound holds for every region, every law and all places of the sensors.

*Proof.* By the chain rule E log q = −½ Σᵢ [log 2πvᵢ + eᵢ/vᵢ]. Let ỹᵢ be yᵢ minus its best linear prediction. The map y → ỹ is triangular with ones on the diagonal, so it keeps
volumes, and E log p(y) = −h(y) = −h(ỹ) ≥ −Σᵢ h(ỹᵢ) ≥ −½ Σᵢ [log 2πtᵢ + 1], because joint entropy is at most the sum of the entropies and the normal distribution has the largest
entropy for a given variance. Subtracting,

  E log p/q ≥ ½ Σᵢ [log(vᵢ/tᵢ) + eᵢ/vᵢ − 1] ≥ ½ Σᵢ log(eᵢ/tᵢ),

since log v + e/v is smallest at v = e. ∎

**How long can it take?** Let the alarm compare the law with a mixture that contains the truth with weight w and go off when the Bayes factor exceeds 1/α; if the law holds, that
happens with probability at most α. If the law's error is f times the smallest one possible at every reading, the expected log evidence passes the threshold after at most
2 log(1/(αw)) / log f readings. For α = 0.05, w = 1: 27 readings at 1 dB, 9 at 3 dB. With w = 1/7 (seven sizes of the leak): 43 and 15.

**Scope.** The theorem is about expectations, and it compares with the truth: a leak that is unlike everything in the mixture gathers evidence more slowly.

*Related:* learning curves of a Gaussian process with the wrong prior go back to [Sollich 2001](https://arxiv.org/abs/cond-mat/0106475); `turning.py` computes them for two priors at once.

*Close to:* the prequential view (Dawid; Rissanen) and [van Erven, Grünwald and de Rooij 2012](https://academic.oup.com/jrsssb/article/74/3/361/7075307), who use the accumulated
predictions of two models to choose between them.

## 2. There is a turning point, and it recedes as the leak shrinks

The field is f = g + √ε h: g obeys the law, h does not, ε is the size of the leak. The region D is compact without isolated points, and mean errors are averages over D. g and h are
independent, with mean zero and continuous covariances K_g and K_h. With probability one g lies in H, a closed linear space of square-integrable fields, and δ² = E dist(h, H)² > 0.
Sensors, dense in D, read f with independent noise of variance s² > 0. *Exact* predicts with K_g, *free* with K_g + K_h, both with this noise, and at every n the two predictions
differ on a part of D.

**Proposition.**

1. For every ε > 0 there is an n from which on *exact* has the larger mean error.
2. For every N there is an ε_N > 0 such that *exact* is ahead at all n ≤ N for every ε < ε_N. So the turning point goes to infinity as ε → 0.

*Proof.* (1) For every place x and direction a, K_g(·, x)a = E[g(·) aᵀg(x)] is a mean of elements of H and lies in H. A prediction of *exact* is a finite sum of such functions, so its
mean error is at least ε δ² for every n. The weights of *free* are fixed, and the error of a prediction with fixed weights grows with the covariance and the noise. As
K_g + εK_h ≤ c (K_g + K_h) with c = max(1, ε), its error at x is at most c Vₙ(x), where Vₙ(x) is the error that it expects of itself. That is the smallest one of all linear predictions for a
field F with covariance K_g + K_h, so no larger than that of the mean of the k nearest sensors: max E|F(x) − F(xᵢ)|² + s²/k for each component. k can grow while these sensors approach x,
so Vₙ → 0, and its average over D as well. From some n on it stays below ε δ²/c.
(2) At ε = 0 *exact* uses the true covariance and is the only best linear prediction. *Free* has other weights on a part of D, so its mean error is larger. Both mean errors are affine in
ε for fixed n, so the order stays for small ε. ∎

The proposition says *that* there is a turning point. Where it lies, `turning.py` computes, from the covariances and the places of the sensors.
