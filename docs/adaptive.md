# Sampling the next accepted particle

Let the box have side $L$ and the particle have unit area. A trial is a uniform position and an independent uniform orientation. The angle has normalized measure $d\theta/\Theta$ on one rotation period. Fix the accepted configuration. Write $F$ for the remaining set of allowed poses, with measure $f$.

## Why the next position is uniform on the free set

For any measurable $A\subseteq F$, let $Q$ be the next accepted pose and $W$ the number of proposals up to and including this acceptance. For $f>0$,

$$
\Pr(Q\in A,W=w)=(1-f/L^2)^{w-1}\,\frac{|A|}{L^2},\qquad w=1,2,\ldots .
$$

The failed proposals leave the configuration unchanged. Summing over $w$ gives $\Pr(Q\in A)=|A|/f$. Consequently the waiting count and accepted pose are conditionally independent given the configuration.

The adaptive solver maintains an envelope $E$ containing $F$. It draws a pose uniformly in $E$ by choosing a cell in proportion to its measure and then choosing a point within that cell. If the trial is blocked, the solver may tighten the envelope before the next draw. For disks, a boundary cell can be clipped by exclusion arcs. If its stored weight is $u$ and its newly computed area is $a\leq u$, the draw survives with probability $a/u$ and the accepted point is uniform on the clipped region. The effective proposal area is the sum of the current sampling bounds, including any bucket ceilings.

For any current bound $f\le V\le L^2$, a weighted draw succeeds in $A$ with probability $|A|/V$. Imagine that each raw trial first triggers such a draw with probability $V/L^2$. Then the probability of accepting in $A$ on that trial is exactly $|A|/L^2$. This holds conditionally on every previous rejection, even if the partition changes. The skipped trials and the draw itself are counted by a geometric random variable with parameter $V/L^2$ on $1,2,\ldots$. A failed draw still counts. Discarding a cell is valid only when every pose in it is blocked, up to sets of zero measure. Reapplying the same argument after each acceptance gives the ideal RSA law.

## Selecting a sampler and observing the process

The [automatic choice](../USAGE.md#automatic-selection) is fixed before drawing the first proposal. For each fixed input and each admissible sampler, the conditional law of the next accepted pose is the same uniform law on $F$. Starting from the empty box and applying this identity after each acceptance gives the same law for the ordered poses and hence for the terminal coverage. Selecting the fastest *realization* after seeing the trials would require a different argument.

For the standard particle solver, a time $t$ specifies $\mathrm{round}(t L^2)$ raw proposals. When $m$ equal cells of normalized measure $v$ remain active, each original trial reaches the active list with probability $p=mv/L^2$. An independent geometric draw counts the raw proposals up to and including that trial. The count uses the volume **before** the trial, including when the trial is rejected. Reading the coverage at additional counts leaves the sequence of poses unchanged.

## Physical time

With a Poisson proposal rate of one per unit area, interarrival times are independent exponentials with rate $L^2$. If a waiting interval spans $w$ proposals, its duration has the conditional distribution

$$
\Delta t\mid W=w \sim \mathrm{Gamma}(\text{shape}=w,\text{rate}=L^2).
$$

The solver adds up proposal counts before drawing this time increment. If the uniform stage ends after several rejected trials, those rejections belong to the next successful interval. The clock uses a separate random stream, so enabling it leaves the sequence of centers and orientations unchanged for the same solver and configuration settings.

## Several neighbors can rule out a cell together

Consider a trial centered at $c$ with rotation $R$, and a point $p$ in the closure of a placed particle's interior. Suppose an inscribed polygon of the trial particle has only one face through which $p$ could escape over the entire cell. Avoiding overlap requires $n_i\cdot R^T(p-c)\ge b_i$, with outward unit normal $n_i$ and offset $b_i$ in body coordinates. A second point $q$ may have a corresponding condition for face $j$. If $\lVert c-c_0\rVert\le h$, both conditions require

$$
b_i+b_j \le
\tfrac12\lVert n_i-n_j\rVert\,\lVert p-q\rVert
+\tfrac12\lVert n_i+n_j\rVert
\left(\lVert p+q-2c_0\rVert+2h\right).
$$

This follows by adding the conditions and grouping their sum into a midpoint and a difference. When $n_i=-n_j$, translation drops out. For opposite sides of a unit square the two points must then be at least one unit apart. This test requires ruling out escape through all other faces first. For a concave particle the polygons used for these tests must lie inside the material, with their offsets kept relative to the same rotation center.

## Numerical scope

The derivation assumes exact geometry and independent continuous sampling. The implementation uses finite random words and floating-point arithmetic. The disk clipper has a higher-precision fallback for difficult intersections. The final overlap check tests accepted particles. Proving that the free region is exhausted is a separate task. An incomplete or unresolved box must stay visible in the output, and the batch has no reported saturation mean.

The same seed fixes the random stream for a particular sampling algorithm. Sampling directly in the box and sampling a cell first use the stream differently. Compare matched raw proposals for decision tests, and independent ensembles for distribution tests.
