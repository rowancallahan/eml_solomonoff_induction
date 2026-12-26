# A guard against runaway predictions (theory; nothing fitted, nothing changed)
**Facts** (stored equations, notes/real_loss.md). In 13 of 585 folds a prediction lies more than 10 sd from the mean. The worst row of 7 of them is INSIDE the training range of every input used; 6 are outside. Two of the 6 (mu284) are right to be large: predicted +11.1 and +10.6 sd, true +14.4 and +11.5. The rest are products, ratios, near poles, and exponentials of sums that take values at combinations of inputs no training row had.

**Why the likelihood cannot help.** Two equations with the same values on the training rows have the same likelihood, whatever they do between and beyond the rows. Only the prior, or an honest width, can tell them apart.

| form | changes answers at rows inside the box? | catches | honest exponential growth |
|---|---|---|---|
| **A. predictive distribution**, one equation | no | nothing in the answer: for an additive output its centre is today's prediction (up to N/(N+1)). It only shows the width s sqrt(1 + h), h = g'(G'G)^-1 g of the new row. Behind exp the mean is infinite once s is integrated (Student tails), so the median, today's answer, has to stay | kept, with a growing width |
| **B. today's box rule applied to new rows** | no | the 6 outside at best, not the 7 inside. Replacing all outside rows by lasso gains nothing: -.001 [-.018, +.014] | refused or flagged, though it may be right |
| **C. prior on the range of the mean function** over the box | **yes, through the choice of equation** | those inside whose equation is large somewhere in the box; none outside | kept: a monotone curve takes its extremes at the ends of the data, no charge |
| D. cut at the range of the training y | no rule about the equation | most | **destroyed**: flat beyond the largest y (mu284's two predictions stay just below it, so they would pass) |

**Proposal: C, with A as the printed width.** rho = (max f - min f over the box) / (max f - min f over the training rows) >= 1, on the scale of y, output included. Prior density rho^-2, proper: charge 2 ln rho. Today's rule "finite on the box" is the case that charges nothing for rho < infinity and forbids infinity; C continues it, no new kind of rule. Like the g-prior it uses the training inputs, not y.
- f = one plain input, or any monotone curve of one input: rho = 1, charge 0.
- Sum of K unrelated inputs of equal size: rho about sqrt(K); K = 10 costs about 2.3 nats. So C also charges inputs, mildly, and we already use too few on wide sets.
- exp of a sum with large opposite coefficients of correlated inputs (the NIR equation): the corner of the box is far from every row, ln rho is of the order of the exponent's range there, tens to thousands of nats. Excluded in practice. The same sum without exp pays only 2 ln rho.

**The condition "must not change an answer inside the box" cannot be kept together with catching the 7 folds:** they are inside. What C can promise is less: equations with rho near 1 keep their scores, and an answer changes only when another equation explains the rows almost as well (within 2 ln rho) without the excursion. The condition should be read as: right terms on the family sets must not fall.

**Weak points**
- rho needs the range over a box, not a yes or no. Interval bounds exceed the true range when an input occurs twice; halving the box repairs that at a cost, and with 20 inputs it may stay loose. A loose bound would charge honest equations.
- The box ignores correlation. For 200 nearly equal inputs almost all of it is empty, so C charges harmless linear equations there too. A region that follows the data (rows with h at most the largest training h) avoids that, but NIR's worst row has h = .15 against .17 in training: it would pass. No region tried here separates all cases.
- The exponent 2 is a choice (the smallest whole power that is proper). It has to be fixed before any run.
- Outside the box no form above protects without also refusing true growth. There the honest output is the prediction, its width, and the words "outside the data", not another number.
- C is a change of the prior, separate from equation + background. Both at once would be two changes; the background may already remove some of the runaway by leaving less for the equation to explain, which is not known.
