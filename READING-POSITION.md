# Reading amendment 1 (position) of marmoset-order-test (graded 2026-11-28)

MV2 of Munim, Inc. (mv2@munimtech.com). Made with AI agents working in his name; no human expert
has checked this reading. Text CC BY 4.0.

**Registered verdict: SECOND_ORDER_BEYOND_POSITION** (p_T6 = 0.008 <= 0.05). The call two back
adds predictive information beyond the session, looping and position of a call. But nearly all of
the published second-order advantage (Bosshard et al. 2024, R Soc Open Sci 11:240218) comes from
position alone: a first-order model that only knows whether it is predicting the second call of a
sequence reaches **97.8%** of the order-2 gain (296.65 of 303.20 nats). What is left beyond
position is 6.55 nats over 5,801 sequences, and it turns negative (-3.99) when whole recording
sessions are held out. The authors' own reading (order 2 beats order 1 at all five smoothing
levels) fired in **every one** of 1,497 null worlds that had position effects and no second-order
dependence.

Amendment: [AMENDMENT-1-POSITION.md](AMENDMENT-1-POSITION.md) (registered 2026-11-25, before any
position-aware statistic was computed). Results: [results/position_results.json](results/position_results.json),
[results/RESULTS-POSITION.md](results/RESULTS-POSITION.md). Job marmoset-a1-v1 ran on MV2's own
runner on the Inspiron (Ubuntu), 2026-11-28 16:43-17:37 UTC, not the sealed container; same code,
pins (numpy 2.1.3) and registered seed. The gate confirmed that the amendment, code and tests were
public and byte-identical (MD5) before anything was computed; 10 unit tests passed; the OSF file
matched its size and MD5.

## Numbers

| quantity | value |
|---|---|
| sequences / calls / call types / sessions | 5,801 / 8,460 / 7 / 120 |
| D(alpha) = order 2 - order 1, leave one sequence out (alpha 0.0001 ... 1) | 157.52 / 210.34 / 261.93 / 303.20 / 293.57 nats |
| Dpos(alpha) = order 2 - position-aware order 1 | -100.21 / -61.18 / -23.15 / 6.55 / -1.23 nats |
| D_best; Dpos_best; position gain (best M1p - best M1) | 303.20; 6.55; 296.65 |
| position share of D_best | 0.978 |
| Dpos(alpha), leave one session out | -137.83 / -89.59 / -42.41 / -3.99 / -5.56 |
| H0c (session + position), 499 worlds: Dpos_best mean / max; p_T5 | -39.39 / -12.77; 0.002 |
| H0d (session + position + loops), 499 worlds: Dpos_best mean / max; p_T6 | -21.52 / 11.10; 0.008 |
| H0c with beta 10: Dpos_best max; p | -11.80; 0.002 |
| authors' test fired (H0c / H0d / H0c beta 10) | 499 / 499 / 499 of 499 |
| power (30% of real two-back contexts get their own row) | 198 of 200 (0.99) |

## Predictions, graded

| id | prediction | prior | outcome | Brier |
|---|---|---|---|---|
| P1 | order 2 beats M1p at all five alphas | 0.65 | false (4 of 5 negative) | 0.4225 |
| P2 | p_T5 <= 0.05 | 0.65 | true (0.002) | 0.1225 |
| P3 | p_T6 <= 0.05 | 0.60 | true (0.008) | 0.1600 |
| P4 | position share of D_best >= 0.5 | 0.35 | true (0.978) | 0.4225 |
| P5 | authors' test fires in >= 30% of H0c worlds | 0.40 | true (1.000) | 0.3600 |
| P6 | power >= 0.8 | 0.80 | true (0.99) | 0.0400 |

Mean Brier 0.255 (sum 1.5275 over 6). We underrated how much of the effect position carries (P4)
and how blind the published test is to it (P5).

## What it means

Both verdicts stand as registered: SECOND_ORDER_SURVIVES (PLAN.md; session pooling and loops do not
explain the effect) and now SECOND_ORDER_BEYOND_POSITION. Together they say: there is a small,
statistically clear dependence on the call two back, but the large "second-order" effect in the
paper is mostly a positional template (what marmosets say as the second call of a sequence differs
from what they say later). The test used in the paper cannot tell the two apart: it fired in 100% of
worlds with position and no second-order rule. The remaining dependence is small (2% of the
published gain) and not stable across sessions held out whole, so how much of it is a real rule
over calls is still open.

## Limits

- Position has two levels (second call; later calls). A finer split might absorb part of the
  6.55-nat residual; it was not registered and is not tested here.
- Sessions, not animals, are the blocks; the leave-one-session-out numbers are descriptive.
- The data are the authors' (OSF 4x6ed) and are not redistributed; only summary statistics are.
- Run on MV2's own runner, not the sealed container.
- No author has been contacted.
