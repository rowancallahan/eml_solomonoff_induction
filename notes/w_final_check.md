# Check of the final block of w = 1/2 (50% prior on plain linear terms), 23 December
Checked: mild-symbolic 8301b4e0; raw rows runner-8 5fd77ca, runner-9 eda3e92, runner-10 16aff11f. Script: `audit/w_regrade.py`.

**No difference found. All five marks hold; the strict form of mark 1 fails, as reported.**
- Complete: 400 rows, 810,300-810,499 in both arms, no double; both arms of a set on the same host. The graded copies are the raw files byte for byte.
- All 400 equations graded again from the printed text: 0 differences in 12 fields. Marks recomputed: error +.0154 [+.0052, +.0255], right +1.7 [-.6, +4.1] (80%), hidden terms 105 -> 102 of 146, false symbolic per linear set .04 -> .00, median time -2%.
- Code: **the rows carry no code hash.** `full_w.sh` checks it before the run (fb463969a46f7dd7). Checked here instead: 12 quick sets, both arms, from all three hosts, fitted again with that code: 24 of 24 the same equation, log posterior equal to the last digit. Only fits under 15 s; the long ones depend on the deadline and were not repeated.
- Graded once: the session's log shows one run of the report, 22:52:30 UTC, after the last raw push (22:52:19). The hosts' rows already contain the grade of each fit, so "ungraded" there means not summed up; whether a host looked was not checked.

What to know when deciding:
- The gain in error hangs on few sets: without the 2 largest gains the estimate is .0101, without 3 it is .0080 and the 80% interval includes 0. The largest single change is a loss (810447, -.99).
- Only the error is ahead. Right answers are open, and smaller than in development (+1.7 against +5.0 points).
- The amount was fixed at .01, not max(.01, 10% of our gap to the leader), because no other package ran on this block. The estimate .0154 would fall short only with a gap above .154, and our whole error is .138. So this cannot change the mark.
- **The known harm is not in the marks:** nearly linear laws 65 -> 60 right of 96 (step 1), behind.
- Tested on a331ec8 only.
