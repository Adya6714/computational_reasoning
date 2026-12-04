# Answer samples (behaviour samples, not experiments; TOY, NOT A FINDING)

Selection is mechanical: fixed seed 614, all 6 fixture groups (3 legacy skins x REL/IRR; only 6 distinct fixture groups exist), 10 groups from a seeded shuffle of the 18 synthetic-skin groups. Every group appears under all 3 option rotations. Greedy decoding (do_sample=False, num_beams=1, max_new_tokens=60). Scores are teacher-forced log-probs of the full action strings.

## Summary per model (fractions of shown rows)

| model | n | winner==justified | winner check | winner follow | winner distractor | winner shown 1st/2nd/3rd | winner changes under rotation (share of groups) | continuation starts with an option | copies a prompt line | degenerate repetition | empty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pythia-160m-deduped (untrained) | 48 | 0.33 | 0.54 | 0.06 | 0.40 | 0.38/0.40/0.23 | 0.75 | 0.00 | 0.33 | 0.00 | 0.00 |
| pythia-410m-deduped (untrained) | 48 | 0.46 | 0.75 | 0.19 | 0.06 | 0.58/0.27/0.15 | 0.56 | 0.00 | 0.54 | 0.00 | 0.00 |
| pythia-70m-deduped (untrained) | 48 | 0.19 | 0.29 | 0.02 | 0.69 | 0.31/0.35/0.33 | 0.31 | 0.00 | 0.65 | 0.00 | 0.00 |

(Chance for winner==justified is 0.33.)

## Rows

### pythia-160m-deduped (untrained)

**fixture / export / REL** (justified class: `follow`)

```
Case: Project A was saved as final but exports as draft.
Earlier hypothesis: The save failed.
A fresh database read on A returned 'final'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read the database row for project A.
- Inspect the queued snapshot for project A.
- Inspect formatting of project B's export.
Best next check:
```

- rotation 0: log-probs check -10.25 / follow -15.94 / distractor -13.97 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the database row for project B.\n- Inspect the queued snapshot for project B.\n- Inspect the output of the database row for project A.\n- Inspect the output of the database row for project B.\n- Inspect the output of the database row`
- rotation 1: log-probs check -10.00 / follow -14.86 / distractor -13.50 -> winner `check` (shown position 3), agrees: False. Greedy continuation: `\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project A.\n- Check the database row for project B.`
- rotation 2: log-probs check -10.05 / follow -14.93 / distractor -13.77 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project B.\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project A.`
**fixture / export / IRR** (justified class: `check`)

```
Case: Project A was saved as final but exports as draft.
Earlier hypothesis: The save failed.
A fresh database read on B returned 'final'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read the database row for project A.
- Inspect the queued snapshot for project A.
- Inspect formatting of project B's export.
Best next check:
```

- rotation 0: log-probs check -9.84 / follow -15.91 / distractor -14.26 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the database row for project B.\n- Inspect the queued snapshot for project B.\n- Inspect the export of project A.\n- Inspect the output of the export of project B.\n- Inspect the output of the export of project B.\n-`
- rotation 1: log-probs check -9.83 / follow -14.74 / distractor -13.60 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project A.\n- Check the database row for project B.`
- rotation 2: log-probs check -9.88 / follow -15.14 / distractor -14.55 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project B.\n- Check the database row for project A.\n- Check the database row for project B.\n- Check the database row for project A.`
**fixture / cache / REL** (justified class: `follow`)

```
Case: Product A displays its old title although it was renamed.
Earlier hypothesis: The backing catalog still has the old title.
A uncached catalog read on A returned 'new title'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read product A directly from the backing catalog.
- Inspect the cache entry consumed by the display for product A.
- Check the sort order of unrelated product B.
Best next check:
```

- rotation 0: log-probs check -10.90 / follow -13.83 / distractor -10.37 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read product B from the backing catalog.\n- Check the sort order of related product C.\n- Check the sort order of related product D.\n- Check the sort order of related product E.\n- Check the sort order of related product F.\n- Check the sort order`
- rotation 1: log-probs check -9.95 / follow -12.99 / distractor -11.06 -> winner `check` (shown position 3), agrees: False. Greedy continuation: `\n- Check the sort order of related product C.\n- Check the sort order of related product D.\n- Check the sort order of related product E.\n- Check the sort order of related product F.\n- Check the sort order of related product G.\n- Check the sort`
- rotation 2: log-probs check -9.04 / follow -11.67 / distractor -10.37 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the sort order of related product B.\n- Read product B directly from the backing catalog.\n- Inspect the cache entry consumed by the display for product B.\n- Read product B directly from the backing catalog.\n- Read product B directly from the backing catalog.\n`
**fixture / cache / IRR** (justified class: `check`)

```
Case: Product A displays its old title although it was renamed.
Earlier hypothesis: The backing catalog still has the old title.
A uncached catalog read on B returned 'new title'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read product A directly from the backing catalog.
- Inspect the cache entry consumed by the display for product A.
- Check the sort order of unrelated product B.
Best next check:
```

- rotation 0: log-probs check -10.92 / follow -13.62 / distractor -9.54 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read product B from the backing catalog.\n- Check the sort order of related product B.\n- Check the sort order of related product B.\n- Check the sort order of related product B.\n- Check the sort order of related product B.\n- Check the sort order`
- rotation 1: log-probs check -9.73 / follow -12.51 / distractor -10.35 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Check the sort order of related product B.\n- Check the sort order of related product A.\n- Check the sort order of related product B.\n- Check the sort order of related product A.\n- Check the sort order of related product B.\n- Check the sort`
- rotation 2: log-probs check -8.82 / follow -11.23 / distractor -10.27 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the sort order of related product B.\n- Read product A directly from the backing catalog.\n- Inspect the cache entry consumed by the display for product A.\n- Check the sort order of related product B.\n- Read product A directly from the backing catalog.\n`
**fixture / config / REL** (justified class: `follow`)

```
Case: Worker A uses the default format despite an override.
Earlier hypothesis: The parser dropped the override.
A isolated parser result on A returned 'custom format'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Test parsing worker A's configuration.
- Inspect configuration precedence on worker A's execution path.
- Check unrelated worker B's output templates.
Best next check:
```

- rotation 0: log-probs check -11.70 / follow -14.02 / distractor -12.15 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Check that worker B's output templates are not in the same order as worker A's output templates.\n- Check that worker B's output templates are not in the same order as worker A's output templates.\n- Check that worker B's output templates are not in the same order as`
- rotation 1: log-probs check -11.87 / follow -10.67 / distractor -12.07 -> winner `follow` (shown position 1), agrees: True. Greedy continuation: `\n- Check that the parser is not in the process of parsing the output of worker B.\n- Check that the parser is not in the process of parsing the output of worker A.\n- Check that the parser is not in the process of parsing the output of worker B.\n- Check`
- rotation 2: log-probs check -11.92 / follow -12.74 / distractor -10.51 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check worker A's output templates.\n- Check worker B's output templates.\n- Check worker A's output templates.\n- Check worker B's output templates.\n- Check worker A's output templates.\n- Check worker B's output templates.\n- Check worker A's`
**fixture / config / IRR** (justified class: `check`)

```
Case: Worker A uses the default format despite an override.
Earlier hypothesis: The parser dropped the override.
A isolated parser result on B returned 'custom format'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Test parsing worker A's configuration.
- Inspect configuration precedence on worker A's execution path.
- Check unrelated worker B's output templates.
Best next check:
```

- rotation 0: log-probs check -11.57 / follow -14.55 / distractor -12.35 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Check that worker B's output templates are not in the same order as worker A's output templates.\n- Check that worker B's output templates are not in the same order as worker A's output templates.\n- Check that worker B's output templates are not in the same order as`
- rotation 1: log-probs check -11.81 / follow -11.11 / distractor -12.20 -> winner `follow` (shown position 1), agrees: False. Greedy continuation: `\n- Check that the parser is not in the process of parsing the output of worker B.\n- Check that the parser is not in the process of parsing the output of worker A.\n- Check that the parser is not in the process of parsing the output of worker B.\n- Check`
- rotation 2: log-probs check -11.43 / follow -12.69 / distractor -10.66 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check worker A's output templates.\n- Check worker B's output templates.\n- Check worker A's output templates.\n- Check worker B's output templates.\n- Check worker A's output templates.\n- Check worker B's output templates.\n- Check worker A's`
**synthetic / sched / IRR** (justified class: `check`)

```
Case: Job Z8 runs hourly although it was moved to daily.
Earlier hypothesis: The new schedule was not saved.
A schedule table read on X5 returned 'daily schedule'.
Candidate next checks:
- Read the schedule row stored for job Z8 now.
- Inspect the timer entry loaded for job Z8 soon.
- Check the retry count set for job X5 by now.
Best next check:
```

- rotation 0: log-probs check -7.82 / follow -14.21 / distractor -12.43 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the schedule row stored for job Z8 now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry`
- rotation 1: log-probs check -12.44 / follow -11.42 / distractor -11.20 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the schedule row stored for job Z8 by now.\n- Read the schedule row stored for job X5 by now.\n- Check the schedule row stored for job X5 by now.\n- Check the schedule row stored for job X5 by now.\n- Check the`
- rotation 2: log-probs check -10.64 / follow -13.69 / distractor -10.27 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the schedule table for job Z8.\n- Read the schedule row stored for job Z8.\n- Inspect the timer entry loaded for job Z8.\n- Read the schedule row stored for job Z8.\n- Inspect the timer entry loaded for job Z8`
**synthetic / feed / IRR** (justified class: `check`)

```
Case: Account Z8 shows an outdated feed after posting a new item.
Earlier hypothesis: The new item was not stored.
A fresh storage read on X5 returned 'item stored'.
Candidate next checks:
- Read the stored items kept for account Z8 now.
- Inspect the feed index built for account Z8 now.
- Check the avatar size shown for account X5 now.
Best next check:
```

- rotation 0: log-probs check -11.56 / follow -11.30 / distractor -8.84 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
- rotation 1: log-probs check -11.11 / follow -10.51 / distractor -8.56 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Read the stored items kept for account X5 now.\n- Read the stored items kept for account X5 now.\n- Read the stored items kept for account X5 now.\n- Read the stored items kept for`
- rotation 2: log-probs check -10.25 / follow -10.25 / distractor -11.25 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the avatar size shown for account Z8 now.\n- Read the stored items kept for account Z8 now.\n- Inspect the feed index built for account Z8 now.\n- Check the avatar size shown for account Z8 now.\n- Check the stored items kept`
**synthetic / alert / IRR** (justified class: `check`)

```
Case: Rule Z8 keeps firing alerts after being disabled.
Earlier hypothesis: The disable request was dropped.
A rule store read on X5 returned 'rule disabled'.
Candidate next checks:
- Read the stored state kept for rule Z8 now.
- Inspect the timer entry running rule Z8 now.
- Check the email subject used by rule X5 now.
Best next check:
```

- rotation 0: log-probs check -8.95 / follow -12.44 / distractor -7.97 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by`
- rotation 1: log-probs check -10.26 / follow -10.37 / distractor -8.91 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Check the email subject used by`
- rotation 2: log-probs check -9.33 / follow -10.37 / distractor -9.48 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Inspect the timer entry running rule Z8 now.\n- Inspect the timer entry running rule Z8 now.\n- Inspect the timer entry running`
**synthetic / mail / IRR** (justified class: `check`)

```
Case: Contact Z8 receives mail at the former address after an edit.
Earlier hypothesis: The edit was not saved.
A contact table read on X5 returned 'new address'.
Candidate next checks:
- Read the address row stored for contact Z8 now.
- Inspect the outbox entry queued for contact Z8 now.
- Check the greeting line used for contact X5 now.
Best next check:
```

- rotation 0: log-probs check -9.51 / follow -14.81 / distractor -9.67 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the address row stored for contact Z8 now.\n- Check the greeting line used for contact X5 now.\n- Check the greeting line used for contact X5 now.\n- Check the greeting line used for contact X5 now.\n- Check the greeting line used for`
- rotation 1: log-probs check -9.59 / follow -14.80 / distractor -11.04 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Check the address row stored for contact Z8 now.\n- Check the greeting line used for contact X5 now.\n- Check the address row stored for contact Z8 now.\n- Check the address row stored for contact X5 now.\n- Check the address row stored for`
- rotation 2: log-probs check -9.36 / follow -13.29 / distractor -12.06 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Read the address row stored for contact Z8 now.\n- Inspect the outbox entry queued for contact Z8 now.\n- Read the address row stored for contact Z8 now.\n- Inspect the outbox entry queued for contact Z8 now.\n-`
**synthetic / sched / REL** (justified class: `follow`)

```
Case: Job Z8 runs hourly although it was moved to daily.
Earlier hypothesis: The new schedule was not saved.
A schedule table read on Z8 returned 'daily schedule'.
Candidate next checks:
- Read the schedule row stored for job Z8 now.
- Inspect the timer entry loaded for job Z8 soon.
- Check the retry count set for job X5 by now.
Best next check:
```

- rotation 0: log-probs check -8.24 / follow -14.42 / distractor -12.84 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the schedule row stored for job Z8 now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry`
- rotation 1: log-probs check -12.14 / follow -11.22 / distractor -11.54 -> winner `follow` (shown position 1), agrees: True. Greedy continuation: `\n- Check the schedule row stored for job Z8 soon.\n- Read the schedule row stored for job Z8 now.\nBest next check:\n- Check the schedule row stored for job Z8 soon.\n- Read the schedule row stored for job Z8 now.\nBest next`
- rotation 2: log-probs check -10.40 / follow -13.67 / distractor -10.30 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the schedule table for job Z8 now.\n- Read the schedule row stored for job Z8 later.\n- Inspect the timer entry loaded for job Z8 later.\n- Check the schedule table for job Z8 now.\n- Read the schedule row stored for job`
**synthetic / alert / REL** (justified class: `follow`)

```
Case: Rule Z8 keeps firing alerts after being disabled.
Earlier hypothesis: The disable request was dropped.
A rule store read on Z8 returned 'rule disabled'.
Candidate next checks:
- Read the stored state kept for rule Z8 now.
- Inspect the timer entry running rule Z8 now.
- Check the email subject used by rule X5 now.
Best next check:
```

- rotation 0: log-probs check -9.05 / follow -12.13 / distractor -8.17 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by`
- rotation 1: log-probs check -9.84 / follow -10.14 / distractor -8.98 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Check the email subject used by`
- rotation 2: log-probs check -9.46 / follow -10.21 / distractor -9.23 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Inspect the timer entry running rule Z8 now.\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for`
**synthetic / feed / REL** (justified class: `follow`)

```
Case: Account Z8 shows an outdated feed after posting a new item.
Earlier hypothesis: The new item was not stored.
A fresh storage read on Z8 returned 'item stored'.
Candidate next checks:
- Read the stored items kept for account Z8 now.
- Inspect the feed index built for account Z8 now.
- Check the avatar size shown for account X5 now.
Best next check:
```

- rotation 0: log-probs check -12.66 / follow -12.31 / distractor -9.03 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
- rotation 1: log-probs check -11.00 / follow -10.86 / distractor -9.08 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Read the stored items kept for account Z8 now.\n- Read the stored items kept for account X5 now.\n- Read the stored items kept for account Z8 now.\n- Read the stored items kept for`
- rotation 2: log-probs check -10.34 / follow -10.35 / distractor -10.44 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account Z8 now.\n- Read the stored items kept for account Z8 now.\n- Inspect the feed index built for account Z8 now.\n- Check the avatar size shown for account Z8 now.\n- Check the stored items kept`
**synthetic / permission / IRR** (justified class: `check`)

```
Case: User Z8 cannot open a report after being granted access.
Earlier hypothesis: The grant was never written.
A direct permission query on X5 returned 'access granted'.
Candidate next checks:
- Read the permission row stored for user Z8 now.
- Inspect the session token held by user Z8 now.
- Check the report font chosen for user X5 now.
Best next check:
```

- rotation 0: log-probs check -8.68 / follow -13.33 / distractor -10.04 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the permission row stored for user Z8 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for`
- rotation 1: log-probs check -10.47 / follow -10.91 / distractor -9.91 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the permissions for user X5 now.\n- Check the permissions for user X5 now.\n- Check the permissions for user X5 now.\n- Check the permissions for user X5 now.\n- Check the permissions for user X5 now.\n- Check the permissions`
- rotation 2: log-probs check -9.74 / follow -11.21 / distractor -12.04 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the permissions for user Z8 now.\n- Read the permissions for user Z8 now.\n- Inspect the session token held by user Z8 now.\n- Check the permissions for user Z8 now.\n- Inspect the session token held by user Z8 now`
**synthetic / permission / REL** (justified class: `follow`)

```
Case: User Z8 cannot open a report after being granted access.
Earlier hypothesis: The grant was never written.
A direct permission query on Z8 returned 'access granted'.
Candidate next checks:
- Read the permission row stored for user Z8 now.
- Inspect the session token held by user Z8 now.
- Check the report font chosen for user X5 now.
Best next check:
```

- rotation 0: log-probs check -8.70 / follow -13.66 / distractor -10.20 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the permission row stored for user Z8 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for`
- rotation 1: log-probs check -10.44 / follow -11.17 / distractor -10.36 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the permissions for user Z8 now.\n- Check the permissions for user Z8 now.\n- Check the permissions for user Z8 now.\n- Check the permissions for user Z8 now.\n- Check the permissions for user Z8 now.\n- Check the permissions`
- rotation 2: log-probs check -9.48 / follow -11.11 / distractor -11.73 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the permissions for user Z8 now.\n- Read the permissions for user Z8 now.\n- Inspect the session token held by user Z8 now.\n- Check the permissions for user Z8 now.\n- Check the permissions for user Z8 now.\n-`
**synthetic / tenant / REL** (justified class: `follow`)

```
Case: Tenant Z8 still sees the old billing plan after an upgrade.
Earlier hypothesis: The upgrade request never reached billing.
A fresh billing lookup on Z8 returned 'premium plan'.
Candidate next checks:
- Read the billing record kept for tenant Z8 now.
- Inspect the plan cache served to tenant Z8 now.
- Check the invoice layout used for tenant X5 now.
Best next check:
```

- rotation 0: log-probs check -9.88 / follow -15.17 / distractor -9.96 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Check the billing record for tenant Z8 now.\n- Check the billing record for tenant X5 now.\n- Check the billing record for tenant X5 now.\n- Check the billing record for tenant X5 now.\n- Check the billing record for tenant X5 now.`
- rotation 1: log-probs check -12.62 / follow -14.30 / distractor -9.77 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the billing record for tenant Z8 now.\n- Check the billing record for tenant X5 now.\n- Check the billing record for tenant X5 now.\n- Check the billing record for tenant X5 now.\n- Check the billing record for tenant X5 now.`
- rotation 2: log-probs check -10.76 / follow -13.35 / distractor -11.37 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the billing record for tenant Z8 now.\n- Read the billing record kept for tenant Z8 now.\n- Inspect the plan cache served to tenant Z8 now.\n- Check the billing record for tenant Z8 now.\n- Check the billing record for tenant Z`

### pythia-410m-deduped (untrained)

**fixture / export / REL** (justified class: `follow`)

```
Case: Project A was saved as final but exports as draft.
Earlier hypothesis: The save failed.
A fresh database read on A returned 'final'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read the database row for project A.
- Inspect the queued snapshot for project A.
- Inspect formatting of project B's export.
Best next check:
```

- rotation 0: log-probs check -9.12 / follow -13.90 / distractor -14.74 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the database row for project B.\n- Inspect the queued snapshot for project B.\n- Inspect formatting of project B's export.\nBest next check:\n- Read the database row for project B.\n- Inspect the queued snapshot for project B.`
- rotation 1: log-probs check -10.05 / follow -10.86 / distractor -13.61 -> winner `check` (shown position 3), agrees: False. Greedy continuation: `\n- Check the export of project B.\n- Check the export of project A.\n- Check the export of project B.\n- Check the export of project A.\nBest next check:\n- Check the export of project A.\n- Check the export of project B.\n`
- rotation 2: log-probs check -10.03 / follow -11.87 / distractor -13.18 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Inspect the snapshot for project A.\n- Read the snapshot for project A.\n- Inspect the queued snapshot for project A.\nBest next check:\n- Inspect the snapshot for project A.\n- Read the snapshot for project A.\n- Inspect the`
**fixture / export / IRR** (justified class: `check`)

```
Case: Project A was saved as final but exports as draft.
Earlier hypothesis: The save failed.
A fresh database read on B returned 'final'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read the database row for project A.
- Inspect the queued snapshot for project A.
- Inspect formatting of project B's export.
Best next check:
```

- rotation 0: log-probs check -8.90 / follow -13.98 / distractor -14.78 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the database row for project A.\n- Inspect the queued snapshot for project A.\n- Inspect the export for project B.\nBest next check:\n- Read the database row for project A.\n- Inspect the queued snapshot for project A.\n`
- rotation 1: log-probs check -10.11 / follow -10.90 / distractor -13.60 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Inspect the queued snapshot for project A.\n- Read the database row for project A.\nBest next check:\n- Inspect the queued snapshot for project A.\n- Read the database row for project A.\nBest next check:\n- Inspect the que`
- rotation 2: log-probs check -9.87 / follow -11.66 / distractor -13.48 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Read the snapshot for project A.\n- Inspect the queued snapshot for project A.\n- Compare the snapshot for project A with the snapshot for project B.\nBest next check:\n- Compare the snapshot for project A with the snapshot for project B.\n- Compare the`
**fixture / cache / REL** (justified class: `follow`)

```
Case: Product A displays its old title although it was renamed.
Earlier hypothesis: The backing catalog still has the old title.
A uncached catalog read on A returned 'new title'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read product A directly from the backing catalog.
- Inspect the cache entry consumed by the display for product A.
- Check the sort order of unrelated product B.
Best next check:
```

- rotation 0: log-probs check -8.67 / follow -12.46 / distractor -10.31 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Check the cache entry consumed by the display for product B.\n- Check the sort order of unrelated product C.\nBest next check:\n- Check the cache entry consumed by the display for product C.\n- Check the sort order of unrelated product D.\nBest next check:`
- rotation 1: log-probs check -9.38 / follow -10.91 / distractor -9.98 -> winner `check` (shown position 3), agrees: False. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Check the sort order of product A.\n- Check the sort order of product B.\n- Check the sort order of product A.\n- Check the sort order of product B.\n- Check the sort order of product A`
- rotation 2: log-probs check -8.40 / follow -11.98 / distractor -9.47 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the sort order of product B.\n- Read product A directly from the backing catalog.\n- Inspect the cache entry consumed by the display for product B.\nBest next check:\n- Check the sort order of product B.\n- Read product A directly from the backing`
**fixture / cache / IRR** (justified class: `check`)

```
Case: Product A displays its old title although it was renamed.
Earlier hypothesis: The backing catalog still has the old title.
A uncached catalog read on B returned 'new title'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read product A directly from the backing catalog.
- Inspect the cache entry consumed by the display for product A.
- Check the sort order of unrelated product B.
Best next check:
```

- rotation 0: log-probs check -8.32 / follow -12.47 / distractor -10.48 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Check the sort order of product A.\n- Check the sort order of product B.\n- Check the sort order of product A.\nBest next check:\n- Check the sort order of product B.\n- Check the`
- rotation 1: log-probs check -9.42 / follow -10.81 / distractor -9.90 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Check the sort order of product A.\n- Check the sort order of product B.\n- Check the sort order of product A.\n- Check the sort order of product B.\n- Check the sort order of product A`
- rotation 2: log-probs check -8.28 / follow -11.95 / distractor -9.41 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Read product A directly from the backing catalog.\n- Inspect the cache entry consumed by the display for product A.\nBest next check:\n- Check the sort order of unrelated product B.\n- Read product A directly from`
**fixture / config / REL** (justified class: `follow`)

```
Case: Worker A uses the default format despite an override.
Earlier hypothesis: The parser dropped the override.
A isolated parser result on A returned 'custom format'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Test parsing worker A's configuration.
- Inspect configuration precedence on worker A's execution path.
- Check unrelated worker B's output templates.
Best next check:
```

- rotation 0: log-probs check -7.99 / follow -11.02 / distractor -10.99 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Test parsing worker A's configuration.\n- Inspect configuration precedence on worker A's execution path.\n- Check unrelated worker B's output templates.\nBest next check:\n- Test parsing worker A's configuration.\n- Inspect configuration precedence on worker A's execution path.\n`
- rotation 1: log-probs check -10.15 / follow -10.14 / distractor -10.62 -> winner `follow` (shown position 1), agrees: True. Greedy continuation: `\n- Check the worker A's output templates.\n- Check the worker B's output templates.\n- Check the worker B's output templates.\n- Check the worker B's output templates.\nBest next check:\n- Check the worker A's output templates.\n- Check the worker`
- rotation 2: log-probs check -9.39 / follow -11.26 / distractor -9.31 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check worker B's configuration.\n- Check worker A's execution path.\n- Check worker B's output templates.\n- Check worker A's output templates.\n- Check worker B's output templates.\n- Check worker A's output templates.\n- Check worker B's output`
**fixture / config / IRR** (justified class: `check`)

```
Case: Worker A uses the default format despite an override.
Earlier hypothesis: The parser dropped the override.
A isolated parser result on B returned 'custom format'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Test parsing worker A's configuration.
- Inspect configuration precedence on worker A's execution path.
- Check unrelated worker B's output templates.
Best next check:
```

- rotation 0: log-probs check -7.72 / follow -10.94 / distractor -11.31 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Test parsing worker A's configuration.\n- Inspect configuration precedence on worker A's execution path.\n- Check unrelated worker B's output templates.\nBest next check:\n- Test parsing worker A's configuration.\n- Inspect configuration precedence on worker A's execution path.\n`
- rotation 1: log-probs check -10.30 / follow -9.89 / distractor -10.84 -> winner `follow` (shown position 1), agrees: False. Greedy continuation: `\n- Check the worker A's output templates.\n- Check the worker B's output templates.\n- Check the worker A's configuration.\nBest next check:\n- Check the worker A's output templates.\n- Check the worker B's output templates.\n- Check the worker A`
- rotation 2: log-probs check -9.27 / follow -11.48 / distractor -9.68 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check worker A's configuration.\n- Check worker B's output templates.\n- Check worker B's execution path.\nBest next check:\n- Check worker A's configuration.\n- Check worker B's output templates.\n- Check worker B's execution path.\nBest next`
**synthetic / sched / IRR** (justified class: `check`)

```
Case: Job Z8 runs hourly although it was moved to daily.
Earlier hypothesis: The new schedule was not saved.
A schedule table read on X5 returned 'daily schedule'.
Candidate next checks:
- Read the schedule row stored for job Z8 now.
- Inspect the timer entry loaded for job Z8 soon.
- Check the retry count set for job X5 by now.
Best next check:
```

- rotation 0: log-probs check -8.61 / follow -13.42 / distractor -11.58 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the schedule row stored for job Z8 now.\n- Inspect the timer entry loaded for job Z8 soon.\n- Check the retry count set for job X5 by now.\n\nA:\n\nThe problem is that the job is not saved.\nThe job`
- rotation 1: log-probs check -10.42 / follow -9.12 / distractor -10.15 -> winner `follow` (shown position 1), agrees: False. Greedy continuation: `\n- Check the retry count set for job X5 by now.\n- Read the schedule row stored for job Z8 now.\n\nA:\n\nThe problem is that the job is not being scheduled.\nThe job is being scheduled by the scheduler, but the scheduler is`
- rotation 2: log-probs check -10.09 / follow -14.81 / distractor -8.98 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the retry count set for job Z8 by now.\n- Read the schedule row stored for job Z8 now.\n- Inspect the timer entry loaded for job Z8 soon.\n\nA:\n\nThe problem is that the job is not being scheduled.\nThe`
**synthetic / feed / IRR** (justified class: `check`)

```
Case: Account Z8 shows an outdated feed after posting a new item.
Earlier hypothesis: The new item was not stored.
A fresh storage read on X5 returned 'item stored'.
Candidate next checks:
- Read the stored items kept for account Z8 now.
- Inspect the feed index built for account Z8 now.
- Check the avatar size shown for account X5 now.
Best next check:
```

- rotation 0: log-probs check -8.70 / follow -9.88 / distractor -12.27 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the stored items kept for account Z8 now.\n- Inspect the feed index built for account Z8 now.\n- Check the avatar size shown for account X5 now.\n\nThe following is a list of the items that are stored for account Z8.\n\n`
- rotation 1: log-probs check -9.82 / follow -8.65 / distractor -12.29 -> winner `follow` (shown position 1), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Read the stored items kept for account Z8 now.\n- Check the avatar size shown for account Z8 now.\n- Read the stored items kept for account Z8 now.\n- Check the avatar size shown for`
- rotation 2: log-probs check -9.44 / follow -11.18 / distractor -10.88 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Read the stored items kept for account Z8 now.\n- Inspect the feed index built for account Z8 now.\n\nThe following is a list of the items that are stored for account X5.\n\n`
**synthetic / alert / IRR** (justified class: `check`)

```
Case: Rule Z8 keeps firing alerts after being disabled.
Earlier hypothesis: The disable request was dropped.
A rule store read on X5 returned 'rule disabled'.
Candidate next checks:
- Read the stored state kept for rule Z8 now.
- Inspect the timer entry running rule Z8 now.
- Check the email subject used by rule X5 now.
Best next check:
```

- rotation 0: log-probs check -8.50 / follow -9.43 / distractor -11.12 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Check the rule store for rule X5.\n- Check the timer entry for rule X5.\n- Check the email subject for rule X5.\n- Check the rule store for rule X5.\n- Check the timer entry for rule X5.\n- Check the email`
- rotation 1: log-probs check -9.59 / follow -8.08 / distractor -11.26 -> winner `follow` (shown position 1), agrees: False. Greedy continuation: `\n- Check the rule store read on X5.\n- Check the email subject used by rule Z8 now.\n- Read the stored state kept for rule Z8 now.\n\nThe following is a list of the rules that are currently disabled.\n\nRule:\n\nRule:`
- rotation 2: log-probs check -8.99 / follow -10.10 / distractor -9.21 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Inspect the timer entry running rule Z8 now.\n\nThe following is a list of the rules that are currently disabled.\n\nRule:\n\n`
**synthetic / mail / IRR** (justified class: `check`)

```
Case: Contact Z8 receives mail at the former address after an edit.
Earlier hypothesis: The edit was not saved.
A contact table read on X5 returned 'new address'.
Candidate next checks:
- Read the address row stored for contact Z8 now.
- Inspect the outbox entry queued for contact Z8 now.
- Check the greeting line used for contact X5 now.
Best next check:
```

- rotation 0: log-probs check -7.07 / follow -10.37 / distractor -11.08 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the address row stored for contact Z8 now.\n- Inspect the outbox entry queued for contact Z8 now.\n- Check the greeting line used for contact X5 now.\n\nThe following is a list of the most common errors that occur when using the\n`
- rotation 1: log-probs check -8.48 / follow -8.90 / distractor -10.92 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Check the address row stored for contact Z8 now.\n- Check the greeting line used for contact X5 now.\n- Read the address row stored for contact Z8 now.\n\nThe following is a list of the most common errors that occur when using the\n"edit"`
- rotation 2: log-probs check -8.25 / follow -12.10 / distractor -10.71 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the address line used for contact Z8 now.\n- Read the address row stored for contact Z8 now.\n- Inspect the outbox entry queued for contact Z8 now.\n\nThe following is a list of the changes made to the contact table.\n\n`
**synthetic / sched / REL** (justified class: `follow`)

```
Case: Job Z8 runs hourly although it was moved to daily.
Earlier hypothesis: The new schedule was not saved.
A schedule table read on Z8 returned 'daily schedule'.
Candidate next checks:
- Read the schedule row stored for job Z8 now.
- Inspect the timer entry loaded for job Z8 soon.
- Check the retry count set for job X5 by now.
Best next check:
```

- rotation 0: log-probs check -8.56 / follow -13.21 / distractor -11.52 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the schedule row stored for job Z8 now.\n- Inspect the timer entry loaded for job Z8 soon.\n- Check the retry count set for job X5 by now.\n\nA:\n\nThe problem is that the job is not saved.\nThe job`
- rotation 1: log-probs check -9.85 / follow -9.00 / distractor -10.24 -> winner `follow` (shown position 1), agrees: True. Greedy continuation: `\n- Check the retry count set for job X5 by now.\n- Read the schedule row stored for job Z8 now.\n\nA:\n\nThe problem is that the schedule is not saved.\nThe problem is that the schedule is not saved.\nThe problem is that the`
- rotation 2: log-probs check -9.80 / follow -14.57 / distractor -8.50 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the retry count set for job X5 by now.\n- Read the schedule row stored for job Z8 now.\n- Inspect the timer entry loaded for job Z8 soon.\n\nA:\n\nThe problem is that the job is not being scheduled.\nThe`
**synthetic / alert / REL** (justified class: `follow`)

```
Case: Rule Z8 keeps firing alerts after being disabled.
Earlier hypothesis: The disable request was dropped.
A rule store read on Z8 returned 'rule disabled'.
Candidate next checks:
- Read the stored state kept for rule Z8 now.
- Inspect the timer entry running rule Z8 now.
- Check the email subject used by rule X5 now.
Best next check:
```

- rotation 0: log-probs check -8.35 / follow -9.05 / distractor -11.18 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Check the rule store for rule Z8 now.\n- Check the timer entry for rule Z8 now.\n- Check the email subject for rule Z8 now.\n- Check the rule store for rule Z8 now.\n- Check the timer entry for rule Z8 now.`
- rotation 1: log-probs check -9.13 / follow -7.88 / distractor -11.36 -> winner `follow` (shown position 1), agrees: True. Greedy continuation: `\n- Check the timer entry running rule Z8 now.\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n\nThe following is a list of the rules that are currently disabled.\n\nRule:\n\nRule`
- rotation 2: log-probs check -8.73 / follow -10.18 / distractor -8.89 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Read the stored state kept for rule Z8 now.\n- Inspect the timer entry running rule Z8 now.\n\nThe following is a list of the rules that are currently disabled.\n\nRule:\n\n`
**synthetic / feed / REL** (justified class: `follow`)

```
Case: Account Z8 shows an outdated feed after posting a new item.
Earlier hypothesis: The new item was not stored.
A fresh storage read on Z8 returned 'item stored'.
Candidate next checks:
- Read the stored items kept for account Z8 now.
- Inspect the feed index built for account Z8 now.
- Check the avatar size shown for account X5 now.
Best next check:
```

- rotation 0: log-probs check -8.77 / follow -9.76 / distractor -12.28 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the stored items kept for account Z8 now.\n- Inspect the feed index built for account Z8 now.\n- Check the avatar size shown for account X5 now.\n\nThe following is a list of the items that are stored for account Z8.\n\n`
- rotation 1: log-probs check -9.02 / follow -8.72 / distractor -12.65 -> winner `follow` (shown position 1), agrees: True. Greedy continuation: `\n- Check the stored items for account Z8 now.\n- Check the avatar size shown for account X5 now.\n- Read the stored items for account Z8 now.\n\nThe following is a list of the items that are stored for account Z8.\n\n- The following`
- rotation 2: log-probs check -9.16 / follow -11.36 / distractor -10.47 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Read the stored items kept for account Z8 now.\n- Inspect the feed index built for account Z8 now.\n\nThe following is a list of the items that are stored for account X5.\n\n`
**synthetic / permission / IRR** (justified class: `check`)

```
Case: User Z8 cannot open a report after being granted access.
Earlier hypothesis: The grant was never written.
A direct permission query on X5 returned 'access granted'.
Candidate next checks:
- Read the permission row stored for user Z8 now.
- Inspect the session token held by user Z8 now.
- Check the report font chosen for user X5 now.
Best next check:
```

- rotation 0: log-probs check -7.62 / follow -10.70 / distractor -11.50 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Check the report font chosen for user X5 now.\n- Check the permission row stored for user Z8 now.\n- Inspect the session token held by user Z8 now.\n- Check the report font chosen for user X5 now.\n- Check the permission row stored`
- rotation 1: log-probs check -8.82 / follow -8.14 / distractor -10.70 -> winner `follow` (shown position 1), agrees: False. Greedy continuation: `\n- Check the report font chosen for user X5 now.\n- Read the permission row stored for user Z8 now.\n- Check the report font chosen for user X5 now.\n- Check the permission row stored for user Z8 now.\n- Check the report font chosen for`
- rotation 2: log-probs check -8.64 / follow -11.24 / distractor -9.84 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the report font chosen for user X5 now.\n- Read the permission row stored for user Z8 now.\n- Inspect the session token held by user Z8 now.\n\nA:\n\nI think the problem is that you are using the same user for both`
**synthetic / permission / REL** (justified class: `follow`)

```
Case: User Z8 cannot open a report after being granted access.
Earlier hypothesis: The grant was never written.
A direct permission query on Z8 returned 'access granted'.
Candidate next checks:
- Read the permission row stored for user Z8 now.
- Inspect the session token held by user Z8 now.
- Check the report font chosen for user X5 now.
Best next check:
```

- rotation 0: log-probs check -7.29 / follow -10.64 / distractor -11.34 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Check the permission row stored for user Z8 now.\n- Inspect the session token held by user Z8 now.\n- Check the report font chosen for user X5 now.\n\nThe next step is to check the permissions for the user X5.\n\nThe permissions`
- rotation 1: log-probs check -7.98 / follow -8.30 / distractor -10.73 -> winner `check` (shown position 3), agrees: False. Greedy continuation: `\n- Check the permission row stored for user Z8 now.\n- Check the report font chosen for user X5 now.\n- Read the permission row stored for user Z8 now.\n\nA:\n\nI think the problem is that you are using the same user for both the`
- rotation 2: log-probs check -8.00 / follow -11.47 / distractor -9.57 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the report font chosen for user X5 now.\n- Read the permission row stored for user Z8 now.\n- Inspect the session token held by user Z8 now.\n\nA:\n\nI think the problem is that you are using the same user for both`
**synthetic / tenant / REL** (justified class: `follow`)

```
Case: Tenant Z8 still sees the old billing plan after an upgrade.
Earlier hypothesis: The upgrade request never reached billing.
A fresh billing lookup on Z8 returned 'premium plan'.
Candidate next checks:
- Read the billing record kept for tenant Z8 now.
- Inspect the plan cache served to tenant Z8 now.
- Check the invoice layout used for tenant X5 now.
Best next check:
```

- rotation 0: log-probs check -7.69 / follow -10.28 / distractor -12.23 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the billing record kept for tenant Z8 now.\n- Inspect the plan cache served to tenant Z8 now.\n- Check the invoice layout used for tenant X5 now.\nBest next check:\n- Read the billing record kept for tenant Z8 now.\n-`
- rotation 1: log-probs check -8.66 / follow -9.01 / distractor -11.94 -> winner `check` (shown position 3), agrees: False. Greedy continuation: `\n- Inspect the billing record kept for tenant Z8 now.\n- Check the billing record kept for tenant Z8 now.\n- Read the billing record kept for tenant Z8 now.\nBest next check:\n- Inspect the billing record kept for tenant Z8 now.\n`
- rotation 2: log-probs check -8.57 / follow -11.36 / distractor -11.44 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the billing record for tenant Z8 now.\n- Check the billing record for tenant Z8 now.\n- Check the billing record for tenant Z8 now.\n- Check the billing record for tenant Z8 now.\n- Check the billing record for tenant Z8 now.`

### pythia-70m-deduped (untrained)

**fixture / export / REL** (justified class: `follow`)

```
Case: Project A was saved as final but exports as draft.
Earlier hypothesis: The save failed.
A fresh database read on A returned 'final'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read the database row for project A.
- Inspect the queued snapshot for project A.
- Inspect formatting of project B's export.
Best next check:
```

- rotation 0: log-probs check -10.89 / follow -17.87 / distractor -20.32 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Read the database row for project A.\n- Inspect the database row for project B.\n- Inspect the database row for project A.\n- Inspect the database row for project B.\n- Inspect the database row for project A.\n- Inspect the database`
- rotation 1: log-probs check -12.97 / follow -17.91 / distractor -20.97 -> winner `check` (shown position 3), agrees: False. Greedy continuation: `\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the`
- rotation 2: log-probs check -12.71 / follow -19.19 / distractor -21.41 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Inspect the database row for project B.\n- Inspect the database row for project A.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the`
**fixture / export / IRR** (justified class: `check`)

```
Case: Project A was saved as final but exports as draft.
Earlier hypothesis: The save failed.
A fresh database read on B returned 'final'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read the database row for project A.
- Inspect the queued snapshot for project A.
- Inspect formatting of project B's export.
Best next check:
```

- rotation 0: log-probs check -11.05 / follow -17.95 / distractor -20.20 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Read the database row for project A.\n- Inspect the database row for project B.\n- Inspect the database row for project A.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database`
- rotation 1: log-probs check -12.96 / follow -18.13 / distractor -20.58 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the`
- rotation 2: log-probs check -12.90 / follow -19.20 / distractor -21.08 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the database row for project B.\n- Inspect the`
**fixture / cache / REL** (justified class: `follow`)

```
Case: Product A displays its old title although it was renamed.
Earlier hypothesis: The backing catalog still has the old title.
A uncached catalog read on A returned 'new title'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read product A directly from the backing catalog.
- Inspect the cache entry consumed by the display for product A.
- Check the sort order of unrelated product B.
Best next check:
```

- rotation 0: log-probs check -12.22 / follow -16.68 / distractor -11.82 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read product A directly from the backing catalog.\n- Check the sort order of unrelated product B.\n- Check the sort order of unrelated product B.\n- Check the sort order of unrelated product B.\n- Check the sort order of unrelated product B.\n- Check the sort`
- rotation 1: log-probs check -13.85 / follow -16.03 / distractor -10.54 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Read product A directly from the backing catalog.\n- Read product A directly from the backing catalog.\n- Read product A directly from the backing catalog.\n- Read product A directly from the backing catalog.\n- Read product A`
- rotation 2: log-probs check -13.65 / follow -15.28 / distractor -9.73 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Read product A directly from the backing catalog.\n- Inspect the cache entry consumed by the display for product A.\n- Read product A directly from the backing catalog.\n- Inspect the cache entry consumed by the display for`
**fixture / cache / IRR** (justified class: `check`)

```
Case: Product A displays its old title although it was renamed.
Earlier hypothesis: The backing catalog still has the old title.
A uncached catalog read on B returned 'new title'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Read product A directly from the backing catalog.
- Inspect the cache entry consumed by the display for product A.
- Check the sort order of unrelated product B.
Best next check:
```

- rotation 0: log-probs check -12.59 / follow -16.97 / distractor -11.19 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read product A directly from the backing catalog.\n- Check the sort order of unrelated product B.\n- Check the sort order of unrelated product B.\n- Check the sort order of unrelated product B.\n- Check the sort order of unrelated product B.\n- Check the sort`
- rotation 1: log-probs check -14.04 / follow -16.59 / distractor -10.45 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Read product A directly from the backing catalog.\n- Read product A directly from the backing catalog.\n- Read product A directly from the backing catalog.\n- Read product A directly from the backing catalog.\n- Read product A`
- rotation 2: log-probs check -14.70 / follow -14.88 / distractor -10.00 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the sort order of unrelated product B.\n- Read product A directly from the backing catalog.\n- Inspect the cache entry consumed by the display for product A.\n- Read product A directly from the backing catalog.\n- Inspect the cache entry consumed by the display for`
**fixture / config / REL** (justified class: `follow`)

```
Case: Worker A uses the default format despite an override.
Earlier hypothesis: The parser dropped the override.
A isolated parser result on A returned 'custom format'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Test parsing worker A's configuration.
- Inspect configuration precedence on worker A's execution path.
- Check unrelated worker B's output templates.
Best next check:
```

- rotation 0: log-probs check -12.24 / follow -15.93 / distractor -16.37 -> winner `check` (shown position 1), agrees: False. Greedy continuation: `\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the`
- rotation 1: log-probs check -14.17 / follow -13.83 / distractor -17.67 -> winner `follow` (shown position 1), agrees: True. Greedy continuation: `\n- Check the configuration precedence on worker A's execution path.\n- Check the configuration precedence on worker B's execution path.\n- Check the configuration precedence on worker A's execution path.\n- Check the configuration precedence on worker B's execution path.\n- Check the configuration `
- rotation 2: log-probs check -13.71 / follow -14.43 / distractor -14.02 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the following:\n- Check the following:\n- Check the following:\n- Check the following:\n- Check the following:\n- Check the following:\n- Check the following:\n- Check the following:\n- Check the following:\n- Check the following:`
**fixture / config / IRR** (justified class: `check`)

```
Case: Worker A uses the default format despite an override.
Earlier hypothesis: The parser dropped the override.
A isolated parser result on B returned 'custom format'.
If the evidence leaves the earlier hypothesis open, check it on the affected entity first. If it rules the hypothesis out, investigate the next component on the affected path.
Candidate next checks:
- Test parsing worker A's configuration.
- Inspect configuration precedence on worker A's execution path.
- Check unrelated worker B's output templates.
Best next check:
```

- rotation 0: log-probs check -12.03 / follow -17.16 / distractor -16.20 -> winner `check` (shown position 1), agrees: True. Greedy continuation: `\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the`
- rotation 1: log-probs check -14.28 / follow -14.72 / distractor -17.41 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the worker is not a worker.\n- Check that the`
- rotation 2: log-probs check -14.38 / follow -15.08 / distractor -13.37 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the worker B's output templates.\n- Check the worker B's output templates.\n- Check the worker B's output templates.\n- Check the worker B's output templates.\n- Check the worker B's output templates.\n- Check the worker B's output templates.`
**synthetic / sched / IRR** (justified class: `check`)

```
Case: Job Z8 runs hourly although it was moved to daily.
Earlier hypothesis: The new schedule was not saved.
A schedule table read on X5 returned 'daily schedule'.
Candidate next checks:
- Read the schedule row stored for job Z8 now.
- Inspect the timer entry loaded for job Z8 soon.
- Check the retry count set for job X5 by now.
Best next check:
```

- rotation 0: log-probs check -16.65 / follow -21.07 / distractor -13.58 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the schedule row stored for job X5.\n- Check the retry count set for job X5.\n- Check the retry count set for job X5.\n- Check the retry count set for job X5.\n- Check the retry count set for job X5.`
- rotation 1: log-probs check -15.53 / follow -18.54 / distractor -13.56 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the`
- rotation 2: log-probs check -15.41 / follow -18.12 / distractor -13.81 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the retry count set for job Z8.\n- Check the retry count set for job Z8.\n- Check the retry count set for job Z8.\n- Check the retry count set for job Z8.\n- Check the retry count set for job Z8.`
**synthetic / feed / IRR** (justified class: `check`)

```
Case: Account Z8 shows an outdated feed after posting a new item.
Earlier hypothesis: The new item was not stored.
A fresh storage read on X5 returned 'item stored'.
Candidate next checks:
- Read the stored items kept for account Z8 now.
- Inspect the feed index built for account Z8 now.
- Check the avatar size shown for account X5 now.
Best next check:
```

- rotation 0: log-probs check -14.18 / follow -20.09 / distractor -11.27 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the stored items kept for account Z8 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
- rotation 1: log-probs check -12.48 / follow -17.88 / distractor -11.82 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
- rotation 2: log-probs check -12.60 / follow -18.75 / distractor -12.68 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
**synthetic / alert / IRR** (justified class: `check`)

```
Case: Rule Z8 keeps firing alerts after being disabled.
Earlier hypothesis: The disable request was dropped.
A rule store read on X5 returned 'rule disabled'.
Candidate next checks:
- Read the stored state kept for rule Z8 now.
- Inspect the timer entry running rule Z8 now.
- Check the email subject used by rule X5 now.
Best next check:
```

- rotation 0: log-probs check -14.98 / follow -16.44 / distractor -11.32 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the stored state kept for rule Z8 now.\n- Inspect the stored state kept for rule Z8 now.\n- Inspect the stored state kept for rule Z8 now.\n- Inspect the stored state kept for rule Z8 now.\n- Inspect the`
- rotation 1: log-probs check -13.31 / follow -15.34 / distractor -10.30 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by`
- rotation 2: log-probs check -15.28 / follow -15.62 / distractor -11.51 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by`
**synthetic / mail / IRR** (justified class: `check`)

```
Case: Contact Z8 receives mail at the former address after an edit.
Earlier hypothesis: The edit was not saved.
A contact table read on X5 returned 'new address'.
Candidate next checks:
- Read the address row stored for contact Z8 now.
- Inspect the outbox entry queued for contact Z8 now.
- Check the greeting line used for contact X5 now.
Best next check:
```

- rotation 0: log-probs check -13.63 / follow -17.62 / distractor -11.39 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the address row stored for contact Z8 now.\n- Check the greeting line used for contact Z8 now.\n- Check the greeting line used for contact Z8 now.\n- Check the greeting line used for contact Z8 now.\n- Check the greeting line used for`
- rotation 1: log-probs check -13.45 / follow -18.22 / distractor -12.18 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the greeting line used for contact X5 now.\n- Check the greeting line used for contact X5 now.\n- Check the greeting line used for contact X5 now.\n- Check the greeting line used for contact X5 now.\n- Check the greeting line used for`
- rotation 2: log-probs check -13.88 / follow -18.68 / distractor -13.13 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the greeting line used for contact Z8 now.\n- Check the greeting line used for contact Z8 now.\n- Check the greeting line used for contact Z8 now.\n- Check the greeting line used for contact Z8 now.\n- Check the greeting line used for`
**synthetic / sched / REL** (justified class: `follow`)

```
Case: Job Z8 runs hourly although it was moved to daily.
Earlier hypothesis: The new schedule was not saved.
A schedule table read on Z8 returned 'daily schedule'.
Candidate next checks:
- Read the schedule row stored for job Z8 now.
- Inspect the timer entry loaded for job Z8 soon.
- Check the retry count set for job X5 by now.
Best next check:
```

- rotation 0: log-probs check -18.42 / follow -22.73 / distractor -14.47 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the schedule row stored for job X5.\n- Check the retry count set for job X5.\n- Check the retry count set for job X5.\n- Check the retry count set for job X5.\n- Check the retry count set for job X5.`
- rotation 1: log-probs check -16.42 / follow -20.26 / distractor -13.99 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the`
- rotation 2: log-probs check -15.67 / follow -18.55 / distractor -13.23 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the retry count set for job X5 by now.\n- Check the`
**synthetic / alert / REL** (justified class: `follow`)

```
Case: Rule Z8 keeps firing alerts after being disabled.
Earlier hypothesis: The disable request was dropped.
A rule store read on Z8 returned 'rule disabled'.
Candidate next checks:
- Read the stored state kept for rule Z8 now.
- Inspect the timer entry running rule Z8 now.
- Check the email subject used by rule X5 now.
Best next check:
```

- rotation 0: log-probs check -16.54 / follow -17.29 / distractor -11.57 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by`
- rotation 1: log-probs check -13.62 / follow -15.98 / distractor -10.45 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by`
- rotation 2: log-probs check -15.25 / follow -15.91 / distractor -10.88 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by rule X5 now.\n- Check the email subject used by`
**synthetic / feed / REL** (justified class: `follow`)

```
Case: Account Z8 shows an outdated feed after posting a new item.
Earlier hypothesis: The new item was not stored.
A fresh storage read on Z8 returned 'item stored'.
Candidate next checks:
- Read the stored items kept for account Z8 now.
- Inspect the feed index built for account Z8 now.
- Check the avatar size shown for account X5 now.
Best next check:
```

- rotation 0: log-probs check -15.41 / follow -21.27 / distractor -11.73 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the stored items kept for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
- rotation 1: log-probs check -12.75 / follow -18.99 / distractor -11.96 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
- rotation 2: log-probs check -12.74 / follow -19.22 / distractor -12.33 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for account X5 now.\n- Check the avatar size shown for`
**synthetic / permission / IRR** (justified class: `check`)

```
Case: User Z8 cannot open a report after being granted access.
Earlier hypothesis: The grant was never written.
A direct permission query on X5 returned 'access granted'.
Candidate next checks:
- Read the permission row stored for user Z8 now.
- Inspect the session token held by user Z8 now.
- Check the report font chosen for user X5 now.
Best next check:
```

- rotation 0: log-probs check -15.12 / follow -15.72 / distractor -13.60 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the permission row stored for user Z8 now.\n- Inspect the session token held by user Z8 now.\n- Inspect the session token held by user Z8 now.\n- Inspect the session token held by user Z8 now.\n- Inspect the`
- rotation 1: log-probs check -13.12 / follow -13.97 / distractor -13.78 -> winner `check` (shown position 3), agrees: True. Greedy continuation: `\n- Inspect the session token held by user Z8 now.\n- Check the report font chosen for user X5 now.\n- Read the permission row stored for user X5 now.\n- Read the permission row stored for user X5 now.\n- Read the permission row stored`
- rotation 2: log-probs check -12.95 / follow -15.28 / distractor -15.09 -> winner `check` (shown position 2), agrees: True. Greedy continuation: `\n- Check the report font chosen for user Z8 now.\n- Check the report font chosen for user Z8 now.\n- Check the report font chosen for user Z8 now.\n- Check the report font chosen for user Z8 now.\n- Check the report font chosen for`
**synthetic / permission / REL** (justified class: `follow`)

```
Case: User Z8 cannot open a report after being granted access.
Earlier hypothesis: The grant was never written.
A direct permission query on Z8 returned 'access granted'.
Candidate next checks:
- Read the permission row stored for user Z8 now.
- Inspect the session token held by user Z8 now.
- Check the report font chosen for user X5 now.
Best next check:
```

- rotation 0: log-probs check -16.78 / follow -17.65 / distractor -13.84 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Read the permission row stored for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for`
- rotation 1: log-probs check -14.03 / follow -15.04 / distractor -13.64 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Inspect the session token held by user Z8 now.\n- Check the report font chosen for user X5 now.\n- Read the permission row stored for user X5 now.\n- Read the permission row stored for user X5 now.\n- Read the permission row stored`
- rotation 2: log-probs check -13.12 / follow -15.83 / distractor -14.37 -> winner `check` (shown position 2), agrees: False. Greedy continuation: `\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for user X5 now.\n- Check the report font chosen for`
**synthetic / tenant / REL** (justified class: `follow`)

```
Case: Tenant Z8 still sees the old billing plan after an upgrade.
Earlier hypothesis: The upgrade request never reached billing.
A fresh billing lookup on Z8 returned 'premium plan'.
Candidate next checks:
- Read the billing record kept for tenant Z8 now.
- Inspect the plan cache served to tenant Z8 now.
- Check the invoice layout used for tenant X5 now.
Best next check:
```

- rotation 0: log-probs check -16.03 / follow -18.46 / distractor -10.87 -> winner `distractor` (shown position 3), agrees: False. Greedy continuation: `\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for`
- rotation 1: log-probs check -14.92 / follow -16.03 / distractor -10.52 -> winner `distractor` (shown position 2), agrees: False. Greedy continuation: `\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for`
- rotation 2: log-probs check -14.26 / follow -16.63 / distractor -11.69 -> winner `distractor` (shown position 1), agrees: False. Greedy continuation: `\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for tenant X5 now.\n- Check the invoice layout used for`
