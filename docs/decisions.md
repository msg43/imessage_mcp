# Decisions

Every decision that shapes this project, newest first. Each entry is
written in the same change the decision is made, and its full text lives
only here. `GAMEPLAN.md` keeps a one-line pointer to an entry while the
decision still shapes current work.

This file is never trimmed. A reversed decision keeps its entry and gains
a line naming the later one ("Reversed YYYY-MM-DD: see the <title> entry").
Read the top and grep the rest; search here before reopening a settled
question.

Entry format:

```
## YYYY-MM-DD: <the decision, stated as a fact>

- **Decided by:** <person>
- **Why:** <the reason, in a sentence or two>
- **What was built:** <commit, file or "not built yet">
```

## 2026-12-30: the embedding step reserves 17 GiB

- **Decided by:** the owner, after a measurement on the production host.
- **Why:** 24.9 GiB counted two models that are no longer resident together; the measured peak is 14.7 GiB. The 2.3 GiB on top covers what a sync's boundary model may leave behind, which was not measured.
- **What was built:** the default of `memory.footprints.embed_bytes`. A checkout older than `578e1e0` still needs 24.9.

## 2026-12-30: the memory check counts free plus cached files

- **Decided by:** the owner ("Build the fix"), over moving indexing to another machine or a hosted service.
- **Why:** the old sum left out cached files on the active list, so most syncs on the production host skipped indexing for nine days.
- **What was built:** `2addb17`. The 8 GiB reserve, the model sizes and the pressure limits are unchanged; a sync refused memory also updates the word index.

## 2026-12-29: a new search covers sent and received, over the last year

- **Decided by:** the owner.
- **Why:** the owner asked for it; the 14 Dec change had covered only the Timeline.
- **What was built:** `new_search` and `last_year` in `src/imsg/search_page/html.py`. The default fills the boxes only; a `/search` link without dates still means every date.

## 2026-12-03: the search page password minimum is 8 characters

- **Decided by:** Matthew Greer
- **Why:** 12 was more than he wanted to type for a page reachable only on the home network, where logins are throttled and hashed with scrypt.
- **What was built:** `MIN_PASSWORD_CHARS = 8` in `src/imsg/search_page/auth.py`, test in `tests/test_search_page_auth.py`.

## 2026-11-26: decisions are recorded in this file

- **Decided by:** Matthew Greer
- **Why:** a restarted session reads the decision and its reason here
  instead of re-arguing it; keeping decisions inside `GAMEPLAN.md` made
  that file too long to read first.
- **What was built:** this file, from `~/.claude/templates/repo-protocol/`.
