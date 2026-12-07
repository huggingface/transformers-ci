# Does a coding agent need `tci`? A/B results

Two controlled experiments measuring whether giving a coding agent the `tci` CLI
(and `relore`, the history search) changes its cost and its answer on real CI
failures. Each experiment runs two identical agents — same model, same prompt,
isolated git worktrees of `huggingface/transformers` — and varies only the tool
access. One agent has no CI-specific helper and must dig the failure out of the
Grafana/Tempo backend (or GitHub) by hand; the other uses `tci` + `relore`.

Numbers are the measured tokens / tool-calls / wall-clock for each run.
Single runs carry real variance, so read the direction, not the last digit.

## Experiment 1 — an obvious expectation drift

Task: fix a GPU integration test whose expected string drifted
(`mistral3` — `test_mistral3_integration_batched_generate_multi_image`, run
`47598193027`). The model now emits `"Silent waters calm,"` where the test
still expects `"stretch,"`. The agent with tools used lean output
(`tci failure --fields details.parsed,device.expectations_key_python` and
`--compact`).

| Metric      | no tools | `tci` + `relore` (lean) |
|-------------|---------:|------------------------:|
| Tokens      |   22,914 |              **19,372** |
| Tool calls  |       11 |                   **5** |
| Wall-clock  |      56s |                 **34s** |
| Patch       | correct  | correct (identical)     |

Both agents produce the same correct one-line patch — add a
`("cuda", (8, 6))` key with the actual `"calm,"` string. With lean output the
tool-equipped agent wins on all three metrics.

The payload size is the whole story here. An earlier run with *verbose* `tci`
output cost **more** tokens than the no-tools agent (21,901 vs 18,242), because
the full multi-KB failure record inflated the agent's context. Trimming the
record with `--fields` / `--compact` (5.7 KB → ~850 bytes for a real failure)
flipped the comparison. The tax was the payload, not the tool.

## Experiment 2 — a non-obvious failure

Task: analyze a cryptic `KeyError: 'read_index'` CI failure on PR #51816. The
no-tools agent was not told about the dashboard (it could use `gh`).

| Metric      | no tools (`gh`) | `tci` + `relore` |
|-------------|----------------:|-----------------:|
| Tokens      |          46,900 |           50,984 |
| Tool calls  |              23 |           **16** |
| Wall-clock  |            272s |         **234s** |
| Conclusion  |       **WRONG** |      **CORRECT** |

The conclusions diverged — that is the result.

- **With tools (correct):** `tci pr-diff 51816` showed the PR adds a new file,
  a decorator across ~28 models, and a *different, passing* test — it never
  touches the failing test or `cache.py`. `tci history` showed the same test
  passing *and* failing on identical code (and passing *after* the failing
  run): a flake. Recommendation: re-run and harden the test, no PR change.
- **Without tools (wrong):** invented a stale `as_view` → `gathered` parameter
  rename, with a fabricated test call signature, and recommended a rebase. The
  PR's own new code calls `cache.get_conv_state(..., as_view=False)` — no
  rename exists. A confident, detailed, plausible, wrong root cause.

Both agents were pointed at a local checkout on the wrong branch — it did not
contain the failing test or `cache.py`. The no-tools agent leaned on reading
code and confabulated. `tci` answers from the server keyed by PR and test id,
so it was immune to the wrong checkout.

## Takeaways

- **Easy bug:** with lean output the tools are cheaper, fewer calls, and faster
  for the same patch. The verbose payload was the only reason tools ever cost
  more; `--fields` / `--compact` removes it.
- **Hard bug:** the tools are the difference between a right answer and a
  confidently wrong one. Authoritative `pr-diff` / `history` stops the agent
  from inventing a plausible root cause.
- **Checkout-independence is the feature.** `tci` and `relore` answer from the
  server by PR / test / run id, not from the local tree — so they survive wrong
  branches, stale checkouts, and other people's PRs, which is exactly when an
  agent without ground truth confabulates.
