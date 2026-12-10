# Experiment protocols

Run commands from the repository root using the matching checkpoint and dependencies. Each section records its own inputs, comparison and limits.

## Environment

Use the project virtual environment with Python 3.12 or 3.13. In the Linux cluster checkout, retrieve the large files and install the pinned V100 dependencies.

```sh
./cluster git lfs pull
./cluster python -m pip install -r requirements.txt
```

For the Qwen diagnostic or its CPU regression suite, also install the three reference dependencies.

```sh
./cluster python -m pip install --no-cache-dir --no-compile --only-binary=:all: gguf==0.17.1 accelerate==1.10.1 psutil==7.0.0
```

A full Git checkout retains the historical source blobs used to authenticate older receipts. The [original experiment implementation](https://github.com/wassilysavin/for-mu-cluster/tree/013f8878f9658229f1c65d72af2a314db7631b7b) remains available for resuming a run created with that implementation.

## Native plan choice

Run this pilot from the completed scenario curriculum checkout on four allocated V100s.

```sh
./cluster git pull --ff-only && ./cluster python -u plan_choice.py
```

Three policies share the frozen FunctionGemma `new` weights. A generates the native answer greedily. B scores complete executable programs proposed from TRAIN, the function registry and the visible conversation. C also proposes ordered combinations of actions retrieved for clauses of the request. Each policy follows its own displayed replies across 12 open DEV dialogues (29 turns). Three pairs share a final question whose answer depends on the earlier exchanges.

B and C each consider up to eight programs per turn. They retain a valid greedy program among their proposals and admit options in proposal order within a budget of 384 additional model forwards, including one prompt prefill. Each complete native token sequence receives its full log probability through the stop token. An empty scoring set falls back to greedy. The report counts exact allowed programs proposed, scored and selected, paired gains and losses of whole dialogues, critical flags and unresolved cases. This small panel diagnoses where the correct answer is lost. Independent release evaluation uses a separate panel.

The runner authenticates the original scenario receipts and checks native greedy token parity on one archived decision per GPU before scoring. Each GPU prints an estimate of its remaining time after its first complete dialogue. Repeat the command on the same revision to resume saved arm/dialogue results. Use `./cluster python plan_choice.py --check` for the CPU oracle check and `./cluster python plan_choice.py --report` to verify the finished report in `runs/native-plan-choice-v1/result.json`.

A CPU scheduling run with a fixed greedy `decline_request` and tied scores scheduled 2,385, 2,565, 2,597 and 2,200 additional scoring forwards on GPUs 0–3 respectively. Actual choices change subsequent prompts, candidates and decode time. Historical single-GPU DEV155 greedy evaluations took 499–542 seconds for 155 responses after model load.

### Expanded comparison with a nine-hour total budget

After the pilot exits, use the same checkout and allocation.

```sh
./cluster git pull --ff-only && ./cluster python -u plan_choice_expanded.py --hours 9
```

The expanded experiment selects 256 complete dialogues (896 turns) from the previously evaluated, open scenario DEV. Each design contributes four dialogues for each of its four wording variants. Selection uses a fixed hash and the original scenario grader. All three policies run on their own answers. The 12 original pilot dialogues are reported separately. Each group of 16 in the fixed run order covers all 16 designs. Each group of 64 covers every design and wording combination. The oracle exercised 87 domain functions across the selected dialogues.

The budget charges the elapsed time between the pilot manifest and its final report, plus five minutes for the unrecorded pilot startup. Idle time between the completed pilot and the expanded launch is excluded. Four minutes of the remaining budget are reserved for CPU verification. The model workers have a hard timer. Each complete arm/dialogue result is saved separately.

The default budget is five hours. If that expanded run is already active, let its command exit before pulling the update and using the nine-hour command above. It resumes the same 256 dialogues and reuses the saved arm results. The nine-hour deadline is calculated from the original expanded start and original pilot charge. Interruptions after that start count toward the deadline. Reissuing the command keeps the same deadline.

At cutoff the report shows the number of complete three-policy comparisons and scores the longest consecutive prefix made of complete groups of 16. It records whole-dialogue gains and losses for each design and the range of effects when dropping one design at a time. Read the verified result inside `runs/native-plan-choice-expanded-v1/`. Use `./cluster python plan_choice_expanded.py --report` for CPU replay if the time allowance expired during verification.

## Paired teacher comparison

After the scenario curriculum has completed, run this command in the project checkout on the four allocated V100s.

```sh
./cluster git pull --ff-only && ./cluster python -u paired_teacher.py --gpus 4
```

The runner authenticates the completed scenario result and replays the saved FunctionGemma `new` answers on CPU. For each of 3,712 decisions it gives Qwen the same question, the complete 97-function contract and the history visible to the student at that turn, including earlier student errors. Qwen uses its own chat template and Hermes output syntax. Both answers are executed from the same before-state and graded for the delivered answer and resulting state. The 1,024 preselected dialogue turns provide the primary comparison. The other supported turns and 128 outside-scope controls remain in the report. Independent conversations with Qwen would require a separate evaluation.

The command uses the project's existing reference environment. Each GPU loads one FP16 inference replica from the pinned Q3_K_S weights of Qwen3-4B-Instruct-2507. The coordinator streams one verified 1.89 GB GGUF into shared anonymous Linux memory. It caches 15.9 MB of tokenizer and configuration files in the checkout. The disk guard counts the existing reference cache, the new cache and the diagnostic outputs, and reserves 512 MiB of free space. A restart downloads the weights again if additional answers are needed.

If the first version stopped during memory setup before generating any answers, pull the update and repeat the same command. It keeps the original manifest and tests that the Linux kernel can create, seal and reopen a four-byte memory file before downloading weights. After each worker saves 25 new answers it estimates its remaining time from its own measured speed. The slowest worker determines when generation finishes.

The shared lease covers all four workers. Each worker saves every answer before processing the next one. After interruption repeat the command on the same revision. The short report counts wins, regressions, critical flags, disputed grades and differences in functions, arguments and history references. The full report is `runs/paired-teacher-qwen4b-v1/result.json`. To verify and print a completed report on CPU, use `./cluster python paired_teacher.py --report`. The comparison measures this particular quantized teacher on saved student trajectories and uses zero training updates.

## Scenario curriculum

Use the `cluster-python` checkout with the completed weekly comparison and its two saved checkpoints. From an existing tmux session on the allocated four V100s, run

```sh
./cluster git pull --ff-only && ./cluster python -u scenario_compare.py --gpus 4
```

The runner checks the identities of the actual-history parent at step 7991 and the weekly full checkpoint at step 12035. It obtains the first two model responses for each of 4,044 TRAIN scenarios from the parent and records what was actually displayed. Those histories determine the training targets, including what can be repeated, corrected or retried after an unsuccessful reply. Three target turns per scenario plus 4,044 examples from the frozen weekly dataset give 16,176 presentations. A two-update numerical pilot runs separately. The new branch inherits the parent's optimizer and trains for 4,044 updates with one example per GPU per update. Both old checkpoints are reused directly.

The new TRAIN combines 475 scientific source examples across seven workflows. Each new dialogue uses a distinct pair of scientific calls with their arguments. The 4,044 replay examples cover the 229 strata of the earlier TRAIN. The final training receipt counts the parent's actual errors and the supervised retries that followed them.

All three checkpoints then pass through the same fresh DEV in closed loop. Each follows its own replies during 1,024 supported dialogues with one preselected target turn each. The suite also contains 128 standalone outside-scope requests. The 1,024 dialogues use distinct scientific pairs and 16 authored dialogue designs. The report gives paired gains and losses, results by design, success of whole dialogues, critical flags and unresolved reviews. Its primary comparison is the new checkpoint against the weekly full checkpoint. Independent expert review and browser acceptance use separate evidence.

The bootstrap resamples the 16 dialogue designs. Estimates from this authored panel describe performance on these designs. Generalization to users' questions and variation across training seeds require separate measurements.

After completion, `./cluster python -u -m diagnostics.inspect_scenario_failures` verifies the saved comparison and replays all 12 DEV shards on CPU. It reports the first failing turn under the frozen evaluator, flags earlier unresolved reviews, and groups results by target depth and the scientific functions present in the new TRAIN scenarios. Each checkpoint follows its own recorded history. Add `--families` for results by dialogue design. The reader prints its report to the terminal.

Before publication, the CPU audit executed 12,132 TRAIN targets and 4,361 allowed DEV programs against the function registry on scripted histories. All 97 domain functions occurred in DEV. Reference DEV inputs ranged from 12,946 to 19,728 tokens. None of the 1,820 distinct normalized DEV questions occurred among the 15,214 question forms checked in earlier open TRAIN and DEV sets. Scientific facts and individual function calls recur by design. The unordered scientific call pairs are disjoint across the new TRAIN, fresh DEV and pairs found together in the weekly TRAIN.

The shared execution lease, seven-day deadline and disk guard apply across restarts. After a disconnect, reattach to the running tmux session. If the process exited, repeat the launch command on the same revision. Completed rollout groups, optimizer checkpoints and DEV receipts provide resume points. The final report is `runs/scenario-curriculum-v1/result.json`. To verify the corpora on CPU only, use `./cluster python -u scenario_compare.py --check`.

## Compare explicit history references

Run this in the existing cluster tmux session, from this repository on `cluster-python` with the project environment active.

```sh
./cluster git pull --ff-only && ./cluster python -u history_prompt_ab.py --gpus 4
```

Both arms load the existing treatment checkpoint at step 7991 and evaluate all 1,250 public actual-history DEV cases. The control uses the existing prompt. The explicit arm adds an index of actual exchanges, scientific subanswers, revisions, failures and active clarifications. The original transcript and tool contract stay in the prompt. Both arms expose all 97 domain functions plus the currently legal dialogue functions. With an empty history their prompts are identical.

Each arm uses four independent V100 replicas in parallel. A complete dialogue stays with one replica and continues from its own displayed output. Fixed-prefix cases use their authored histories. The arms run sequentially under the shared execution lease. Both use the same weights, greedy decoding and generation limits, with zero training updates.

`runs/history-prompt-ab-v1/result.json` records the scores for each panel, including whole dialogues, outside-scope handling, critical and unresolved cases, and context overflows. The primary effect is the paired difference in complete supported answers and state on closed loop, with a 95% interval resampled by scenario family. This is a diagnostic comparison on public DEV.

After an interruption, repeat `./cluster python -u history_prompt_ab.py --gpus 4` with the same checkout and GPU allocation. The runner verifies saved observations and generates the remaining cases. It enforces the 3 GB diagnostic disk budget and the 512 MiB physical reserve. To verify the frozen DEV and tool contract on CPU, run `./cluster python history_prompt_ab.py --check`.

## Compare history formats on fixed prefixes

After the earlier job exits, run this command from the repository in your cluster tmux session with the project environment active.

```sh
./cluster python -u history_prompt_abc.py --check && ./cluster python -u history_prompt_abc.py --gpus 4
```

The runner uses the saved `treatment-1729` checkpoint at step 7991. Each condition sees the same 288 reviewed public DEV prefixes and all 97 domain functions. `control` uses the standard prompt, `flat` and `indexed` add the same facts with the same instruction, and `instruction` adds only that instruction. Each prefix is evaluated independently with a neutral session ID. Four replicas process each condition under the shared execution lease. Model weights stay fixed.

The primary contrast is indexed minus control on complete answer and state. The report also includes secondary contrasts, gains and losses, new automatically flagged critical errors, unresolved-score bounds and a paired interval over the 96 authored scenario blocks. The frozen scorer is used for this diagnostic. Source-level adjudication, generalization to new scenarios, multi-obligation scientific requests, whole dialogues and outside-scope quality require separate evidence.

The CPU check verifies the tokenizer budget, full menu and reproduction of the authored scores. GPU execution requires four allocated V100s, the previously completed history experiment and parity receipt, and the existing LFS assets. The run enforces the 3 GB diagnostic disk budget and 512 MiB free-space reserve. Results go to `runs/history-prompt-abc-v1/result.json`. Repeat the same command after an interruption to continue from its last verified observation. The earlier A/B stays in `runs/history-prompt-ab-v1/` and uses its original commit for resume.

For a short read-only report of indexed-versus-control losses and newly flagged critical cases, run:

```sh
./cluster python -m diagnostics.inspect_history_prompt_abc
```

The report verifies all four saved conditions and lists the affected cases once. It shows the native calls, reference choices, displayed-answer excerpts and matches against frozen alternatives. The replay uses saved outputs and the exact evaluator. Its flags retain their automatic status.

## Fresh history prompt comparison

From the existing cluster checkout on `cluster-python` in tmux:

```sh
./cluster git pull --ff-only && ./cluster python -u history_probe.py --gpus 4
```

One frozen comparison measures the effect of adding the nested index to the stock prompt at treatment step 7991. Each prompt answers the same 192 authored questions about the same fixed histories, with all 97 domain functions available. Each scenario contributes one scored answer. Six design blocks of 32 cover dialogue repair, object selection, pending clarifications and everyday scientific follow-ups. The primary outcome requires the complete displayed answer and dialogue state to agree with a frozen allowed outcome. The older 288 cases are excluded from the denominator.

Before publication we replayed the 470 history exchanges and all 237 allowed final programs. All 662 question texts were distinct after normalization, and none matched the 14,552 distinct normalized questions recovered from the 16 open TRAIN and DEV files. This comparison checks exact reuse of wording. Several scenarios intentionally exercise the same scientific functions and dialogue operations.

Startup replays all authored programs, checks both prompt lengths and verifies the source checkpoint. Four GPU workers share each arm, and the two arms run in succession. Completed generations survive interruption. Rerun the same command to resume. The CPU preflight alone is available as `./cluster python history_probe.py --check`. Output is contained in `runs/history-probe-v1/` under the shared lease and existing disk limits.

`result.json` records paired gains and losses, changes within each design block, newly flagged critical cases and the possible net change under unresolved reviews. The two-sided exact McNemar test and paired intervals describe sampling uncertainty under an independent-root model. The unresolved bounds separately describe grading uncertainty. Review new critical flags and discordant outputs before proposing any change to the default prompt.

After completion, run `./cluster python -m diagnostics.inspect_history_probe` for a short CPU report. It verifies the eight saved observation files, replays the recorded answers, and counts each scenario where both arms missed. The table assigns one type to each automatically determined nonpass and shows how often both arms share that type. For rejected arguments it compares the saved calls with the frozen alternatives, preserving ties and mixed differences. Three examples illustrate the most frequent pairs of types.

The review section counts scenarios disputed in control only, indexed only and both. A determined verdict paired with a disputed one still contributes to its own arm’s column. Add `--cases` to list the selected case IDs, grouped by the two verdicts. Classification describes the frozen evaluator and executor outputs. Independent scientific review is still required for disputed answers.

These are authored engineering scenarios selected for coverage. They share domain functions and authorship and were not sampled from production traffic. They measure a single continuation with a supplied history. Independent end-to-end dialogues and representative user requests are needed to estimate application accuracy.

For scale, if gains occur on 12% and losses on 2% of independent pairs, 192 pairs have about 97% power for a two-sided exact test at 5%. At gains of 6/288 and losses of 11/288, as in the older diagnostic, power is about 10% at 192 pairs and 82% at 1,700. These are calculated planning scenarios. The calculation averages the exact binomial test over the possible counts of discordant pairs.

## Targeted TRAIN supplement and dialogue DEV

`assets/targeted-train-v1.jsonl` adds 141 examples for the errors shared by both weekly checkpoints. In 24 dialogue families, the same question follows four different histories. A prior failure can shift an answer ID, remove the requested answer or leave another clarification pending. Another 45 examples cover function selection and argument shape or values. The check verifies that 37 invalid argument mutations fail at execution.

`assets/targeted-dev-v1.json` contains nine new five-turn dialogues and 24 fixed-history or standalone challenges. For the dialogue panel, each next prompt must use the model's actual history. The evaluator resolves the expected reference against that history. The audit executes the gold path and checks how the remaining turns behave after an error at each of the first four positions. It also checks normalized wording for overlap against published TRAIN and DEV files. `assets/targeted-corpus-v1.json` records corpus and authoring hashes.

Verify both assets on CPU from the repository root.

```sh
./cluster python -m training.targeted_dialogues check
```

Use this TRAIN as a supplement to the weekly corpus. In a paired experiment, start from the same checkpoint, keep the optimizer and update budget fixed, and replace matched replay slots with targeted cases in one arm. Evaluate both arms on the fresh targeted DEV and the frozen DEV233, DEV155 and DEV1250. Report whole dialogues, exact supported answers with correct state, critical errors and unresolved reviews. The targeted DEV is sized to diagnose these particular failures. The training and evaluation comparison is pending.

## Expanded weekly TRAIN and its size comparison

The full dataset is `assets/week-train-v2.jsonl`. It preserves the original 5,169 examples and adds continuations of recorded histories, scientific questions with changing conditions, and mixed-scope requests. The data reader also supplies a 5,169-example subset drawn from this expanded mix for the size comparison. Both arms receive four examples per optimizer update and the same order of task types and token-length bins. The small arm revisits more examples.

To verify every example on CPU from this checkout, run

```sh
./cluster python -u extended_train.py check
```

After the step-8151 TRAIN-fit report is complete, run this from the repository root in the existing cluster tmux session with the virtual environment active.

```sh
./cluster git pull --ff-only && ./cluster python -u week_compare.py --gpus 4
```

The two arms run sequentially on four V100s. Each starts from the saved step-7991 checkpoint with its FP32 Adafactor state and completes 4,044 updates. The matched arm draws from 5,169 distinct examples, the full arm from 16,174. Each arm makes 16,176 draws with the same stratum at each position. The runner reads the packed corpus directly and records exact draw hashes and token totals. The small arm has one update in which the frozen schedule repeats an example.

A two-update numerical pilot must pass before training. The run ends at step 12035 for both arms and compares their final checkpoints on the same public DEV233, DEV155 and DEV1250 as the authenticated baseline. The primary metric is the supported answer plus state score on the DEV233 closed-loop panel. The report includes paired uncertainty by scenario family and separates this diagnostic result from checkpoint promotion.

The deadline is 168 elapsed hours from the initial launch, including interruptions and evaluation. Both arms share the existing disk accounting and 512 MiB physical reserve. After interruption, rerun the Python command with the same checkout to reuse the saved checkpoint and observation journals. The report is `runs/week-train-volume-v2/result.json`. To verify both schedule hashes and exposure totals without GPU work, run `./cluster python -u week_compare.py --check`. The [dataset audit](train-audit.md) describes the corpus, overlap checks and limitations.

## Original weekly TRAIN for FunctionGemma

`assets/week-train-v1.jsonl` is the complete native supervised dataset. It contains 5,169 distinct training inputs. There are 2,957 curated replay cases, 1,472 new dialogue continuations and 740 new scientific multi-part questions. The dialogues cover repeating a displayed reply or a single answer, retrying after failure, revising an argument, and asking for clarification. Scientific compositions preserve the requested order of two or three obligations. The 2,212 new rows reuse scientific facts and questions from TRAIN anchors.

In the current checkout, run

```sh
./cluster python -u week_train.py check
```

This CPU check reads the published dataset and validates every native token receipt. Developer prefixes reference shared text fragments. Both prefixes and fragments are stored once in this UTF-8 JSONL. Each `example` contains the user's question, the complete user-turn suffix with the displayed history, the native target, the expected calls and the original TRAIN IDs. The summary records corpus counts and the body checksum. The published file is 20,927,555 bytes, with SHA-256 `5187779fc940c9ff19adaa90fee2233b9ea5815a5acb74420b0f012af12ae50e`. The Python reader `week_train.iter_batches(updates=..., seed=1729)` reconstructs exact `input_ids` and `prompt_tokens`, shuffles cases reproducibly per epoch, and carries leftover examples across epochs to fill batches of four. The loss applies only to tokens after the prompt boundary.

**Planned experiment.** First complete the existing step-8151 TRAIN-fit diagnostic. Keep step 7991 as the weekly baseline. Compare +160 updates on the weekly set with the baseline on the same DEV, then evaluate after the first full pass (+1,293 updates). A second pass (+2,585 cumulative updates) is worth testing if longer training is improving transfer and preserving previously supported tasks. Examine complete dialogues, literal quotations, critical errors, out-of-scope requests, unresolved reviews and earlier DEV regressions alongside supported answers. If TRAIN is already well learned and DEV stalls, investigate the first divergent turn on actual model trajectories.

The original dataset remains available for inspection and rebuilds. The volume comparison above draws the matched control from the expanded corpus.

The 1,472 new dialogue rows use 384 authored history families and recurring language patterns. The 740 compositions use 370 families, including both orderings. Executing gold calls verifies compatibility with the frozen application. Independent scientific adjudication and performance on real user dialogues require separate evidence.

## Compare paraphrases and semantic contrasts on four V100s

From the repository root on the Python branch, run the following command in your cluster tmux session with the project environment active.

```sh
./cluster python -u transfer_run.py --gpus 4
```

Both arms start from the saved FunctionGemma treatment checkpoint at step 7991 with its FP32 optimizer state. Each trains for 160 updates of four examples, using four V100s together. The runner completes the arms sequentially under one lease. It checks the saved cluster artifacts and disk allowance, runs a numerical pilot, and resumes recorded progress when the same command is repeated. All transfer artifacts are inside this checkout. The combined additional disk budget is 3 GB, including the existing reference-model cache and reserve.

The two TRAIN files use the same 160 dialogue roots and the same overall distribution of wording and intended actions. The ordinary arm pairs two paraphrases of one request with a history. The contrast arm pairs two different requests with that history. For example, a user can ask to quote the displayed failure or retry the underlying question. Each arm has 320 variable presentations and 320 common replay examples. Half of the variable presentations also coincide across arms. Sixteen roots use saved student histories. The runner reconstructs the other 144 and verifies native targets and prompt/target token balance before training.

The new DEV contains 161 primary turns, including 24 four-turn dialogues, and a separate 72-case panel with controlled histories. Each candidate generates its own dialogue history. The report compares full delivered answers and dialogue state, whole dialogues, outside-scope handling, critical errors and unresolved reviews. It also checks the frozen DEV155 and DEV1250 regressions. The first seed is 1729. A gain of at least five percentage points on supported primary turns, a positive lower family-bootstrap confidence bound, more complete dialogues and passing regression guards trigger the confirmatory pair with seed 2718. The terminal prints the effect and interval. The complete comparison is saved in `runs/semantic-transfer-v1/result.json`.

The dataset declarations are in `assets/transfer-train-*.jsonl` and `assets/transfer-dev-v1.json`. The CPU preflight is `./cluster python transfer_run.py --check`. The new DEV is public and diagnostic. The independent product TEST remains closed.

### Compare the saved outcomes

From the same checkout with the environment active, print the report with one command:

```sh
./cluster python inspect_transfer.py
```

The report pairs cases by ID across the original step 7991 and both trained arms. It prints gains and losses for supported turns, complete dialogues, outside-scope requests and the fixed-history challenge panel. A breakdown by request type includes retries and ambiguous references even when their totals did not change. Examples show all three verdicts and whether the two trained arms saw the same prior conversation. The final two model-table columns give supported scores on DEV155 and the closed-loop portion of DEV1250. The script reads saved observations and verifies their hashes. It requires the existing run folders and uses CPU only.

### Measure TRAIN fit after 160 updates

From the same checkout, evaluate the saved step-8151 checkpoints with the four cluster GPUs:

```sh
./cluster python -u check_new_train_fit.py --gpus 4
```

Each branch generates answers from its exact saved training prompts. The four GPUs divide the examples for one checkpoint at a time. The diagnostic checks 320 new examples and 320 shared replay examples per arm. Within the new examples it separately counts identical prompt–target pairs present in the other arm and pairs unique to this arm. A pass requires the expected delivered answer and resulting dialogue state. The report includes exact calls, unresolved reviews, critical errors, and a breakdown by request type.

The saved fresh DEV score provides a transfer check. High fit on branch-unique TRAIN alongside low DEV suggests prioritizing generalization. When many training answers still fail, inspect those errors before testing extra updates against the current checkpoint. The 90% threshold is a diagnostic guide. Each arm has its own new cases, so the unique-case scores alone cannot establish which training method is better.

Results are written under `runs/new-train-fit-v1/` within the existing disk allowance. Repeating the command verifies and reuses saved generations. It performs no training and uses the existing DEV report without regenerating answers.

If the previous JavaScript runner saved only its experiment receipt for the same inputs, the Python run writes to `runs/new-train-fit-v1/revisions/python-v1/`. The previous receipt stays in place. A previous run with recorded generations requires its original implementation.

## Saved error reports

Run these CPU reports from the repository root on a checkout with the saved results.

```sh
./cluster python -m diagnostics.inspect_student_errors
./cluster python -m diagnostics.inspect_qwen_failures
./cluster python -m diagnostics.inspect_qwen_cases --remaining-reviews
```

## Recheck Qwen format on the same 32 TRAIN cases

After `TRAIN_FIT_COMPLETE_REFERENCE_NOT_QUALIFIED`, run this in the existing environment and checkout:

```sh
./cluster python -u qualify_reference.py --gpus 4
```

This runs **only the original 32 qualification cases**, split across four V100 GPUs. It performs no training, student evaluation or DEV generation. It uses the existing pinned Qwen snapshot offline; no weights or dependencies are downloaded. Results are separate under `runs/train-fit-reference-v1/revisions/qwen-hermes-v1/result.json`. The original diagnostic's 3 GB disk account includes this child directory and its existing results/cache; the account is not reset. The shared execution lease and private temporary paths remain in effect.

The adapter requests Qwen's documented [Hermes JSON tool-call format](https://qwen.readthedocs.io/en/latest/framework/function_call.html), using the official non-thinking chat wrapper and the complete original compact function contract. It does not expand that contract into a duplicated per-tool `tools=` payload. Only two transport instruction lines and the output-format instructions change; the question, history, function meanings and all argument constraints are retained. Greedy decoding, FP16 weights, context and completion limits remain those of the previous reference recipe; this is not a claim of optimal Qwen quality. Each worker explicitly enables the recorded deterministic numerical policy.

Every original response and token ID is saved. Only a complete, valid Hermes batch ending at the model's EOS is serialized into the executor's native format. Names, arguments, types and order remain model-selected; prose, malformed JSON, duplicate keys and unfinished batches are failures, not repaired outputs. Admission still requires at least **30/32 valid batches and one complete supported answer**. Passing this check does not start any further experiment or establish domain quality or product acceptance.

Use `./cluster python -u qualify_reference.py --gpus 4` to resume after interruption, without pulling new code. Saved responses are verified and reused; a completed run only verifies and displays its report without loading a model. Run inside your existing private tmux session if you may disconnect. Offline checks: `./cluster python -m unittest tests.test_qwen_transport tests.test_qualify_reference tests.test_inspect_reference`.

## Finish the stopped current comparison

The original `history --repair-parity` command retains its 36-hour budget and returns an existing `budget_stopped` result. The user authorized completing both current arms and their checks regardless of duration on 2026-11-16. Once that coordinator has exited, use the separate continuation below inside the same personal checkout and original Python environment:

```sh
. ../.venv/bin/activate
./cluster python -u finish_history.py --gpus 4
```

Run this inside an existing tmux session. If outside tmux, first enter one with `./cluster tmux new -A -s gemprf-history`, then run the commands there. This uses the private socket in the checkout. Do not nest tmux sessions or run two coordinators. The shared execution lease rejects concurrent model jobs.

This continuation authenticates the original numerical PASS, collected TRAIN, worker identities, schedules, checkpoints and saved DEV prefixes. It finishes only **control-1729 and treatment-1729**: 786 updates per arm from 7205 to 7991, known DEV155 at 7598, and all 1,250 fresh DEV observations at 7991. A completed control training checkpoint and its known DEV are reused. Only missing fresh DEV replies are generated; treatment resumes from its latest saved checkpoint if present. Four GPUs train each arm; the original evaluator still uses the primary GPU. No new model or dependency download is needed.

Only the elapsed-time cutoff is removed. Original model/training/evaluation files, dataset hashes, optimizer recipe, 3,246 cumulative update ceiling, disk admission and 512 MiB reserve remain intact. The original `budget.json`, `result.json`, manifests and existing stage receipts are preserved. Pending worker checkpoints and evaluation logs advance in their existing paths; the new manifest, inherited work account and stage receipts are under:

```text
runs/actual-history-v3-4gpu/revisions/rope-alignment-v1/recovery/checkpoint-io-v1/completion-v1/
```

Repeat `./cluster python -u finish_history.py --gpus 4` after an interruption without changing files or resetting accounts. Its final `result.json` compares the full first pair using the original gates; unresolved reviews remain unresolved. It does not start seed 2718 or establish product acceptance. Conservative elapsed accounting can include an uncertain offline interval, so it is not GPU compute time. The TRAIN-fit diagnostic below automatically uses and authenticates this completed continuation; an incomplete continuation blocks diagnostic admission.

## TRAIN fit and stronger reference

To inspect a completed reference admission, including `TRAIN_FIT_COMPLETE_REFERENCE_NOT_QUALIFIED`, run:

```sh
./cluster python inspect_reference.py
```

The reporter reads the saved identities, qualification receipt and all 32 responses, verifies their hashes and counts, then prints failed conditions and two bounded response excerpts. It distinguishes insufficient valid native formats from zero complete supported answers. It does not load models, access the network, rerun evaluations or change saved results. A newer reporting-only Git commit is allowed; the original saved experiment identity remains authoritative. Use `--examples 0` for counts only or `--examples 4` for more examples.

Run this diagnostic **after the actual-history comparison has finished**, using the continuation above if it stopped on time. Keep the checkout unchanged while a coordinator is running. The diagnostic requires a saved terminal result containing the baseline and both complete seed-1729 arms; it refuses partial pairs and an active execution lease before downloading any model. The diagnostic itself does not resume, retrain or modify the history experiment.

Inside your personal `vsavin/for-mu-cluster` checkout, with the existing environment active:

```sh
./cluster git lfs pull &&
./cluster python -m pip install --no-cache-dir --no-compile --no-deps --only-binary=:all: gguf==0.17.1 accelerate==1.10.1 psutil==7.0.0 &&
./cluster python diagnose.py --check &&
./cluster python -u diagnose.py --gpus 4
```

Run the final command inside your existing tmux session. If you need a new one, start `./cluster tmux new -s gemprf-diagnostic`, then run `./cluster python -u diagnose.py --gpus 4` inside it. Reconnect with `./cluster tmux attach -t gemprf-diagnostic`. After an interruption, repeat the same diagnostic command with the same code and run directory. Do not reset source budgets, remove checkpoints, or create a second coordinator.

**Storage:** this revision replaces the earlier 8B proposal. It uses a **3,000,000,000-byte additional disk budget**, including new diagnostic results, one shared reference snapshot, temporary files/cache growth, a 512 MiB free-space reserve and 64 MiB allowance for the Git/LFS sidecar and small dependency. Existing environments, source runs and frozen assets are retained separately and do not have to fit into that additional allowance. Have 3 GB free before the branch update. The eight pinned reference files total **1,850,319,396 bytes**; weights alone are 1,834,426,016 bytes. GGUF expands into RAM, with no FP16 weight copy on disk. Four workers share those files. No existing folders or caches are cleaned.

Before downloading, the coordinator admits the missing pinned bytes plus 384 MiB for outputs and cache metadata. Every controlled result write is serialized under one disk lock and checked against the cumulative budget and current free space. It counts allocated bytes, deduplicates hardlinks, includes private cache growth, and never treats deleting an old cache as new budget. A larger-than-expected result or external loss of free space stops safely before the next record; no cases are silently discarded. The budget bounds storage; completion still depends on actual output sizes and shared-filesystem availability. This is application-level accounting, not an operating-system quota on other processes.

**Product limit:** the browser model still must fit within **200 MB**. Qwen is a temporary diagnostic reference, not an application artifact. Higher reference quality would guide experiments; it would not prove that the same quality can be compressed into 200 MB.

**Hardware:** four allocated V100 32 GB GPUs, with at least 12 GiB free per GPU. The existing pinned `requirements.txt` stays unchanged; the extra small dependencies are `gguf==0.17.1`, `accelerate==1.10.1` and `psutil==7.0.0`, installed from binary wheels without a dependency upgrade or build. Each GPU holds an independent inference replica. Model loading is staggered to reduce host-memory pressure. Cases are distributed across GPUs; all turns of one DEV dialogue stay on one GPU. This is parallel inference, not distributed training.

The diagnostic performs:

1. Authenticate the latest completed history recovery, its numerical PASS receipt, checkpoint lineage, frozen schedules and complete DEV observations. Measure baseline 7205 and both seed-1729 checkpoints 7991; do not select a winner or cherry-pick the better seed.
2. Restore the exact fixed TRAIN inputs. The panel contains 1,572 common examples and 480 examples from each history arm: 2,532 distinct cases. The 720 historical common contexts are supplied in a checked sidecar, reconstructed from original authoring records and matched to the original tokenized prompts. Existing TRAIN is unchanged.
3. Admit the reference transport on 32 predetermined TRAIN-only cases, including the longest native-token prefix. At least 30 must produce parseable native batches and at least one supported case must pass fully. A failed format gate withholds reference DEV but still measures all three students' TRAIN fit and saves the failed reference evidence. This is a transport check, not proof of strong domain competence.
4. Generate answers for all 2,532 fixed cases with each student and Qwen. Score full delivered answer plus state, literal native exact match, canonical call match, errors and unresolved cases separately. Legitimate complete equivalent programs are accepted by the semantic rubric. Frozen TRAIN labels remain the reference; this does not independently establish their scientific truth.
5. Evaluate Qwen on the unchanged DEV1250, retaining its own actual histories. Reuse the students' authenticated, complete source DEV observations with the unchanged executor/rubric, rather than run their evaluations again. Fixed-prefix inputs are identical; closed-loop inputs naturally differ after each model's own earlier answers. Report panels and whole dialogues separately, with paired pass/fail counts and unresolved cases disclosed.

Each trained arm saw 2,052 distinct examples in 3,144 presentations. Its **own-seen TRAIN fit** excludes the other arm's 480 examples; those are reported as cross-history transfer. Baseline fit covers the 1,572 common members of its earlier full-v2 TRAIN, not all 2,977 original examples. Qwen did not train on this corpus, so its score is reference performance on the TRAIN panel, not memorization fit.

The reference is the official [`Qwen/Qwen3-1.7B-GGUF` Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077), pinned to revision `90862c4b9d2787eaed51d12237eafdfe7c5f6077`. Native configuration/tokenizer files are pinned separately to [`Qwen/Qwen3-1.7B@70d244c`](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e); no native weight shards are downloaded. Official Transformers 4.57.3 loads the quantized GGUF into FP16 memory. This measures a quantized reference recipe, not equivalence to the original full-precision weights. Non-thinking greedy decoding has a 2,048-token generation limit. FunctionGemma keeps its original 512-token limit; tokenizers differ. Qwen receives the same developer contract and complete JSON question/history, with a mechanical chat-wrapper change and explicit native-call formatting instructions. There is no semantic routing, output repair, reasoning extraction, hidden tool-name conversion or context truncation. Prefill uses 256-token chunks and the official full cache with MATH attention. Context overflow remains a recorded planned failure; OOM and nonfinite logits stop for investigation and preserve completed observations.

Greedy non-thinking inference is a fixed diagnostic recipe; Qwen's model card recommends sampling. A poor reference result may reflect prompting, format adaptation or domain knowledge. It is not a demonstrated ceiling of the compact model. No new training, parameter updates, sealed TEST access or product acceptance occur in this command.

Results are in `runs/train-fit-reference-v1/result.json`. `COMPLETE_DIAGNOSTIC` means both TRAIN fit and reference DEV completed; `TRAIN_FIT_COMPLETE_REFERENCE_NOT_QUALIFIED` means student TRAIN fit completed but the reference failed its format gate. Neither is product acceptance. Raw generations, original tokenizer IDs, hashes, delivered replies, all scores and per-GPU observations remain beside the report. Shared TRAIN prompts are reconstructed from the immutable tokenized TRAIN file; original before states are stored once. Compact receipts replace repeated states with hashes. Replaying the pinned executor restores full states without another model call. Frozen identities bind resumes to each checkpoint, phase and GPU assignment. Dataset, code, model revision, source results and dependency versions cannot silently change during a resumed diagnostic. The same shared execution lease covers downloads and all model workers; workers exit if their coordinator disappears.

Local checks before publication cover recovered contexts, equivalent programs, complete dialogue sharding, resume integrity, shared disk accounting, compact receipt reconstruction, private paths and a tiny random official-Qwen dense/chunked calculation. Actual reference quality, FP16 behavior and V100 memory fit are measured only when this cluster command runs.

```sh
./cluster python -m unittest tests.test_diagnose tests.test_diagnose_integration tests.test_reference_model
./cluster python -m unittest tests.test_eval_diagnose_data tests.test_eval_diagnose_dev
```

| File or folder | Purpose |
| --- | --- |
| `experiments.json` | Architecture, training recipe, dataset identities and hashes, experiment IDs, and comparison criteria. |
| `experiments-volume.json` | Frozen TRAIN volume comparison and fresh development suite. |
| `experiments-full.json` | Full TRAIN course: batch four, three epochs, resource limits and checkpoint selection. |
| `experiments-history.json` | Current actual-history comparison from checkpoint 7205, including fresh DEV and matched schedules. |
| `run.py` | The entry point for training, evaluation, and reports. |
| `model.py`, `ledger.py` | The PyTorch model and checkpoint code, and the run log. |
| `eval_tools/evaluate.py`, `evaluation/` | Development scoring against actual conversation history. |
| `assets/` | Base weights, tokenizer, starting checkpoint, frozen datasets, and evaluator contracts. |
| `runs/` | Local results, checkpoints, and observations. Git ignores this folder. |
| `cluster`, `private_runtime.py` | Launch commands with temporary files and dependency caches confined to `.runtime/` in this checkout. |
| `diagnose.py`, `eval_tools/diagnose_data.py`, `eval_tools/diagnose_dev.py` | Post-run TRAIN-fit measurement and four-GPU reference comparison. |
| `finish_history.py` | Finish the existing seed-1729 pair without an elapsed-time cutoff, preserving its original protocol and records. |
| `inspect_reference.py` | Read a completed reference-admission report and display verified counts and short failed-response examples. |
| `qualify_reference.py`, `qwen_transport.py` | Recheck only the same 32 TRAIN cases using Qwen Hermes output and the existing weights. |
| `reference_model.py` | Pinned local Qwen download, transport adapter and bounded-memory inference. |
| `assets/diagnostic-train-contexts.*` | Exact restored TRAIN histories and their provenance; no new training examples. |

## Private temporary files

Keep this checkout inside your personal directory, for example `vsavin/for-mu-cluster`. Use `./cluster` before Python, pip or new tmux commands:

```sh
./cluster
./cluster python test_history.py
./cluster python -m pip install -r requirements.txt
```

The launcher overrides inherited temporary/cache settings before the child process starts. Python temporary directories use `.runtime/tmp`; pip, PyTorch, Triton, CUDA and Hugging Face caches use `.runtime/cache`. Atomic checkpoint and receipt staging remains beside the destination inside `runs/`. New tmux sessions use the explicit short socket `.runtime/tmux`. Python bytecode writes are disabled. Scratch directories must be real directories owned by your user and not writable by others; symlinks are rejected. Tests remove only their newly created temporary directories. Existing external caches are neither moved nor deleted. `HOME` and system settings are not changed.

Python entry points also configure these paths, but the launcher is required to cover interpreter startup, pip and other child tools. This configures this workflow; it is not an operating-system sandbox for arbitrary commands. `.runtime/` is excluded from Git.

## Checkpoint cleanup recovery

The latest V100 run passed the exact RoPE controls, short dense/chunked MATH controls and both complete native generations (48 and 43 tokens). It then stopped while cleaning the temporary checkpoint-reload directory with `Errno 39: Directory not empty`. Training and TRAIN-history collection had not started; no complete parity PASS receipt was published.

The checkpoint reader returned CPU tensors sharing the safetensors file mapping. Those tensors could keep the temporary file open after its reader context exited, preventing cleanup on NFS. The reader now copies tensors into owned memory before validation. JSON publication also closes its temporary file before linking or unlinking it. Cleanup failures cannot replace an earlier validation error. These are resource-lifetime corrections; model calculations, weights, optimizer, data and tolerances are unchanged.

Inside the same checkout, active environment and existing tmux session:

```sh
./cluster python -u run.py history --gpus 4 --repair-parity
```

The fixed `checkpoint-io-v1` recovery validates the stored cleanup failure and frozen `rope-alignment-v1` evidence before creating its own manifest. A recorded numerical failure, existing parity PASS or started training blocks this recovery. All earlier manifests, failures and checkpoints remain intact. The recovery records the old and new source hashes and shares the original budget and execution lease. Spent time is retained; budget rollback and `--hours` overrides are rejected.

The official reference continues to use MATH, its own DynamicCache and prefill chunks of at most 256 tokens without dropping prompt tokens. The gate checks canonical RoPE components at long positions, repeats short dense/chunked controls and full-prompt logits, compares complete native calls for both the median and longest prompts, and checks loss, gradients and checkpoint reload. The 7205 baseline and both training arms will be evaluated using the same corrected runtime. The existing four-GPU pilot remains mandatory before training.

A new numerical mismatch blocks training and retains its failure report. If time remains, a full-prompt mismatch also captures compact layer differences in the same process. For an ordinary interruption, repeat the same command without changing the checkout. Recovery reports are under `runs/actual-history-v3-4gpu/revisions/rope-alignment-v1/recovery/checkpoint-io-v1/`; the shared account remains the original `budget.json`.

The complete gate is repeated before collection and training. The cleanup correction has local regression tests; the complete recovered V100 run remains unverified. Do not delete the failed run, reset its budget, or restart it under a new ID. All temporary paths remain inside the personal checkout.

The earlier RoPE correction remains: canonical CPU `1 / base**exponent` frequencies replace per-call GPU `base**(-exponent)`. Its previous long-prompt logit discrepancy no longer appeared in the latest V100 log. The original MATH and RoPE failure evidence is retained.

## Current experiment: actual-history-v3

This branch compares how the model learns to address actual dialogue history. It starts from your completed **7205 checkpoint and its optimizer**, already stored under `runs/full-train-v2-4gpu-full-course/`. It never substitutes the earlier 6419 selection or the bundled 4847 checkpoint.

From this repository, inside your existing environment and tmux session:

```sh
./cluster git lfs pull
./cluster python -m pip install -r requirements.txt
./cluster python test_history.py
./cluster python run.py --suite history check
./cluster python -u run.py history --gpus 4
```

If you are already inside tmux, run the command there. Otherwise create a private session with `./cluster tmux new -s gemprf-history` first. Reconnect to that session using `./cluster tmux attach -t gemprf-history`; earlier sessions created without the launcher still use their original socket. For an ordinary interruption, repeat **the same** `./cluster python -u run.py history --gpus 4` command with this checkout unchanged. The existing cleanup failure requires the explicit recovery above; numerical failures require investigation. Fresh runs use the same corrected runtime and bounded MATH reference. One repository lease prevents duplicate model jobs.

The run performs these stages automatically:

1. Verify the real 7205 weights, complete optimizer, original full-course receipts and frozen inputs. Compare the custom runtime with **Transformers 4.57.3 Gemma3**, using identical effective weights, tokenization and declared numerical tolerances. This is an offline reference check; no extra model download occurs. Numerical failure blocks training.
2. Collect 360 TRAIN-only prefixes from 7205, requiring 1,452 generation requests before resumptions. Materialize 480 reviewed continuation policies across 192 scenario families and eight groups. Raw model replies remain in the histories; they never become supervised gold merely because the model generated them. Actual histories are collected here because the 7205 checkpoint is on your cluster.
3. Freeze tokenized schedules. Every update contains two common old TRAIN examples and two history examples. Common replay covers all 97 domain functions. Both seeds use 3,144 presentations per arm (786 updates); prompt and supervised-token totals must each differ by at most 5%, without truncation or dropped cases.
4. Run the four-GPU numerical pilot, evaluate the unchanged 7205 baseline, then train control A and treatment B **sequentially**, each using all four allocated GPUs. Evaluate known DEV155 at update 393 and the fresh panels after update 786. Evaluations and history collection use the primary GPU; training uses all four.
5. Apply the frozen diagnostic gates. Run the second pair from the same 7205 with seed 2718 only if the first pair passes and the complete second pair fits the remaining budget. Unresolved semantic reviews or infrastructure failures prevent automatic promotion.

**Prospective protocol amendment:** strict old-row matching was impossible for the new dialogue scenarios. Both variable halves therefore use the same collected content: A reconstructs the earliest legal, content-preserving target order; B retains the actual order. Address wording and native IDs are remapped together. Invalid-reference errors, conditions and pending requests must retain their meaning. If no earlier order preserves them, the identity pair is retained and counted. This tests the position/order training package, **not** pure history provenance or old-data-only continuation. The 50% common replay remains identical at the same positions. See `assets/history-amendment.json`.

Fresh evaluation has separate denominators: 288 fixed-prefix cases; 898 closed-loop turns (834 supported, 64 outside scope, 128 whole dialogues, including 194 standalone questions covering 97 functions); and 64 additional turns in eight long dialogues. Complete answer plus state is primary. Whole-reply and answer-level quotations admit equivalent complete programs only for the same actual occurrence and scope. Repeated questions link whole scenario families into conservative bootstrap blocks. No fresh DEV output is used to author TRAIN. Sealed TEST is absent and remains closed.

The entire experiment has a 36-hour model-worker budget and at most 3,246 charged optimizer updates, including pilots and repeated work after interrupted checkpoints. It preserves a 512 MiB free-disk reserve, verifies hashes on resume, keeps atomic checkpoints and records actual before/after states. Interrupted phase time is conservatively charged through recovery; the budget does not reset. The larger-model reference and a separate model-based sample-sizing study are deferred. Panel sizes are engineering choices, not a claim of statistical optimality.

Files added for this experiment:

| File | Purpose |
|---|---|
| `experiments-history.json` | Frozen assets, recipe, panel sizes and prospective amendments. |
| `history.py` | Stage orchestration, budget, checkpoint provenance and paired decisions. |
| `training/history_prepare.py`, `data_tools/history_data.py` | TRAIN-only collection and matched schedule preparation. |
| `history_parity.py` | Independent official-runtime numerical gate. |
| `eval_tools/evaluate_actual.py`, `eval_tools/evaluate_known.py`, `evaluation/` | Actual-history evaluation and the reviewed old DEV rubric. |
| `assets/history-*`, `assets/actual-history-v3-dev.json` | Readable scenario specifications, source hashes, review receipts and fresh DEV. |
| `tests/test_history.py` | CPU tests for interruptions, provenance, budgets and decisions. |

Results stay under `runs/actual-history-v3-4gpu/`; individual training arms use sibling folders with that prefix. `result.json` contains the complete comparison, `comparison-1729.json` and optional `comparison-2718.json` preserve each pair, and `budget.json` records charged work. `collection/` retains the collected histories and immutable TRAIN, while evaluation folders retain raw generations and full semantic observations. The terminal prints a short summary and the report path. This selects diagnostic evidence, not a production-ready model.

## Historical full TRAIN v2

With earlier jobs stopped, use your existing environment and checkout:

```sh
git lfs pull
python run.py --suite full check
python run.py full --gpus 4
```

This is one model trained from the bundled **4847 checkpoint**, not from a remote intermediate run. The frozen corpus contains 2,977 distinct examples: 2,941 retained examples and 36 reviewed recovery examples using the actual-dialogue v2 contract. Each epoch contains 3,144 presentations, including 120 outside-scope and 47 clarification repeats. Its fixed order repeats for three epochs. There is no random shuffle or mutable data generation on the cluster.

Five retained retry targets are corrected for the v2 failed-exchange contract, and five later histories are rebuilt coherently from those corrections. The earlier dataset files remain unchanged. Each line of `assets/train-full-v2.jsonl` is one case: `question` is readable user text, `calls` is its supervised function program, and `history_origin` identifies the provenance of its context. `input_ids` contains tokenizer IDs, `prompt_tokens` marks the answer boundary, and `positions.full` / `positions.pilot` specify exactly when the case is presented. Constructed recovery examples are identified as constructed contexts; they are not represented as fresh model-error observations.

Visible GPUs 0–3 each process one example, then their token-weighted gradients are summed for one Adafactor update. The global batch is **four**, intentionally different from the earlier volume experiment's batch of two. The learning rate remains 1e-4. Each epoch has 786 updates; epoch checkpoints are steps 5633, 6419 and 7205. This course therefore cannot isolate the effect of TRAIN size by comparison with the old batch-two runs.

The runner first audits two extreme four-example batches against an independent sequential reference, repeats each reference update from identical state, and verifies checkpoint save/reload. Strict deterministic kernels, complete gradient capture and the numerical gates are mandatory. Pilot updates do not initialize the course. Next it evaluates the original 4847 on all 155 DEV cases, then trains and evaluates each full epoch. Evaluation preserves complete five-turn dialogues and runs on the primary GPU. TEST is absent from the course and remains closed.

One shared execution lease covers the entire course. Frozen data, code, runtime and GPU identities are recorded. Checkpoints include optimizer state and the schedule cursor, and are saved every ten updates and at each epoch boundary. Reissue the same command after interruption; do not pull new code during a run. The command resumes its original identity, elapsed deadline and optimizer budget. Repeated or interrupted attempts consume the same budget; the maximum is 3,246 charged updates including pilot reference checks. The elapsed limit is 36 hours from the first start, including disconnected time and evaluations. A smaller `--hours` can be set only when first creating a course. The cluster allocation should also impose its hard walltime limit.

Before each epoch, the runner checks remaining disk and estimated training-plus-DEV time. Its first estimate uses the slowest measured pilot update; later estimates use completed course updates with a safety margin. If another complete epoch cannot fit, it reports the checkpoints already evaluated. Inputs are shared, without additional dataset copies. Output-space admission counts the pilot checkpoint, three epoch checkpoints, one temporary checkpoint, four DEV logs and a 512 MiB free-space reserve. Existing files and other folders are not deleted.

The default controller directory is `runs/full-train-v2-4gpu/`. Its `course.json` fixes the clock and experiment identities; `optimizer-budget.json` records charged updates. `selection-epoch-N.json` records each provisional choice. Final `result.json` contains baseline and epoch scores, the selected checkpoint and any budget-related stop. Individual pilot, baseline and course logs are in the adjacent folders named with the same prefix.

Selection requires strictly more complete supported answers while preserving whole-dialogue and outside-scope success, without increasing unresolved reviews or allowing detected critical errors. Equal supported scores keep the earlier checkpoint. This is provisional DEV selection; it is not product acceptance or a guarantee of quality.

To survive an SSH disconnect, open a tmux session from the repository with your environment active:

```sh
tmux new -s gemprf-full
```

Inside that session, with the same environment active, start the course:

```sh
python -u run.py full --gpus 4
```

Detach with `Ctrl-B`, then `D`. Reconnect after logging in with `tmux attach -t gemprf-full`. Start the course only once; reconnect to its existing session to inspect progress.

## Historical TRAIN-volume comparison

Use the `train-volume-v1` branch and keep the checkout fixed until both arms finish. Run these commands from the repository in your existing Python environment. Use the same `runs/` directory for all jobs sharing the GPU. From an empty run directory, the free-space check needs about 684 MiB for the first round or 782 MiB for both rounds, including a 512 MiB reserve. The runner checks space again when saving checkpoints and writing evaluation observations.

```sh
git lfs pull
python run.py --suite volume check
python run.py compare
```

`compare` runs a two-update pilot on the longest inputs and longest target, reloads the pilot checkpoint, scores the original 4847, then trains and evaluates both arms sequentially. Both arms start from the original 4847. The pilot's updates are discarded. The first round compares 1,280 and 1,520 distinct cases after 760 updates per arm. Both arms receive 1,520 presentations with the same capability quotas. The difference in dose is 61 input tokens and four supervised tokens per arm. The wider arm spends 240 draws on distinct matched programs where the smaller arm repeats cases.

After checking the first-round results, you can repeat the frozen order in each arm to reach 1,520 updates per arm.

```sh
python run.py compare --rounds 2
python run.py report
```

The runner saves the exact checkpoint and the DEV observation log for each milestone. The paired results are in `runs/train-volume-v1/comparison-760.json` and `comparison-1520.json` inside the same directory. Supported answers, outside-scope responses, and whole dialogues have separate paired counts. DEV155 includes 51 standalone supported questions, 16 complete five-turn dialogues, and 24 outside-scope questions. The v2 dialogue contract can replay the displayed answer or error, retry a failed exchange, and clarify an ambiguous reference. Score differences are preliminary until independent review of disputed answers.

Reissue the same command after an interruption to continue from its last saved checkpoint. A comparison holds one execution lock across all stages. Its time budget defaults to 36 elapsed hours from first start, including evaluations and interruptions. You can set a smaller budget at first start with `--hours`. Before each round the runner estimates whether both arms and both DEV checks fit from pilot and baseline timings, with a safety margin. Use the cluster allocation for a hard walltime limit. Keep one checkout and shared run directory during execution.

### Four GPUs

After the previous command has exited, update the checkout and use four V100 GPUs from your cluster allocation:

```sh
python run.py compare --gpus 4
```

The default run ID is `train-volume-v1-4gpu-v2`, separate from the one-GPU comparison. It starts both arms from 4847 and preserves all existing results. The earlier `train-volume-v1-4gpu` pilot records remain separate. New code or GPU layout cannot silently resume an old run identity. Do not update the checkout during an active comparison.

Narrow uses visible GPUs 0 and 1; wide uses 2 and 3. Each pair processes the same two examples per update concurrently, sums gradients normalized by their combined supervised-token count, and applies one Adafactor update. Batch size, learning rate, example order, and checkpoint format remain unchanged. `CUDA_VISIBLE_DEVICES`, if set by your allocation, determines these logical indices. The recorded identity includes the selected devices and execution mode.

Each pair must first match two independent sequential reference updates for loss, normalized gradients, adapter weights, and optimizer state, then save and reload its checkpoint. Each reference update is also repeated from its identical saved in-memory state to check repeatability. The original reference trajectory is restored afterwards; it is not aligned to the paired trajectory. All differences are recorded in a `pilot_numerical_audit` event before a failed comparison stops execution. Four-GPU mode enables strict deterministic PyTorch algorithms and sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization (an existing `:16:8` setting is also accepted). The execution identity records this policy. Unsupported deterministic operations stop the pilot. Loss, weight, and optimizer tolerances are unchanged from v1; the additional gradient check also limits relative L2 error to 1e-5. This hardware pilot is required; CPU fixture checks are not a substitute. After a fresh baseline DEV evaluation, the two training arms run concurrently. Each arm's DEV evaluation runs on its primary GPU with complete dialogues in order, so all four GPUs are used for training, while baseline and evaluation stages use fewer GPUs. Speedup is measured by the pilot rather than assumed to be fourfold.

The first round needs about 718 MiB free, including the 512 MiB reserve, two pilot checkpoints, and two simultaneous temporary checkpoints. Both rounds from scratch need about 815 MiB. Inputs are shared without extra copies. Each worker inherits the coordinator's execution lock and stops if the coordinator disconnects; a worker failure stops its sibling and keeps saved checkpoints. Reissue the same command to recover. An unverified pilot restarts from 4847, and completed evaluations are reused.

Results are written to `runs/train-volume-v1-4gpu-v2/comparison-760.json`. For the optional second round, use `python run.py compare --gpus 4 --rounds 2` with the same checkout and run ID. The 36-hour budget remains measured from the comparison's first start. The time gate uses the slower parallel arm, including its DEV evaluation.

## Distillation versus error corrections

After the active job exits, stay on `cluster-python` and run:

```sh
./cluster git pull --ff-only && ./cluster python -u distill_resume.py --gpus 4
```

The coordinator authenticates the completed `scenario-curriculum-v1` report, checkpoint `new` and its saved observations. Both arms fork that checkpoint and its optimizer state. Historical runs, the sealed TEST and application architecture are unchanged. Use a persistent terminal session on the cluster; the same command resumes saved work after interruption. Do not update source files during a run. Only the user operates the cluster.

The December 10 launcher repairs teacher process ownership while preserving the original frozen study. Linux binds the parent-death signal to the thread that created a child. In revision `3dfd4b7` the lazy teacher started inside a temporary inference worker; retiring that pool could kill the server after warmup. `distill_resume.py` starts a needed teacher from the persistent main thread before the pool opens. Fully cached phases use CPU replay without starting the teacher. Its parent-death protection, shared lease, model, backend, decoding and study bindings remain unchanged. The original source files stay frozen for existing receipts; use the new launcher for fresh and resumed work.

Before any new teacher call, the launcher records an immutable `infrastructure/teacher-main-thread-v1.json` amendment linked to the frozen manifest and its own source hash. It authenticates existing baseline files and retains warmup journals as byte prefixes that may grow only by appending new records. The final result links this amendment. Existing baseline checks and committed teacher generations are reused; a process restart streams the RAM-only weights again.

**A: ordinary distillation.** Qwen3.8-27B generates one complete three-turn trajectory for each of the 4,044 existing TRAIN scenario roots. This teacher pool is frozen and reused across rounds.

The first 16 roots in each shard form a transport warmup (64 roots, 192 turns in total). At least 90% of these replies must have complete valid native batches, and at least one root must pass every answer+state check. Otherwise training stops with the raw replies saved. These roots are reused in the full 4,044-root collection. This checks adapter operation; it is not the quality benchmark or a substitute for the complete DEV.

**B: corrections on student histories.** Before each of two rounds, the current B checkpoint answers those same three-turn scenarios. The teacher then answers each request from the student's exact displayed before-state, including failed exchanges. A teacher correction never replaces an earlier student response in that trajectory. First student errors, all teacher failures and rejected targets remain in the evidence.

Only roots whose three teacher targets pass complete answer-and-state checks in both arms enter that round. The same root IDs enter A and B. Incomplete calls, contract errors, detected critical failures and unresolved grades are rejected. The checker verifies the teacher's actual program rather than substituting an allowed reference program. This filters demonstrations using the existing formal contract; it does not establish independent scientific adjudication. Filtering coverage and the number of admitted corrections are reported.

Targets must also fit the student's native input and output limits; this is recorded separately from answer-and-state verification. A valid teacher reply on an oversized student history remains in the raw evidence and cannot silently become a truncated training example.

Before each round, at least 25% of all roots and 10% of each TRAIN workflow must remain paired-admissible. These are predeclared engineering coverage gates to prevent days of repeating only a few verified labels, not statistical guarantees about dataset quality. Insufficient coverage stops that round before training and preserves all evidence.

Every arm receives **4,044 optimizer updates per round**, batch size four: exactly three scenario draws and one identical common replay draw in each update. There are 12,132 scenario presentations and 4,044 replay presentations per arm per round. Admitted scenarios cycle deterministically when filtering leaves fewer than 4,044 roots; rejected roots are never silently counted as learned. The replay covers all 97 functions. Learning rate, Adafactor state handling and token-weighted completion loss use the existing frozen recipe. Full prompts and completion masks are checked with the native tokenizer, without truncation. Prompt/target token counts are reported because student and teacher histories can differ in length. Each stage must pass the existing strict four-GPU numerical and checkpoint reload pilot before training.

The fresh [DEV artifact](../distillation/dev-v1.json) contains **1,024 authored dialogues, 3,712 total turns including 128 outside-scope requests**, with all 97 functions and 16 design families. Scientific parameter pairs are disjoint from the scenario TRAIN and 22 prior open TRAIN/DEV artifacts; follow-up wording is newly authored. The dataset remains a systematic developer-authored benchmark. It is not a representative independent user study or a sealed acceptance TEST. Its generating code, exclusions and exact source hashes are retained in [distillation/](../distillation/).

The baseline and both arms after every round receive the same complete closed-loop DEV. The report retains primary answer+state accuracy, full-dialogue accuracy, outside-scope results, automatic critical flags, unresolved grades and paired gains/losses. It compares A/B and each arm against baseline. Unresolved grades stay in planned denominators. Confidence intervals resample the 16 authored design families; they do not imply 1,024 independent design samples. This is a one-seed diagnostic experiment, with no automatic product promotion or claim of 95% quality. No best round is selected on DEV and presented as an independent test result.

The teacher is pinned to [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and a hashed [Q8_0 GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF). It runs with the official chat template, reasoning effort `xhigh`, greedy decoding, 4,096 generated tokens, and the complete 97-function contract. Only its final complete native action batch becomes a student target; reasoning is preserved in compressed evidence. This is supervised sequence distillation, without cross-tokenizer probability matching. Length-limited reasoning is retained as a failed target, never relabelled as a complete answer.

Teacher inference uses one pinned llama.cpp CUDA 11.8 / SM70 server split across all four V100s, with four request slots and FP32 KV caches. Student training uses four gradient replicas; DEV uses four independent workers with complete dialogues kept together. Phases share the existing exclusive execution lease. The teacher server inherits that lease and terminates if its parent dies.

The **29,047,086,048-byte teacher file stays in sealed anonymous host RAM** and is never written to disk. It is streamed once per coordinator process, retained between phases, and released when that process exits; the GPU server closes between teacher and student phases. At least that much available RAM plus 2 GiB is required. The server backend, tokenizer and license are small project-local downloads; no package upgrades or system installation are required. Downloads use pinned hashes, and the backend is compiled in GitHub CI, not on the cluster. The download's [MIT license](../distillation/LLAMA-LICENSE) accompanies the release and this checkout. All temporary files, logs and caches stay inside the checkout. The coordinator enforces the shared 3,000,000,000-byte experiment/cache budget, including the existing Qwen cache, a 512 MiB reserve and auxiliary allowance. Disk guards can stop before an over-budget write without discarding evidence. The wall-clock duration is not capped; progress prints per-shard estimates after 25 new roots.

Results are in `runs/distillation-correction-v1/result.json`. The two-round plan preserves all 4,044 scenarios and leaves more space for their auditable replies under the 3 GB policy. Ordinary JSONL targets would require about 59 MB per arm per round; the generated `training.json` instead contains readable identity/size/hash metadata and one compressed JSONL payload. It expands into bounded host RAM for random access, without an uncompressed disk file or archive. The source TRAIN and DEV in GitHub remain readable JSON/JSONL.

Rollouts and DEV use lossless compressed JSON records. Teacher token IDs are stored once in a binary representation; the pinned tokenizer reproduces the exact original reasoning and raw response on CPU. The full original record hash is checked after reconstruction. No reasoning text is discarded. Checkpoint milestones share hardlinks with the latest checkpoint. A restarted rollout can repeat its last incomplete three-turn root. Training can repeat updates since the last checkpoint (at most nine); committed checkpoints and completed DEV shards are reused. Results print after every DEV and every paired round. After completion, the same command verifies stored files and replays DEV evidence on CPU without loading a model. An explicit `--report` requires a completed result. `--check` verifies the fresh DEV on CPU without loading teacher weights.

Local CPU and Linux memfd tests verify protocol, isolation, resume and dataset mechanics. The CUDA backend is compiled for V100 in GitHub CI; actual teacher loading, memory use and numerical training pilots must be measured by the user's cluster run.

## Earlier wording comparison

```sh
python run.py train pilot-4847-fp32
python run.py test baseline-4847
python run.py train replay-control
python run.py test replay-control
python run.py train replay-treatment
python run.py test replay-treatment
python run.py report
```

The pilot runs one FP32 update using the two longest examples and verifies the saved checkpoint by reloading it. It records time and peak allocated GPU memory. The first FP16 pilot produced a nonfinite loss. Use `pilot-4847-fp32` for the new runtime and keep the original run log for comparison. For interrupted training with the same runtime, rerun the command with `--resume`. Checkpoints are saved every ten updates and at the final update. Use `--run-id NAME` for a new replicate and the same ID for evaluation. To use a pilot with a custom run ID, pass `--pilot-run-id NAME` when training either arm.

### Earlier experiment design

Both arms contain 760 examples in fixed order and run 380 updates. They share 668 examples. The treatment replaces 92 old wordings with independently reviewed new wordings matched by function calls and typed arguments. Both arms cover 97 functions and include 84 outside-scope cases and 40 clarifications. The eligible matched additions were all standalone examples. This experiment measures wording changes with replay.

Each TRAIN line stores one example. `prompt_tokens` marks where the supervised answer starts in `input_ids`. `positions` gives the example's index in each arm that uses it.

`test` runs the 700-case development suite. Session IDs are fixed across arms. The evaluator uses the model's actual conversation history. Prefixes that need independent review remain visible as unresolved. Critical counts are preliminary until independent review. Compare full supported answers and state, whole dialogues, outside-scope responses, critical errors, and unresolved reviews separately.

Each run writes `run.json` with code, architecture, device, checkpoint, TRAIN and DEV identities. `events.jsonl` records progress. `result.json` binds the measured DEV scores to the exact checkpoint and observation log. `report` emits these identities and metrics together as JSON for comparison. Use the same `--runs` directory for jobs that share an execution lock.
