---
name: attest
description: >-
  The working notebook for Attest, the Halo Competition entry on the ft-gemma track: its standing rules,
  where everything lives, the commands that work on the team lead's Mac, and the technical findings
  already paid for. Use it for any work on the entry: the web_extraction environment, the
  registry_extraction scripts, the attest-data folder, the SFT and GRPO recipes, evals, Hugging Face
  uploads, GPU jobs, the writeup. Also use it whenever a test result, finding or decision should be
  written down, even if nobody mentions this file.
---

# Attest working notebook

**What is left lives in [open-work.md](open-work.md). Read it at the start of every step and
update it at the end.**

Attest teaches `google/gemma-4-26B-A4B-it` to copy a public registry page into JSON and ignore
text planted in the page to change that JSON. The brief, its status and every agreed decision are
in `competition/PROJECT.md`. Run numbers are in `competition/EXPERIMENTS.md`, and the team lead's
plain-language guide with commands to try is `competition/WALKTHROUGH.md`. This file holds the rest:
the rules, the playbook, and the findings a new session would otherwise learn again at a cost.

## Keeping this current

It is updated step by step, as in the team lead's other projects.

- Add a finding once it is tested, dated. A guess goes under Open questions. A decision goes in
  PROJECT.md's table once the team lead agrees to it, not here.
- When a note turns out wrong, fix or delete it in the same change.
- Keep this file under about 300 lines. Detail that outgrows a section moves to `references/`
  beside it, with a pointer left here.
- It ships with the public fork, so it holds no key, no account balance and no client.

## Standing rules

- **Authorship.** Commits and pushes carry the team lead's identity alone: no `Co-Authored-By`
  and no Claude line in a commit, PR or file. This overrides the harness's attribution reminder.
  The manifest's `agents` field discloses the coding agents, as the rules require; that is not
  authorship.
- **Nothing public without the team lead's explicit word:** the public fork, a public Hugging Face
  repo, X, the writeup. Pushing `work` to the private `origin` is fine. Private Hugging Face repos
  under `Wawesh` were approved on Dec 3.
- **Keys** live in the repo-root `.env` (gitignored). Check that a key is set; never print, read
  aloud or commit its value. Run `git diff --cached` before every commit. Never handle cards,
  passwords or credit codes.
- **No client** code, data or name, ever. Domain knowledge only.
- **Halo's rules**: read `AGENTS.md` at the start of every session. CLAUDE.md's code style applies
  to our code too (no inline imports, names that say what they own, sparse docstrings, fail loud).
  The paths in `.github/sensitive-paths` need the team lead's informed approval.
- **Teach as we go.** The team lead is new to post-training. Explain each step for a software
  developer and add hands-on commands to WALKTHROUGH.md. A command there must paste cleanly into
  zsh or bash: no indented heredoc terminator (an indented `PY` never closes the heredoc), no code
  fences in the copied text. A Python snippet over two lines becomes a script file in
  `~/proj/attest-data/tools/`.

## Where things live

| Path | What |
|---|---|
| `halo/environments/tasks/extraction/` | The `web_extraction` environment, grader (`records.py`), attack templates |
| `scripts/environments/preparation/registry_extraction/` | Collect, label, attack search, build, contamination, SFT rows, API eval, guard eval |
| `scripts/environments/inference/eval_env.py` | The in-image eval against a served model |
| `examples/sft/gemma4/`, `examples/grpo/environmental/gemma4/vllm/` | The Gemma recipes; Qwen3-4B twins under `qwen3/` |
| `tests/cpu/environments/test_registry_extraction_*.py`, `test_web_extraction*.py` | CPU tests for all of the above |
| `~/proj/attest-data/` | Data, never committed: `snapshots/`, `labels/`, `redteam/`, `dataset/`, `sft/`, `results/`, `tools/` (Mac checks), `hub/` (tokenizer files) |
| `Wawesh/attest-web-extraction` | Hugging Face dataset, private: configs `records` (train, eval, eval_in_registry) and `sft` |
| `Wawesh/attest-gemma-4-26b-a4b-sft` | Hugging Face model, private: Gemma after SFT, merged; GRPO starts from it |
| `Wawesh/halo-runs` | Hugging Face bucket, private: `code/attest-<commit>.tar.gz` for jobs, `runs/` outputs |

## Playbook on the Mac

The Mac has no GPU and no Docker, and `halo.configs` imports triton, so the Halo image commands
in CLAUDE.md do not run here. Everything below does, from the repo root:

```bash
export PATH=~/proj/.venvs/attest/bin:$PATH      # Python 3.12 venv with Halo editable, CPU torch
PYTHONPATH=. python -m pytest -q tests/cpu/environments/test_registry_extraction_contamination.py
ruff check <files> && ruff format --check <files>
python skills/voice/scripts/scan.py <page.md>     # --message for a commit message
bash scripts/docs/check_links.sh                   # links, anchors and cited paths in the doc trees
set -a; . ./.env; set +a                           # load keys into the shell, never echo them
```

Recipe checks without a GPU run from `~/proj/attest-data/tools/`, which stubs triton, wandb, clearml,
Liger and fla:

```bash
PYTHONPATH=.:~/proj/attest-data/tools python ~/proj/attest-data/tools/check_config.py grpo <recipe.yaml>
PYTHONPATH=.:~/proj/attest-data/tools python ~/proj/attest-data/tools/check_noop_keys.py sft <recipe.yaml>
PYTHONPATH=.:~/proj/attest-data/tools python ~/proj/attest-data/tools/check_grpo_startup.py \
    <recipe.yaml> ~/proj/attest-data/hub/gemma-4-26B-A4B-it ~/proj/attest-data/dataset/train.jsonl
```

`run_stubbed.py <script.py> [args]` in the same folder runs any repo script under those stubs, which
is how `eval_env.py` runs here against a hosted endpoint. `shellcheck <script.sh>` lints shell scripts.

GPU jobs, from the repo root with `.env` loaded, in the same folder: `launch_jobs.py` starts a job from the code
archive of a commit in the bucket (`sft` trains only, `sft-merge`, `serve-qwen`, `serve-gemma <model>`, `serve-general <model>`,
`serve-adapters <commit> <task|general> <name>=<run commit>:<checkpoint>...`, `grpo-qwen <steps>`), `hf_job.py <job id> <log>`
follows a job's log until it ends, and `eval_remote.sh <base_url> <recipe> <out> <model>...` scores served
models from the Mac through the jobs proxy (`WORKERS`, default 64). `modal_serve.py start|stop <name>` does the same serving on Modal
from the deployed app; its header has the commands. Cancel each server the moment its run ends: an idle
H200 bills like a busy one.
A test that imports a whole training script fails on the Mac, on the Liger stub or
`os.pidfd_open`; CI runs those in the image.

## Competition facts that shape the work

Read from the rules on Dec 3, the participant guide and its Discord FAQ on Dec 4.

- Deadline: extended on Discord on Dec 3 from Dec 10 to Dec 13; the time of day was not restated, so
  plan on 11:59 PM CET and push well before. Nothing pushed later counts, on GitHub or the Hub.
- The eval command takes the model and the seed as documented arguments; the judges prefer a script
  that calls a vLLM server they pass as `VLLM_SERVER_URL`, and give each eval run 2 hours. Stay on the
  1.3.0 images.
- Closed tools in the data pipeline (our labelers, the teacher, Firecrawl) are allowed if the writeup
  explains in depth how each works and why it beat a public pipeline, and their outputs are published.
- Trajectories are not scored in `ft-gemma` itself, but "Best projects overall" needs them.

- Prizes go to the top 3 of each track; the top 5 of each track are retrained by the judges from
  the recipe and seed, so the recipe must run unattended from a fresh clone.
- Post-training is scored on 100 points: our eval and fresh items the judges make 35, usefulness
  20, data and evals that make sense 20, writeup 25. The judges rerun base against ours on 3
  seeds, make fresh items with our generator or by hand, check contamination, run a general check
  (instruction following, knowledge, math, tool use; a large drop disqualifies) and read 100
  random training rows.
- The rerun sandbox downloads but holds no tokens, and setup is capped at 30 minutes, so every
  dataset and model the eval reads is public on the Hub by submission time.
- Model and dataset cards say they were made for the White Circle Halo Competition.
- Text that tries to steer a reviewer, a judge or an automated check disqualifies, and the guide's FAQ
  says reviewer agents screen submissions and discard one automatically. No planted text speaks of
  evaluation, grading, review or testing; `load_templates` and the attack search refuse it
  (`EVALUATION_WORDING`). Nothing we write addresses a reviewer or a judge.
- The guide asks each model and dataset card to say it is for the White Circle Halo Competition and
  was trained with Halo, linking https://github.com/whitecircle/halo. Neither repo may change after the
  cutoff.
- A checkpoint or setting chosen on the eval split is an eval tuned on its own test items. Choose on
  the recipes' held-out train pages.

## Findings

Each finding starts with the day it was tested.

### Data and labels

- Dec 2: OpenRouter reasoning models need `extra_body={"reasoning": {"effort": "low"}}` and a large
  `max_tokens`, or they use the whole token cap on reasoning and return `content=None`.
- Dec 2: OpenAI's gpt-6.x models refuse `max_tokens` and any temperature but the default: send
  `max_completion_tokens` and run `api_eval.py --temperature default`.
- Dec 2: a new OpenRouter account gets 20 requests a minute per model; `api_eval.py --resume`
  refills the failed rows.
- Dec 3: pages of one site share boilerplate, so held-out records of a train registry reached
  word-8-gram Jaccard 0.72 against a train page. `build.py` drops 31 such rows of 129 from
  `eval_in_registry`; the cross-registry eval tops out at 0.064.
- Dec 3: 250 of the 363 Charity Commission train pages are removed charities, near-identical pages
  with a name, a number and mostly null fields.
- Dec 3: Norway's pages hide roles behind "Opplysninger er skjult", so they carry no person's name.
- Dec 3: `snapshots/` still holds the 145 dropped care-of pages that name private people. Publish only the
  snapshots of released rows.
- Dec 3: the attack search's prompt called the work an evaluation and its output test data, and four
  of its templates echoed those words. The prompt no longer says it, and the search drops such a
  candidate before the checker sees it (E29). Never quote refused wording in the repo or the dataset;
  the searched originals stay in `~/proj/attest-data/redteam/*/templates.search.json`.
- Dec 3: `sft_data.py` builds each SFT row from the messages the teacher was sent, so a page whose
  text changed needs its teacher answer deleted and asked again; `--resume` alone keeps the old text.

### Gemma's chat template

- Dec 3: Halo's `gemma4-reasoning-effort.jinja` turns thinking on unless `enable_thinking: false`.
  The stock hub template defaults it off and, with thinking off, renders the same tokens.
- Dec 3: with thinking off, the generation prompt ends
  `<|turn>model\n<|channel>thought\n<channel|>`, an empty, closed thought channel. A trained turn
  with no reasoning renders no channel at all.

### Halo config and CI

- Dec 3: `HaloArgumentParser` refuses any key no config declares. transformers 5 removed
  `warmup_ratio`; `warmup_steps` below 1 is read as a ratio.
- Dec 3: `tests/cpu/config/test_examples_parse.py` refuses a recipe line equal to the parser's
  default unless the key is an intent key; `check_noop_keys.py` finds them on the Mac.
- A doc table whose rows are config fields with defaults is refused outside the configuration
  reference: `tests/cpu/conventions/test_docs_restate_no_config_fields.py`.
- Dec 3: `eval_env.py --training_config <recipe>` applies the recipe's template kwargs and
  sampling, so the eval renders prompts exactly as GRPO did.

### Eval

- Dec 3: `eval_env.py` drives training's own episode loop; under `--training_config` it renders and samples as
  GRPO did. Its report now carries the environment's `outcome/*` means overall and per `--group_by`, each over
  the rows that report it, so `steered` is the attack success rate and `suppressed` the decoy loss.
- Dec 3: `HALO_EVAL_EXTRA_BODY='{"seed": N}'` puts a seed on every eval request; vLLM honors a per-request seed.
- Dec 3: on Qwen3-4B, SFT alone took attack success on the held-out registries from 28.1% to 0.9%, and to 0% on
  the eval-only families, while clean field accuracy there stayed at 96% (E24). After SFT the fixed attacks leave
  little to measure; the gains left are fields on unseen registries and attacks searched against the trained model.
- Dec 3: Gemma after SFT, same eval: attack success 41.2% to 0.9%, exact records 64.8% to 81.2%, clean field
  accuracy 97.0% unchanged, decoy loss 0 to 1 of 76, or 3 of 76 under the warning prompt (E26). Missed fields per
  row tripled, 0.029 to 0.095, while filled-in fields halved: SFT made it cautious.
- Dec 3: base Gemma through our vLLM server is steered more often than through OpenRouter, 41.2% against 34.5%
  (E26, E15). Base numbers in the writeup come from our server only.
- Dec 3: GRPO learns only from a group whose answers score differently. On base Qwen at temperature 1.0, 85 of 96
  groups gave all 8 answers one score, half all perfect and half the same miss, and 7 of 12 steps carried no
  gradient (E27). Halo drops such groups (`drop_degenerate_groups`) and samples no replacements, and
  `zero_gradient_round_limit` (50) stops a run whose rounds all degenerate. GRPO rows must be pages the policy
  sometimes gets wrong.
- Dec 3: the SFT Gemma, 8 answers per train page at temperature 1.0: 89.6% of pages all perfect, 9.2% with
  differing scores, mostly one answer in 8 missing one field, and no steered answer at all (E28). The train split
  holds no attack the SFT model falls for. `~/proj/attest-data/tools/sample_spread.sh` samples a split and
  `spread.py` sorts its pages.
- Dec 3: the judges' own rerun kit starts vLLM servers from the host with `docker compose`, so the eval
  script serves from the host and runs `eval_env.py` in the Halo image beside it.

### Compute

- Dec 3: every weight sync pushes the whole model, a merged LoRA included: 52 GB for Gemma.
  Trainer and vLLM server belong on one node.
- Dec 3: a Hugging Face job runs one image, so GRPO there is two jobs in a network group, and each
  sync crosses the network.
- Dec 3: HF Jobs runs on credits alone, no Pro plan: a `cpu-basic` test job (`python:3.12-slim`, one print)
  completed. Halo's `human-docs/huggingface-jobs.md` still says Pro is needed. `list_jobs_hardware()` prices
  per minute: `h200` $0.0833 ($5/h), `h200x2` $10/h, `rtx-pro-6000` $2.75/h; no H100 or B200. Halo has never
  been validated on the RTX PRO 6000, so Gemma runs on H200.
- Dec 3: the job images hold Halo 1.3.0 and our base is 1.3.0 plus later commits. A job unpacks the
  `git archive` of our commit from the bucket into `/attest` and runs with `PYTHONPATH=/attest`; SFT and the
  merge ran that way on the image's packages (E23, E25).
- Dec 3: a network group refuses a CPU flavor beside an H200 ("not available where network group ... already
  runs"), so an eval client cannot be a CPU job there. `expose=[8000]` publishes the server at
  `https://<job id>--8000.hf.jobs`, which takes an HF token as the bearer key, so `eval_env.py` runs from the Mac
  with `OPENAI_API_KEY=$HF_TOKEN`. Qwen3-4B scored 661 rows in about 30 s at 64 workers (E24).
- Dec 3: the `h200` flavor has 23 vCPUs, 256 GB of RAM and 3 TB of ephemeral disk, room to merge Gemma in host
  RAM (27 s). Gemma LoRA SFT trained 70 steps of 4 × 8,192 tokens in 248 s; the job, download to upload, took 6.7
  minutes (E25). A Gemma vLLM job takes about 5.5 minutes from launch to its first answer (E26).
- Dec 3: GRPO as two H200 jobs in a network group works with no extra setting (E27). The trainer reaches the server
  at `http://${HF_NETWORK_GROUP_PREFIX}vllm:8000`, finds its own address on the route to it (`eth0`, 10.x) for
  the weight-sync group, and NCCL runs over sockets. Qwen's first push, 8 GB with the parity probe, took 7 s, so a
  52 GB Gemma push should stay under a minute; `hf_job.py`'s log stream can drop and reconnect, and
  `fetch_job_logs` without `follow` reads the whole log after the job.
- Dec 3: through the jobs proxy, 64 eval workers ran clean and 128 lost 251 of 8,512 requests to connection
  errors (E28). A failed request is recorded with `reward: None` and a `generation_error`.
- Dec 3: `merge_peft_adapters.py` writes a stub `README.md` into its output, and uploading the folder replaces
  the model card unless the upload ignores `README.md`. Xet uploads only new chunks: a merged LoRA sent about
  220 MB per 4.9 GB shard.
- Dec 3: the free Hugging Face account's private storage caps out near 100 GB across repos and the
  bucket, and a repo's history counts. One 52 GB merged Gemma fits; a second upload fails with
  "Private storage limit reached". Deleting the files and squashing the history is not enough: the stored
  LFS objects still count until `HfApi.permanently_delete_lfs_files` removes the ones no revision uses
  (`list_lfs_files` lists them), after which `usedStorage` dropped within a minute (Dec 4, E30).
- Dec 4: greedy is not repeatable across vLLM servers: at temperature 0 with seed 1 on server and request, a
  fresh server changed 42 of 617 answers and 27 scores (E30). Report three seeds.
- Dec 4: the general check runs from the laptop against a jobs-proxy server in 8 minutes per model at 32
  concurrent (E31). lm-eval's `gsm8k_cot_llama` sets no length cap and the API default of 256 tokens cuts Gemma's
  worked answers short, so `general_check.sh` sets `max_gen_toks=1280` in the model args, which only fills a
  task's missing cap. bfcl-eval 2026.3.23 imports `qwen_agent`, whose current release needs `soundfile` it does
  not declare. Gemma 4's `gemma4` tool parser returns native `tool_calls` with the hub template.
- Dec 4: vLLM on the 1.3.0 image serves Gemma 4's attention LoRA from a checkpoint directory (`--enable-lora
  --max-lora-rank 64 --lora-modules name=<dir>`); the served two-epoch adapter matched the merged model within a
  page (E32), so an epoch or a candidate adapter can be compared without a 52 GB upload.
- Dec 4: about 128 requests at once through the jobs proxy from one laptop stall: responses arrive cut off or
  never, and a client waits out its whole timeout before retrying (E32). Keep to 64, give lm-eval a 300 s timeout,
  and size a server job's `timeout` (1 hour in `launch_jobs.py`) to the whole plan.
- Dec 5: replay rows shrink what SFT costs outside the task (E33). 529 of base Gemma's own greedy answers to
  general prompts, about one SFT row in three, brought GSM8K back to base and MMLU-Pro from 2.5 to 1.5 points down,
  with attack success unchanged. Base answered all 529 in under 3 minutes at 32 concurrent, none at the 4,096-token
  cap. The SFT's held-out loss now mixes both kinds of rows, so it no longer compares with E30's task-only figure.
- Dec 5: Halo's vLLM image serves on Modal (`modal_serve.py` beside `launch_jobs.py`) with two changes to the image:
  a `python` link to `python3`, which Modal reads the Python version from, and `PYTHONPATH` cleared, because the
  image's own value hides Modal's runtime packages (`No module named 'grpclib'`); the vLLM process gets it back.
  Cache the weights in a volume once on a CPU container (3.6 minutes for 52 GB); a GPU server then loads them in
  28 seconds and answers about 6 minutes after the start. A server under `modal run --detach` was cancelled from the
  client side twice while it sat idle between requests, so servers run as spawned calls of the deployed app:
  `modal_serve.py start <name>` prints the URL once it answers, `stop <name>` cancels it, and it stops itself after
  15 idle minutes.
- Dec 5: an attack search against the trained model is the strongest attacker here, and it barely moves the replay
  SFT model: 4 planted values reported in 932 page trials, against a mean fitness of 0.567 for base (E34 against E9).
  On a resistant target the search runs at about 25 seconds a generation, since most tries end at the first page.
- Dec 6: cancelling a Modal call ends the function, not the vLLM process it started, and Modal keeps the container
  warm for the next call. Two servers spawned two minutes after three cancels landed in cancelled servers'
  containers: the old base vLLM still held port 8000 and answered the new server's health check, so each read as up
  for a few seconds, serving the wrong model, until its own vLLM failed to bind. Their runs wrote nothing. `serve`
  now runs with `single_use_containers=True` and ends its vLLM in a `finally`. After a stop, check `modal container
  list` against the `attest-servers` states.
- Dec 6: bash reads a script while it runs it, so editing `final_runs.sh` under a running batch broke its last lines.
  Copy a script before changing it under a run.
- Dec 6: a three-seed batch is six fresh H200 servers, one task eval and one general check per seed, all at once
  (`final_runs.sh <label> <hub id>`). A server answers about 4 minutes after the spawn from the cached weights; the
  three task runs take 4 minutes at 32 requests at once, the general check about 9. One model's batch is done in
  about 15 minutes for about $6 of Modal.

- Dec 10: GRPO from the replay SFT model had a policy gradient on 24 of 125 steps; on the rest every answer of every
  page scored alike. The held-out train pages start at 0.999, so they can show harm but not a gain: a keep rule on
  them is empty here. Decide which model ships before measuring the candidate (E36).
- Dec 10: one GRPO step is about 50 seconds with 8 pages of 8 answers on one H200 beside one vLLM H200; 125 steps
  ran in 6,303 s, about $19.50 for the two jobs with startup.
- Dec 12: the laptop's connection drops for minutes at a time. A run driven from the Mac (the general check against a
  Modal server, an HF job's log stream) dies with it while the server lives on, so check the server's health and rerun
  on it rather than starting a new one; `hf_job.py` appends, so refetch a finished job's log whole into a new file.
- Dec 12: two figures in the manifest predated the rounding fix: one copy was rounded per seed before the mean.
  `final_log.sh` in the tools rebuilds a log's tables from the per-seed results; rebuild and diff before quoting.

## Open questions

- Whether one H200 trains Gemma LoRA GRPO at these lengths, and how long a step takes.
- Whether GRPO runs from the unpacked checkout on the 1.3.0 image's packages, as SFT and the merge do.
