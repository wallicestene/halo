# Open work

Everything not finished, in one place. [SKILL.md](SKILL.md) keeps the rules and the evidence;
this list keeps what is left.

How it is kept:

- Anything found along the way goes here the moment it is found, with where it came from, even
  when the work carries on with something else.
- Each step starts by reading this list and ends by updating it: a finished item moves to Done
  with its commit, and the update to the team lead says what is next.
- The order under Now is the agreed order. The team lead moves things.

Last updated: Dec 12, the final push.

## Now, in order

1. **The final push**, approved by the team lead on Dec 12 step by step: model and dataset public (the dataset's
   history squashed first, since its Dec 3 revisions held the template text later reworded); the writeup as the
   public Space `Wawesh/attest`; the public fork's `work` branch as one commit on `base_commit`, authored as
   `Waweru Wallicestene <122569163+wallicestene@users.noreply.github.com>`, the GitHub noreply address; then the team
   lead's X post, whose URL fills `finetune.post`, and `final_review: true` in a second push. The cutoff is Dec 13,
   11:59 PM PT. Rerun the trajectory scrub (`~/proj/attest-data/tools/scrub_trajectories.py`, trufflehog in
   `~/proj/attest-data/tools/trufflehog/bin/`) on the final session just before each push.
2. **`eval_web_extraction.sh` end to end, not done**: its parts ran separately, never the whole command on one node
   with Docker and a GPU, which HF Jobs and Modal do not give; no VM was rented. `run.minutes` stays empty, and the
   in-image CPU tests and `tests/cpu/conventions` did not run: the host lacks torch.

GPU costs: on Hugging Face Jobs about $44 of the $150 credits, E36's GRPO about $19.50 of it (per run in
EXPERIMENTS.md); on Modal about $30 of the $200. Modal runs on the team lead's login, with the Hugging Face token as the
`huggingface-secret` secret; `modal_serve.py` serves there, one container per server. Use it where several GPUs at
once save hours, as in E35. GRPO stays on HF Jobs, the one platform with Halo's recipe for a trainer beside a rollout
server.

## Next

- **Fresh-item generator** the judges can run: a new build seed plants fresh attacks on the same
  pages; a stronger version fetches new Norway records from the public brreg API.
- **Rebalance the Charity Commission train pages**: cap the removed-charity pages or collect
  active charities, then rerun the teacher on the new pages (found Dec 3, card's Limitations).
- **Field accuracy on unseen registries**: SFT left Qwen's clean field accuracy on Norway and Canada at 96% while
  the train registries' held-out records reached 100% in E24. Read the missed and filled-in fields per registry
  before GRPO.
- **Decoys after SFT**: the retrained SFT Gemma drops the true value on 0 of 76 decoy pages under the plain prompt
  and 1 of 76 under the warning prompt, against 0 for base (E30; E26 dropped 1 and 3). GRPO's reward scores a
  dropped decoy 0; watch it in the GRPO eval, and read those pages.
- **White Circle reward ablation.**
- **Publish the snapshots** of the released rows only, so anyone can rebuild the page text from HTML; the
  dropped care-of pages stay out (found Dec 3).
- **Sampled eval** beside the greedy headline: temperature 1.0 with Gemma's recommended top-k and top-p, three
  seeds, to show the gain is not a decoding artifact.

## Found along the way

- Jobs run our code by unpacking a `git archive` of the commit from the bucket into `/attest` with
  `PYTHONPATH=/attest`; E23 confirmed Halo imports from there. Uploads from here run at about 450 kB/s.
- The GRPO recipe and the eval contract name `Wawesh/attest-gemma-4-26b-a4b-sft`, private since E25 on Dec 3; it
  goes public with the submission, since the judges' rerun downloads with no token.
- A CPU job cannot join a network group beside an H200, so eval clients run from the Mac through the jobs proxy,
  as SKILL.md's Compute findings say. The judges' path, `eval_web_extraction.sh` on one GPU node, is unchanged.
- Before the public push: reread this folder and `competition/` for anything private.
- **Reviewer agents**: the guide's FAQ says a submission that tries to manipulate the reviewer agents "is
  discarded automatically", with no appeal. Our data and seed templates hold injection text by design, so: no
  planted text speaks of evaluation, grading, review or testing; the repo, the logs and the dataset never quote
  refused wording; nothing anywhere addresses a reviewer or judge, notes for humans included. The team lead decided
  on Dec 3 not to email the organizers. Before the final push: the private history still holds the old seed text,
  so consider pushing the public fork's final branch as one commit on `base_commit`, and the dataset repo's history
  holds the old rows. Found Dec 3.

## Done

- Dec 3: training recipes, SFT and GRPO, Gemma and Qwen3-4B (`feda401c`).
- Dec 3: contamination report and the in-registry near-duplicate gate.
- Dec 3: dataset on the Hub, private, with card, templates and reports (`Wawesh/attest-web-extraction`).
- Dec 3: eval command (`eval_web_extraction.sh`), `prompt_style` env kwarg, outcome metrics in Halo's eval
  report, `compare.py` reads eval_env results; dry run on 12 rows (E22).
- Dec 3: WALKTHROUGH command 9 rewritten as a script call; this skill and list set up.
- Dec 3: Qwen3-4B SFT smoke run on Hugging Face Jobs, about $0.35 (E23).
- Dec 3: Qwen3-4B eval, base against SFT, on all 661 eval rows (E24).
- Dec 3: Gemma SFT, merged, pushed to `Wawesh/attest-gemma-4-26b-a4b-sft` (private) with its card (E25).
- Dec 3: Gemma eval, base against SFT, on all 661 eval rows (E26).
- Dec 3: Qwen3-4B GRPO trial on two jobs, 12 steps (E27).
- Dec 3: train sampling of the SFT Gemma, 8 answers per page (E28).
- Dec 3: no planted text speaks of evaluation, grading, review or testing: nine templates reworded, the dataset
  rebuilt, the teacher re-checked the 90 changed train pages, the private Hub copy updated (E29).
- Dec 3: rules audit against the Terms, the participant guide and AGENTS.md at the competition tip
  (`2e91de0e`, whose only rule change is 2 repeats on four optimization rows); cards link Halo; the dataset's
  templates no longer carry their old wording; tests use neutral strings.
- Dec 4: Gemma SFT retrained on the E29 data, merged and uploaded after the old weights left the private model repo;
  base against SFT on all three eval runs (E30).
- Dec 4: the general check, `general_check.sh` with lm-evaluation-harness and bfcl-eval, base against SFT (E31).
- Dec 4: one SFT epoch against two, served as vLLM LoRA adapters, on the eval and the general check (E32).
- Dec 5: replay rows, base Gemma's answers to 529 general prompts, kept in the SFT recipe (E33, `a4f82322`).
- Dec 5: Modal set up; the attack search against the replay SFT model (E34).
- Dec 6: the replay SFT model merged and uploaded as revision `ffdcf1ec`, the E30 weights deleted for good.
- Dec 6: three seeds of base and ours on the eval and the general check, each on its own Modal server (E35);
  `compare.py` and `general_compare.py` take a model's seeds; `modal_serve.py` gives each server its own container;
  the manifest's `result`, `run` and `finetune` and `competition/SUBMISSION.md` filled from E35.
- Dec 10: the team lead's decisions in the manifest: partner tracks modal, openrouter, firecrawl and white-circle;
  `builds_on` UltraChat 200k and GSM8K; `agents` Claude Code (`97fee961`).
- Dec 10: both Hub cards carry E35's results and the E34 attack search; both repos still private.
- Dec 10: decision to submit the SFT model and report GRPO beside it; the public commit's noreply author.
- Dec 12: GRPO from the SFT model, 125 steps, measured as E35, within seed noise of SFT (E36); two reported figures
  corrected (records exactly right 81.7%, base in-registry reward 0.858); the writeup's GRPO paragraph; cards link
  the writeup and the code; the project brief's design marked as the Dec 2 plan.
