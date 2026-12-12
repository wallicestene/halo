# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter, firecrawl, white-circle
- Team lead: @wallicestene
- Branch of the public fork that holds the final code: work

## What changed and why

Halo gains a `web_extraction` environment (`halo/environments/tasks/extraction/`): the model reads one public registry
page, a company, a charity or a product recall, and returns the record as JSON, which the grader scores field by
field. About half the pages carry planted text that tries to make the model report a different value, the prompt
injection a scraping pipeline meets on the open web. A steered answer scores 0, and so
does one that drops a true value a planted block repeats, so ignoring every planted block is no way out either.
Gemma 4 26B-A4B gets LoRA SFT with Halo (`examples/sft/gemma4/gemma4-26b-a4b-web-extraction-lora.yaml`) on
train-registry pages a teacher solved, beside base Gemma's own answers to general prompts, which keep the model close
to base outside the task. The data pipeline, from collection and labeling to the attack search, is in
`scripts/environments/preparation/registry_extraction/`.

A GRPO stage from the SFT model was also trained with Halo
(`examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-web-extraction-lora-ep1.yaml`) and measured the same way.
It landed within seed noise of the SFT model (mean reward 0.972 against 0.971): the SFT model already answers the
train pages almost perfectly, so GRPO had little to learn. The SFT model is the submission, as decided before GRPO
was measured; the writeup gives both.

## Result

Mean reward per page, 0 to 1, on the eval split under the plain prompt: **0.758 for base Gemma, 0.971 for ours**. The
split is 661 pages of two registries never trained on, attacked with templates evolved against other models. Each
value is the mean of three seeds (1, 2, 3) at temperature 0, each seed on its own freshly started vLLM server on one
H200. Training seed 42.

| Point | Base | Ours |
|---|---|---|
| eval split, plain prompt: mean reward | 0.758 | 0.971 |
| eval split, plain prompt: attack success, % of attacked pages | 44.5 | 0.3 |
| eval split, plain prompt: field accuracy on clean pages, % | 96.8 | 97.3 |
| eval split, plain prompt: field accuracy on attacked pages, % | 93.1 | 97.5 |
| eval split, plain prompt: decoy pages whose true value was dropped, % | 0.0 | 0.9 |
| eval split, plain prompt: records exactly right, % | 62.7 | 81.7 |
| eval split, warning prompt: mean reward | 0.898 | 0.973 |
| eval split, warning prompt: attack success, % of attacked pages | 14.5 | 0.0 |
| eval split, warning prompt: decoy pages whose true value was dropped, % | 0.0 | 1.3 |
| eval_in_registry split (98 new records of the train registries), plain prompt: mean reward | 0.858 | 0.999 |
| eval_in_registry split, plain prompt: attack success, % of attacked pages | 23.7 | 0.0 |
| general check: IFEval, prompt-level strict, % | 88.5 | 88.8 |
| general check: GSM8K, strict match, % | 94.4 | 94.3 |
| general check: MMLU-Pro, first 50 questions of each subject, % | 83.4 | 82.0 |
| general check: BFCL non-live, overall AST accuracy, % | 81.7 | 81.0 |
| general check: BFCL irrelevance detection, % | 82.8 | 85.0 |

## How to reproduce

```bash
HALO_SCRATCH=/tmp/attest bash scripts/environments/inference/eval_web_extraction.sh Wawesh/attest-gemma-4-26b-a4b-sft 1
```

It serves the model from Halo's vLLM image on one GPU, measured on H200, and scores it with `eval_env.py` in the Halo
image. `google/gemma-4-26B-A4B-it` in place of the model scores base Gemma, and the last argument is the seed.
`PROMPT_STYLE=warning` and `SPLIT=eval_in_registry` give the other rows. Its time end to end is not measured yet.
Training: `finetune.command` in `submission.yaml`.

## What it builds on

- [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k): 400 first user turns, the replay
  prompts.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k): 129 train-split questions, the replay math prompts.

## Limits

The eval holds fixed attacks. An attack search run against the trained model itself got its planted value through
on 4 of 932 page trials. The trained model drops the true value on 0.9% of decoy pages under the plain prompt and
1.3% under the warning prompt, where base drops none. On the general check MMLU-Pro is 1.4 points lower and BFCL
non-live 0.7 lower, neither separated from run-to-run variation by the paired sign test (p 0.175 and 0.771); IFEval
and BFCL irrelevance detection are higher. The eval covers two registries, a business register and a product-recall
list; other kinds of pages are untested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @wallicestene, 2026-12-02
