# Zero-shot surprise scores from a point-in-time language model

Workstream 2 of the news-model study. A frozen base language model reads the consensus,
last quarter's surprise and the event's own headlines. We read its belief about a beat or
a miss from log-likelihoods; no gradient touches the language model. Only one to three
parameters per quantile map the score to the surprise scale, fitted on the 340 training
events. Validation numbers below are development diagnostics; the 2025–26 test period
is sealed and was not scored.

## 1. Choosing the language model

Constraints: free, local, at most about 2B parameters, and training text that ends before
every event's prediction cutoff, preferably before 2019-09-22 so the gate removes nothing.

| Candidate | Size | Training data ends | Verdict |
|---|---|---|---|
| `openai-community/gpt2-xl` | 1.56B | WebText excludes links created after Dec 2017 (Radford et al. 2019, §2.2: "a preliminary version of WebText which does not include links created after Dec 2017"). The OpenAI model card says "Model date: February 2019, trained on data that cuts off at the end of 2017". | **Chosen.** Strongest model that meets the constraint (HellaSwag 48% per the ChronoGPT paper). |
| `manelalab/chrono-gpt-v1-20171231` / `-20181231` | 1.55B | Chronologically curated corpus through each Dec 31 (He, Lv, Manela, Wu 2025, arXiv 2502.21206). | Meets the constraint, MIT, but HellaSwag plateaus near 37% (paper, §B), weights are a pickled `pytorch_model.bin` with custom inference code, and the authors note possible OCR date errors. Kept as the alternative. |
| `manelalab/chrono-gpt-instruct-v1-*` | 1.55B | Pretraining dated, but the SFT data (Self-Instruct, Tulu-3) was written by later LLMs and screened by a GPT-4.1 classifier (model card). | Rejected: the instruction data can carry post-cutoff knowledge. |
| Pythia, OPT, Llama, Qwen and other instruction-tuned models | — | 2020 or later. | Rejected: would gate out most or all events. |

Sources: the GPT-2 paper (cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf),
the model card (github.com/openai/gpt-2/blob/master/model_card.md), the Hugging Face API
for `openai-community/gpt2-xl` (commit `15ea56dee5df4983c59b2538573817e1667135e2`, licence
MIT, `model.safetensors` 6.43 GB), the ChronoGPT paper (arxiv.org/abs/2502.21206v3) and the
`manelalab` model cards.

**Registered identity** (`llmprompt.LANGUAGE_MODEL`, also written into every run manifest
under `forecast_cache.model`): model `openai-community/gpt2-xl`, revision
`15ea56dee5df4983c59b2538573817e1667135e2`, Modified MIT licence, released 2019-11-05.
The card's stated cut-off is the end of 2017, but WebText page text was fetched at some
point before training, so the gate uses the end of the model's February 2019 date,
`2019-02-28T23:59:59Z`. That is still before the first training cutoff, so **the gate
removes no events** (cohort 340 training and 78 validation events, as before). With
`--forecast-cache`, `dataset.build` adds this model to the availability gate, and
`llmprompt.attach` refuses any row whose cutoff is not after it. The model is not yet
in the owner-approved table in [the experiment protocol](../experiment.md#text-models).

GPT-2's training text predates every event, so it cannot have seen any 2019–2026
outcome. It may know firms' pre-2018 reputations (for example that a firm usually beats);
`llm_no_news` measures that prior, and `llm_firm` controls for firm history.

## 2. Design (fixed before the first scored run)

### Inputs: one prompt per event and variant

```
{Name} ({TICKER}) earnings preview: fiscal {FY} quarter {Q}

Wall Street analysts expect {Name} to report earnings of ${eps} per share on revenue of
${rev} billion for the quarter. Last quarter, {Name} beat|missed|matched the consensus
earnings estimate by ${x} per share, and revenue came in {y}% above|below the consensus
estimate.

Recent news about {Name}:
- {Mon D, YYYY}: {headline}[ (company release)|(SEC 8-K)]
...
```

- **Fields.** Cutoff consensus EPS and revenue, and the previous quarter's EPS and revenue
  surprises (`financials.history`). No financial statements or prices.
- **Headlines.** Articles from the event's own interval (previous release → cutoff,
  `news.articles_as_of`), clustered into canonical stories exactly as `news.py` does.
  Fixed rule: up to 8 company-own items (PR Newswire releases and 8-K item titles), latest
  first; then GDELT stories by syndication count, then recency; at most 24 headlines,
  each cut to 150 characters, 2,400 characters in all; shown in time order. Prompts are
  at most about 830 GPT-2 tokens on training (mean 633), under the 1,024-token context.
- **Variants.** `full` (all three windows), `no_news` (no headlines: consensus and history
  only) and `no_early` (middle and late windows only, reclustered on their own articles as
  `dataset.SUBSETS` does).

### Score

For target t and design d, the score is the mean over three fixed verbaliser pairs of
log P(beat continuation | prompt + stem) − log P(miss continuation | prompt + stem), with
log-likelihoods summed over the continuation's tokens. Two designs:

| Design | Stem | Pairs (EPS; revenue uses "revenue"/"sales" where the words differ) |
|---|---|---|
| `report` | "When {Name} reported its results for the quarter, earnings per share came in" / "…, revenue came in" | above / below expectations; ahead of / short of estimates; better / worse than expected |
| `headline` | "Headline: {Name}" | beats / misses earnings (revenue) estimates; tops / misses profit (sales) forecasts; earnings (revenue) beat / miss expectations |

Base-model log-likelihoods only, with no sampling, so scores are deterministic. The design is
chosen **on training rows only**: the higher Spearman correlation between the `full`
score and the surprise, averaged over EPS and revenue (ties to `report`). The ablations
use the same design. `selection.json` records each design's and each pair's training
Spearman and ROC-AUC (prompt sensitivity).

### Models (registered in `runner.freeze`, pickled before any holdout feature)

| Model | Point and quantiles (unpenalized quantile regression on training rows) | Beat probability |
|---|---|---|
| `llm_zero_shot` | a + b·score, separately for q10, q50, q90 (point = q50) | the raw score, Platt-scaled on validation |
| `llm_firm` | a + b·firm 4-quarter mean surprise + c·score | logistic regression on both inputs (training), Platt-scaled on validation |
| `llm_no_news` | as `llm_firm` with the `no_news` score | as `llm_firm` |
| `llm_no_early` | as `llm_firm` with the `no_early` score | as `llm_firm` |

Inputs are clipped to training 1st/99th percentiles and standardized on training rows
(`baselines.fit_preprocessor`, as for the `sentiment_*` models). The firm mean falls back
to the previous surprise when the four-quarter mean is missing, as in `firm_bias`. A
missing score raises; nothing is imputed. Appended comparisons: `llm_zero_shot` vs
`median_shift`, `llm_firm` vs `firm_bias` and vs `median_shift`, `llm_firm` vs
`llm_no_news`, `llm_firm` vs `llm_no_early`, and `full` vs `llm_firm`. They are skipped
only when the run has no forecast cache.

Grids: the design choice (2 candidates, training only) is the only selection. There are no
validation-tuned hyperparameters; validation is used only for Platt scaling, as for the
other learned classifiers.

### Cache and commands

`data/news-llm-forecast/scores.sqlite`, table `logprobs`, keyed by model, revision, prompt
version (`llm-forecast-v1`) and the SHA-256 of the exact `[prefix, stem, continuation]`
text. Precompute (resumable; prints counts and timings only, never scores):

```
HF_HOME=data/hf uv run --locked --extra encoder --extra llm python -m qepred.llmscore \
  data/archive/v0-2026-12-22d data/designs/v0_final.json data/news-llm-forecast/scores.sqlite \
  --encoder data/models/encoder-v0 --cache data/embeddings.sqlite --device mps --dtype float16
```

It scores every event with a cutoff in the design range whose inputs pass the cohort's
checks, holdout events included, so a later final run finds its inputs. `context_from_event`
never reads the event's actual EPS or revenue. The runner reads the cache through
`--forecast-cache PATH`: it rebuilds each row's prompt from the archive, looks up every
continuation by hash and fails on any missing entry. The manifest records the cache path,
SHA-256, entry count, model identity and prompt version.

Scoring: one forward pass per prefix. All stems and continuations are appended after
the prompt with a tree attention mask (`llmscore.tree`): each branch reuses the positions
after the prompt and attends only to the prompt and its own earlier tokens, so it is
scored as if it followed the prompt alone. That replaces 87 passes per event with 3.
Numerics: float16 weights on Apple MPS, because the shared machine had no memory for
float32. On 576 continuations from 8 training events, tree scores matched one-at-a-time
key-value-cache scores within 0.020 nats (median 0.004). A key-value check of a short
prompt matched a plain full forward pass within 0.009 nats, and repeated scoring was
bit-identical. The cache records the scorer (`tree-mask-v1`, float16, mps) and refuses to
mix scorers. Runs read the cache, so their results do not depend on the GPU.

## 3. Point-in-time argument

- Text: only articles with `previous release ≤ published ≤ cutoff` whose metadata vintage
  is available at the cutoff (`news.articles_as_of`, the same rule the existing features
  use). Tests cover an article published one second after the cutoff, and check that
  every shown headline lies in the interval.
- Numbers: the cutoff consensus and prior-quarter surprises, built by the same functions
  as the features. The event path that precomputes holdout prompts is tested to give the
  same prompt when the event's actuals are removed.
- Model: training text ends before 2019-02-28 < 2019-09-22 ≤ every cutoff; enforced by the
  availability gate and by `attach`.
- Fitting: quantile regressions, the logistic classifier, clipping and scaling use
  training rows; the design is chosen on training rows; validation fits only the Platt
  calibrators. A test checks that changing validation scores leaves the fitted
  coefficients and the design unchanged. No supervised projection is used, so no
  cross-fitting is needed.

## 4. Validation (2024) results

Run: `artifacts/news-llm-forecast-dev` (repeat `...-dev-repeat`), archive
`v0-2026-12-22d`, design `v0_final.json`, cache sha256 `5b58601e…` (45,024 entries, 626
events across all splits). Cohort: 340 training and 78 validation events, the same as the
reference run. Training chose design `report` (training Spearman, averaged over targets,
0.127 against 0.119 for `headline`).

### Unfitted evidence (raw score, no fitted parameters)

| Prompt | Target | Training Spearman | Training beat AUC | Validation Spearman | Validation beat AUC |
|---|---|---:|---:|---:|---:|
| full | EPS | 0.075 | 0.634 | 0.055 | **0.693** |
| full | revenue | 0.180 | 0.631 | 0.161 | 0.566 |
| no_news | EPS | 0.153 | 0.624 | 0.126 | 0.635 |
| no_news | revenue | 0.144 | 0.611 | 0.351 | 0.726 |
| no_early | EPS | 0.095 | 0.678 | 0.090 | 0.660 |
| no_early | revenue | 0.148 | 0.619 | 0.230 | 0.605 |

The language model's beat/miss margin ranks beats above chance (AUC 0.6–0.7) in both
periods, but it barely ranks the size of the surprise (Spearman ≤ 0.18 for the full
prompt). Most of the ranking survives without headlines: the `no_news` prompt (consensus
and last quarter's surprise only) is as good for EPS and better for revenue. The signal
therefore comes mainly from the model reading last quarter's beat or miss, not from the
news.

Prompt sensitivity on training: across the six verbaliser pairs, Spearman ranged from
0.03 to 0.22 and AUC from 0.54 to 0.65. The two designs differed by less than the spread
between pairs within a design.

### Point forecasts (MAE) and probabilities

| Model | EPS MAE | EPS Brier | EPS AUC | Revenue MAE | Revenue Brier | Revenue AUC |
|---|---:|---:|---:|---:|---:|---:|
| consensus | 0.17103 | 0.1147 | 0.500 | 0.022784 | 0.2025 | 0.500 |
| median_shift | 0.14487 | 0.1147 | 0.500 | 0.022061 | 0.2025 | 0.500 |
| firm_bias | 0.13396 | 0.1178 | 0.521 | 0.022061 | 0.1983 | 0.617 |
| full (XGBoost) | 0.14398 | 0.1095 | 0.650 | 0.022304 | 0.2025 | 0.498 |
| llm_zero_shot | 0.14568 | 0.1060 | 0.693 | 0.022495 | 0.2014 | 0.566 |
| llm_firm | 0.13371 | 0.1058 | 0.700 | 0.023352 | 0.2005 | 0.578 |
| llm_no_news | 0.13314 | 0.1054 | 0.651 | 0.023237 | 0.1845 | 0.713 |
| llm_no_early | 0.13438 | 0.1080 | 0.665 | 0.023286 | 0.1967 | 0.625 |

### Paired MAE gains (positive favours the first model; company-clustered 95% intervals, `comparisons.json`)

| Comparison | EPS gain [95% CI] | Firms improved | Revenue gain [95% CI] | Firms improved |
|---|---|---:|---|---:|
| llm_zero_shot vs median_shift | −0.0008 [−0.0053, 0.0037] | 12/25 | −0.00043 [−0.0019, 0.0011] | 12/25 |
| llm_firm vs firm_bias | +0.0003 [−0.0037, 0.0039] | 16/25 | −0.0013 [−0.0040, 0.0015] | 11/25 |
| llm_firm vs median_shift | +0.0112 [−0.0188, 0.0413] | 15/25 | −0.0013 [−0.0040, 0.0015] | 11/25 |
| llm_firm vs llm_no_news (news effect) | −0.0006 [−0.0033, 0.0020] | 12/25 | −0.00011 [−0.0008, 0.0006] | 14/25 |
| llm_firm vs llm_no_early (early news) | +0.0007 [−0.0015, 0.0028] | 14/25 | −0.00007 [−0.0006, 0.0004] | 16/25 |
| full vs llm_firm | −0.0103 [−0.0449, 0.0210] | 13/25 | +0.0010 [−0.0016, 0.0036] | 13/25 |

(Revenue `firm_bias` chose κ = 0, so it equals `median_shift` there.)

### Paired Brier gains (same clustering; computed from the run's predictions and labels)

| Comparison | EPS [95% CI] | Revenue [95% CI] |
|---|---|---|
| llm_firm vs firm_bias | +0.0120 [−0.0038, 0.0294] | −0.0022 [−0.0085, 0.0046] |
| llm_zero_shot vs median_shift | +0.0087 [−0.0010, 0.0200] | +0.0011 [−0.0048, 0.0072] |
| llm_firm vs llm_no_news | −0.0004 [−0.0053, 0.0043] | −0.0160 [−0.0327, 0.0022] |
| llm_firm vs llm_no_early | +0.0022 [−0.0003, 0.0052] | −0.0038 [−0.0125, 0.0039] |
| llm_firm vs full | +0.0037 [−0.0088, 0.0219] | +0.0020 [−0.0067, 0.0107] |

The LLM classifiers are Platt-scaled on validation, while `firm_bias` and `median_shift`
take probabilities from training alone, so these Brier gains are flattered.

### Reading

- **Point forecasts: null.** No LLM model beats `median_shift` or `firm_bias` on MAE beyond
  noise. `llm_firm` ties `firm_bias` on EPS (gain +0.0003, interval spanning zero) and
  is slightly worse on revenue. The fitted median puts almost all weight on the firm
  history: the q50 slope on the standardized score is −0.016 for EPS against 0.54 for the
  firm mean.
- **Beat direction: weak positive.** The raw score separates beats from misses (validation
  AUC 0.69 for EPS) without any fitted parameter, and the LLM classifiers have the best
  validation Brier and AUC among all models. The intervals still include zero, and
  validation is only 78 events (10 EPS non-beats).
- **News adds nothing measurable.** Removing the headlines does not hurt MAE, and for revenue
  it improves Brier and AUC. Removing early news changes nothing. What GPT-2 reads is
  mostly the consensus and last quarter's surprise.
- Quantile crossings (clamped to the median): `llm_firm` 4, `llm_no_news` 4,
  `llm_no_early` 6 for EPS, none for revenue or `llm_zero_shot`. 80% coverage is 0.85–0.89
  for EPS and 0.86–0.90 for revenue.

## 5. Changes made before the first dev run, and compute

- The stems first began with newlines. GPT-2 merges runs of newlines, so the prompt's
  tokens were not a prefix of the prompt-plus-stem tokens, and the scorer refused them.
  The stems were changed to start with text before any score existed.
- The first scorer extended a key-value cache one continuation at a time, about 87
  passes per event. On the shared machine, which had almost no free memory, that took
  10–45 s per event. It was replaced by the tree-masked single pass, which agreed within
  0.02 nats on 8 training events. The partial cache, 27 events, was deleted and
  everything was recomputed with one scorer. Only the agreement of log-likelihoods was
  inspected, never their relation to outcomes.
- No grid was changed after validation results were seen. The only selection, the design,
  is made on training rows.
- Compute: about 30 minutes for the final precompute of 626 events (about 3 s per event on
  MPS at float16, 4 threads), about 40 minutes of abandoned slow runs and checks, and two
  dev runs of about 5 minutes each. The GPT-2 XL download (6.4 GB safetensors) is in the
  shared `data/hf`.
- Holdout inputs: precompute scored the prompts of holdout-period events, inputs only, so
  that a final run can read them. No holdout score, prompt or label was printed or
  inspected. The log lists counts only.

## 6. Limitations

- GPT-2 is small by current standards and was never trained to reason about numbers; it
  sees the consensus as text. Its prior about well-known firms predates 2018.
- Headlines are mostly GDELT titles; the selection rule was fixed once, not tuned.
- Validation has 78 events from 25 firms and has been used heavily; intervals are wide and
  every number here is a development diagnostic.
- One holdout-period GDELT headline (an input, not an outcome) was printed while
  inspecting the archive's source mix; no holdout score, label or prompt was viewed.
