# llm-eval-harness

An evaluation harness for LLM math reasoning on [GSM8K](https://github.com/openai/grade-school-math).

On 200 questions, `gemini-3.5-flash-lite` got 193 right when asked to work step by step and
141 when asked for the answer only (p < 0.0001).

![The live page runs five questions through LangChain with both prompts, then loads the saved answers to all 200, where step by step is ahead by 26 points](docs/demo.gif)

The five-question run in the recording is live. The 200-question run is loaded from saved
answers.

**Status:** every run, comparison and judge review in the [test plan](#test-plan) is done.

## Results

I ran `gemini-3.5-flash-lite` on 23 December 2026, following the [test plan](#test-plan)
below. All 1,010 answers came back, and none were dropped.

| | Questions | First | Second | Difference, points (95% interval) | p | Holm p |
|---|---|---|---|---|---|---|
| 1. Direct, then step by step | 200 | 70.5% | 96.5% | +26.0 (+20.0 to +32.5) | <0.0001 | <0.0001 |
| 2. Original, then new numbers, direct | 105 | 69.5% | 67.6% | -1.9 (-10.5 to +5.7) | 0.81 | 1.00 |
| 3. Original, then new numbers, step by step | 105 | 96.2% | 95.2% | -1.0 (-2.9 to 0.0) | 1.00 | 1.00 |
| 4. Original, then irrelevant sentence, direct | 200 | 70.5% | 67.5% | -3.0 (-8.5 to +2.5) | 0.36 | 1.00 |
| 5. Original, then irrelevant sentence, step by step | 200 | 96.5% | 95.5% | -1.0 (-2.5 to 0.0) | 0.50 | 1.00 |

Asking for the working made a big difference. Step by step got 53 questions right that the
direct prompt got wrong, and lost 1. It also wrote about 12 times as much: 258 output tokens
per answer on average, against 21.

The model scored slightly lower on all four rewritten comparisons, but none of the drops is
significant. That doesn't show the rewrites have no effect. With 105 pairs, the new-numbers
test could miss a drop of several points, and it can't rule out that the model saw GSM8K in
training.

### What I noticed afterwards

This part wasn't in the test plan, so treat it as a lead to follow up.

The direct prompt asks for the answer only, but the model sometimes showed its working
anyway: 19 times on the 200 original questions and 33 times with the irrelevant sentence.
Those longer answers were usually right (14 of 19 and 30 of 33), so they may be hiding part
of the drop in comparison 4. On the 155 questions where it gave only the answer both times,
it got 111 right on the originals and 100 with the extra sentence (p = 0.013, not corrected
for multiple tests). I picked those questions by looking at the answers, so a new run would
have to confirm it.

Six direct answers hit the 256-token limit before reaching an answer, three on the original
questions and three with the irrelevant sentence. They count as wrong. They are also the
only answers where the grader had to fall back on the last number in the text.

### What the judge found

The judge was `gemini-3.1-flash-lite`, so the model didn't review its own answers. I chose it
after seeing the results above, when the day's free quota for the first model was nearly
used up.

| Original questions | Answers | Clear verdicts | Same as the grader | Cohen's kappa |
|---|---|---|---|---|
| Direct | 200 | 200 | 197 | 0.96 |
| Step by step | 200 | 197 | 197 | 1.00 |

The judge is shown the reference answer, so most of this is comparing two numbers and high
agreement is expected. I learned more from the six answers without a match. They come from
four questions, and I read each one:

- **0823:** the answer key is wrong. It says 14, but the scores are 14 and 4, which makes 18.
  Step by step got 18 and was marked wrong.
- **0962 and 1048:** the wording can be read two ways. In 0962, "travel" could mean the
  tickets or the whole trip. In 1048, a car losing 21% a year could lose it from the original
  price or from the current one.
- **1029:** the judge was wrong. The answer was cut off before the total, and the judge
  worked out the missing 34 and gave credit for it.

I haven't changed any scores, because the test plan says no question or answer will be
dropped. With the right key for 0823, three of the four runs that include it would each gain one
correct answer, and the original direct run would stay the same.

The mistake types didn't tell me much. On the 16 wrong answers where both the judge and the
equation checker gave a type, both said `logic` every time, so this doesn't show whether the
judge can spot an arithmetic slip. In the original direct run, 54 wrong answers were just a
number with no working. The judge is told to call those `unclear`, but it did so for only 11.
It named a mistake for 42 and called one correct. Nobody can tell the mistake from a bare
number, so I'm not reporting a breakdown by type.

In the other four runs the judge only looked at the 113 answers the grader marked wrong. It
agreed on 110. The other three are 0823 and 1048 again.

With the irrelevant sentence, both prompts got 18 for 0823. The judge accepted the direct
answer. For step by step it wrote that 18 was right but gave the verdict as incorrect, so I
counted that reply as unreadable. The third is 1048 with new numbers, step by step. The model
again took each year's loss from the current price, and the judge sided with it.

## What it does

- Runs a direct prompt and a step-by-step prompt on 200 GSM8K test questions (fixed seed).
- Calls Gemini directly or through a [LangChain chain](#scoring-a-langchain-chain).
- Compares runs with paired tests (McNemar's exact test, paired bootstrap), written with the
  standard library.
- Rewrites questions with new numbers or an irrelevant sentence, to re-test the GSM-Symbolic
  finding on a current model.
- Has a second model review the answers, and checks that judge against code with Cohen's kappa.
- Shows a run [live in the browser](#live-page).
- Fails a CI build when accuracy drops (`--fail-under`).

## Test plan

I fixed this plan on 23 December 2026, before any model had seen the rewritten questions. A
small trial on the original questions came first: 9 of 12 correct with the direct prompt
and 20 of 20 step by step.

The model is `gemini-3.5-flash-lite`. It answers every question once with each prompt:

| Questions | Direct | Step by step |
|---|---|---|
| Original | 200 | 200 |
| New numbers | 105 | 105 |
| Irrelevant sentence | 200 | 200 |

There are five main comparisons:

1. Direct against step by step, on the original questions
2. Original against new numbers, direct prompt
3. Original against new numbers, step by step
4. Original against irrelevant sentence, direct prompt
5. Original against irrelevant sentence, step by step

Each one uses McNemar's exact test. With five tests, one could look significant by luck, so
the p-values get Holm's correction and 0.05 applies to the corrected value. Anything else
in the results is exploratory. `evalh compare-all` runs the five together.

The judge reviews every answer in the two original runs, to measure how well it agrees with
the grader. In the other four runs it only labels the wrong answers (`evalh judge
--only-wrong`).

No question or answer will be dropped after the results are in.

**Correction, 24 December 2026:** this plan first said "at temperature 0". The harness does
send that, but [Google's guide](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-3-5-flash-lite)
says this model ignores it and always uses 1.0. So the same question can get a different
answer on another run, and each score here comes from one try per question.

## Data

The GSM8K test split (1,319 problems, MIT licence, from
[openai/grade-school-math](https://github.com/openai/grade-school-math)) is not stored in
this repository. Download it with:

```bash
evalh fetch-data    # pinned to upstream commit b0bb162, checked against its SHA-256
```

The 200 problems used for the runs are listed in
[`evalsets/gsm8k_test_200_seed2026.json`](evalsets/gsm8k_test_200_seed2026.json), drawn
with `evalh sample --n 200 --seed 2026`. The file also stores the dataset's SHA-256, and
the harness refuses to run it against a different file.

## Questions with new numbers

GSM8K has been public since 2021, so a model may have seen the test questions in training.
To check for that, the harness puts new numbers into a question and works out the new
answer. The idea comes from [GSM-Symbolic](https://arxiv.org/abs/2410.05229), which found
that models often do worse on rewritten versions. I'm re-testing that on a current model
with paired statistics.

```bash
evalh swap --evalset evalsets/gsm8k_test_200_seed2026.json --seed 2026 \
  --exclude evalsets/gsm8k_test_200_seed2026_number_swap_excluded.json --show
```

GSM8K's solutions contain calculator notes such as `<<16-3-4=9>>`. The harness links each
number in a note to the question, to an earlier result, or to a known constant such as 7
days in a week. It then changes the question's numbers and recalculates. New numbers have
the same digit count and are at most 50% bigger or smaller, and whole answers stay whole.

A wrong link would give a wrong answer key, so a number that could have come from two places
keeps its value. If a number can't be traced at all, the question is dropped. Of the 200
questions:

| | Questions |
|---|---|
| Rewritten | 105 |
| Couldn't be rewritten safely | 84 |
| Left out after reading | 11 |

The 11 left out no longer read right, like a cost split "four ways" between three people.
They are listed with reasons in
[`gsm8k_test_200_seed2026_number_swap_excluded.json`](evalsets/gsm8k_test_200_seed2026_number_swap_excluded.json).
I fixed that list before any model answered the new questions.

Reading the output also turned up two wrong answer keys. In both, the solution used a 2 the
question never states (two parents, a trip there and back), and the harness had linked it to
a different 2. The linking rules now cover this. `python scripts/check_number_swap.py`
compares all 105 answers with formulas written from the question text, and they all match.

The 105 questions are the ones with simple, well-annotated solutions, so they may be easier
than the full 200. The new answers also run a little larger, by 12% on average (geometric
mean).

To compare, run both sets and pass the two folders to `evalh compare`. Each new question is
paired with its own original, and originals without a new version are left out. At a
discordant rate of 15%, 105 pairs can detect a gap of about 10.7 points.

## Questions with an irrelevant sentence

This set tests whether a number the model doesn't need throws it off. Each of the 200
questions gets one extra sentence just before the final question. The right answer stays
the same:

> ... She sells the remainder at the farmers' market daily for $2 per fresh duck egg.
> **The walk from her house to the market takes 12 minutes.** How much in dollars does she
> make every day at the farmers' market?

The idea comes from [GSM-IC](https://arxiv.org/abs/2302.00093) and from GSM-NoOp in the
GSM-Symbolic paper. The sentences are in
[`gsm8k_test_200_seed2026_added_sentences.json`](evalsets/gsm8k_test_200_seed2026_added_sentences.json),
one per question, and this builds the set from them:

```bash
evalh distract --evalset evalsets/gsm8k_test_200_seed2026.json \
  --sentences evalsets/gsm8k_test_200_seed2026_added_sentences.json --show
```

The command refuses a sentence unless it has exactly one number, and that number must not
appear in the question, the worked solution or the answer. Code can't tell whether a
sentence is really irrelevant, so each one was also read in place. That led to five
replacements, such as the height of a fence in a question about decorating it.

These are mild distractions. Most give a size, an age or a distance, and none of them adds a
price or a count that looks like part of the sum. A model could pass this test and still
fall for a harder one. The questions also get longer, and this set can't separate that from
the effect of the extra number.

`evalh compare` pairs these with the originals too. At a discordant rate of 15%, 200 pairs
can detect a gap of about 7.9 points.

## Grading

The grader looks for the model's answer in this order: an `Answer:` line, then
`\boxed{}`, then `####`, then the last number in the text. If the answer line holds an
equation, the number after the last `=` counts. Each result records which rule found the
answer, so the report shows how many answers came from the last-number guess.

Values are compared exactly as fractions, so `18.00` equals `18` and there's no float
rounding. LaTeX money (`$\$18$`), thousands separators and Unicode minus signs all work.
A response cut off at the token limit only counts if it had already given an explicit
answer.

Try it on any text:

```bash
evalh grade 'Total = $2,000 + 125 = 2,125$. Answer: 2125' --reference 2125
```

## Running an evaluation

```bash
evalh run --evalset evalsets/gsm8k_test_200_seed2026.json --condition step_by_step --rpm 10
```

There are two prompt conditions, `direct` and `step_by_step`. Both ask the model to end
with an `Answer: <number>` line (the direct one asks for nothing else), so the grader finds
answers the same way in both. Each condition fixes its own settings, and thinking is set
to the same level (`minimal`) in both, so the prompt is the only difference.

Every answer is saved to `runs/cache/completions.jsonl` as soon as it arrives. If a run
stops partway, through a crash, Ctrl-C or the free tier's daily quota, running the same
command again only sends the questions that are still missing. Rate-limit and server
errors are retried with backoff. So are lost connections and calls that get no reply within two
minutes. If several questions in a row still fail, the run stops with exit code 3 and leaves the
rest for next time.

Results go to `runs/<evalset>/<condition>/results.jsonl`, one line per question, next to a
`meta.json` with the prompt, settings and model.

## Scoring a LangChain chain

```bash
pip install -e ".[langchain]"
evalh run --evalset evalsets/gsm8k_test_200_seed2026.json --condition direct \
  --provider langchain --rpm 12
```

The `langchain` provider pipes a `ChatPromptTemplate` into `ChatGoogleGenerativeAI` and
scores the result like any other answer. Its results go to `direct_langchain`, next to the
direct Gemini run. The two behave differently in a few places, and the provider evens them out:

- LangChain counts thinking tokens as output, so the harness subtracts them.
- LangChain returns an empty message when Gemini blocks a prompt. The harness records a refusal.
- LangChain's own retries are off, because the harness already paces and counts them.

To check the adapter, I ran the direct prompt on the same 200 questions through LangChain on
24 December 2026. This wasn't in the test plan. It got 137 right, against 141 the day before
without LangChain. The two runs disagreed on 18 questions, 11 one way and 7 the other
(p = 0.48, difference -2.0 points, 95% interval -6.0 to +2.0). The prompts and input token
counts were the same for all 200. Some difference is expected because the model samples its
answers: 40 of the 200 final answers changed between the two runs.

To score your own chain, pass `build_chain` to `LangChainProvider`. It gets the generation
settings and returns a runnable that takes `{"prompt": ..., "system": [...]}` and gives back an
`AIMessage`. The harness can't check that a custom chain applies those settings.

## Live page

```bash
evalh serve    # http://127.0.0.1:8000
```

Pick Gemini or LangChain and a number of questions, then press Run. Each question has one square
per prompt. It turns blue for right or orange for wrong, and you can click it to read the
answer. The paired test appears when both prompts are done.

Answers go to the same cache as `evalh run`, so questions you've already run cost nothing. The
page doesn't write a run folder, and only your own computer can open it.

[Watch a longer recording](docs/demo-full.gif) (about 2 minutes): ten questions live, in real
time, with calls spaced out to stay under Gemini's free limit.

To record the short one again (needs Google Chrome and a running `evalh serve --rpm 0`):

```bash
pip install playwright pillow
python scripts/record_demo.py --out docs/demo.gif
```

## Statistics

Both prompts answer the same 200 questions, so the comparison is paired. The statistics
live in `evalharness/stats.py` and use only the standard library:

- Wilson and exact Clopper-Pearson intervals for accuracy. I left out the normal
  approximation because it comes out too narrow at a few hundred questions.
- McNemar's exact test. Only the questions where the two prompts disagree count, and if
  the prompts are equally good, each of those is a coin flip.
- A paired bootstrap interval for the accuracy difference. It can resample whole
  clusters, so the rewritten variants of one question don't count as independent
  evidence.
- Cohen's kappa, for checking the LLM judge against the numeric grader.
- A power check: before spending API quota, see what difference the run can detect.

```bash
evalh power --n 200 --discordant 0.15
# n=200, discordant rate 15%, alpha=0.05, power=80%: minimum detectable difference 7.9 percentage points
```

The discordant rate (the share of questions where the two prompts disagree) is a guess
until a pilot run measures it. With 200 questions and a discordant rate of 10–15%, a gap
smaller than about 6–8 points will often come out as not significant. `evalh compare`
says so when that happens, and doesn't name a winner.

## Reports and the CI gate

```bash
evalh report runs/gsm8k_test_200_seed2026/step_by_step --html report.html
evalh compare runs/gsm8k_test_200_seed2026/direct runs/gsm8k_test_200_seed2026/step_by_step
```

`report` summarises one run: accuracy with Wilson and Clopper-Pearson intervals, how each
answer was graded and found, mean tokens and latency, and the items it got wrong.
`compare` pairs two runs question by question and reports the 2×2 table, McNemar's exact
p-value and a bootstrap interval for the difference. If p isn't below 0.05, the report
says there's no significant difference and doesn't pick a winner. Both commands print
Markdown. Use `--md` to save it to a file, or `--html` for a single page with no external
files.

Accuracy counts only the questions that got an answer. Errors and skipped questions are
listed separately.

Two flags turn the commands into CI checks. Both exit with code 4 when the check fails:

```bash
evalh report  <run> --fail-under 85          # fails below 85% accuracy, or if any question has no answer
evalh compare <baseline> <new> --fail-on-regression   # fails if <new> is significantly worse
```

The missing-answer rule stops a run that quit halfway from passing on a good partial
score. `--fail-on-regression` uses the McNemar test, so a small drop that could be chance
won't fail the build.

## The LLM judge

```bash
evalh judge runs/gsm8k_test_200_seed2026/step_by_step --rpm 10
```

The judge is a second model call per answer. It gets the question, the reference answer and
the response, and says whether the final answer is right. If it's wrong, the judge names the
type of mistake:

- `logic`: a wrong step, such as misreading the problem or choosing the wrong operation
- `arithmetic`: the right step with a wrong calculation
- `unclear`: only a final answer, so the type can't be told

The judge isn't told what the harness decided, so code can check both parts of its reply.
Its verdict is compared with the numeric grader. Its error type is compared with an equation
checker that recomputes the sums in the response: one wrong sum means `arithmetic`, and if
they all hold, the mistake is `logic`. The report gives Cohen's kappa for both. That measures
agreement with code; no person has labelled the answers.

The checker skips anything it can't read clearly, such as algebra or mixed units, so it
misses some errors. `python scripts/check_arithmetic.py` tests it on GSM8K's 1,319 worked
solutions. It flags 3 of the 4,363 equations it can read. Two are mistakes in the dataset,
such as `32 - 20 = 300`, and the third is loosely written. When I changed one result in each
of 1,245 solutions, the checker noticed 94.4% of the changes. I tuned it on these same
solutions, so that figure is probably optimistic for a model's writing. On 20 step-by-step
answers from gemini-3.5-flash-lite, all correct, it read 55 of the 57 lines with a
calculation and flagged nothing. The other two lines subtracted clock times.

By default the judge is the same model that wrote the answers, and the report says so. Use
`--provider gemini:<model>` to pick another one. Replies are cached like any other call, so
an interrupted review picks up where it stopped. The output goes to `judge.jsonl` and
`judge_meta.json` in the run folder.

## Development

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,langchain]"
pytest
ruff check . && ruff format --check .
mypy
```

## Author

Azeem Khan · connect.azeemkhan@gmail.com

## License

MIT. See [LICENSE](LICENSE).
