# Season 1 judge calibration

The Season 1 judge was chosen with the rule in
[ADR 0008](../decisions/0008-judge-selection-and-cross-check.md). Three candidates judged the
same 200 hand-labelled examples with judge prompt v3 at medium reasoning effort, on
2026-11-27.

| Judge | Agreement | False accept | False reject | Cost |
| --- | --- | --- | --- | --- |
| Claude Sonnet 5.5 | 86.5% | 0 of 78 | 27 of 122 (22.1%) | $1.34 |
| GPT-6 Sol | 85.5% | 5 of 78 (6.4%) | 24 of 122 (19.7%) | $0.93 |
| GPT-6 Luna | 83.0% | 5 of 78 (6.4%) | 29 of 122 (23.8%) | $0.05 |

False accept: the judge said correct where the human said incorrect. False reject: the
reverse. With 78 examples, a count of 0 puts the true rate below about 4% at 95% confidence.

**Result.** Claude Sonnet 5.5 has the highest agreement. GPT-6 Sol is within 2 points on
agreement, but its false-accept rate is 6.4 points higher, so it is not tied and no
tie-break applies. Claude Sonnet 5.5 is the Season 1 judge.

## Agreement by tag

| Tag | Examples | Sonnet 5.5 | GPT-6 Sol | GPT-6 Luna |
| --- | --- | --- | --- | --- |
| single-hop | 56 | 96.4% | 91.1% | 91.1% |
| multi-hop | 43 | 76.7% | 81.4% | 74.4% |
| temporal | 35 | 85.7% | 82.9% | 82.9% |
| open-domain | 24 | 79.2% | 70.8% | 70.8% |
| adversarial (abstention) | 42 | 88.1% | 92.9% | 88.1% |
| long-context | 81 | 81.5% | 79.0% | 76.5% |
| disputed | 20 | 90.0% | 85.0% | 85.0% |
| plausible-wrong | 18 | 100% | 100% | 94.4% |
| mem0 | 22 | 81.8% | 81.8% | 81.8% |

An example can carry more than one tag.

## The examples

All 200 come from LoCoMo runs stored before the calibration:

- 20 "disputed" questions on which two runs had received different verdicts.
- 100 standard and 40 abstention questions, split evenly by earlier verdict and by short or
  long context.
- 22 contexts returned by Mem0 (tag `mem0`); the other 178 are from Recalld.
- 18 "plausible-wrong" cases, made by pairing a question with the context retrieved for
  another question in the same conversation.

One person labelled all 200 by hand without seeing any judge's verdict: 122 correct, 78
incorrect. The labelling page could show lines that an AI helper had marked as worth reading
first. The marks gave no verdict, were hidden unless asked for, and are not part of the
labels.

## What it shows, and its limits

- All three judges are stricter than the human labeller: each rejects about one in five
  examples the labeller accepted. Most of these have a gold answer in several parts and a
  context that holds most of them. Judge prompt v3 does not say how to score a partial
  answer.
- One labeller, LoCoMo only, no knowledge-update questions, and 178 of 200 contexts from one
  system. A second labeller and contexts from more systems would make it stronger.

## Files and how to repeat it

- [`season-1/labels.jsonl`](season-1/labels.jsonl): the 200 examples with their labels.
- [`season-1/calibration.json`](season-1/calibration.json): the full report, including every
  disagreement by example id.

```bash
memjudge calibrate docs/calibration/season-1/labels.jsonl \
  --judge anthropic:claude-sonnet-5-5 --judge openai:gpt-6-sol --judge openai:gpt-6-luna \
  -o calibration.json
```

Question and conversation text in `labels.jsonl` comes from LoCoMo and keeps its licence
(CC BY-NC 4.0).
