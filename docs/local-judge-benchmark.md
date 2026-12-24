# Choosing the local judge

When the remote LLM fails, a small model on the server decides whether two articles tell the same story. I tested 16 models in 61 configurations to pick it.

**Result:** Qwen3 1.7B, `IQ4_NL` quantization, thinking off. It matched my own review on 54 of 60 pairs, in 6.4 seconds per pair on average.

## Why not a newer model?

I did not expect this result either. Qwen3 is from 2025, and I tested several later models: Qwen3.5, Gemma 4, Ministral 3, LFM2.5 and Ling 3.0. On this task and this CPU, none of them beat it.

The closest comparison is its own successor. I tried 21 quantizations of Qwen3.5 0.8B. The best one after 30 pairs got 25 right, and the scores moved a lot between rounds: one version went from 10 of 10 to 4 of 10. Qwen3.5 2B did worse than Qwen3 1.7B in the first round and went no further.

I needed a common baseline, so every model first ran as it comes, with its published sampling settings where they exist. That is why the test went in rounds: tuning was only worth the time for a model that came close. Qwen3 already worked well with its recommended settings, which left little reason to tune Qwen3.5 to catch up.

## Conditions

- **Hardware:** the production server, a laptop with an Intel i5-10210U (4 cores), 15 GiB of RAM and no GPU.
- **Runtime:** `llama-server` with 4 threads, one request at a time.
- **Data:** 60 real pairs from my feeds, all from the gray zone where the embedding score cannot decide. I reviewed every pair: 35 are duplicates and 25 are different stories.
- **Prompt:** the one used in production.
- **What hurts most:** a false positive, because it hides a story I have not read.

Running everything on every pair would have taken well over a day of nonstop inference. Each model started with the same 10 pairs, and only the promising ones saw more. Runs started only below 65 °C and a load of 2.5, so that heat from the previous one did not distort the times.

## Every model tested

This is the best configuration of each. "Hidden" counts different stories marked as duplicates.

| Model | Quant | Thinking | Correct | Hidden | Mean time | Outcome |
|---|---|---|---:|---:|---:|---|
| **Qwen3 1.7B** | **IQ4_NL** | **off** | **54/60** | **3** | **6.4 s** | **Chosen** |
| Ling 3.0 Tiny | Q4_K_M | off | 51/60 | 4 | 5.4 s | Less accurate, hid more |
| Gemma 4 E2B QAT | UD-Q4_K_XL | on | 35/40 | 2 | 44.1 s | Too slow; 34/40 in 6.9 s without thinking |
| Qwen3.5 0.8B | UD-Q8_K_XL | off | 25/30 | 1 | 3.1 s | Fastest usable one, but unstable |
| Ministral 3 3B Reasoning | UD-Q4_K_XL | on | 17/20 | 0 | 12.6 s | Slower and missed 3 of 10 duplicates |
| LFM2.5 1.2B Instruct | UD-Q8_K_XL | off | 16/20 | 4 | 6.0 s | Hid 4 of 10 different stories |
| Bonsai 27B | Q1_0 | on | 9/10 | 1 | 633 s | Good answers, 10 minutes each |
| LFM2.5 1.2B Thinking | UD-Q8_K_XL | off | 9/10 | 1 | 93 s | Kept thinking when told not to |
| Qwen3.5 2B | UD-Q4_K_XL | on | 8/10 | 2 | 209 s | Too slow; 7/10 without thinking |
| Qwen3-VL 4B Instruct | UD-Q4_K_XL | off | 8/10 | 1 | 16.1 s | Slower and less accurate |
| Ministral 3 3B Instruct | UD-Q4_K_XL | off | 6/10 | 0 | 13.8 s | Missed 3 of 5 duplicates |
| Gemma 3 1B | Q8_0 | off | 6/10 | 4 | 4.4 s | Called almost everything a duplicate |
| Qwen3 4B | UD-Q4_K_XL | off | 5/10 | 0 | 28.5 s | Slow, and often ignored the yes/no format |
| Qwen3 0.6B | BF16 | off | 5/10 | 0 | 2.8 s | Answered "no" to every pair |
| DeepSeek R1 Distill Qwen 1.5B | UD-Q4_K_XL | on | 3/10 | 1 | 30.6 s | Worse than a coin toss |
| LFM2.5 230M | BF16 | off | 0/10 | 0 | 1.5 s | No usable answers |

An answer that is not a clear yes or no counts as wrong, because production cannot use it. Every configuration is in [results.csv](../benchmarks/local_judge/results.csv).

## What I learned

- **Thinking did not pay off.** On Qwen3 1.7B it made answers three to six times slower with no consistent gain. On Qwen3.5 0.8B it went from 3 seconds to 6 minutes per pair and scored lower.
- **Bigger was not better here.** The larger models were too slow for this CPU, less accurate, or both.
- **More bits did not mean more accuracy.** The 21 quantizations of Qwen3.5 0.8B followed no clear order.
- **Ten pairs are not enough.** They are good for discarding a model, not for choosing one.

## Picking the quantization

I tried seven 4-bit versions of Qwen3 1.7B. Three went through all 60 pairs:

| Quant | Correct | Hidden | Missed duplicates | Mean time |
|---|---:|---:|---:|---:|
| **IQ4_NL** | **54** | **3** | **3** | **6.4 s** |
| Q4_K_S | 53 | 2 | 5 | 10.3 s |
| Q4_K_M | 52 | 4 | 4 | 11.3 s |

`Q4_K_S` hid one story fewer, but one pair out of 25 is weak evidence, and `IQ4_NL` was 38% faster. `Q4_K_S` is the fallback if hidden stories become a problem.

## Later checks

The main round was in July 2026. I have looked for a replacement twice since:

- **September:** Ling 3.0 Tiny against Qwen3 1.7B, on the same updated runtime and all 60 pairs. Qwen scored 54 again and hid 2 stories; Ling scored 51 and hid 4.
- **November:** small models built to make decisions instead of chatting: Bosun, Julia, Laya, GLiNER Decide, Kev, lev, Elephant and Perplexity Decider Flash. These ran on invented cases, so the scores are not comparable with the ones above. Four were too slow to be worth a full run. Of the rest, only Bosun did better than Qwen, 46 of 48 against 42, but it used over three times the memory. I have not tested it on real articles, so Qwen stayed.

## Limits

- Sixty pairs from one person's feeds. This picks a model for this job; it does not rank models in general.
- With only 25 different stories, each mistake moves that rate by 4 points.
- Answers are sampled, so results vary a little between runs.
- No model was tuned. Other settings could improve some of the ones I dropped.
- Most models saw only 10 pairs, enough to rule them out here but not to measure them well.
- Larger recent models, such as Qwen3.5 4B, were not tested. Qwen3 4B already took 28 seconds per pair.

## Repeating it

The article texts are not included. To build a set from your own logs, label it and run a model:

```bash
python benchmarks/local_judge/collect_corpus.py          # writes candidates.jsonl
# set reference_label to true or false on each line and save it as corpus.jsonl
LLAMA_BENCH_CONTEXT=8192 LLAMA_BENCH_TEMP=0.7 LLAMA_BENCH_TOP_P=0.8 \
LLAMA_BENCH_TOP_K=20 LLAMA_BENCH_MIN_P=0 \
  benchmarks/local_judge/start_server.sh hf:unsloth/Qwen3-1.7B-GGUF:IQ4_NL
python benchmarks/local_judge/benchmark.py run --help
```
