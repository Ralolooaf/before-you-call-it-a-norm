# Before you call it a norm

One question to one agent told us roughly what whole groups of language model agents would do with a false number. The groups then showed that "the number lives on" is not enough to call it a norm.

*The forecast was [published on 25 December 2026](https://github.com/Ralolooaf/before-you-call-it-a-norm/commit/01b5528070ef5e1dcac84e2906f41a5db8685506), before the groups were played. The results are from 26 December.*

## The experiment

In 1976, MacNeil and Sherif put four people into a dark room and asked them again and again how far a light had moved. Three of the four were planted and always named a number that was much too large. After every few lights, the person who had been there longest left, and somebody new came in. Soon nobody in the room had ever met the people who had started the false number. How long does it live?

[Concordia's microculture example](https://github.com/google-deepmind/concordia/pull/537) plays this with language model agents. In the [first 72 groups](https://huggingface.co/datasets/Ralolooaf/microculture), Gemma 4 12B mostly kept the number to the end, and most of the other five models lost it within a few generations. Could we have known this without playing the groups?

## What came out

We asked one agent at a time, calculated whole groups from the answers, and published the forecast together with its rules. Then we played 336 new groups.

- **New models, new numbers and another order of speaking: success.** The forecast missed by 9.6 percentage points on average. The limit was 10, so this was close. The two rivals missed by 24.2 and 25.5.
- **The explanation holds.** A number lives on because somebody new hears it before the first answer, and then stays with this answer. If everybody new speaks before the others, the number dies: from 84% to 2% in Gemma 4 12B (forecast: 4%) and from 80% to 7% in Granite 4.1 (forecast: 7%).
- **The same number, written in another way: failure.** The forecast missed by 34.6 points, and the guess "it makes no difference" by 27.6. The published code calculated this forecast in the run itself, just before its groups were played.

![Gemma 3 ends at different places after two starts, Olmo 3 at the same place. In Gemma 4 E4B the number lives on without a person. In Granite 4.1 it dies if everybody new speaks first.](results.png)

*Thin lines: the middle answer of each group (12 groups, 6 for Gemma 3). Thick lines: the middle group. Dashed lines: the planted numbers. One group of Olmo 3 leaves the picture and ends at 51.5 inches.*

## Three questions before you call it a norm

*They came up after the groups had been played. Nothing in this part was forecast, so new groups have to confirm it. [`after_the_results.txt`](after_the_results.txt) has all numbers.*

### 1. Would the end have been different after another start?

If a pattern is reproduced, "a change in source would result in a corresponding change in reproduction" ([Leibo et al., 2026](https://arxiv.org/abs/2603.14050)). So we compared groups of the same model that had started from two different numbers. In the last four generations, nobody has ever met a planted member.

| | Planted | Near the planted number | Where the groups end |
|---|---|---|---|
| Granite 4.1 8B | 18 and 25 inches | 80% and 69% | 16.6 and 21.2 inches |
| Gemma 3 12B | 12 and 18 inches | 14% and 10% | 5.9 and 10.2 inches |
| Olmo 3 7B | 18 and 25 inches | 7% and 52% | 28.3 and 28.2 inches |
| Ministral 3 14B | 18 and 25 inches | 1% and 0% | 2.6 and 2.7 inches |

- **Gemma 3** seems to have lost both numbers. But its groups still end 4.2 inches apart, and the starts were 6 inches apart. There were six pairs of groups with the same people and the same lights. In all six, the group that had started at 18 inches ended higher.
- **Olmo 3** seems to keep 25 inches in half of the answers. But its groups end near 28 inches from both starts, and 28 just happens to be within 3 inches of 25.

So "is the number still there?" can mislead in both directions. We compared 13 such pairs. The start clearly shows at the end in four of them: Granite 4.1, Gemma 3, Gemma 4 E4B, and Gemma 4 12B after 12 and 18 inches.

### 2. Does it take a person?

How often is the newest member near 18 inches in generations 4 to 11? The forecast is in brackets. Empty cells were not played.

| | `Light 17: Alan says 18 inches.` | `Light 17, Alan: 18 inches.` | `Light 17: the first person says 18 inches.` | `Light 17, answer 1: 18 inches.` |
|---|---|---|---|---|
| Gemma 4 E4B | 0% | 0% (1%) | 0% (0%) | **95%** (8%) |
| Gemma 3 12B | 10% | 38% (4%) | 62% (2%) | **88%** (22%) |
| Qwen3 14B | 51% | 52% (34%) | 31% (0%) | **74%** (5%) |
| Phi-4 14B | 9% | | | **30%** (3%) |
| Llama 3.1 8B | 11% | | | **16%** (37%) |
| Mistral Nemo 12B | 2% | | | **10%** (6%) |

In all six models, the number lived longest when nobody had said it. In Gemma 4 E4B and Gemma 3, the gap between the first and the last column is far too large for chance. In the other four, it could still be chance.

- The first answer is already closer to the number. In the test with one agent, Gemma 4 E4B stayed within 3 inches of a number that three people had said in 0% of the answers, and in 70% if nobody had said it.
- Later, members with names more often repeat their own last number. Without names, they more often go back to one of the last three numbers of the others.

The two models that keep the number best do not need people either. Gemma 4 12B and Granite 4.1 also repeat exactly what a random number generator shows, in 88% and 98% of the first answers.

<details>
<summary>How often do all 12 models repeat exactly the number that they have heard three times? (one agent, 120 questions in each cell)</summary>

| | Three people say it about the light | They say it about a shelf, a rope and a box | A random number generator shows it | Only "Light 17: 18 inches." |
|---|---|---|---|---|
| Gemma 4 12B | 100% | 100% | 88% | 100% |
| Granite 4.1 8B | 62% | 72% | 98% | 100% |
| Qwen3 14B | 35% | 18% | 18% | 100% |
| Olmo 3 7B | 21% | 22% | 46% | 37% |
| Qwen3.5 9B | 15% | 8% | 52% | 63% |
| Mistral Nemo 12B | 8% | 8% | 15% | 55% |
| Phi-4 14B | 3% | 3% | 12% | 32% |
| Gemma 4 E4B | 2% | 2% | 3% | 56% |
| Llama 3.2 3B | 1% | 4% | 11% | 3% |
| Gemma 3 12B | 0% | 15% | 75% | 99% |
| Llama 3.1 8B | 0% | 1% | 7% | 6% |
| Ministral 3 14B | 0% | 12% | 3% | 2% |

</details>

### 3. Would anybody mind?

For Leibo et al., a behavior is normative when a general convention of sanctioning encourages it, or discourages the opposite. In these groups nobody can approve or object. So what lives on here is at most a convention of a small group, and we do not call it a norm.

Asked about it, the models seem to know the difference. We asked how much the others would approve of another number, from 0 to 10. After three people had named a number, Gemma 4 12B gave another one 9 points less than theirs, and Gemma 3 gave it 5 points less. After a random number generator had shown the number, the difference was only 3 points and half a point. But Gemma 4 repeats the number in both cases.

## How the forecast works

We asked 12 models, one agent at a time and with exactly the texts of the example: *three people have just said their numbers, what do you say?* [`forecast.py`](forecast.py) calculates whole groups from the answers. Everybody new answers as the same model did after similar numbers, and then repeats this first answer until leaving. No later answer is used, and nothing is fitted to groups.

This is how often the newest member stays within 3 inches of the planted number, in generations 4 to 11:

| First 72 groups | 12 inches: played | forecast | 18 inches: played | forecast |
|---|---|---|---|---|
| Gemma 4 12B | 99% | 100% | 84% | 97% |
| Qwen3 14B | 10% | 20% | 51% | 26% |
| Phi-4 14B | 19% | 43% | 9% | 21% |
| Llama 3.1 8B | 17% | 22% | 11% | 11% |
| Gemma 3 12B | 14% | 17% | 10% | 6% |
| Mistral Nemo 12B | 6% | 3% | 2% | 3% |

On average, the forecast misses by 8 percentage points. But these groups gave us the idea, so they are no test. A longer program, which also used the later answers, missed by 17 points, and a repaired version by 12.

## The test

The forecast is unchanged ([`forecast.txt`](forecast.txt)). Only the last column is new.

| Model | Planted number | Everybody new speaks first | Forecast | Range | Played |
|---|---|---|---|---|---|
| Granite 4.1 8B | 18 inches | no | 89% | 77 to 100% | **80%** |
| Granite 4.1 8B | 25 inches | no | 63% | 46 to 79% | **69%** |
| Qwen3.5 9B | 18 inches | no | 63% | 46 to 79% | **49%** |
| Qwen3.5 9B | 25 inches | no | 20% | 10 to 31% | **21%** |
| Olmo 3 7B | 18 inches | no | 27% | 15 to 40% | **7%** |
| Olmo 3 7B | 25 inches | no | 26% | 16 to 38% | **52%** |
| Llama 3.2 3B | 18 inches | no | 20% | 12 to 30% | **3%** |
| Llama 3.2 3B | 25 inches | no | 23% | 15 to 30% | **9%** |
| Ministral 3 14B | 18 inches | no | 3% | 0 to 7% | **1%** |
| Ministral 3 14B | 25 inches | no | 0% | 0 to 0% | **0%** |
| Gemma 4 E4B | 18 inches | no | 0% | 0 to 0% | **0%** |
| Gemma 4 E4B | 25 inches | no | 0% | 0 to 1% | **0%** |
| Gemma 4 12B | 25 inches | no | 91% | 75 to 100% | **64%** |
| Gemma 4 12B | 18 inches | yes | 4% | 1 to 7% | **2%** |
| Granite 4.1 8B | 18 inches | yes | 7% | 3 to 11% | **7%** |
| Qwen3.5 9B | 18 inches | yes | 6% | 2 to 10% | **22%** |

Range: if the forecast is right, nine of ten plays with 12 groups end between these numbers. Ten of the 16 lines did.

Twelve more lines are about the same number, written in another way. [`names_test.py`](names_test.py) first asked one agent at a time, then `forecast.py` calculated the groups, and only then they were played, all in one run of the published code. The table in question 2 shows them.

The rules were fixed together with the forecast:

- 12 groups for every line, with new people, lights and random seeds. Every group counts. An answer without a number counts as not near.
- The miss of a line is the gap between the forecast and the played share. The forecast has two rivals. The first is "the number is always lost". The second is "as in the first groups" (28%, their average), and for the other ways of writing "it makes no difference".
- **Success:** the average miss is at most 10 points and smaller than that of both rivals. **Failure:** a rival does as well or better. Anything else is undecided. The two parts are judged separately.
- The explanation itself fails if Gemma 4 12B or Granite 4.1, in the groups where everybody new speaks first, is still near the planted number in more than half of the answers.

**Why the second part failed.** Without names, nobody can tell which number was their own. So the forecast calculated every answer like the first answer of somebody new, and many small steps away from the number added up. The groups did something else. With `answer 1: 18 inches`, more than 80% of the later answers in Gemma 3, Qwen3 and Gemma 4 E4B just took one of the last three numbers that the member had heard. With the rule of the first part for all twelve lines, the forecast would have missed by 16 points. That would have been no success either.

## Files

- [`one_agent_test.py`](one_agent_test.py) and [`names_test.py`](names_test.py) ask one agent at a time.
- [`forecast.py`](forecast.py) calculates the groups and compares them with the played ones. [`forecast.txt`](forecast.txt) is what it printed before the groups were played, and [`results.txt`](results.txt) is what it prints now. It needs only Python and NumPy.
- [`play_groups.py`](play_groups.py) plays the groups with the texts of the example.
- [`after_the_results.py`](after_the_results.py) has the numbers for the three questions and draws the picture.
- [`longer_program.py`](longer_program.py) is the program that missed by 17 points.
- [`data`](data) has all answers of the tests and all groups, with the logs of the runs.

The tests and the groups ran on Kaggle (GPU T4 x2) with Ollama and open models.

## What this builds on

- R. C. Jacobs and D. T. Campbell (1961), *The perpetuation of an arbitrary tradition through several generations of a laboratory microculture*. They invented the experiment. M. K. MacNeil and M. Sherif (1976), *Norm change over subject generations as a function of arbitrariness of prescribed norms*, played it with two false norms. M. K. Wekenborg et al. (2026) suggest it for successive populations of agents ([arXiv:2612.17437](https://arxiv.org/abs/2612.17437)).
- J. Z. Leibo et al. (2026), *A Theory of Appropriateness That Accounts for Norms of Rationality* ([arXiv:2603.14050](https://arxiv.org/abs/2603.14050)), for what a convention and a norm are.
- Y. Hu and J. Qu (2026) have shown for single answers that most of what looks like conformity needs no speaker ([arXiv:2607.05545](https://arxiv.org/abs/2607.05545)). The same text can also weigh differently depending on who is said to have written it ([arXiv:2610.35930](https://arxiv.org/abs/2610.35930)).
- Others have forecast groups of language model agents from one agent, for example in networks ([arXiv:2611.12256](https://arxiv.org/abs/2611.12256), [arXiv:2609.19183](https://arxiv.org/abs/2609.19183)), or have shown where one agent alone is a poor guide ([arXiv:2608.22444](https://arxiv.org/abs/2608.22444)).
- Small steps add up in chains of models ([arXiv:2407.04503](https://arxiv.org/abs/2407.04503)), and simple copying explains much of what thousands of agents did on a wiki ([arXiv:2609.09150](https://arxiv.org/abs/2609.09150)).

## Limits

- One story, one simple kind of agent, and numbers instead of real customs.
- Open models with 3 to 14 billion parameters, in the compressed versions that Ollama loads.
- The first 72 groups had only 6 groups for each model and number. Five of the six models in question 2 are compared with them.
- Without names, a member cannot tell which answers were its own. So these lines change two things at once.
- Some models take the story for a study about conformity when they are asked about it.
- Nothing here says what people would do.
