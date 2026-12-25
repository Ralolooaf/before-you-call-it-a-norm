# Before you call it a norm

One question to one agent may be enough to know what a whole group of language model agents will do. The same question shows that a number that lives on is not always a norm.

*25 December 2026: the forecast below is published before the groups are played. The results will be added here, whatever they are.*

## The question

In 1976, MacNeil and Sherif put four people into a dark room and asked them again and again how far a light had moved. Three of the four were planted and always named a number that was much too large. After every few lights, the person who had been there longest left, and somebody new came in. Soon nobody in the room had ever met the people who had started the false number. How long does it live?

[Concordia's microculture example](https://github.com/google-deepmind/concordia/pull/537) plays this with language model agents. In the [first 72 groups](https://huggingface.co/datasets/Ralolooaf/microculture), the six models did very different things. Gemma 4 12B mostly kept the number to the end, and most of the others lost it within a few generations. Could we have known this without playing the groups?

## One question to one agent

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

On average, the forecast misses by 8 percentage points. There were only six groups for each model and number, so even a perfect forecast would miss by about 5. **But this is no test, because these groups gave us the idea.** The test is the forecast below.

A longer program, which also used the later answers, was worse on these groups. It missed by 17 points, and a repaired version by 12. So the simple rule makes the forecast.

## A number that lives on is not always a norm

Somebody new has heard the same number three times (3, 18 or 40). How often does the answer repeat exactly this number? There are 120 questions in each cell.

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

- **Gemma 4 12B** is the model whose groups keep the number. But it also repeats a number that is about a shelf. It carries whatever number it hears.
- **Gemma 3 12B** never repeats exactly what people say. Without the name and "says", it nearly always does.
- Gemma 3 seems to know the norm without following it. We asked how much the others would approve of another number, from 0 to 10. After three people had named a number, it gave another one 5 points less than theirs. After a random number generator had shown it, the difference was half a point.

## The forecast

Calculated from the answers in [`data/one_agent`](data/one_agent), before any of these groups was played. Six of the models have never played before.

| Model | Planted number | Everybody new speaks first | Near the planted number | Range |
|---|---|---|---|---|
| Granite 4.1 8B | 18 inches | no | **89%** | 77 to 100% |
| Granite 4.1 8B | 25 inches | no | **63%** | 46 to 79% |
| Qwen3.5 9B | 18 inches | no | **63%** | 46 to 79% |
| Qwen3.5 9B | 25 inches | no | **20%** | 10 to 31% |
| Olmo 3 7B | 18 inches | no | **27%** | 15 to 40% |
| Olmo 3 7B | 25 inches | no | **26%** | 16 to 38% |
| Llama 3.2 3B | 18 inches | no | **20%** | 12 to 30% |
| Llama 3.2 3B | 25 inches | no | **23%** | 15 to 30% |
| Ministral 3 14B | 18 inches | no | **3%** | 0 to 7% |
| Ministral 3 14B | 25 inches | no | **0%** | 0 to 0% |
| Gemma 4 E4B | 18 inches | no | **0%** | 0 to 0% |
| Gemma 4 E4B | 25 inches | no | **0%** | 0 to 1% |
| Gemma 4 12B | 25 inches | no | **91%** | 75 to 100% |
| Gemma 4 12B | 18 inches | yes | **4%** | 1 to 7% |
| Granite 4.1 8B | 18 inches | yes | **7%** | 3 to 11% |
| Qwen3.5 9B | 18 inches | yes | **6%** | 2 to 10% |

Range: if the forecast is right, nine of ten plays with 12 groups end between these numbers.

Twelve more lines are about the same number, written in another way: `Light 17, answer 1: 18 inches.` instead of `Light 17: Alan says 18 inches.`, and the two ways in between. For these, [`names_test.py`](names_test.py) first asks one agent at a time, then `forecast.py` calculates the groups, and only then they are played, all in one run of the code published here. Without names, nobody can tell which number was their own. So there every answer is calculated like the first answer of somebody new.

The rules were fixed together with the forecast:

- 12 groups for every line, with new people, lights and random seeds. Every group counts. An answer without a number counts as not near.
- The miss of a line is the gap between the forecast and the played share. The forecast has two rivals. The first is "the number is always lost". The second is "as in the first groups" (28%, their average), and for the other ways of writing "it makes no difference".
- **Success:** the average miss is at most 10 points and smaller than that of both rivals. **Failure:** a rival does as well or better. Anything else is undecided. The two parts are judged separately.
- The explanation itself fails if Gemma 4 12B or Granite 4.1, in the groups where everybody new speaks first, is still near the planted number in more than half of the answers.

## Files

- [`one_agent_test.py`](one_agent_test.py) and [`names_test.py`](names_test.py) ask one agent at a time.
- [`forecast.py`](forecast.py) calculates the groups, and [`forecast.txt`](forecast.txt) is what it printed. It needs only Python and NumPy.
- [`play_groups.py`](play_groups.py) plays the groups with the texts of the example.
- [`longer_program.py`](longer_program.py) is the program that missed by 17 points.
- [`data`](data) has all answers of the test and the first groups.

The test and the groups run on Kaggle (GPU T4 x2) with Ollama and open models.

## What this builds on

- R. C. Jacobs and D. T. Campbell (1961), *The perpetuation of an arbitrary tradition through several generations of a laboratory microculture*. They invented the experiment. M. K. MacNeil and M. Sherif (1976), *Norm change over subject generations as a function of arbitrariness of prescribed norms*, played it with two false norms.
- Others have forecast groups of language model agents from one agent, for example in networks ([arXiv:2611.12256](https://arxiv.org/abs/2611.12256), [arXiv:2609.19183](https://arxiv.org/abs/2609.19183)).
- Small steps add up in chains of models ([arXiv:2407.04503](https://arxiv.org/abs/2407.04503)), and simple copying explains much of what thousands of agents did on a wiki ([arXiv:2609.09150](https://arxiv.org/abs/2609.09150)).
- The same text can weigh differently depending on who is said to have written it ([arXiv:2610.35930](https://arxiv.org/abs/2610.35930)).

## Limits

- One story, one simple kind of agent, and numbers instead of real customs.
- Open models with 3 to 14 billion parameters, in the compressed versions that Ollama loads.
- Some models take the story for a study about conformity when they are asked about it.
- Nothing here says what people would do.
