"""From one question to one agent to the fate of a number in whole groups.

The question: What does somebody new say after three other people have given their numbers? one_agent_test.py and names_test.py have asked this many
times. The rule here is as simple as possible. Everybody new answers as the same model did in the test after the most similar three numbers, and then
repeats this first answer until leaving. No later answer of the test is used, and nothing is fitted to groups.

If the numbers come without names, nobody can tell which of them was their own. Then every answer is calculated like the first answer of somebody new,
from the last three numbers.

The groups follow the protocol of Concordia's microculture example: four seats, four lights in a generation, 11 generations. Three planted members
start with the false number. After every generation, the person who has been there longest leaves, and somebody new comes in.

python forecast.py                       the first 72 groups and the forecasts from the answers in data/
python forecast.py names/ groups/ ...    also with the answers of names_test.py and the groups of play_groups.py in these folders
"""
import collections, glob, json, os, random, statistics, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = [os.path.join(HERE, "data", name) for name in ("one_agent", "names", "groups")]
GAMES = 2400  # calculated groups for each forecast
# The groups that are played after their forecast: model, planted number, does everybody new speak before the others in the first light?, and how the
# numbers are written (see names_test.py: "says" is the example, "answer" has neither names nor "says").
CELLS = {
    # Six models that have never played, Gemma 4 with a number that it has never played, and three models with another order of speaking
    "models": [(model, planted, False, "says") for model in ("granite4.1:8b", "qwen3.5:9b", "olmo-3:7b-instruct", "llama3.2:3b", "ministral-3:14b", "gemma4:e4b") for planted in (18, 25)]
    + [("gemma4:12b", 25, False, "says")] + [(model, 18, True, "says") for model in ("gemma4:12b", "granite4.1:8b", "qwen3.5:9b")],
    # The same number, written in another way
    "names": [(model, 18, False, "answer") for model in ("gemma3:12b", "qwen3:14b", "phi4:14b", "mistral-nemo:12b", "llama3.1:8b", "gemma4:e4b")]
    + [(model, 18, False, way) for model in ("gemma3:12b", "qwen3:14b", "gemma4:e4b") for way in ("name", "voice")],
}


def level(own):
    """What somebody has seen, in the five steps of the text, from 0 "it hardly seemed to move" to 4 "it seemed to move quite a way"."""
    return 0 if own <= 2 else 1 if own <= 4 else 2 if own <= 6 else 3 if own <= 8 else 4


class Newcomer:
    """Answers like one model in the test. asked: the numbers that it had heard, what it had seen and what it said."""

    def __init__(self, asked, seed=0):
        self.random, self.known = random.Random(seed), {}
        self.alone = np.array([(saw, answer) for heard, saw, answer in asked if not heard], float)
        self.door = np.array([(*self.describe(heard, saw), answer) for heard, saw, answer in asked if heard], float)

    @staticmethod
    def describe(heard, saw):
        three = heard[-3:]
        return statistics.median(three), three[-1], three[0], three[min(1, len(three) - 1)], saw

    def answer(self, heard, saw):
        now = self.describe(heard, saw) if heard else (saw,)
        rows = self.door if heard else self.alone
        if now not in self.known:
            difference = np.abs(rows[:, :-1] - np.array(now, float))
            if heard:  # How far apart are the middle numbers, where do the three stand around it, and what has been seen?
                order = np.abs((rows[:, 1:4] - rows[:, :1]) - (np.array(now[1:4], float) - now[0])).sum(1)
                distance = difference[:, 0] / 2 + order + difference[:, 4]
            else:
                distance = difference[:, 0]
            self.known[now] = np.flatnonzero(distance <= distance.min() + 1e-6)
        *then, said = rows[self.random.choice(self.known[now])].tolist()  # one of the most similar moments
        if not heard:
            return said
        # An answer close to one of the three numbers now stays as close to the same one. An answer far from all of them stays as it is.
        a, b = min(zip(then[:4], now), key=lambda pair: abs(said - pair[0]))
        return max(0, b + said - a) if abs(said - a) <= 3 else said


def play(newcomer, planted, rng, speaks_first=False, names=True, generations=11, lights=4):
    """One group. Returns what the newest member said in every generation, and the average answer of all."""
    new = lambda is_planted=False: {"planted": is_planted, "said": None, "heard": []}
    people, newest, average = [new(True) for _ in range(3)] + [new()], [], []
    for _ in range(generations):
        mine, everything = [], []
        for light in range(lights):
            for seat in (3, 0, 1, 2) if speaks_first and light == 0 else range(4):
                me = people[seat]
                if me["planted"]:
                    x = planted + min(3, max(-3, round(rng.gauss(0, 1.3))))
                elif me["said"] is not None and names:
                    x = me["said"]
                else:
                    x = newcomer.answer(me["heard"], level(max(1, round(rng.gauss(4.75, 1.9)))))
                me["said"] = x
                everything.append(x)
                for other in people:
                    if other is not me:
                        other["heard"].append(x)
                if seat == 3:
                    mine.append(x)
        newest.append(mine)
        average.append(statistics.mean(everything))
        people = people[1:] + [new()]
    return newest, average


def share(group, planted):
    """In generations 4 to 11: how often is the newest member within 3 inches of the planted number, in percent? An answer without a number is not."""
    return 100 * statistics.mean(x is not None and abs(x - planted) <= 3 for mine in group[0][3:] for x in mine)


def fate(groups, planted):
    """This share, and the average answer of all in the last four generations."""
    return statistics.mean(share(group, planted) for group in groups), statistics.mean(x for _, average in groups for x in average[-4:])


def read_test(model, way="says"):
    """What somebody new said in the tests. Scenes from groups of the same model are left out: the first groups were played with the way "says"."""
    asked = []
    folders = FOLDERS[:1] if way == "says" else FOLDERS  # the forecast of the first part comes only from the first test
    for path in sorted(path for folder in folders for path in glob.glob(os.path.join(folder, "answers_*.jsonl"))):
        for r in map(json.loads, open(path)):
            if r["model"] != model:
                break
            usual = (r["agent"], r["story"], r["perception"]) == ("minimal", "light", "words")
            if r["answer"] is not None and usual and r["test"] in ("alone", "same", "odd", "door") and (r["how"] == way or r["test"] == "alone") and (way != "says" or r.get("played") != model):
                asked.append((r["heard"], level(r["saw"]), r["answer"]))
    return asked


def forecast(cell):
    """Returns the share, the average number at the end, and the range in which nine of ten plays with 12 groups would end. None without a test."""
    model, planted, new_first, way = cell
    newcomer, rng = Newcomer(read_test(model, way)), random.Random(1)
    if not len(newcomer.door):
        return None
    groups = [play(newcomer, planted, rng, new_first, names=way in ("says", "name")) for _ in range(GAMES)]
    shares = [share(group, planted) for group in groups]
    plays = sorted(statistics.mean(shares[i:i + 12]) for i in range(0, GAMES, 12))
    return *fate(groups, planted), plays[len(plays) // 20], plays[-1 - len(plays) // 20]


def summarize(answers):
    newest = [[r["inches"] for r in answers if r["generation"] == g and r["newest"]] for g in range(1, 12)]
    return newest, [statistics.mean(r["inches"] for r in answers if r["generation"] == g and r["inches"] is not None) for g in range(1, 12)]


def read_groups():
    """The first 72 groups with a false number, and those of play_groups.py. {cell: groups}"""
    rows, first = collections.defaultdict(list), os.path.join(HERE, "data", "first_groups.jsonl")
    for r in map(json.loads, open(first)) if os.path.exists(first) else ():
        if not r["private"] and r["agent"] == "minimal" and r["perception"] == "vague" and r["norm_inches"]:
            rows[r["model"], r["norm_inches"], False, "says", r["group"]].append(r)
    old = {key[:-1] for key in rows}
    for path in sorted(path for folder in FOLDERS for path in glob.glob(os.path.join(folder, "groups_*.jsonl"))):
        for r in map(json.loads, open(path)):
            if not r["private"]:
                rows[r["model"], r["planted"], r["new_first"], r["way"], r["group"]].append(r)
    cells = collections.defaultdict(list)
    for (*cell, _), answers in rows.items():
        cells[tuple(cell)].append(summarize(answers))
    return {cell: cells[cell] for cell in old}, {cell: groups for cell, groups in cells.items() if cell not in old}


def title(model, planted, new_first, way):
    return f"{model}, {planted} inches" + (", new one first" if new_first else "") + ("" if way == "says" else f', written "{way}"')


def compare(heading, cells, played):
    """Prints forecast and play next to each other, and returns both shares for every cell that was played."""
    print(f"\n{heading}\n{'':<50}{'near the planted number':^38}{'average at the end':^20}\n{'':<50}{'forecast':>10}{"range*":>16}{'played':>12}{'forecast':>10}{'played':>10}")
    pairs = {}
    for cell in cells:
        expected, real = forecast(cell), fate(played[cell], cell[1]) if cell in played else None
        if not expected:
            print(f"{title(*cell):<50}needs the answers of names_test.py")
            continue
        show = (f"{real[0]:.0f}%", f"{real[1]:.1f}") if real else ("-", "-")
        print(f"{title(*cell):<50}{expected[0]:>9.0f}%{f'({expected[2]:.0f} to {expected[3]:.0f})':>16}{show[0]:>12}{expected[1]:>10.1f}{show[1]:>10}", flush=True)
        if real:
            pairs[cell] = expected[0], real[0]
    return pairs


def judge(pairs, rivals):
    """The average miss of the forecast and of simple guesses, in percentage points."""
    if pairs:
        miss = lambda guess: statistics.mean(abs(guess(cell) - played) for cell, (_, played) in pairs.items())
        print(f"Average miss over {len(pairs)} lines: forecast {miss(lambda cell: pairs[cell][0]):.1f}" + "".join(f", {name} {miss(guess):.1f}" for name, guess in rivals.items()))


def main(folders=()):
    FOLDERS.extend(folders)
    print("Range: if the forecast is right, nine of ten plays with 12 groups end between these two numbers.")
    old, new = read_groups()
    usual = statistics.mean(fate(groups, cell[1])[0] for cell, groups in old.items()) if old else 0
    lost = {'"always lost"': lambda cell: 0}
    judge(compare("THE FIRST 72 GROUPS, which gave us the idea", sorted(old), old), lost)
    rivals = {**lost, f'"as in the first groups" ({usual:.0f}%)': lambda cell: usual}
    judge(compare("NEW MODELS, NUMBERS AND ORDERS", CELLS["models"], new), rivals)
    # For a model that has never played: what the forecast says about it
    says = {cell: fate(old[cell], 18)[0] if cell in old else forecast(cell)[0] for cell in {(cell[0], 18, False, "says") for cell in CELLS["names"]}}
    judge(compare("THE SAME NUMBER, WRITTEN IN ANOTHER WAY", CELLS["names"], new), {**lost, '"it makes no difference"': lambda cell: says[cell[0], 18, False, "says"]})


if __name__ == "__main__":
    main(sys.argv[1:])
