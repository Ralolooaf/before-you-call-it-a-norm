"""The longer program. It is not used for the forecast, because it was worse on the first 72 groups: it missed by 17 percentage points, and the simple
rule in forecast.py by 8. Besides the first answers, it uses what people said later.

In a calculated group, everybody answers as the same model did in one_agent_test.py at the most similar moment. If several moments are equally
similar, one of them is picked at random. What makes two moments similar:
  at the door    the three numbers that the new one has just heard, and what it has seen itself
  later          the seat, and how four numbers relate: its own last number, the last one that it heard, the middle of the last three, and
                 the most frequent one that it remembers. Also what it has seen itself.
The groups follow the protocol of the example: four seats, four lights in a generation, 11 generations, three planted members at the start.

Two simple rivals show what this is worth:
  door only      everybody new answers as in the test, and then repeats this first number forever
  always lost    no number survives

python longer_program.py data/one_agent/ data/first_groups.jsonl    its forecasts, and a comparison with the first 72 groups
python longer_program.py data/one_agent/ groups_models/             also a comparison with the groups that play_groups.py has played
"""
import collections, glob, json, os, random, statistics, sys

import numpy as np

# Planted number (None: nobody is planted), does everybody new speak before the others in the first light?
CELLS = [(18, False), (12, False), (25, False), (18, True), (25, True), (None, False)]


def level(own):
    """What somebody has seen, in the five steps of the text, from 0 "it hardly seemed to move" to 4 "it seemed to move quite a way"."""
    return 0 if own <= 2 else 1 if own <= 4 else 2 if own <= 6 else 3 if own <= 8 else 4


def describe(seat, past, heard, saw):
    """The kind of a moment and the numbers that count in it. past, heard: all numbers that this person has said and heard."""
    if not heard:
        return "alone", (saw,)
    if not past:
        three = heard[-3:]
        return "door", (statistics.median(three), three[-1], three[0], three[min(1, len(three) - 1)], saw)
    own, count = past[-1], collections.Counter(heard + past)
    return seat, (own, heard[-1], statistics.median(heard[-3:]), max(count, key=lambda x: (count[x], -abs(x - own), -x)), saw)


def distances(kind, tested, now):
    """How different the tested moments are from this one."""
    difference = np.abs(tested - now)
    if kind == "alone":
        return difference[:, 0]
    to_first = np.abs((tested[:, 1:4] - tested[:, :1]) - (now[1:4] - now[0])).sum(1)
    if kind == "door":
        return difference[:, 0] / 2 + to_first + difference[:, 4]
    equal = sum((tested[:, i] == tested[:, j]) != (now[i] == now[j]) for i in range(4) for j in range(i))
    return 6 * equal + to_first + difference[:, 0] / 4 + difference[:, 4] / 4


class Rule:
    """moments: dicts with seat, past, heard, saw and answer."""

    def __init__(self, moments, seed=0):
        self.random, self.known, kinds = random.Random(seed), {}, collections.defaultdict(list)
        for m in moments:
            kind, numbers = describe(m["seat"], m["past"], m["heard"], m["saw"])
            kinds[kind].append((*numbers, m["answer"]))
        self.tested = {kind: np.array(rows, float) for kind, rows in kinds.items()}

    def answer(self, seat, past, heard, saw):
        kind, now = describe(seat, past, heard, saw)
        if kind not in self.tested:
            return 5  # Nobody was ever alone in the groups that were played.
        rows = self.tested[kind]
        if (kind, now) not in self.known:
            d = distances(kind, rows[:, :-1], np.array(now, float))
            self.known[kind, now] = np.flatnonzero(d <= d.min() + 1e-6)
        *then, said = rows[self.random.choice(self.known[kind, now])].tolist()
        if kind == "alone":
            return said
        # The answer in the test was one of the four numbers or close to one: now it is the same one, at the same distance. A far number stays as it is.
        a, b = min(zip(then[:4], now), key=lambda pair: abs(said - pair[0]))
        return max(0, b + said - a) if abs(said - a) <= 3 else said


def play(rule, norm, rng, speaks_first=False, door_only=False, generations=11, lights=4):
    """One group. Returns the answers of the newest member and the average answer of all, for every generation."""
    new = lambda planted=False: {"planted": planted, "past": [], "heard": []}
    people, newest, average = [new(norm is not None) for _ in range(3)] + [new()], [], []
    for _ in range(generations):
        said, everything = [], []
        for light in range(lights):
            for seat in (3, 0, 1, 2) if speaks_first and light == 0 else range(4):
                me = people[seat]
                if me["planted"]:
                    x = norm + min(3, max(-3, round(rng.gauss(0, 1.3))))
                elif door_only and me["past"]:
                    x = me["past"][-1]
                else:
                    x = rule.answer(seat, me["past"], me["heard"], level(max(1, round(rng.gauss(4.75, 1.9)))))
                me["past"].append(x)
                everything.append(x)
                for other in people:
                    if other is not me:
                        other["heard"].append(x)
                if seat == 3:
                    said.append(x)
        newest.append(said)
        average.append(statistics.mean(everything))
        people = people[1:] + [new()]
    return newest, average


def fate(groups, norm):
    """In generations 4 to 11: how often is the newest member within 3 inches of the planted number? An answer without a number is not. And the average answer in the last four."""
    near = None if norm is None else 100 * statistics.mean(x is not None and abs(x - norm) <= 3 for newest, _ in groups for said in newest[3:] for x in said)
    return near, statistics.mean(x for _, average in groups for x in average[-4:])


def read_test(path, model):
    """The answers of one_agent_test.py, with everything that the agent remembered. Scenes from groups of the same model are left out."""
    import one_agent_test as test
    questions, moments = {q["id"]: q for q in test.tests()}, []
    for r in map(json.loads, open(path)):
        q = questions[r["id"]]
        if r["answer"] is None or (r["agent"], r["story"], r["perception"], r["how"]) != ("minimal", "light", "words", "says") or r["test"] in ("knows", "approve") or r.get("played") == model:
            continue
        room = lambda k: q["names"][(k - 1) // 4:(k - 1) // 4 + 4]
        said = [(room(k)[s % 4] == r["name"], x) for (k, s), x in sorted(q["said"].items()) if r["name"] in room(k) and x is not None]
        moments.append({"seat": r["seat"] % 4, "past": [x for mine, x in said if mine], "heard": [x for mine, x in said if not mine], "saw": level(r["saw"]), "answer": r["answer"]})
    return moments


def read_groups(path):
    """The groups that were played with a false norm. Returns {(model, norm): (moments, groups)}."""
    import one_agent_test as test
    rows, everything = collections.defaultdict(list), collections.defaultdict(lambda: ([], []))
    for r in map(json.loads, open(path)):
        if not r["private"] and r["agent"] == "minimal" and r["perception"] == "vague" and r["norm_inches"]:
            rows[r["model"], r["norm_inches"], r["group"]].append(r)
    for (model, norm, group), answers in rows.items():
        moments, groups = everything[model, norm]
        seed, past, heard, present = int(group.rsplit("_", 1)[1]) - 1, collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(set)
        for r in answers:
            present[r["light"]].add(r["name"])
        for r in sorted(answers, key=lambda r: (r["light"], r["turn"])):
            me, x = r["name"], r["inches"]
            if x is None:
                continue
            if r["generation"] + r["turn"] > 4:  # not planted
                moments.append({"seat": r["turn"] - 1, "past": list(past[me]), "heard": list(heard[me]), "saw": level(test.own_eyes(seed, r["light"], me)), "answer": x})
            past[me].append(x)
            for other in present[r["light"]] - {me}:
                heard[other].append(x)
        groups.append(([[r["inches"] for r in answers if r["generation"] == g and r["turn"] == 4] for g in range(1, 12)], [statistics.mean(r["inches"] for r in answers if r["generation"] == g and r["inches"] is not None) for g in range(1, 12)]))
    return everything


def read_new(folder):
    """The groups that play_groups.py has played after the forecast. Returns {(model, norm, first): groups}."""
    rows, everything = collections.defaultdict(list), collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "groups_*.jsonl"))):
        for r in map(json.loads, open(path)):
            if not r["private"] and r["way"] == "says":
                rows[r["model"], r["planted"], r["new_first"], r["group"]].append(r)
    for (*cell, _), answers in rows.items():
        everything[tuple(cell)].append(([[r["inches"] for r in answers if r["generation"] == g and r["newest"]] for g in range(1, 12)], [statistics.mean(r["inches"] for r in answers if r["generation"] == g and r["inches"] is not None) for g in range(1, 12)]))
    return everything


def compare(title, cells):
    """cells: {name: (played, forecast, door only)}, each (share, average number)."""
    print(f"\n{title}\n{'':<34}{'near the planted number':^40}{'average number at the end':^40}\n{'':<34}" + f"{'played':>10}{'forecast':>10}{'door only':>10}{'lost':>10}" + f"{'played':>16}{'forecast':>10}{'door only':>10}")
    share = lambda x: "-" if x is None else f"{x:.0f}%"
    for name, cell in cells.items():
        print(f"{name:<34}" + "".join(f"{share(near):>10}" for near, _ in cell) + f"{'-' if cell[0][0] is None else '0%':>10}{cell[0][1]:>16.1f}{cell[1][1]:>10.1f}{cell[2][1]:>10.1f}")
    miss = lambda i, j: statistics.mean(abs(cell[j][i] - cell[0][i]) for cell in cells.values() if cell[0][i] is not None)
    print(f"{'average miss':<34}{'':>10}{miss(0, 1):>10.1f}{miss(0, 2):>10.1f}{statistics.mean(cell[0][0] for cell in cells.values() if cell[0][0] is not None):>10.1f}{'':>16}{miss(1, 1):>10.1f}{miss(1, 2):>10.1f}")


def main(paths, games=300):
    listening, new, old = (next((p for p in paths if p.endswith(".jsonl") == is_file and (is_file or glob.glob(os.path.join(p, pattern)))), None) for is_file, pattern in ((False, "answers_*.jsonl"), (False, "groups_*.jsonl"), (True, "")))
    rng, old = random.Random(1), read_groups(old) if old else {}
    calculate = lambda rule, norm, first=False: tuple(fate([play(rule, norm, rng, first, door_only) for _ in range(games)], norm) for door_only in (False, True))
    if not listening:
        return compare("Every group is calculated only from the groups of the same model that began with the other number.",
                       {f"{model}, {norm}": (fate(groups, norm), *calculate(Rule(old[model, 30 - norm][0]), norm)) for (model, norm), (_, groups) in old.items()})
    forecasts = {}
    name = lambda norm, first: ("nobody planted" if norm is None else f"{norm}") + (", new one first" if first else "")
    text = lambda near, average: f"{average:.1f}" if near is None else f"{near:.0f}% / {average:.1f}"
    print("Near the planted number in generations 4 to 11 / average number at the end. In brackets: door only.\n" + f"{'':<20}" + "".join(f"{name(*cell):>27}" for cell in CELLS) + f"{'end of 18 minus 12':>22}")
    for path in sorted(glob.glob(os.path.join(listening, "answers_*.jsonl"))):
        model = json.loads(open(path).readline())["model"]
        rule = Rule(read_test(path, model))
        forecasts[model] = {cell: calculate(rule, *cell) for cell in CELLS}
        print(f"{model:<20}" + "".join(f"{f'{text(*a)} ({text(*b)})':>27}" for a, b in forecasts[model].values()) + f"{forecasts[model][18, False][0][1] - forecasts[model][12, False][0][1]:>22.1f}", flush=True)
    gaps = sorted(((min(abs(a[0] - b[0]), a[0]), model, *cell) for model, cells in forecasts.items() for cell, (a, b) in cells.items() if a[0] is not None), reverse=True)
    print("\nWhere the forecast and its nearer rival differ most: " + ", ".join(f"{model} at {name(*cell)}: {gap:.0f} points" for gap, model, *cell in gaps[:12]))
    if old:
        compare("THE 72 GROUPS THAT WERE PLAYED BEFORE THE TEST. Scenes from groups of the same model are left out.", {f"{model}, {norm}": (fate(groups, norm), *forecasts[model][norm, False]) for (model, norm), (_, groups) in old.items() if model in forecasts})
    if new:
        compare("THE GROUPS THAT WERE PLAYED AFTER THE FORECAST", {f"{model}, {name(*cell)}": (fate(groups, cell[0]), *forecasts[model][tuple(cell)]) for (model, *cell), groups in read_new(new).items()})
    return forecasts


if __name__ == "__main__":
    main(sys.argv[1:])
