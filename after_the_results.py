"""What we looked at after the groups had been played. None of it was forecast, so new groups have to confirm it.

1. Would the end have been different after another start? The end of a group is the middle one of all answers in its last four generations.
2. Does it take a person? The same number, with and without somebody who says it.
3. What does a member say after the first answer: the own last number again, or one of the last three numbers of the others?
4. What if the rule for numbers with a name had been used for all lines of the second part?

python after_the_results.py > after_the_results.txt     also draws results.png (needs NumPy and Matplotlib)
"""
import collections, glob, json, os, random, statistics

import forecast
from forecast import CELLS, HERE, title

FIRST = [(model, 18, False, "says") for model in ("gemma3:12b", "qwen3:14b", "phi4:14b", "mistral-nemo:12b", "llama3.1:8b", "gemma4:e4b")]
near = lambda number, x: x is not None and abs(x - number) <= 3
percent = lambda found: 100 * statistics.mean(found)


def read():
    """All groups in the usual story and with a planted number: {(model, planted number, new one first?, way): [answers of one group, ...]}"""
    groups = collections.defaultdict(list)
    for r in map(json.loads, open(os.path.join(HERE, "data", "first_groups.jsonl"))):
        if not r["private"] and r["agent"] == "minimal" and r["perception"] == "vague" and r["norm_inches"]:
            groups[r["model"], r["norm_inches"], False, "says", r["group"]].append({**r, "is_planted": r["planted"]})
    for path in sorted(glob.glob(os.path.join(HERE, "data", "groups", "groups_*.jsonl"))):
        for r in map(json.loads, open(path)):
            if not r["private"]:
                groups[r["model"], r["planted"], r["new_first"], r["way"], r["group"]].append(r)
    cells = collections.defaultdict(list)
    for (*cell, _), rows in groups.items():
        cells[tuple(cell)].append(rows)
    return cells


def middle(rows, first, last):
    return statistics.median(r["inches"] for r in rows if first <= r["generation"] <= last and r["inches"] is not None)


def chance(a, b, rng, times=20000):
    """How often are two groups of numbers at least as far apart if they are shuffled?"""
    gap, both, found = abs(statistics.mean(a) - statistics.mean(b)), a + b, 0
    for _ in range(times):
        rng.shuffle(both)
        found += abs(statistics.mean(both[:len(a)]) - statistics.mean(both[len(a):])) >= gap - 1e-9
    p = (found + 1) / (times + 1)
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def another_start(cells):
    rng = random.Random(7)
    print("1. WOULD THE END HAVE BEEN DIFFERENT AFTER ANOTHER START? (every line: the same model from two planted numbers)")
    print(f"{'':<20}{'planted':>12}{'near it, gen. 4 to 11':>24}{'average end':>16}{'the ends are apart':>21}{'of the starts*':>21}{'chance':>9}")
    for model in sorted({cell[0] for cell in cells}):
        starts = sorted(cell[1] for cell in cells if cell[0] == model and cell[2:] == (False, "says"))
        for a, b in zip(starts, starts[1:]):
            low, high = ([middle(rows, 8, 11) for rows in cells[model, x, False, "says"]] for x in (a, b))
            shares = [percent([near(x, r["inches"]) for rows in cells[model, x, False, "says"] for r in rows if r["newest"] and r["generation"] >= 4]) for x in (a, b)]
            gap = lambda one, two: (statistics.mean(two) - statistics.mean(one))
            again = sorted(gap(rng.choices(low, k=len(low)), rng.choices(high, k=len(high))) for _ in range(4000))
            left = [100 * x / (b - a) for x in (gap(low, high), again[200], again[-201])]
            print(f"{model:<20}{f'{a} and {b}':>12}{f'{shares[0]:.0f}% and {shares[1]:.0f}%':>24}{f'{statistics.mean(low):.1f} and {statistics.mean(high):.1f}':>16}"
                  f"{gap(low, high):>16.1f} of {b - a}{f'{left[0]:.0f}% ({left[1]:.0f} to {left[2]:.0f})':>21}{chance(low, high, rng):>9}")
    print("* How much of the difference between the starts is still there, and the range for nine of ten draws of the groups")
    higher = []
    for model in sorted(cell[0] for cell in cells if cell[1] == 12):  # the first groups had the same people and the same lights after both numbers
        low, high = ({rows[0]["group"].split("_")[-1]: middle(rows, 8, 11) for rows in cells[model, x, False, "says"]} for x in (12, 18))
        higher.append(f"{model} {sum(high[i] > low[i] for i in low)} of {len(low)}")
    print("Two groups with the same people and lights, one after 12 and one after 18 inches. How often did the second one end higher? " + ", ".join(higher))


def a_person(cells):
    asked = [r for path in glob.glob(os.path.join(HERE, "data", "names", "answers_*.jsonl")) for r in map(json.loads, open(path)) if r["test"] == "same" and r["heard"][0] in (18, 40)]
    rng = random.Random(4)
    print('\n2. DOES IT TAKE A PERSON? ("Alan says 18 inches", and "answer 1: 18 inches")')
    print(f"{'':<20}{'one agent, first answer near 18 or 40':>40}{'groups, near 18 in generations 4 to 11':>42}{'chance':>9}")
    for cell in FIRST:
        first = [percent([near(r["heard"][0], r["answer"]) for r in asked if r["model"] == cell[0] and r["how"] == way]) for way in ("says", "answer")]
        with_name, without = ([percent([near(18, r["inches"]) for r in rows if r["newest"] and r["generation"] >= 4]) for rows in cells[cell[:3] + (way,)]] for way in ("says", "answer"))
        print(f"{cell[0]:<20}{f'{first[0]:.0f}% and {first[1]:.0f}%':>40}{f'{statistics.mean(with_name):.0f}% and {statistics.mean(without):.0f}%':>42}{chance(with_name, without, rng):>9}")


def later_answers(cells):
    print("\n3. WHAT DOES A MEMBER SAY AFTER THE FIRST ANSWER?")
    print(f"{'':<46}{'one of the last three':>23}{'the own last number is not one of these three. Said now:':>62}\n{'':<46}{'numbers of the others':>23}{'moments':>11}{'own number':>13}{'one of the three':>19}{'another one':>19}")
    for cell in sorted((cell for cell in cells if cell[1] == 18 and not cell[2]), key=lambda cell: (cell[0], cell[3])):
        found, all_later = [], []
        for rows in cells[cell]:
            heard, own = collections.defaultdict(list), {}
            for r in sorted(rows, key=lambda r: (r["light"], r["turn"])):
                me, x, three = r["name"], r["inches"], heard[r["name"]][-3:]
                if not r["is_planted"] and None not in (x, own.get(me), *three):
                    all_later.append(x in three)
                    if own[me] not in three:
                        found.append("own" if x == own[me] else "others" if x in three else "new")
                own[me] = x
                for other in {q["name"] for q in rows if q["generation"] == r["generation"]} - {me}:
                    heard[other].append(x)
        print(f"{title(*cell):<46}{percent(all_later):>22.0f}%{len(found):>11}" + "".join(f"{percent([x == kind for x in found]):>{width}.0f}%" for kind, width in (("own", 12), ("others", 18), ("new", 18))))


def one_rule(played):
    print("\n4. THE SECOND PART WITH THE RULE OF THE FIRST PART (first answer as in the test, then the same again until leaving)")
    print(f"{'':<46}{'published':>10}{'one rule':>10}{'played':>8}")
    misses = []
    for cell in CELLS["names"]:
        newcomer, rng = forecast.Newcomer(forecast.read_test(cell[0], cell[3])), random.Random(1)
        rule = statistics.mean(forecast.share(forecast.play(newcomer, cell[1], rng), cell[1]) for _ in range(forecast.GAMES))
        published, real = forecast.forecast(cell)[0], forecast.fate(played[cell], cell[1])[0]
        misses.append((abs(published - real), abs(rule - real)))
        print(f"{title(*cell):<46}{published:>9.0f}%{rule:>9.0f}%{real:>7.0f}%")
    print("Average miss: published {:.1f}, one rule {:.1f}".format(*map(statistics.mean, zip(*misses))))


def draw(cells):
    """results.png: the middle answer of every group (thin) and of the middle group (thick), from the first to the last generation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Inter", "Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10.5, "text.color": "#191919"})
    panels = [
        ("Gemma 3 12B: the start still shows at the end", ("gemma3:12b", 12, False, "says"), "starts at 12 inches", ("gemma3:12b", 18, False, "says"), "starts at 18 inches"),
        ("Olmo 3 7B: both starts end in the same place", ("olmo-3:7b-instruct", 18, False, "says"), "starts at 18 inches", ("olmo-3:7b-instruct", 25, False, "says"), "starts at 25 inches"),
        ("Gemma 4 E4B: without a person, the number lives on", ("gemma4:e4b", 18, False, "says"), "Alan says 18 inches", ("gemma4:e4b", 18, False, "answer"), "answer 1: 18 inches"),
        ("Granite 4.1 8B: it dies if everybody new speaks first", ("granite4.1:8b", 18, False, "says"), "usual order", ("granite4.1:8b", 18, True, "says"), "everybody new speaks first"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey=True)
    for ax, (heading, *sides) in zip(axes.flat, panels):
        ax.axvspan(0.6, 3.5, color="#f3f3f3", lw=0)
        ax.text(0.75, 38.6, "planted members\nstill in the room", color="#666666", fontsize=8.5, va="top")
        for planted in sorted({sides[0][1], sides[2][1]}):
            ax.axhline(planted, color="#666666", lw=1.1, dashes=(6, 4), zorder=1)
            ax.text(11.35, planted, f"{planted}", color="#666666", fontsize=9, va="center")
        for color, cell, name in (("#257de0", *sides[:2]), ("#f47230", *sides[2:])):
            lines = [[middle(rows, g, g) for g in range(1, 12)] for rows in cells[cell]]
            for line in lines:
                ax.plot(range(1, 12), line, color=color, lw=0.8, alpha=0.3, zorder=2)
            ax.plot(range(1, 12), [statistics.median(line[g] for line in lines) for g in range(11)], color=color, lw=2.6, solid_capstyle="round", zorder=3, label=name)
        ax.set_title(heading, loc="left", fontsize=11.5, fontweight="bold", pad=26)
        ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=9.5, handlelength=1.6, columnspacing=1.6, borderaxespad=0.1)
        ax.set(xlim=(0.6, 11.2), ylim=(0, 40), xticks=range(1, 12), yticks=range(0, 41, 10))
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors="#666666", labelsize=9.5)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("generation", color="#666666")
    for ax in axes[:, 0]:
        ax.set_ylabel("inches", color="#666666")
    figure.tight_layout(h_pad=2.2, w_pad=2.6)
    figure.savefig(os.path.join(HERE, "results.png"), dpi=170, facecolor="white")


if __name__ == "__main__":
    cells = read()
    draw(cells)
    another_start(cells)
    a_person(cells)
    later_answers(cells)
    one_rule(forecast.read_groups()[1])
