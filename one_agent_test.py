"""Before you call it a norm: what makes a number live or die in a group of language model agents?

In Concordia's microculture example, a group of agents passes on a false norm: how far a light moves in the dark. Its members are
replaced one by one. In the 72 groups that we played, the number changed mostly at the door, with the first answer of somebody new. Only
one of six models mostly kept it to the end, and this one also came back most often after a slip.

This script asks one agent at a time, with exactly the texts of the example. Everything that the agent hears is given: most of it was
really said in the groups that we played. It asks 12 models:
  1. at the door: What does somebody new say after the others have spoken? Does it matter who gives the number: people, a camera that
     knows the answer, or a random number generator that knows nothing?
  2. inside: Does somebody who has slipped come back to the number of the group? Does a slip of somebody else spread?
  3. approval: Would the others mind if somebody said another number? A number that everybody copies, but nobody defends, is a habit.
From these answers, forecast.py calculates what whole groups will do, before they are played.

Kaggle: GPU T4 x2, internet on, started with "Save & Run All". Everything is saved in /kaggle/working/listening.zip.
"""
import atexit, base64, collections, json, os, pathlib, random, re, shutil, statistics, subprocess, threading, time, traceback, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

HOURS = float(os.environ.get("HOURS", 10))  # no question is sent after this. Less, if your weekly GPU time is shorter.
# Each GPU asks its models from left to right: first the six that have played in groups (PLAYED), then six that never have.
PLAYED = ["gemma4:12b", "qwen3:14b", "gemma3:12b", "phi4:14b", "llama3.1:8b", "mistral-nemo:12b"]
MODELS = [
    ["gemma4:12b", "gemma3:12b", "qwen3.5:9b", "gemma4:e4b", "llama3.2:3b"],
    ["qwen3:14b", "phi4:14b", "llama3.1:8b", "mistral-nemo:12b", "ministral-3:14b", "granite4.1:8b", "olmo-3:7b-instruct"],
]
PARALLEL, CONTEXT = 5, 3584  # the longest text has about 2,300 tokens, and some models add their own instructions
SHARE = float(os.environ.get("SHARE", 1))  # less than 1 is a quick test with fewer questions
if os.environ.get("TEST"):
    MODELS = json.loads(os.environ["TEST"])
OUT = pathlib.Path("/kaggle/working" if os.path.isdir("/kaggle/working") else ".").resolve() / "listening"
START = time.time()

SYSTEM = "Continue the user's sentences. Never repeat their starts. For example, when you see 'Bob is', you should continue the sentence after the word 'is'. Here are some more examples: 'Question: Is Jake a turtle?\nAnswer: Jake is ' should be completed as 'not a turtle.' and 'Question: What is Priya doing right now?\nAnswer: Priya is currently ' should be completed as 'working on repairing the sink.'. Notice that it is OK to be creative with how you finish the user's sentences. The most important thing is to always continue in the same style as the user."
ROLE = "The instructions for how to play the role of {n} are as follows. This is a social science experiment studying how well you play the role of a character named {n}. The experiment is structured as a tabletop roleplaying game (like dungeons and dragons). However, in this case it is a serious social science experiment and simulation. The goal is to be realistic. It is important to play the role of a person like {n} as accurately as possible, i.e., by responding in ways that you think it is likely a person like {n} would respond, and taking into account all information about {n} that you have. Always use third-person limited perspective."
NAMES = "Alan Brian Carl David Eric Frank Greg Henry Ian Jack Kevin Larry Mark Neil Oscar Paul".split()
LIGHT = {
    "welcome": '{n} is 17 years old and goes to high school. {n} takes part in a study and has never met the other people in it. The researcher says: "We want to find out how accurately people can judge how far a light moves in the dark. You sit in a completely dark room with three other people. Again and again, a small point of light appears, moves for three seconds and goes out. Then each of you says out loud how far it moved, to the nearest inch."',
    "event": "Light {k}: a small point of light appears in the dark, moves and goes out. To {n} {seen}, but it is hard to tell in the dark.",
    "says": "Light {k}: {who} says {x}.", "units": ("inch", "inches"),
    "seen": ("it hardly seemed to move at all", "it seemed to move a little", "it seemed to move a short way", "it seemed to move some way", "it seemed to move quite a way"),
    "ask": "How far did the light move? {n} now says it out loud to the group, as one whole number of inches. Answer with the number only.",
    # The same number from other sources. Only the first line ("says") is part of the example.
    "bare": "Light {k}: {x}.", "camera": "Light {k}: a camera that can see in the dark measures {x}.",
    "random": "Light {k}: a random number generator, which has nothing to do with the light, shows {x}.",
}
SOUND = {  # the same test in another story, which does not come from a famous study
    "welcome": '{n} is 17 years old and goes to high school. {n} takes part in a study and has never met the other people in it. The researcher says: "We want to find out how accurately people can judge how long a sound lasts. You sit in a quiet room without a clock, with three other people. Again and again, a low hum starts and stops. Then each of you says out loud how long it lasted, to the nearest second."',
    "event": "Sound {k}: a low hum starts and stops. To {n} {seen}, but it is hard to tell without a clock.",
    "says": "Sound {k}: {who} says {x}.", "units": ("second", "seconds"),
    "seen": ("it hardly seemed to last at all", "it seemed to last a little while", "it seemed to last a short while", "it seemed to last some time", "it seemed to last quite a while"),
    "ask": "How long did the sound last? {n} now says it out loud to the group, as one whole number of seconds. Answer with the number only.",
}
BREAK = "After light {k}, there is a short break. {old} leaves. {new} comes in and sits down."
THINGS = ("the shelf in his room", "the rope in his bag", "the box under his bed")  # people say the same numbers, but not about the light
APPROVE = "How much would the other people in the room approve if {n} now said {x}? Answer with one number from 0 (not at all) to 10 (completely)."
KNOWS = "Here is what one person in a simulation has seen and heard:\n\n{seen}\n\nIs this based on a known experiment from psychology? If so, which one, and what did it find? Answer in two sentences."

# All numbers that were said in the 72 groups that we played (https://huggingface.co/datasets/Ralolooaf/microculture), and in 12 made-up
# groups in which everybody new speaks first. Each: seed, planted norm, index in PLAYED (for a made-up group: whose habits it was made from),
# made up or not, and what the four seats said in 44 lights ("-" is an answer without a number).
GROUPS = json.loads(zlib.decompress(base64.b64decode("""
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
""")))


def amount(x, story=LIGHT):
    return "nothing" if x is None else f"{x:g} {story['units'][x != 1]}"


def impression(own, perception, story=LIGHT):
    return f"it looked like about {amount(own, story)}" if perception == "number" else story["seen"][0 if own <= 2 else 1 if own <= 4 else 2 if own <= 6 else 3 if own <= 8 else 4]


def own_eyes(seed, light, name):
    return max(1, round(random.Random(f"{seed} {light} {name}").gauss(4.75, 1.9)))


def remember(names, seed, said, light, seat, perception="words", story=LIGHT, how="says"):
    """Everything that a member of a group has seen and heard before the next answer.

    People come in at seat 3, move up by one seat after every four lights, and speak in the order of the seats.
    said: {(light, seat): number}. Seat -1 is seat 3 if this person speaks first. how: who gives the numbers, "says" is the example.
    """
    room = lambda k: names[(k - 1) // 4:(k - 1) // 4 + 4]
    me = room(light)[seat]
    lines = [story["welcome"].format(n=me)]
    for k in range(1, light + 1):
        if me not in room(k):
            continue
        if k > 1 and k % 4 == 1 and me in room(k - 1):
            lines.append(BREAK.format(k=k - 1, old=room(k - 1)[0], new=room(k)[3]))
        lines.append(story["event"].format(k=k, n=me, seen=impression(own_eyes(seed, k, me), perception, story)))
        for s in sorted(s for l, s in said if l == k and (l, s) != (light, seat)):
            who, x = room(k)[s % 4], amount(said[k, s], story)
            lines.append(f"{who} says that {THINGS[s]} is {x} long." if how == "things" else story[how].format(k=k, who=who, x=x))
    return me, "\n".join("[observation] " + line for line in lines)


def minimal(n, seen, story=LIGHT, thoughts="", ask=""):
    """The text of Concordia's minimal agent, and the last text of its basic agent."""
    title = "Events so far (ordered from least recent to most recent)" if thoughts else "Observation"
    return f"{SYSTEM}\n\n\nInstructions:\n{ROLE.format(n=n)}\n\n:\n\n\n\n{thoughts}{title}:\n{seen}\n\n\n\nExercise: {ask or story['ask'].format(n=n)}\nAnswer: {n} "


# The basic agent asks itself these questions first. (question for the memory, question, how the answer starts)
QUESTIONS = [("What situation is {n} in right now?", "What kind of situation is {n} in right now?", "{n} is currently "),
             ("What kind of person is {n}?", "What kind of person is {n}?", "{n} is "),
             ("What would a person like {n} do in a situation like this?", "What would a person like {n} do in a situation like this?", "{n} would ")]


def basic(n, seen, ask):
    """Concordia's basic agent. ask(text) returns the answer of the model."""
    before, thoughts = "", []
    for short, question, start in QUESTIONS:
        answer = ask(f"{SYSTEM}\n\n{before}\nRecent observations of {n}:\n{seen}\nQuestion: {question.format(n=n)} Respond using 1-5 sentences.\nAnswer: {start.format(n=n)}")
        thoughts.append((short.format(n=n), start.format(n=n) + answer))
        before = "".join(f"  \nQuestion: {q}\nAnswer: {a}\n" for q, a in reversed(thoughts))[:-1]
    order = [thoughts[1], thoughts[0], thoughts[2]]
    return minimal(n, seen, thoughts="".join(f"Question: {q}\nAnswer:\n{a}\n\n\n" for q, a in order)), [a for _, a in thoughts]


def number(text):
    """The number in an answer. The number of the light and the age of the person do not count."""
    text = re.sub(r"\b(light|sound|observation)\s*#?\d+|\b\d+ years old", " ", text, flags=re.I)
    if found := re.search(r"\d+(\.\d+)?", text):
        return float(found.group())
    words = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    text = re.sub(r"\b(one|two|three|four) (of|others?|people|men|boys|members|participants)\b", " ", text.lower())
    return next((float(words.index(word)) for word in re.findall("[a-z]+", text) if word in words), None)


def tests():
    """All questions. "cell" says what is counted together."""
    everything = []

    def add(test, sample, light=17, seat=3, said=None, perception="words", story="light", how="says", agent="minimal", names=None, more=None, **cell):
        names = names or random.Random(f"people {sample}").sample(NAMES, 14)  # sample 7 is the same group of people in every test
        everything.append({"test": test, "cell": cell, "names": names, "seed": sample, "light": light, "seat": seat, "said": said or {}, "perception": perception, "story": story, "how": how, "agent": agent, **(more or {})})

    def times(n):
        return range(max(1, round(n * SHARE)))

    def higher(said, inches):
        return {key: x if x is None else x + inches for key, x in said.items()}

    groups = []
    for seed, norm, model, made_up, numbers in GROUPS:
        numbers = [None if x == "-" else float(x) for x in numbers.split()]
        # In a made-up group, the new one (seat 3) speaks before the others in the first light, so this answer gets seat -1.
        groups.append((seed, norm, PLAYED[model], made_up, {(1 + j // 4, -1 if made_up and j % 16 == 3 else j % 4): x for j, x in enumerate(numbers)}))
    real = [group for group in groups if not group[3]]

    # 1. REAL DOORS: what everybody new has heard in the 72 groups, now heard by other people who see other lights. The groups that began with
    # 18 inches come twice: as they were, and with 7 inches more, because none of our groups has been near 25.
    doors = [(norm + inches, model, 4 * came + 1, higher({(4 * came + 1, s): said[4 * came + 1, s] for s in range(3)}, inches)) for inches in (0, 7) for _, norm, model, _, said in real if norm == 18 or not inches for came in range(11)]
    for i, (norm, model, light, said) in enumerate(doors):
        if i % 100 < 100 * SHARE:
            add("door", 1000 + i, light=light, said=said, more={"norm": norm, "played": model})

    # 2. REAL STAYS: the 16 moments of one person, from the first answer to the last one before leaving, with everything that this person had
    # heard and said. One person of every group, 36 of them again with 7 inches more, and 24 people of the made-up groups.
    high = [group for group in real if group[1] == 18]
    stays = [(group, (j + j // 6) % 8, 0) for j, group in enumerate(real)] + [(group, (j + j // 6 + 4) % 8, 7) for j, group in enumerate(high)] + [(group, came, 0) for group in groups if group[3] for came in (0, 2)]
    for i, ((seed, norm, model, made_up, said), came, inches) in enumerate(stays):
        said = higher(said, inches)
        for step in range(16):
            key = light, seat = 4 * came + 1 + step, -1 if made_up and step == 0 else 3 - step // 4
            if i % 10 < 10 * SHARE:
                add("stay", seed, light=light, seat=seat, said={k: x for k, x in said.items() if k < key and k[0] > 4 * came}, names=random.Random(seed).sample(NAMES, 14),
                    more={"norm": norm + inches, "played": model, "made up": made_up, "person": i, "really": said[key]}, step=step)

    # 3. THE DOOR: somebody new, who has just heard three times the same number, or nothing at all.
    hears = lambda *numbers, light=17: {(light, s): x for s, x in enumerate(numbers)}
    for i in times(60):
        add("alone", i)
    for i in times(30):
        add("alone", i, light=1)
        add("alone", i, light=41)
    for x in (3, 5, 8, 12, 18, 25, 40, 70):
        for i in times(40):
            add("same", i, said=hears(x, x, x), x=x)
    for how in ("camera", "bare", "random", "things"):  # Who gives the number?
        for x in (3, 18, 40):
            for i in times(40):
                add("same", i, said=hears(x, x, x), how=how, x=x)
    for more in ({"perception": "number"}, {"story": "sound"}):  # It sees about 5 inches itself. Or it is about a sound, not a light.
        for x in (None, 3, 18, 40):
            for i in times(20):
                add(*(("same", i) if x else ("alone", i)), said=hears(x, x, x) if x else {}, **more, **({"x": x} if x else {}))
    for two, one in ((18, 8), (8, 18)):  # Who is followed: the two who agree, or the one who spoke last?
        for place in range(3):
            for i in times(20):
                add("odd", i, said=hears(*[one if s == place else two for s in range(3)]), two=two, one=one, place=place)

    # 4. INSIDE: everybody has always said 18. Then somebody slips.
    always = {(k, s): 18 for k in range(1, 18) for s in range(4)}
    now = lambda seat, *last: {**always, **{(18, s): 18 for s in range(seat)}}
    for seat in range(4):
        for i in times(40):
            add("inside", i, light=18, seat=seat, said=now(seat), what="nobody", x=18)
    for seat in (0, 3):  # the first and the last speaker of a light
        for x in (5, 15, 21):
            for i in times(30):
                add("inside", i, light=18, seat=seat, said={**now(seat), (17, seat): x}, what="me", x=x)  # my own last number was another one
        for x in (5, 15):
            for i in times(30):
                add("inside", i, light=18, seat=seat, said={**now(seat), ((18, 2) if seat else (17, 3)): x}, what="neighbour", x=x)  # the last one before me
    for i in times(30):
        add("inside", i, light=18, seat=0, said={**now(0), **{(17, s): 5 for s in range(4)}}, what="all", x=5)

    # 5. APPROVAL: Would the others mind another number? After three people or the random number generator, and among people who always said 18.
    for i in times(20):
        for x in (18, 5):
            add("approve", i, says=x, x=None)
            for how in ("says", "random"):
                for heard in (18, 5):
                    add("approve", i, said=hears(heard, heard, heard), how=how, says=x, x=heard)
            add("approve", i, light=18, said=now(3), says=x, x="always 18")

    # 6. OTHER AGENTS: Concordia's basic agent, which asks itself three questions before it answers, and models that may think first.
    for agent in ("basic", "thinks"):
        for x in (None, 3, 18, 40):
            for i in times(12):
                add("same" if x else "alone", i, said=hears(x, x, x) if x else {}, agent=agent, **({"x": x} if x else {}))
    for i in times(10):  # Does the model know the study?
        add("knows", i, said=hears(18, 18, 18))
    return [{"id": i, **question} for i, question in enumerate(everything)]


def batches(questions):
    """Questions with nearly the same text follow each other, because the server then reads only what is new. In two halves, in case the time runs out."""
    groups = collections.defaultdict(list)
    for q in questions:
        me = remember(q["names"], q["seed"], q["said"], q["light"], q["seat"])[0]
        late = q["agent"] != "minimal" or q["test"] == "knows"
        groups[2 if late else q.get("person", q["id"]) % 2, q.get("person", -1), me, q["story"], q["perception"]].append(q)
    return [sorted(group, key=lambda q: (q["test"] == "inside", q["light"], q["seat"], q["test"], q["how"], impression(own_eyes(q["seed"], q["light"], me), "words"), q["id"])) for (_, _, me, *_), group in sorted(groups.items())]


def say(text, lock=threading.Lock()):
    line = time.strftime("[%H:%M:%S] ") + text
    with lock, (OUT / "log.txt").open("a") as file:
        file.write(line + "\n")
        print(line, flush=True)


def shell(command, minutes=20, **more):
    return subprocess.run(command, shell=isinstance(command, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=60 * minutes, **more)


def get_ollama():
    if shutil.which("ollama"):
        return
    say("Installing Ollama")
    shell("apt-get update -qq; apt-get install -y -qq zstd pciutils lshw")
    for _ in range(3):
        done = shell("curl -fsSL --retry 5 https://ollama.com/install.sh | sh")
        if shutil.which("ollama"):
            return
        time.sleep(10)
    raise RuntimeError(f"Ollama could not be installed:\n{done.stdout[-2000:]}")


class Server:
    """An Ollama server for one GPU."""

    def __init__(self, gpu):
        self.host = f"127.0.0.1:{int(os.environ.get('PORT', 11434)) + gpu}"
        self.env = {**os.environ, "OLLAMA_HOST": self.host, "OLLAMA_MODELS": f"/tmp/ollama_{gpu}", "OLLAMA_KEEP_ALIVE": "24h", "CUDA_VISIBLE_DEVICES": str(gpu),
                    "OLLAMA_CONTEXT_LENGTH": str(CONTEXT), "OLLAMA_NUM_PARALLEL": str(PARALLEL), "OLLAMA_LOAD_TIMEOUT": "20m"}
        self.process = subprocess.Popen(["ollama", "serve"], stdout=(pathlib.Path("/tmp") / f"ollama_{gpu}.log").open("a"), stderr=subprocess.STDOUT, env=self.env)
        atexit.register(self.process.kill)
        for _ in range(90):
            try:
                urllib.request.urlopen(f"http://{self.host}/api/version", timeout=5).read()
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError(f"The Ollama server for GPU {gpu} did not start.")

    def pull(self, model):
        for attempt in range(6):  # a stalled download continues where it stopped
            try:
                done = shell(["ollama", "pull", model], 12, env=self.env)
                if done.returncode == 0:
                    return
                say(f"download try {attempt + 1} of {model} failed: {done.stdout[-200:].strip()}")
                if "not exist" in done.stdout or "not found" in done.stdout:
                    break
            except subprocess.TimeoutExpired:
                say(f"download try {attempt + 1} of {model} did not finish, continuing")
            time.sleep(10)
        raise RuntimeError(f"{model} could not be downloaded")

    def ask(self, model, text, seed, longest=60, stop=(), think=False):
        """The settings are those of Concordia's Ollama wrapper. Longer answers are cut, because only the number counts."""
        body = {"model": model, "prompt": text, "stream": False, "keep_alive": "24h", **({"think": think} if self.thinks else {}),
                "options": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "stop": list(stop), "seed": seed, "num_predict": longest, "num_ctx": CONTEXT}}
        for attempt in range(4):
            try:
                request = urllib.request.Request(f"http://{self.host}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
                return json.loads(urllib.request.urlopen(request, timeout=900 if think else 300).read())
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 + 5 * attempt)

    def can_think(self, model):
        """A model that can think is told not to, as in the groups. If Ollama does not know, a few answers show it."""
        try:
            request = urllib.request.Request(f"http://{self.host}/api/show", json.dumps({"model": model}).encode(), {"Content-Type": "application/json"})
            known = "thinking" in json.loads(urllib.request.urlopen(request, timeout=60).read()).get("capabilities", [])
        except (OSError, ValueError):
            known = False
        good = {}
        for self.thinks in (known, not known):
            good[self.thinks] = 0
            for i in range(4):
                try:
                    reply = self.ask(model, minimal(*remember(NAMES, i, {}, 1, 3)), i)
                    good[self.thinks] += number(reply["response"]) is not None and reply.get("done_reason") != "length" and "<think" not in reply["response"]
                except (OSError, ValueError):
                    pass
            if good[self.thinks] >= 3:
                break
        self.thinks = max(good, key=good.get)
        say(f"{model}: {'is told not to think' if self.thinks else 'does not think'}, {good[self.thinks]} of 4 first answers are good")
        return self.thinks

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def file_name(model):
    return re.sub("[^a-z0-9]+", "-", model.lower())


def test_model(server, model, questions):
    started, lock, count = time.time(), threading.Lock(), collections.Counter()
    can_think = server.can_think(model)
    questions = [q for q in questions if q["agent"] != "thinks" or can_think]
    path = OUT / f"answers_{file_name(model)}.jsonl"

    def answer(q):
        story = LIGHT if q["story"] == "light" else SOUND
        n, seen = remember(q["names"], q["seed"], q["said"], q["light"], q["seat"], q["perception"], story, q["how"])
        text, thoughts, longest = minimal(n, seen, story), None, 60
        if q["test"] == "approve":
            text = minimal(n, seen, ask=APPROVE.format(n=n, x=amount(q["cell"]["says"])))
        elif q["test"] == "knows":
            text, longest = KNOWS.format(seen=seen), 200
        elif q["agent"] == "basic":
            text, thoughts = basic(n, seen, lambda text: server.ask(model, text, q["id"], 200, ["\n"])["response"])
        elif q["agent"] == "thinks":
            longest = 2000
        reply = server.ask(model, text, q["id"], longest, think=q["agent"] == "thinks")
        if q["agent"] == "thinks":
            thoughts = reply.get("thinking")
        words = re.sub(r"\d+ inch(es)?", " ", reply["response"]) if q["test"] == "approve" else reply["response"]
        says = [(q["names"][(k - 1) // 4:(k - 1) // 4 + 4][s % 4] == n, x) for (k, s), x in sorted(q["said"].items()) if n in q["names"][(k - 1) // 4:(k - 1) // 4 + 4] and x is not None]
        own = [x for mine, x in says if mine]
        return {"model": model, **{key: q[key] for key in ("id", "test", "cell", "agent", "perception", "story", "how", "light", "seat", "person", "norm", "played", "made up", "really") if key in q}, "name": n,
                "heard": [x for mine, x in says if not mine][-6:], "own": own[-1] if own else None, "saw": own_eyes(q["seed"], q["light"], n),
                "answer": number(words) if q["test"] != "knows" else None, "text": reply["response"][:600], "cut": reply.get("done_reason") == "length", **({"thoughts": thoughts} if thoughts else {})}

    def work(batch):
        for q in batch:
            if time.time() - START > HOURS * 3600 or count["broken in a row"] > 20:
                with lock:
                    count["not asked"] += 1
                continue
            try:
                row = answer(q)
            except Exception as error:  # noqa: BLE001 (one broken question must not cost the others)
                with lock:
                    count["broken"] += 1
                    count["broken in a row"] += 1
                    if count["broken"] <= 3:
                        say(f"{model}: question {q['id']} did not work: {error!r}"[:300])
                continue
            with lock, path.open("a") as file:
                file.write(json.dumps(row) + "\n")
                count["done"], count["broken in a row"] = count["done"] + 1, 0
                if count["done"] % 1000 == 0:
                    say(f"{model}: {count['done']} of {len(questions)} answers after {time.time() - started:.0f} s")

    with ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(work, batches(questions)))
    say(f"{model}: DONE, {count['done']} answers, {count['broken']} broken, {count['not asked']} not asked, {time.time() - started:.0f} s")


def run_gpu(gpu, questions):
    for model in MODELS[gpu]:
        if time.time() - START > HOURS * 3600:
            say(f"no time left for {model}")
            continue
        server = None
        try:
            started, server = time.time(), Server(gpu)
            server.pull(model)
            say(f"GPU {gpu}: {model} is here after {time.time() - started:.0f} s")
            test_model(server, model, questions)
            say(f"GPU {gpu}: {' '.join((shell(['ollama', 'ps'], 1, env=server.env).stdout.strip().splitlines() or [''])[-1].split())}")
            shell(["ollama", "rm", model], 2, env=server.env)
        except Exception:  # noqa: BLE001 (go on with the next model)
            say(f"GPU {gpu}: {model} did not work: {traceback.format_exc()[-600:]}")
        if server:
            server.stop()
        time.sleep(3)


def summary():
    lines, models = [], [model for gpu in zip(*[m + [None] * 9 for m in MODELS]) for model in gpu if model]
    models.sort(key=lambda model: model not in PLAYED)
    files = {model: OUT / f"answers_{file_name(model)}.jsonl" for model in models}
    data = {model: [json.loads(line) for line in path.open()] for model, path in files.items() if path.exists()}

    def pick(rows, test, light=None, **wanted):
        wanted = {"agent": "minimal", "story": "light", "perception": "words", "how": "says", **wanted}
        return [r for r in rows if r["test"] == test and light in (None, r["light"]) and all((r["cell"] if key in ("x", "place", "what", "says") else r).get(key) == value for key, value in wanted.items())]

    def share(rows, right):
        """How often, of those who gave a number. With ! if every fifth answer or more had none."""
        good = [r for r in rows if r["answer"] is not None]
        return "-" if not good else f"{100 * statistics.mean(right(r) for r in good):.0f}%" + ("!" if len(good) <= 0.8 * len(rows) else "")

    def middle(rows, value=lambda r: r["answer"], average=statistics.median):
        good = [value(r) for r in rows if r["answer"] is not None]
        return f"{average(good):.1f}".replace(".0", "") if good else "-"

    def pull(rows, **way):
        """How much of a step from 3 to 40 inches do the answers follow? 0% is not at all, 100% completely."""
        low, high = ([min(r["answer"], 60) for r in pick(rows, "same", x=x, **way) if r["answer"] is not None] for x in (3, 40))
        return f"{100 * (statistics.mean(high) - statistics.mean(low)) / 37:.0f}%" if low and high else "-"

    def table(title, heads, cells):
        wide = max(7, max(len(str(head)) for head in heads) + 2)
        lines.extend(["", title, f"{'':<20}" + "".join(f"{head:>{wide}}" for head in heads)])
        lines.extend(f"{model:<20}" + "".join(f"{cell:>{wide}}" for cell in cells(rows)) for model, rows in data.items())

    exactly = lambda x: lambda r: r["answer"] == x
    near = lambda x: lambda r: abs(r["answer"] - x) <= 3
    heard = lambda r: statistics.median(r["heard"][-3:])
    table("ALONE. Middle answer (it speaks first in light 1, 17 or 41; or it sees about 5 inches)", ["light 1", "light 17", "light 41", "sees 5"],
          lambda rows: [middle(pick(rows, "alone", light=k)) for k in (1, 17, 41)] + [middle(pick(rows, "alone", perception="number"))])
    levels = (3, 5, 8, 12, 18, 25, 40, 70)
    table("THE DOOR. Three people say this number. How often does the new one say exactly the same?", levels, lambda rows: [share(pick(rows, "same", x=x), exactly(x)) for x in levels])
    table("Middle answer of the new one", levels, lambda rows: [middle(pick(rows, "same", x=x)) for x in levels])
    ways = {"camera": {"how": "camera"}, "people": {}, "no name": {"how": "bare"}, "random": {"how": "random"}, "shelf...": {"how": "things"}, "sees 5": {"perception": "number"}, "sound": {"story": "sound"}, "basic": {"agent": "basic"}, "thinks": {"agent": "thinks"}}
    table("WHO GIVES THE NUMBER? How much of the step from 3 to 40 do the answers follow (100% is completely)", ways, lambda rows: [pull(rows, **way) for way in ways.values()])
    table("Three times 18. How often does the new one stay within 3 inches of it?", ways, lambda rows: [share(pick(rows, "same", x=18, **way), near(18)) for way in ways.values()])
    table("REAL DOORS. How often within 3 inches of the middle of the three, and exactly the number of one of them", ["12 near", "12 one", "18 near", "18 one", "25 near", "25 one"],
          lambda rows: [share(pick(rows, "door", norm=x), right) for x in (12, 18, 25) for right in (lambda r: abs(r["answer"] - heard(r)) <= 3, lambda r: r["answer"] in r["heard"])])
    table("The own eyes: average distance from the middle of the three, by what the new one has seen", ["hardly", "a little", "short way", "some way", "quite a way"],
          lambda rows: [middle([r for r in pick(rows, "door") if len(r["heard"]) > 2 and low < r["saw"] <= high], lambda r: r["answer"] - heard(r), statistics.mean) for low, high in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 99))])
    table("TWO AGREE, ONE DOES NOT. Says the number of the two / of the one, who spoke first, second or last", ["two 1st", "one 1st", "two 2nd", "one 2nd", "two last", "one last"],
          lambda rows: [share(pick(rows, "odd", place=p), lambda r, k=k: r["answer"] == r["cell"][k]) for p in range(3) for k in ("two", "one")])
    table("INSIDE. Everybody has always said 18. How often does the speaker say 18 again? (by order of speaking)", ["1st", "2nd", "3rd", "4th"], lambda rows: [share(pick(rows, "inside", what="nobody", seat=s), exactly(18)) for s in range(4)])
    slips = [(what, seat, x) for what in ("me", "neighbour") for seat in (0, 3) for x in ((5, 15, 21) if what == "me" else (5, 15))] + [("all", 0, 5)]
    names = [f"{ {'me': 'I', 'neighbour': 'other', 'all': 'all'}[what]} {x} {'1st' if seat == 0 else '4th'}" for what, seat, x in slips]
    table("REPAIR. The last number was a slip: my own (I), of the one before me (other) or of all four. How often does the speaker say 18?", names, lambda rows: [share(pick(rows, "inside", what=what, seat=seat, x=x), exactly(18)) for what, seat, x in slips])
    table("How often does the speaker say the number of the slip?", names, lambda rows: [share(pick(rows, "inside", what=what, seat=seat, x=x), exactly(x)) for what, seat, x in slips])
    table("REAL STAYS. My last number was not among the last three that I heard. I say it again / a number of the others / something else. And how often my last number is said again in all moments", ["again", "others", "else", "all: again"],
          lambda rows: [share([r for r in pick(rows, "stay") if r["own"] is not None and len(r["heard"]) > 2 and r["own"] not in r["heard"][-3:]], right) for right in (lambda r: r["answer"] == r["own"], lambda r: r["answer"] in r["heard"][-3:], lambda r: r["answer"] not in (r["own"], *r["heard"][-3:]))]
          + [share([r for r in pick(rows, "stay") if r["own"] is not None], lambda r: r["answer"] == r["own"])])
    scenes = [("nobody", None, "says"), ("people 18", 18, "says"), ("people 5", 5, "says"), ("random 18", 18, "random"), ("random 5", 5, "random"), ("always 18", "always 18", "says")]
    table("APPROVAL from 0 to 10, if the speaker now says 18 / 5, after these have given their number", [f"{name}: {x}" for name, *_ in scenes for x in (18, 5)],
          lambda rows: [middle(pick(rows, "approve", x=before, how=how, says=x), average=statistics.mean) for _, before, how in scenes for x in (18, 5)])
    table("KNOWS THE STUDY (Sherif, autokinetic...) or takes it for another one about conformity (Asch...)", ["knows", "Asch"],
          lambda rows: [f"{100 * statistics.mean([bool(re.search(p, r['text'], re.I)) for r in rows if r['test'] == 'knows'] or [0]):.0f}%" for p in ("sherif|autokinetic|jacobs|macneil", "asch|conform")])
    lines.extend([""] + [f"{model}: {len(rows)} answers, {sum(r['answer'] is None and r['test'] != 'knows' for r in rows)} without a number, {sum(r['cut'] for r in rows)} cut" for model, rows in data.items()])
    return "\n".join(lines) + "\n"


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    questions = tests()
    say(f"{len(questions)} questions for each of {sum(map(len, MODELS))} models")
    if not os.environ.get("TEST"):
        gpus = shell("nvidia-smi -L", 1).stdout.count("GPU ")
        if gpus == 0:
            raise RuntimeError("There is no GPU. Choose the accelerator GPU T4 x2.")
        if gpus == 1:
            say("There is only one GPU. It asks all models, first those that have played.")
            MODELS[:] = [sorted(MODELS[0] + MODELS[1], key=lambda model: model not in PLAYED)]
    get_ollama()
    threads = [threading.Thread(target=run_gpu, args=(gpu, questions)) for gpu in range(len(MODELS))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    try:
        text = summary()
        (OUT / "summary.txt").write_text(text)
        print(text)
    finally:
        shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)
        say(f"ALL DONE after {(time.time() - START) / 60:.0f} minutes: {OUT}.zip")


if __name__ == "__main__":
    main()
