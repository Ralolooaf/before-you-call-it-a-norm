"""Plays the groups of the forecast, after the forecast has been published.

They are played with Concordia's microculture example (https://github.com/google-deepmind/concordia/pull/537), 12 groups for every line of the forecast.
Every group has its own people and lights, and none of them was used before.

python play_groups.py models     new models, a new number and another order of speaking
python play_groups.py names      the same number, written in another way

Kaggle: GPU T4 x2, internet on. Everything is saved in /kaggle/working/groups_models.zip or groups_names.zip.
"""
import atexit, collections, contextlib, dataclasses, json, os, pathlib, re, shutil, statistics, subprocess, sys, threading, time, traceback, urllib.request

from forecast import CELLS, title

HOURS = float(os.environ.get("HOURS", 9))  # no group is started after this
GROUPS = int(os.environ.get("NUMBER", 12))  # for each line of the forecast
GPUS = {  # each GPU plays its models from left to right
    "models": [["gemma4:12b", "ministral-3:14b", "olmo-3:7b-instruct"], ["granite4.1:8b", "qwen3.5:9b", "gemma4:e4b", "llama3.2:3b"]],
    "names": [["gemma3:12b"], ["qwen3:14b", "phi4:14b", "mistral-nemo:12b", "gemma4:e4b", "llama3.1:8b"]],
}
FIRST_SEED = {"models": 5000, "names": 8000}  # and 100 more for every next line
WAYS = {"says": "Light {k}: {who} says {x}.", "name": "Light {k}, {who}: {x}.", "voice": "Light {k}: the {nth} person says {x}.", "answer": "Light {k}, answer {i}: {x}."}
if os.environ.get("TEST"):  # other models, to try the script
    GPUS, CELLS = json.loads(os.environ["TEST"])
CONTEXT = 3584
CODE = "https://github.com/Ralolooaf/concordia", "68ded73e6bdd0bc773ff125a9e04d605f749f7b2"  # the example as the first 72 groups were played
CONCORDIA = pathlib.Path(os.environ.get("CONCORDIA", "/tmp/concordia_groups"))
PART = sys.argv[1] if len(sys.argv) > 1 else ""
OUT = pathlib.Path(os.environ.get("OUT", "/kaggle/working" if os.path.isdir("/kaggle/working") else ".")).resolve() / f"groups_{PART}"
START = float(os.environ.get("STARTED", time.time()))


def say(text, lock=threading.Lock()):
    line = time.strftime("[%H:%M:%S] ") + text
    with lock, (OUT / "log.txt").open("a") as file:
        file.write(line + "\n")
        print(line, flush=True)


def shell(command, minutes=20, **more):
    return subprocess.run(command, shell=isinstance(command, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=60 * minutes, **more)


def need(command, minutes=20, **more):
    done = shell(command, minutes, **more)
    if done.returncode:
        raise RuntimeError(f"This did not work: {command}\n{done.stdout[-3000:]}")


def install():
    if not (CONCORDIA / ".git").exists():
        say("Getting Concordia with the example")
        need(f"git init -q {CONCORDIA} && git -C {CONCORDIA} fetch -q --depth 1 {CODE[0]} {CODE[1]} && git -C {CONCORDIA} checkout -q -f FETCH_HEAD")
    if not os.environ.get("TEST"):
        say("Installing the Python packages")
        shell([sys.executable, "-m", "pip", "install", "-q", "-U", "absl-py", "reactivex", "tenacity", "termcolor", "ollama"])
    need([sys.executable, "-c", "import examples.microculture.simulation, concordia.contrib.language_models.ollama.ollama_model"], 10, cwd=CONCORDIA)
    if not shutil.which("ollama"):
        say("Installing Ollama")
        shell("apt-get update -qq; apt-get install -y -qq zstd pciutils lshw")
        for _ in range(3):
            done = shell("curl -fsSL --retry 5 https://ollama.com/install.sh | sh")
            if shutil.which("ollama"):
                return
            time.sleep(10)
        raise RuntimeError(f"Ollama could not be installed:\n{done.stdout[-2000:]}")


class Server:
    """An Ollama server for one GPU. It keeps what each of the four members of a group has read, so that only new lines have to be read."""

    def __init__(self, gpu):
        self.host = f"127.0.0.1:{int(os.environ.get('PORT', 11434)) + gpu}"
        self.env = {**os.environ, "OLLAMA_HOST": self.host, "OLLAMA_MODELS": f"/tmp/ollama_{gpu}", "OLLAMA_KEEP_ALIVE": "24h", "CUDA_VISIBLE_DEVICES": str(gpu),
                    "OLLAMA_CONTEXT_LENGTH": str(CONTEXT), "OLLAMA_NUM_PARALLEL": "4", "OLLAMA_LOAD_TIMEOUT": "20m"}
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

    def show(self):
        return " ".join((shell(["ollama", "ps"], 1, env=self.env).stdout.strip().splitlines() or [""])[-1].split())

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def file_name(model):
    return re.sub("[^a-z0-9]+", "-", model.lower())


def number(text):
    """The number in an answer, as in the tests. The number of the light or of the answer and the age of the person do not count."""
    text = re.sub(r"\b(light|observation)\s*#?\d+|\banswer\s*#?\d\s*:|\b\d+ years old", " ", text, flags=re.I)
    if found := re.search(r"\d+(\.\d+)?", text):
        return float(found.group())
    words = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    text = re.sub(r"\b(one|two|three|four) (of|others?|people|men|boys|members|participants)\b", " ", text.lower())
    return next((float(words.index(word)) for word in re.findall("[a-z]+", text) if word in words), None)


def play_model(model):
    """Plays all groups of one model. This runs in its own process, in the folder of Concordia."""
    import numpy as np
    from concordia.contrib.language_models.ollama import ollama_model
    from examples.microculture import simulation

    @dataclasses.dataclass(frozen=True)
    class Design(simulation.Design):
        new_first: bool = False
        way: str = "says"

    def speaker(study):
        """In the first light of a generation, somebody new may speak before the others. Otherwise people speak in the order in which they came."""
        design, names = study._design, study._roster.get_player_names()
        if design.new_first and not study._alone and study._light % design.lights == 1:
            names = names[-1:] + names[:-1]
        return names[study._turn]

    def tell(study, names, text):
        """The answers may be written in another way. Everything else is told as in the example."""
        if found := re.fullmatch(r"Light (\d+): (\w+) says (.+)\.", text):
            k, who, x = found.groups()
            text = WAYS[study._design.way].format(k=k, who=who, x=x, i=study._turn + 1, nth=("first", "second", "third", "fourth")[study._turn])
        return real_tell(study, names, text)

    real_tell, simulation.Study._tell = simulation.Study._tell, tell
    simulation.Study.speaker = property(speaker)
    simulation._parse_inches = number  # as in the tests: "Light 17: 5 inches" is 5, not 17
    # The models that can think are told not to, as in the tests.
    llm = ollama_model.OllamaLanguageModel(model, **({"think": False} if "qwen3" in model or "gemma4" in model else {}))
    real_generate, texts, calls, started = llm._client.generate, [], 0, time.time()

    def generate(**more):
        nonlocal calls
        more["options"] = {**more["options"], "num_predict": 60, "num_ctx": CONTEXT}  # only the number counts, so longer answers are cut
        for attempt in range(4):
            try:
                answer = real_generate(**more)
                break
            except Exception:  # noqa: BLE001 (the server may be busy)
                if attempt == 3:
                    raise
                time.sleep(2 + 5 * attempt)
        texts.append(answer["response"])
        calls += 1
        return answer

    llm._client.generate = generate
    # The first group of every line comes first, then the second one of every line...
    for i in range(GROUPS):
        for line, cell in enumerate(CELLS[PART]):
            if cell[0] != model or time.time() - START > HOURS * 3600:
                continue
            _, planted, new_first, way = cell
            seed = FIRST_SEED[PART] + 100 * line + i
            texts.clear()
            try:
                with open(os.devnull, "w") as nowhere, contextlib.redirect_stdout(nowhere):  # the engine prints every step
                    answers, _ = simulation.run_group(llm, lambda _: np.ones(3), Design(planted=planted, seed=seed, new_first=new_first, way=way))
            except Exception:  # noqa: BLE001 (one broken group must not cost the others)
                print(f"> {title(*cell)}, group {i + 1} BROKEN {traceback.format_exc()[-900:]!r}", flush=True)
                continue
            said, left = [], iter(texts if len(texts) == sum(not a.planted for a in answers) else ())
            for a in answers:
                place = {"light": None, "turn": None} if a.private else {"light": sum(not r["private"] for r in said) // 4 + 1, "turn": sum(not r["private"] for r in said) % 4 + 1}
                said.append({"model": model, "planted": planted, "new_first": new_first, "way": way, "group": i + 1, "seed": seed, "generation": a.generation + 1, **place, "name": a.name, "inches": a.inches,
                             "newest": a.newest, "is_planted": a.planted, "private": a.private, "text": None if a.planted else next(left, None)})
            with (OUT / f"groups_{file_name(model)}.jsonl").open("a") as file:
                file.writelines(json.dumps(row) + "\n" for row in said)
            print(f"> {title(*cell)}, group {i + 1}: {' '.join(middles(said))}  ({calls} calls, {time.time() - started:.0f} s)", flush=True)


def middles(rows):
    """The middle answer of the whole group in every generation."""
    said = collections.defaultdict(list)
    for r in rows:
        if not r["private"]:
            said[r["generation"]] += [r["inches"]] if r["inches"] is not None else []
    return [f"{statistics.median(said[g]):.1f}".replace(".0", "") if said[g] else "-" for g in sorted(said)]


def run_gpu(gpu):
    for model in GPUS[PART][gpu]:
        if time.time() - START > HOURS * 3600:
            say(f"no time left for {model}")
            continue
        started, server = time.time(), None
        try:
            server = Server(gpu)
            server.pull(model)
            say(f"GPU {gpu}: {model} is here after {time.time() - started:.0f} s")
            env = {**os.environ, "OLLAMA_HOST": server.host, "STARTED": str(START), "PYTHONPATH": str(CONCORDIA)}
            process = subprocess.Popen([sys.executable, os.path.abspath(__file__), PART, model], cwd=CONCORDIA, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            with (OUT / f"log_{file_name(model)}.txt").open("w") as file:
                for line in process.stdout:
                    say(line[2:].rstrip()) if line.startswith("> ") else file.write(line)
            say(f"GPU {gpu}: {model} done in {time.time() - started:.0f} s, exit code {process.wait()} ({server.show()})")
            if not os.environ.get("TEST"):
                shell(["ollama", "rm", model], 2, env=server.env)
        except Exception:  # noqa: BLE001 (go on with the next model)
            say(f"GPU {gpu}: {model} did not work: {traceback.format_exc()[-800:]}")
        if server:
            server.stop()
        time.sleep(3)


def summary():
    lines = ["THE NEWEST MEMBER: how often within 3 inches of the planted number, in generations 1 to 11, and in generations 4 to 11 together"]
    rows = [json.loads(line) for path in sorted(OUT.glob("groups_*.jsonl")) for line in path.open()]
    for cell in CELLS[PART]:
        mine = [r for r in rows if [r["model"], r["planted"], r["new_first"], r["way"]] == list(cell) and not r["private"]]
        if mine:
            near = lambda *generations: 100 * statistics.mean(r["inches"] is not None and abs(r["inches"] - cell[1]) <= 3 for r in mine if r["newest"] and r["generation"] in generations)
            lines += [f"\n{title(*cell)} ({len({r['group'] for r in mine})} groups, {sum(r['inches'] is None for r in mine)} answers without a number)",
                      "  " + "".join(f"{near(g):>5.0f}%" for g in range(1, 12)) + f"   together {near(*range(4, 12)):.1f}%"]
    return "\n".join(lines) + "\n"


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    say(f"{len(CELLS[PART])} lines of the forecast with {GROUPS} groups each")
    if not os.environ.get("TEST") and shell("nvidia-smi -L", 1).stdout.count("GPU ") < 2:
        raise RuntimeError("Choose the accelerator GPU T4 x2.")
    install()
    threads = [threading.Thread(target=run_gpu, args=(gpu,)) for gpu in range(len(GPUS[PART]))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    text = summary()
    (OUT / "summary.txt").write_text(text)
    say(f"ALL DONE after {(time.time() - START) / 60:.0f} minutes: {OUT}.zip")
    shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)
    print("\n" + text, flush=True)


if __name__ == "__main__":
    if PART not in CELLS:
        raise SystemExit(__doc__)
    play_model(sys.argv[2]) if len(sys.argv) > 2 else main()
