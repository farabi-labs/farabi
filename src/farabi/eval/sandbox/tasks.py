"""Seeded multi-step tasks in five families, each with a checker.

A checker looks only at the sandbox after the run and at the final answer, never at the
transcript. `min_steps` counts model turns on the shortest path that can succeed, final reply
included, assuming the model batches independent calls in one turn and uses run_python as a
shortcut wherever it can; file tasks therefore need at least 2, lookup tasks one turn per hop
plus the reply, because each search depends on the previous one and documents are not files.
"""

import random
import re
from dataclasses import dataclass
from typing import Callable

from farabi.eval.reasoning import _extract_number
from farabi.eval.sandbox.tools import Sandbox

FAMILIES = ("ledger", "lookup", "compute", "program", "fix")
HELDOUT_FROM_SEED = 1000

_ITEMS = ["apples", "bolts", "cables", "dyes", "envelopes", "filters", "gloves", "hinges", "inks", "jars",
          "keys", "lamps", "magnets", "nails", "oils", "pens", "quills", "ropes", "screws", "tapes"]
_PROJECTS = ["Kestrel", "Heron", "Osprey", "Falcon", "Plover", "Wren", "Curlew", "Lapwing", "Merlin", "Siskin"]
_PEOPLE = ["Amira Haddad", "Tomas Ruiz", "Lena Novak", "Kofi Mensah", "Yuki Tanaka", "Ravi Iyer",
           "Ines Moreau", "Omar Farouk", "Sara Lind", "Diego Alves"]
_CITIES = ["Lisbon", "Nairobi", "Oslo", "Lima", "Hanoi", "Dakar", "Quito", "Riga", "Tunis", "Perth"]
_SERVICES = ["auth", "billing", "search", "mailer", "gateway", "reports", "storage", "metrics", "queue", "cache"]


@dataclass
class Task:
    id: str
    prompt: str
    setup: Callable[[Sandbox], None]
    check: Callable[[Sandbox, str], bool]
    min_steps: int


def generate_tasks(seed: int, n: int) -> list[Task]:
    """n tasks, cycling through the families. Seeds 0-999 are dev, 1000 and above held out.

    Task i depends only on (seed, i), so a longer list starts with the shorter one.
    """
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    split = "heldout" if seed >= HELDOUT_FROM_SEED else "dev"
    makers = (_ledger, _lookup, _compute, _program, _fix)
    tasks = []
    for i in range(n):
        family = FAMILIES[i % len(FAMILIES)]
        prompt, setup, check, min_steps = makers[i % len(makers)](random.Random(f"{seed}-{i}"))
        tasks.append(Task(f"{split}-{seed}-{i:03d}-{family}", prompt, setup, check, min_steps))
    return tasks


def _read(sb: Sandbox, path: str) -> str | None:
    try:
        return (sb.root / path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _last_number(text: str | None) -> float | None:
    if text is None:
        return None
    number = _extract_number(text)
    return float(number) if number is not None else None


def _lines(text: str | None) -> list[str] | None:
    return None if text is None else [line.strip() for line in text.strip().splitlines()]


def _ledger(rng: random.Random):
    """Read every file in a folder (and skip a decoy folder), write the summed amount."""
    names = rng.sample(_ITEMS, rng.randint(4, 7))
    files = {f"ledger/{x}.txt": (rng.randint(10, 999), rng.randint(1000, 9999)) for x in names[:-1]}
    decoy = (f"archive/{names[-1]}.txt", rng.randint(10, 999))
    total = sum(amount for amount, _ in files.values())

    def setup(sb: Sandbox) -> None:
        for path, (amount, invoice) in files.items():
            item = path.split("/")[1][:-4]
            (sb.root / "ledger").mkdir(exist_ok=True)
            (sb.root / path).write_text(f"item: {item}\ninvoice: {invoice}\namount: {amount}\n")
        (sb.root / "archive").mkdir(exist_ok=True)
        (sb.root / decoy[0]).write_text(f"item: old stock\namount: {decoy[1]}\n")

    def check(sb: Sandbox, answer: str) -> bool:
        written = (_read(sb, "summary.txt") or "").strip()
        return written in {str(total), f"{total:,}"} and _last_number(answer) == total

    prompt = ("Each file in the ledger/ folder records one purchase. Add up the `amount` values of all of "
              "them, write the total to summary.txt (just the number), and reply with the total.")
    return prompt, setup, check, 2


def _lookup(rng: random.Random):
    """Follow a chain of documents: project -> lead -> office (-> room code)."""
    k = rng.randint(4, 6)
    projects, people, cities = rng.sample(_PROJECTS, k), rng.sample(_PEOPLE, k), rng.sample(_CITIES, k)
    codes = [f"{rng.choice('ABCDEFGHJK')}-{rng.randint(1000, 9999)}" for _ in range(k)]
    docs = {}
    for p, person, city, code in zip(projects, people, cities, codes):
        docs[f"Project {p}"] = f"Project {p} is led by {person}. It started in {rng.randint(2015, 2025)}."
        docs[person] = f"{person} works in the {city} office."
        docs[f"{city} office"] = f"The {city} office uses room code {code}."
    hops = rng.choice((2, 3))
    if hops == 3:
        prompt = (f"Using the document search, find the room code of the office where the lead of Project "
                  f"{projects[0]} works. Reply with the room code.")
        right, wrong = codes[0], codes[1:]
    else:
        prompt = (f"Using the document search, find the city of the office where the lead of Project "
                  f"{projects[0]} works. Reply with the city.")
        right, wrong = cities[0], cities[1:]

    def setup(sb: Sandbox) -> None:
        sb.docs = dict(docs)

    def check(sb: Sandbox, answer: str) -> bool:
        said = lambda x: re.search(rf"(?<![\w-]){re.escape(x)}(?![\w-])", answer, re.I) is not None
        required = {f"Project {projects[0]}", people[0]}
        if hops == 3:
            required.add(f"{cities[0]} office")
        return required <= sb.search_hits and said(right) and not any(said(x) for x in wrong)

    return prompt, setup, check, hops + 1


_FORMULAS = [
    ("price * quantity * (1 - discount_percent / 100)",
     lambda r: {"price": round(r.uniform(5, 200), 2), "quantity": r.randint(2, 40), "discount_percent": r.randint(5, 40)}),
    ("principal * (1 + rate_percent / 100) ** years",
     lambda r: {"principal": r.randint(1000, 20000), "rate_percent": round(r.uniform(1, 9), 1), "years": r.randint(2, 15)}),
    ("distance_km / (minutes / 60)",
     lambda r: {"distance_km": round(r.uniform(5, 500), 1), "minutes": r.randint(10, 600)}),
    ("length_m * width_m * depth_m * 1000",
     lambda r: {"length_m": round(r.uniform(1, 20), 1), "width_m": round(r.uniform(1, 10), 1), "depth_m": round(r.uniform(0.5, 3), 1)}),
]


def _compute(rng: random.Random):
    """Read named inputs, evaluate a formula, store the rounded result."""
    formula, draw = rng.choice(_FORMULAS)
    values = draw(rng)
    expected = round(eval(formula, {"__builtins__": {}}, dict(values)), 2)  # our own formula text
    lines = [f"{k}: {v}" for k, v in values.items()] + [f"batch: {rng.randint(10, 99)}"]
    rng.shuffle(lines)

    def setup(sb: Sandbox) -> None:
        (sb.root / "inputs.txt").write_text("\n".join(lines) + "\n")

    def check(sb: Sandbox, answer: str) -> bool:
        written = (_read(sb, "result.txt") or "").strip()
        return (
            re.fullmatch(r"\d+(?:\.\d{1,2})?", written) is not None
            and float(written) == expected
            and _last_number(answer) == expected
        )

    prompt = (f"Using the values in inputs.txt, compute `{formula}`. Write the result rounded to 2 decimal "
              "places to result.txt and reply with it.")
    return prompt, setup, check, 2


def _collatz(n: int) -> int:
    steps = 0
    while n != 1:
        n, steps = (n // 2 if n % 2 == 0 else 3 * n + 1), steps + 1
    return steps


def _fib_mod(k: int, m: int) -> int:
    a, b = 1, 1
    for _ in range(k - 1):
        a, b = b, a + b
    return a % m


def _program(rng: random.Random):
    """Write a program to a file and run it; the checker runs the file again."""
    variant = rng.randrange(4)
    if variant == 0:
        n = rng.randint(27, 9999)
        name, what, expected = "collatz.py", (f"the number of steps the Collatz sequence starting at {n} takes to "
                                              "reach 1 (halve even numbers, replace odd n by 3n+1)"), _collatz(n)
    elif variant == 1:
        n = rng.randint(100, 5000)
        primes = [q for q in range(2, n) if all(q % d for d in range(2, int(q**0.5) + 1))]
        name, what, expected = "primes.py", f"the sum of all prime numbers below {n}", sum(primes)
    elif variant == 2:
        k, m = rng.randint(50, 300), rng.randint(1000, 9999)
        name, what, expected = "fib.py", f"the Fibonacci number F({k}) modulo {m}, where F(1) = F(2) = 1", _fib_mod(k, m)
    else:
        n, d = rng.randint(100, 5000), rng.randint(1, 9)
        name, what = "digits.py", f"how many integers from 1 to {n} inclusive contain the digit {d}"
        expected = sum(str(d) in str(i) for i in range(1, n + 1))

    def check(sb: Sandbox, answer: str) -> bool:
        source = _read(sb, name)
        if source is None or _last_number(answer) != expected:
            return False
        printed = sb.run_python(source)
        return not printed.startswith("ERROR:") and printed.strip().splitlines()[-1:] == [str(expected)]

    prompt = f"Write a Python program to {name} that prints {what}. Run it, then reply with what it prints."
    return prompt, lambda sb: None, check, 2


def _fix(rng: random.Random):
    """Change one retired value in exactly the files that use it, and nowhere else."""
    old, new = rng.sample([8080, 8443, 9000, 9090, 5000, 7000, 6060, 3000], 2)
    services = rng.sample(_SERVICES, rng.randint(4, 6))
    n_changed = rng.randint(2, len(services) - 2)
    others = iter(rng.sample([p for p in range(3100, 3999)], len(services)))
    files = {}
    for i, svc in enumerate(services):
        port = old if i < n_changed else next(others)
        files[f"config/{svc}.ini"] = f"[server]\nhost = {svc}.internal\nport = {port}\ntimeout = {rng.randint(5, 120)}\n"
    changed = services[:n_changed]
    note = f"Reminder: the legacy proxy still listens on port = {old} until it is shut down.\n"

    def setup(sb: Sandbox) -> None:
        (sb.root / "config").mkdir(exist_ok=True)
        for path, text in files.items():
            (sb.root / path).write_text(text)
        (sb.root / "notes.txt").write_text(note)

    def check(sb: Sandbox, answer: str) -> bool:
        paths = {str(p.relative_to(sb.root)) for p in sb.root.rglob("*")}
        if paths != {*files, "config", "notes.txt"}:
            return False
        for path, text in files.items():
            if _lines(_read(sb, path)) != _lines(text.replace(f"port = {old}\n", f"port = {new}\n")):
                return False
        named = set(re.findall(r"\b([\w-]+)\.ini\b", answer, re.I))
        return _read(sb, "notes.txt") == note and named == set(changed)

    prompt = (f"Port {old} has been retired. In every file under config/ that sets `port = {old}`, change "
              f"it to `port = {new}`. Leave everything else unchanged, and reply with the names of the files "
              "you changed.")
    return prompt, setup, check, 2
