"""Rule guard: rejects a candidate when the two questions differ in a word class that usually changes the answer.
Lists were fixed before any experiment was run."""
import re
from collections import Counter
WORDNUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split()) if w != "one"}
NEG = {"not", "no", "never", "without", "cannot", "non", "none", "neither", "nor", "nahi", "nahin", "bina", "mat"}
TIME = set("today tomorrow yesterday tonight morning afternoon evening night noon midnight weekend weekday am pm monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december next last previous first second third".split())
PAIRS = [("on", "off"), ("enable", "disable"), ("open", "close"), ("start", "stop"), ("increase", "decrease"), ("up", "down"), ("add", "remove"), ("buy", "sell"), ("lock", "unlock"), ("block", "unblock"),
         ("before", "after"), ("maximum", "minimum"), ("max", "min"), ("highest", "lowest"), ("deposit", "withdrawal"), ("upload", "download"), ("install", "uninstall"), ("accept", "reject"), ("in", "out"),
         ("send", "receive"), ("activate", "deactivate"), ("include", "exclude"), ("including", "excluding"), ("arrival", "departure"), ("show", "hide"), ("mute", "unmute"), ("more", "less"), ("raise", "lower"), ("louder", "quieter")]
def toks(s):
    s = s.lower().replace("’", "'"); s = re.sub(r"\b(\w+)n't\b", r"\1 not", s)
    return re.findall(r"[a-z]+|\d+(?:[.:]\d+)?", s)
def flags(a, b):
    A, B = toks(a), toks(b); a_, b_ = set(A), set(B); num = lambda T: Counter(WORDNUM.get(t, t) for t in T if t[0].isdigit() or t in WORDNUM)
    swap = lambda x, y: (x in a_ and y in b_ and x not in b_ and y not in a_) or (y in a_ and x in b_ and y not in b_ and x not in a_)
    fromto = lambda T: re.findall(r"from (?:\w+ )?(\w+) to (?:\w+ )?(\w+)", " ".join(T))
    return {"number": num(A) != num(B), "negation": bool(a_ & NEG) != bool(b_ & NEG), "time": (a_ & TIME) != (b_ & TIME),
            "opposite": any(swap(x, y) for x, y in PAIRS), "order": Counter(A) == Counter(B) and A != B or bool(fromto(A) and fromto(B) and fromto(A) != fromto(B))}
def conflict(a, b): return any(flags(a, b).values())
