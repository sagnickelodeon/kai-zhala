"""Checks the tutor flags real mistakes and leaves correct sentences alone.

    python tests/eval_grammar.py [results.json]

Run after editing rag/*.txt. ~60 Gemini calls."""
import sys, json, logging, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); logging.disable(logging.WARNING)
from concurrent.futures import ThreadPoolExecutor
from langchain_core.messages import HumanMessage
from config import load_languages
from rag import sync_language_rules
from agent import get_graph
CASES = {
 "german": [
  ("Ich habe nach Berlin gefahren.", "wrong", "sein/haben"),
  ("Ich sehe der Hund im Park.", "wrong", "accusative"),
  ("Gestern ich bin ins Kino gegangen.", "wrong", "V2"),
  ("Ich weiß, dass er ist müde.", "wrong", "verb-final"),
  ("Kannst du mich helfen?", "wrong", "dative verb helfen"),
  ("Ich mag nicht Kaffee.", "wrong", "kein vs nicht"),
  ("Ich habe gestern ein schön Buch gelesen.", "wrong", "adjective ending"),
  ("Wenn ich Zeit habe, ich lese ein Buch.", "wrong", "clause inversion"),
  ("Das Geschenk ist für mein Bruder.", "wrong", "für + accusative"),
  ("Ich wohne seit drei Jahren in München.", "correct", ""),
  ("Morgen fahre ich mit dem Zug nach Hamburg.", "correct", ""),
  ("Ich freue mich auf das Wochenende.", "correct", ""),
  ("Er hat mir ein Buch gegeben, aber ich habe es noch nicht gelesen.", "correct", ""),
  ("Ich habe keinen Hunger.", "correct", ""),
  ("Könnten Sie mir bitte helfen?", "correct", ""),
 ],
 "marathi": [
  ("मी काल पुण्याला गेली होतो.", "wrong", "1st person gender"),
  ("त्याने भाकरी खाल्ला.", "wrong", "object agreement"),
  ("तो पुस्तक वाचले.", "wrong", "ने missing"),
  ("माझे नाव राहुल आहेत.", "wrong", "आहे/आहेत"),
  ("ते मुले खेळत आहे.", "wrong", "ती मुले / आहेत"),
  ("मी तुला उद्या फोन करेल.", "wrong", "future 1st person"),
  ("माझा बहीण शाळेत जाते.", "wrong", "possessive agreement"),
  ("मी भूक लागली आहे.", "wrong", "dative मला"),
  ("मला कॉफी आवडतो.", "wrong", "आवडणे agreement"),
  ("मी उद्या शाळेत जाणार आहे.", "correct", ""),
  ("आम्ही काल चित्रपट पाहिला.", "correct", ""),
  ("तुम्ही कुठे राहता?", "correct", ""),
  ("मला चहा आवडतो.", "correct", ""),
  ("ती रोज सकाळी चालायला जाते.", "correct", ""),
  ("मला पाणी पाहिजे.", "correct", ""),
 ],
}
RUNS = 2
L = load_languages()
for k in CASES: sync_language_rules(L[k])
def run(job):
    key, (text, truth, topic), _ = job
    lang = L[key]
    try:
        out = get_graph().invoke({"messages": [HumanMessage(text)], "language": lang.name, "language_key": key,
            "prompt_hint": lang.prompt_hint, "reply_in_english": False, "romanize": lang.romanize, "context": "",
            "final_response": "", "translation": "", "correction": ""})
    except Exception as e:
        return key, text, truth, topic, None, f"ERR {type(e).__name__}", ""
    return key, text, truth, topic, bool(out["correction"].strip()), out["correction"][:160], out["context"][:80]
jobs = [(k, c, r) for k in CASES for c in CASES[k] for r in range(RUNS)]
with ThreadPoolExecutor(4) as ex: res = list(ex.map(run, jobs))
summary = {}
for k in CASES:
    rows = [r for r in res if r[0] == k and r[4] is not None]
    caught = sum(r[4] for r in rows if r[2] == "wrong"); n_wrong = sum(r[2] == "wrong" for r in rows)
    false = sum(r[4] for r in rows if r[2] == "correct"); n_ok = sum(r[2] == "correct" for r in rows)
    summary[k] = dict(caught=f"{caught}/{n_wrong}", false_alarms=f"{false}/{n_ok}", errors=sum(r[4] is None for r in res if r[0]==k))
    print(f"{k:7} mistakes caught {caught}/{n_wrong} | false alarms on correct sentences {false}/{n_ok}")
    for r in res:
        if r[0] == k and r[4] is not None and (r[4] != (r[2] == "wrong")):
            print(f"   MISS [{r[2]}:{r[3]}] {r[1]} -> {r[5]!r}")
if len(sys.argv) > 1:
    json.dump([list(r) for r in res], open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
else:
    for r in res:
        if r[2] == "wrong" and r[4]: print(f"[{r[0]}:{r[3]}] {r[1]}\n    -> {r[5]}")
