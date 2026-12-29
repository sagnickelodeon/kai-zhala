"""Checks the english-letters line under marathi replies.

    python tests/eval_romanize.py

Each reply is checked for: no devanagari, no accents, about the same number of words as
the devanagari, and close to our own transliteration of it (romanize.to_latin). Also
counts how often the model's line was bad and the fallback kicked in. ~24 Gemini calls."""
import sys, logging, pathlib, re, difflib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); logging.disable(logging.WARNING)
from concurrent.futures import ThreadPoolExecutor
from langchain_core.messages import HumanMessage
from config import load_languages
from rag import sync_language_rules
import agent
from romanize import to_latin

PROMPTS = [
    "नमस्कार! तुम्ही कसे आहात?", "मी काल पुण्याला गेलो होतो.", "मला क्रिकेट खेळायला आवडतं.",
    "तुम्हाला कोणता पदार्थ आवडतो?", "आज खूप पाऊस पडतोय.", "माझं नाव राहुल आहे, मी मुंबईत राहतो.",
    "mi ghari jato", "tumhi kay karta?", "How do I say 'I am hungry' in Marathi?",
    "मला मराठी शिकायची आहे पण अवघड वाटतं.", "उद्या आपण चित्रपट बघायला जाऊया का?", "माझा भाऊ डॉक्टर आहे.",
]

raw_lines = {}
_orig = agent._clean_romanized
def _spy(romanized, target):
    out = _orig(romanized, target)
    raw_lines[target] = (romanized, out)
    return out
agent._clean_romanized = _spy

norm = lambda t: re.sub(r"(.)\1+", r"\1", re.sub(r"[^a-z ]", "", t.lower()))

L = load_languages(); lang = L["marathi"]; sync_language_rules(lang)
def run(job):
    text, english = job
    out = agent.get_graph().invoke({"messages": [HumanMessage(text)], "language": lang.name, "language_key": "marathi",
        "prompt_hint": lang.prompt_hint, "reply_in_english": english, "romanize": True, "context": "",
        "final_response": "", "translation": "", "correction": "", "romanized": ""})
    return text, english, out

with ThreadPoolExecutor(4) as ex:
    results = list(ex.map(run, [(p, e) for p in PROMPTS for e in (False, True)]))

fails, fallbacks, sims = 0, 0, []
for text, english, out in results:
    target = out["translation"] if english else out["final_response"]
    rom = out["romanized"]
    model_line, _ = raw_lines.get(target, ("?", rom))
    used_fallback = to_latin(model_line or "").strip() != rom
    fallbacks += used_fallback
    sim = difflib.SequenceMatcher(None, norm(rom), norm(to_latin(target))).ratio()
    sims.append(sim)
    problems = []
    if not rom: problems.append("empty")
    if not rom.isascii(): problems.append("non-ascii")
    tw, rw = len(target.split()), len(rom.split())
    if not (0.7 * tw <= rw <= 1.4 * tw + 1): problems.append(f"words {rw} vs {tw}")
    if sim < 0.6: problems.append(f"sim {sim:.2f}")
    fails += bool(problems)
    print(f"{'EN ' if english else 'MR '}{'FALLBACK ' if used_fallback else ''}{'!! ' + ', '.join(problems) if problems else 'ok'}")
    print(f"   {target}\n   {rom}")

print(f"\n{len(results) - fails}/{len(results)} ok · fallback used {fallbacks}x · "
      f"similarity to transliteration: avg {sum(sims) / len(sims):.2f}, min {min(sims):.2f}")
