"""Devanagari -> casual english letters ("तुम्ही काय करता?" -> "tumhi kay karta?").

Only a fallback for when the model's own romanization is missing or broken, so it
aims for readable, not perfect. No accents, long/short vowels collapsed, and the
silent 'a' dropped roughly the way marathi/hindi speakers drop it.
"""
import re
import unicodedata

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f",
}
VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ru",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ॲ": "a", "ऑ": "o",
}
MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ru",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "a", "ॉ": "o",
}
VIRAMA, NUKTA = "्", "़"
NASALS = {"ं": "n", "ँ": "n", "ः": "h"}
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DEVANAGARI = re.compile(r"[\u0900-\u097F]+")


def _syllables(word: str) -> list[list]:
    """[[consonants], vowel, tail] per syllable. vowel None = inherent 'a'."""
    out, i = [], 0
    while i < len(word):
        ch = word[i]
        if i + 1 < len(word) and word[i + 1] == NUKTA and ch + NUKTA in CONSONANTS:
            ch, i = ch + NUKTA, i + 1
        if ch in CONSONANTS:
            cons = CONSONANTS[ch]
            if out and out[-1][1] == "" and not out[-1][2]:  # previous consonant had a virama
                out[-1][0].append(cons)
                out[-1][1] = None  # cluster takes the next consonant's vowel
            else:
                out.append([[cons], None, ""])
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if nxt == VIRAMA:
                out[-1][1] = ""
                i += 1
            elif nxt in MATRAS:
                out[-1][1] = MATRAS[nxt]
                i += 1
        elif ch in VOWELS:
            out.append([[], VOWELS[ch], ""])
        elif ch in NASALS and out:
            out[-1][2] += NASALS[ch]
        i += 1
    return out


def _word(word: str) -> str:
    syl = _syllables(word)
    last = len(syl) - 1
    if syl and syl[last][1] is None:  # settle the last syllable first, the rule below looks ahead
        if syl[last][2] == "n":  # marathi माझं / आवडतं: the final nasal is said as a plain 'a'
            syl[last][1], syl[last][2] = "a", ""
        else:
            syl[last][1] = "" if last > 0 else "a"  # final 'a' is silent, except in one-syllable words
    for k, (cons, vowel, tail) in enumerate(syl):
        if vowel is not None:
            continue
        nxt, prev_vowel = syl[k + 1], syl[k - 1][1] if k else None
        # drop a medial 'a' before a single consonant carrying a full vowel (करता -> karta),
        # never twice in a row and never into a 3-consonant cluster (नमस्कार stays namaskar)
        silent = (
            k > 0 and prev_vowel != "" and len(cons) == 1 and not tail
            and len(nxt[0]) == 1 and nxt[1] not in (None, "")
        )
        syl[k][1] = "" if silent else "a"
    out = []
    for k, (c, v, t) in enumerate(syl):
        if t == "n" and k < last and syl[k + 1][0] and syl[k + 1][0][0][0] in "pbm":
            t = "m"  # मुंबई -> mumbai
        out.append("".join(c) + (v or "") + t)
    return "".join(out)


def to_latin(text: str) -> str:
    text = text.replace("।", ".").replace("॥", ".").translate(DIGITS)
    out = DEVANAGARI.sub(lambda m: _word(m.group()), text)
    return strip_accents(out)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
