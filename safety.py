"""Prompt check: anything that refers to minors is refused, always."""
import re
import unicodedata

_SMALL = ("one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen").split()
_AGE = r"(?:0?\d|1[0-7]|" + "|".join(_SMALL) + r")"

_BLOCKED = re.compile(
    r"\b(?:"
    r"child(?:ren|like|hood)?|kids?|kiddo|minors?|under ?age[d]?|infants?|bab(?:y|ies)|toddlers?|"
    r"pre ?teens?|tweens?|teen(?:s|y|age[dr]?|agers?)?|adolescents?|juveniles?|(?:pre ?)?pubescents?|"
    r"school ?(?:girl|boy|kid)s?|(?:high|middle|elementary|primary) ?school(?:ers?)?|kindergart\w*|"
    r"loli(?:ta|con|s)?|shota(?:con|s)?|jail ?bait|"
    r"(?:young|little) (?:girl|boy)s?|"
    r"(?:age[ds]? ?(?:of )?)" + _AGE + r"|"
    + _AGE + r" ?(?:yo|y o|yrs?(?: old)?|years? (?:old|of age))"
    r")\b"
)

# Always placed first in the negative prompt, so it is never cut off by the token limit.
NEGATIVE = "child, teenager, underage"

MESSAGE = "Blocked: this app doesn't generate anything involving minors. Reword the prompt."


def is_blocked(text: str) -> bool:
    text = unicodedata.normalize("NFKD", text).lower()
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[\W_]+", " ", text)
    return bool(_BLOCKED.search(text))
