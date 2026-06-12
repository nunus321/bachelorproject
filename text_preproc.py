"""Shared text-preprocessing helpers for the ESCI project.

Used by the BM25 pipeline search, the CV scripts, the WANDS evaluators, and
the ModernBERT training scripts. Each of them used to redefine these inline;
keeping them in one place keeps the preprocessing consistent across scripts.

Exports:
  - STEMMER, LEMMATIZER, STOP_WORDS         NLTK resources
  - GRADED_GAINS, BINARY_GAINS              ESCI relevance maps
  - BASIC_TOKEN_RE, HYPHEN_TOKEN_RE,
    WS_RE, PUNCT_RE, MULTI_DASH_RE          tokenization regexes
  - UNIT_PATTERNS, ATTRIBUTE_PATTERNS       case-insensitive substitution lists
  - clean_text, ascii_fold, apply_patterns,
    normalize_units, normalize_attrs        text helpers
"""

from __future__ import annotations

import html
import json
import re
from typing import Any, Dict, List, Tuple

import ftfy
import nltk
from unidecode import unidecode


# NLTK resources: stemmer, stopwords, lemmatizer

def _ensure_nltk(path: str, name: str) -> None:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(name, quiet=True)


_ensure_nltk("corpora/stopwords", "stopwords")
_ensure_nltk("corpora/wordnet", "wordnet")
_ensure_nltk("corpora/omw-1.4", "omw-1.4")

from nltk.corpus import stopwords as _nltk_sw  # noqa: E402
from nltk.stem import SnowballStemmer, WordNetLemmatizer  # noqa: E402

STEMMER = SnowballStemmer("english")
LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = set(_nltk_sw.words("english"))


# ESCI relevance gain maps
# GRADED_GAINS uses the official ESCI / KDD Cup 2022 Task 1 gains so nDCG is
# comparable to published ESCI results. Also used as ModernBERT LambdaLoss labels.
GRADED_GAINS: Dict[str, float] = {"Exact": 1.0, "Substitute": 0.1, "Complement": 0.01, "Irrelevant": 0.0}
BINARY_GAINS: Dict[str, int] = {"Exact": 1, "Substitute": 1, "Complement": 1, "Irrelevant": 0}


# token / whitespace / punctuation regexes

BASIC_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
HYPHEN_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-/][A-Za-z0-9_]+)*")
WS_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\s]+")
MULTI_DASH_RE = re.compile(r"[-/]+")


# unit / attribute normalization patterns

_NUM = r"(\d+(?:\.\d+)?)"

UNIT_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # compound units first so they match before the single-unit forms
    (re.compile(rf"\b{_NUM}\s*(?:mph|miles?\s*per\s*hour)\b", re.IGNORECASE), r"\1 mph"),
    (re.compile(rf"\b{_NUM}\s*(?:kph|kmh|kilometers?\s*per\s*hour|km/h)\b", re.IGNORECASE), r"\1 kph"),
    (re.compile(rf"\b{_NUM}\s*(?:pounds?\s*per\s*square\s*inch|psi)\b", re.IGNORECASE), r"\1 psi"),

    # length
    (re.compile(rf'\b{_NUM}\s*(?:"|″)', re.IGNORECASE), r"\1 inch"),
    (re.compile(rf"\b{_NUM}\s*(?:inches?|inch|in)\b", re.IGNORECASE), r"\1 inch"),
    (re.compile(rf"\b{_NUM}\s*(?:centimeters?|centimetres?|cm)\b", re.IGNORECASE), r"\1 cm"),
    (re.compile(rf"\b{_NUM}\s*(?:millimeters?|millimetres?|mm)\b", re.IGNORECASE), r"\1 mm"),
    (re.compile(rf"\b{_NUM}\s*(?:micrometers?|micrometres?|um|μm)\b", re.IGNORECASE), r"\1 um"),
    (re.compile(rf"\b{_NUM}\s*(?:nanometers?|nanometres?|nm)\b", re.IGNORECASE), r"\1 nm"),
    (re.compile(rf"\b{_NUM}\s*(?:meters?|metres?)\b", re.IGNORECASE), r"\1 m"),
    (re.compile(rf"\b{_NUM}\s*(?:kilometers?|kilometres?|km)\b", re.IGNORECASE), r"\1 km"),
    (re.compile(rf"\b{_NUM}\s*(?:feet|foot|ft|′)\b", re.IGNORECASE), r"\1 ft"),
    (re.compile(rf"\b{_NUM}\s*(?:yards?|yds?)\b", re.IGNORECASE), r"\1 yd"),
    (re.compile(rf"\b{_NUM}\s*(?:miles?|mi)\b", re.IGNORECASE), r"\1 mi"),

    # weight / mass
    (re.compile(rf"\b{_NUM}\s*(?:ounces?|oz)\b", re.IGNORECASE), r"\1 oz"),
    (re.compile(rf"\b{_NUM}\s*(?:pounds?|lbs?|lb)\b", re.IGNORECASE), r"\1 lb"),
    (re.compile(rf"\b{_NUM}\s*(?:grams?|grammes?|gm)\b", re.IGNORECASE), r"\1 g"),
    (re.compile(rf"\b{_NUM}\s*(?:kilograms?|kilogrammes?|kgs?)\b", re.IGNORECASE), r"\1 kg"),
    (re.compile(rf"\b{_NUM}\s*(?:milligrams?|mg)\b", re.IGNORECASE), r"\1 mg"),
    (re.compile(rf"\b{_NUM}\s*(?:micrograms?|ug|μg|mcg)\b", re.IGNORECASE), r"\1 ug"),
    (re.compile(rf"\b{_NUM}\s*(?:tons?|tonnes?)\b", re.IGNORECASE), r"\1 ton"),
    (re.compile(rf"\b{_NUM}\s*(?:carats?)\b", re.IGNORECASE), r"\1 carat"),

    # volume
    (re.compile(rf"\b{_NUM}\s*(?:fluid\s*ounces?|fl\s*oz)\b", re.IGNORECASE), r"\1 fl oz"),
    (re.compile(rf"\b{_NUM}\s*(?:liters?|litres?|ltr)\b", re.IGNORECASE), r"\1 l"),
    (re.compile(rf"\b{_NUM}\s*(?:milliliters?|millilitres?|ml)\b", re.IGNORECASE), r"\1 ml"),
    (re.compile(rf"\b{_NUM}\s*(?:gallons?|gal)\b", re.IGNORECASE), r"\1 gal"),
    (re.compile(rf"\b{_NUM}\s*(?:quarts?|qt)\b", re.IGNORECASE), r"\1 qt"),
    (re.compile(rf"\b{_NUM}\s*(?:pints?|pt)\b", re.IGNORECASE), r"\1 pt"),
    (re.compile(rf"\b{_NUM}\s*(?:tablespoons?|tbsps?|tbsp|tbs)\b", re.IGNORECASE), r"\1 tbsp"),
    (re.compile(rf"\b{_NUM}\s*(?:teaspoons?|tsps?|tsp)\b", re.IGNORECASE), r"\1 tsp"),
    (re.compile(rf"\b{_NUM}\s*(?:cups?)\b", re.IGNORECASE), r"\1 cup"),

    # network speed before digital storage
    (re.compile(rf"\b{_NUM}\s*(?:gbps|gbit/s|gigabits?\s*(?:per\s*second)?)\b", re.IGNORECASE), r"\1 gbps"),
    (re.compile(rf"\b{_NUM}\s*(?:mbps|mbit/s|megabits?\s*(?:per\s*second)?)\b", re.IGNORECASE), r"\1 mbps"),
    (re.compile(rf"\b{_NUM}\s*(?:kbps|kbit/s|kilobits?\s*(?:per\s*second)?)\b", re.IGNORECASE), r"\1 kbps"),

    # digital storage
    (re.compile(rf"\b{_NUM}\s*(?:petabytes?|pb|p\s*b)\b", re.IGNORECASE), r"\1 pb"),
    (re.compile(rf"\b{_NUM}\s*(?:terabytes?|tb|t\s*b)\b", re.IGNORECASE), r"\1 tb"),
    (re.compile(rf"\b{_NUM}\s*(?:gigabytes?|gb|g\s*b)\b", re.IGNORECASE), r"\1 gb"),
    (re.compile(rf"\b{_NUM}\s*(?:megabytes?|mb|m\s*b)\b", re.IGNORECASE), r"\1 mb"),
    (re.compile(rf"\b{_NUM}\s*(?:kilobytes?|kb|k\s*b)\b", re.IGNORECASE), r"\1 kb"),
    (re.compile(rf"\b{_NUM}\s*(?:bytes?)\b", re.IGNORECASE), r"\1 byte"),

    # electrical / power, specific units before general ones
    (re.compile(rf"\b{_NUM}\s*(?:kilowatt\s*hours?|kwh)\b", re.IGNORECASE), r"\1 kwh"),
    (re.compile(rf"\b{_NUM}\s*(?:watt\s*hours?|wh)\b", re.IGNORECASE), r"\1 wh"),
    (re.compile(rf"\b{_NUM}\s*(?:milliamp(?:ere)?\s*hours?|mah)\b", re.IGNORECASE), r"\1 mah"),
    (re.compile(rf"\b{_NUM}\s*(?:amp(?:ere)?\s*hours?|ah)\b", re.IGNORECASE), r"\1 ah"),
    (re.compile(rf"\b{_NUM}\s*(?:kilowatts?|kw)\b", re.IGNORECASE), r"\1 kw"),
    (re.compile(rf"\b{_NUM}\s*(?:milliwatts?|mw)\b", re.IGNORECASE), r"\1 mw"),
    (re.compile(rf"\b{_NUM}\s*(?:watts?|w)\b", re.IGNORECASE), r"\1 w"),
    (re.compile(rf"\b{_NUM}\s*(?:millivolts?|mv)\b", re.IGNORECASE), r"\1 mv"),
    (re.compile(rf"\b{_NUM}\s*(?:volts?|v)\b", re.IGNORECASE), r"\1 v"),
    (re.compile(rf"\b{_NUM}\s*(?:milliamps?|milliamperes?|ma)\b", re.IGNORECASE), r"\1 ma"),
    (re.compile(rf"\b{_NUM}\s*(?:amperes?|amps?)\b", re.IGNORECASE), r"\1 amp"),
    (re.compile(rf"\b{_NUM}\s*(?:ohms?|ω)\b", re.IGNORECASE), r"\1 ohm"),
    (re.compile(rf"\b{_NUM}\s*(?:horsepower|hp)\b", re.IGNORECASE), r"\1 hp"),

    # time / duration
    (re.compile(rf"\b{_NUM}\s*(?:milliseconds?|ms)\b", re.IGNORECASE), r"\1 ms"),
    (re.compile(rf"\b{_NUM}\s*(?:seconds?|secs?)\b", re.IGNORECASE), r"\1 s"),
    (re.compile(rf"\b{_NUM}\s*(?:minutes?|mins?)\b", re.IGNORECASE), r"\1 min"),
    (re.compile(rf"\b{_NUM}\s*(?:hours?|hrs?|hr)\b", re.IGNORECASE), r"\1 hr"),
    (re.compile(rf"\b{_NUM}\s*(?:days?)\b", re.IGNORECASE), r"\1 day"),
    (re.compile(rf"\b{_NUM}\s*(?:weeks?|wks?)\b", re.IGNORECASE), r"\1 wk"),
    (re.compile(rf"\b{_NUM}\s*(?:months?|mos?)\b", re.IGNORECASE), r"\1 mo"),
    (re.compile(rf"\b{_NUM}\s*(?:years?|yrs?)\b", re.IGNORECASE), r"\1 yr"),

    # speed / rotation
    (re.compile(rf"\b{_NUM}\s*(?:rpm|revolutions?\s*per\s*minute)\b", re.IGNORECASE), r"\1 rpm"),

    # temperature
    (re.compile(rf"\b{_NUM}\s*°\s*f\b", re.IGNORECASE), r"\1 f"),
    (re.compile(rf"\b{_NUM}\s*(?:fahrenheit)\b", re.IGNORECASE), r"\1 f"),
    (re.compile(rf"\b{_NUM}\s*°\s*c\b", re.IGNORECASE), r"\1 c"),
    (re.compile(rf"\b{_NUM}\s*(?:celsius|centigrade)\b", re.IGNORECASE), r"\1 c"),
    (re.compile(rf"\b{_NUM}\s*(?:kelvin)\b", re.IGNORECASE), r"\1 kelvin"),

    # frequency, specific before general
    (re.compile(rf"\b{_NUM}\s*(?:gigahertz|ghz)\b", re.IGNORECASE), r"\1 ghz"),
    (re.compile(rf"\b{_NUM}\s*(?:megahertz|mhz)\b", re.IGNORECASE), r"\1 mhz"),
    (re.compile(rf"\b{_NUM}\s*(?:kilohertz|khz)\b", re.IGNORECASE), r"\1 khz"),
    (re.compile(rf"\b{_NUM}\s*(?:hertz|hz)\b", re.IGNORECASE), r"\1 hz"),

    # pressure, specific before general
    (re.compile(rf"\b{_NUM}\s*(?:kilopascals?|kpa)\b", re.IGNORECASE), r"\1 kpa"),
    (re.compile(rf"\b{_NUM}\s*(?:pascals?|pa)\b", re.IGNORECASE), r"\1 pa"),
    (re.compile(rf"\b{_NUM}\s*(?:bars?)\b", re.IGNORECASE), r"\1 bar"),

    # display / imaging
    (re.compile(rf"\b{_NUM}\s*(?:megapixels?|mp)\b", re.IGNORECASE), r"\1 mp"),
    (re.compile(rf"\b{_NUM}\s*(?:gigapixels?|gp)\b", re.IGNORECASE), r"\1 gp"),
    (re.compile(rf"\b{_NUM}\s*(?:dpi|dots?\s*per\s*inch)\b", re.IGNORECASE), r"\1 dpi"),
    (re.compile(rf"\b{_NUM}\s*(?:ppi|pixels?\s*per\s*inch)\b", re.IGNORECASE), r"\1 ppi"),

    # quantity / count
    (re.compile(r"\b(\d+)\s*(?:pack|pk)\b", re.IGNORECASE), r"\1 pack"),
    (re.compile(r"\b(\d+)\s*(?:count|cnt|cts?)\b", re.IGNORECASE), r"\1 ct"),
    (re.compile(r"\b(\d+)\s*(?:pieces?|pcs?)\b", re.IGNORECASE), r"\1 pc"),
    (re.compile(r"\b(\d+)\s*(?:pairs?)\b", re.IGNORECASE), r"\1 pair"),
    (re.compile(r"\b(\d+)\s*(?:sets?)\b", re.IGNORECASE), r"\1 set"),
    (re.compile(r"\b(\d+)\s*(?:dozen|doz)\b", re.IGNORECASE), r"\1 dozen"),
    (re.compile(r"\b(\d+)\s*(?:rolls?)\b", re.IGNORECASE), r"\1 roll"),
    (re.compile(r"\b(\d+)\s*(?:sheets?)\b", re.IGNORECASE), r"\1 sheet"),
]

ATTRIBUTE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # British to American spelling and common variants
    (re.compile(r"\bgrey\b", re.IGNORECASE), "gray"),
    (re.compile(r"\bcolour\b", re.IGNORECASE), "color"),
    (re.compile(r"\bcolours\b", re.IGNORECASE), "colors"),
    (re.compile(r"\bcoloured\b", re.IGNORECASE), "colored"),
    (re.compile(r"\bcolouring\b", re.IGNORECASE), "coloring"),
    (re.compile(r"\baluminium\b", re.IGNORECASE), "aluminum"),
    (re.compile(r"\bjewellery\b", re.IGNORECASE), "jewelry"),
    (re.compile(r"\bfavourite\b", re.IGNORECASE), "favorite"),
    (re.compile(r"\bfavourites\b", re.IGNORECASE), "favorites"),
    (re.compile(r"\bflavour\b", re.IGNORECASE), "flavor"),
    (re.compile(r"\bdefence\b", re.IGNORECASE), "defense"),
    (re.compile(r"\blicence\b", re.IGNORECASE), "license"),
    (re.compile(r"\bcustomise\b", re.IGNORECASE), "customize"),
    (re.compile(r"\bcustomised\b", re.IGNORECASE), "customized"),
    (re.compile(r"\boptimise\b", re.IGNORECASE), "optimize"),
    (re.compile(r"\bmoulded?\b", re.IGNORECASE), "molded"),

    # color compounds and variants
    (re.compile(r"\bnavy blue\b", re.IGNORECASE), "navy"),
    (re.compile(r"\bcharcoal gr(?:a|e)y\b", re.IGNORECASE), "charcoal"),
    (re.compile(r"\bjet black\b", re.IGNORECASE), "black"),
    (re.compile(r"\bpitch black\b", re.IGNORECASE), "black"),
    (re.compile(r"\bsnow white\b", re.IGNORECASE), "white"),
    (re.compile(r"\bivory white\b", re.IGNORECASE), "ivory"),
    (re.compile(r"\boff white\b", re.IGNORECASE), "off-white"),
    (re.compile(r"\bcream white\b", re.IGNORECASE), "cream"),
    (re.compile(r"\bcherry red\b", re.IGNORECASE), "red"),
    (re.compile(r"\bcrimson red\b", re.IGNORECASE), "crimson"),
    (re.compile(r"\bforest green\b", re.IGNORECASE), "green"),
    (re.compile(r"\bolive green\b", re.IGNORECASE), "olive"),
    (re.compile(r"\bemerald green\b", re.IGNORECASE), "emerald"),
    (re.compile(r"\bmint green\b", re.IGNORECASE), "mint"),
    (re.compile(r"\bsage green\b", re.IGNORECASE), "sage"),
    (re.compile(r"\blime green\b", re.IGNORECASE), "lime"),
    (re.compile(r"\bteal blue\b", re.IGNORECASE), "teal"),
    (re.compile(r"\bturquoise blue\b", re.IGNORECASE), "turquoise"),
    (re.compile(r"\bsilver gr(?:a|e)y\b", re.IGNORECASE), "silver"),
    (re.compile(r"\bgunmetal gr(?:a|e)y\b", re.IGNORECASE), "gunmetal"),
    (re.compile(r"\bslate gr(?:a|e)y\b", re.IGNORECASE), "slate"),
    (re.compile(r"\bsteel gr(?:a|e)y\b", re.IGNORECASE), "steel"),
    (re.compile(r"\brose gold\b", re.IGNORECASE), "rose-gold"),
    (re.compile(r"\bwhite gold\b", re.IGNORECASE), "white-gold"),

    # connectivity / tech
    (re.compile(r"\busb\s*type\s*c\b", re.IGNORECASE), "usb-c"),
    (re.compile(r"\btype\s*c\s*usb\b", re.IGNORECASE), "usb-c"),
    (re.compile(r"\busb\s*c\b", re.IGNORECASE), "usb-c"),
    (re.compile(r"\busb\s*a\b", re.IGNORECASE), "usb-a"),
    (re.compile(r"\busb\s*b\b", re.IGNORECASE), "usb-b"),
    (re.compile(r"\bmicro\s*usb\b", re.IGNORECASE), "micro-usb"),
    (re.compile(r"\bmini\s*usb\b", re.IGNORECASE), "mini-usb"),
    (re.compile(r"\bwi\s*-\s*fi\b", re.IGNORECASE), "wifi"),
    (re.compile(r"\bwi\s*fi\b", re.IGNORECASE), "wifi"),
    (re.compile(r"\bhi\s*fi\b", re.IGNORECASE), "hifi"),
    (re.compile(r"\b4\s*g\s*lte\b", re.IGNORECASE), "4g-lte"),
    (re.compile(r"\b5\s*g\b", re.IGNORECASE), "5g"),
    (re.compile(r"\b4\s*g\b", re.IGNORECASE), "4g"),
    (re.compile(r"\b3\s*g\b", re.IGNORECASE), "3g"),
    (re.compile(r"\bnfc\s+enabled\b", re.IGNORECASE), "nfc"),

    # materials
    (re.compile(r"\bpure\s+cotton\b", re.IGNORECASE), "cotton"),
    (re.compile(r"\bgenuine\s+leather\b", re.IGNORECASE), "leather"),
    (re.compile(r"\bfaux\s+leather\b", re.IGNORECASE), "faux-leather"),
    (re.compile(r"\bpu\s+leather\b", re.IGNORECASE), "pu-leather"),
    (re.compile(r"\bsynthetic\s+leather\b", re.IGNORECASE), "synthetic-leather"),
    (re.compile(r"\bstainless\s+steel\b", re.IGNORECASE), "stainless-steel"),
    (re.compile(r"\bcarbon\s+fib(?:er|re)\b", re.IGNORECASE), "carbon-fiber"),
    (re.compile(r"\bmemory\s+foam\b", re.IGNORECASE), "memory-foam"),
    (re.compile(r"\btempered\s+glass\b", re.IGNORECASE), "tempered-glass"),
    (re.compile(r"\bbpa\s+free\b", re.IGNORECASE), "bpa-free"),

    # resistance / proof
    (re.compile(r"\bwater\s*resistant\b", re.IGNORECASE), "water-resistant"),
    (re.compile(r"\bwater\s*proof\b", re.IGNORECASE), "waterproof"),
    (re.compile(r"\bdust\s*proof\b", re.IGNORECASE), "dustproof"),
    (re.compile(r"\bshock\s*proof\b", re.IGNORECASE), "shockproof"),
    (re.compile(r"\brust\s*proof\b", re.IGNORECASE), "rustproof"),
    (re.compile(r"\bweather\s*proof\b", re.IGNORECASE), "weatherproof"),
    (re.compile(r"\bfire\s*proof\b", re.IGNORECASE), "fireproof"),
    (re.compile(r"\bsweat\s*proof\b", re.IGNORECASE), "sweatproof"),
    (re.compile(r"\bscratch\s*proof\b", re.IGNORECASE), "scratchproof"),
    (re.compile(r"\bchild\s*proof\b", re.IGNORECASE), "childproof"),

    # audio
    (re.compile(r"\bnoise\s*canc(?:ell|el)ing\b", re.IGNORECASE), "noise-cancelling"),
    (re.compile(r"\bnoise\s*canc(?:ell|el)lation\b", re.IGNORECASE), "noise-cancellation"),
    (re.compile(r"\bnoise\s*reducing\b", re.IGNORECASE), "noise-cancelling"),
    (re.compile(r"\bsurround\s+sound\b", re.IGNORECASE), "surround-sound"),
    (re.compile(r"\bdolby\s+atmos\b", re.IGNORECASE), "dolby-atmos"),

    # common product compounds
    (re.compile(r"\bt\s*shirt\b", re.IGNORECASE), "t-shirt"),
    (re.compile(r"\bv\s*neck\b", re.IGNORECASE), "v-neck"),
    (re.compile(r"\bcrew\s+neck\b", re.IGNORECASE), "crew-neck"),
    (re.compile(r"\bturtle\s*neck\b", re.IGNORECASE), "turtleneck"),
    (re.compile(r"\be\s*book\b", re.IGNORECASE), "ebook"),
    (re.compile(r"\be\s*mail\b", re.IGNORECASE), "email"),
    (re.compile(r"\bon\s+line\b", re.IGNORECASE), "online"),
    (re.compile(r"\bhand\s*held\b", re.IGNORECASE), "handheld"),
    (re.compile(r"\blap\s*top\b", re.IGNORECASE), "laptop"),
    (re.compile(r"\bdesk\s*top\b", re.IGNORECASE), "desktop"),
    (re.compile(r"\bsmart\s*phone\b", re.IGNORECASE), "smartphone"),
    (re.compile(r"\bhead\s*phones?\b", re.IGNORECASE), "headphone"),
    (re.compile(r"\bear\s*phones?\b", re.IGNORECASE), "earphone"),
    (re.compile(r"\bear\s*buds?\b", re.IGNORECASE), "earbud"),
    (re.compile(r"\bear\s*piece\b", re.IGNORECASE), "earpiece"),
    (re.compile(r"\bsmart\s*watch\b", re.IGNORECASE), "smartwatch"),
    (re.compile(r"\bcell\s*phone\b", re.IGNORECASE), "cellphone"),
    (re.compile(r"\bback\s*pack\b", re.IGNORECASE), "backpack"),
    (re.compile(r"\bnight\s*stand\b", re.IGNORECASE), "nightstand"),
    (re.compile(r"\bbook\s*shelf\b", re.IGNORECASE), "bookshelf"),

    # sizes
    (re.compile(r"\bextra\s*small\b", re.IGNORECASE), "xs"),
    (re.compile(r"\bextra\s*large\b", re.IGNORECASE), "xl"),
    (re.compile(r"\bxx\s*large\b", re.IGNORECASE), "xxl"),
    (re.compile(r"\bxxx\s*large\b", re.IGNORECASE), "xxxl"),
    (re.compile(r"\bplus\s*size\b", re.IGNORECASE), "plus-size"),
    (re.compile(r"\bone\s*size\b", re.IGNORECASE), "one-size"),
    (re.compile(r"\bking\s*size\b", re.IGNORECASE), "king-size"),
    (re.compile(r"\bqueen\s*size\b", re.IGNORECASE), "queen-size"),
    (re.compile(r"\bfull\s*size\b", re.IGNORECASE), "full-size"),
    (re.compile(r"\btwin\s*size\b", re.IGNORECASE), "twin-size"),

    # display / video
    (re.compile(r"\bfull\s*hd\b", re.IGNORECASE), "fhd"),
    (re.compile(r"\bultra\s*hd\b", re.IGNORECASE), "uhd"),
    (re.compile(r"\b4k\s*uhd\b", re.IGNORECASE), "4k-uhd"),
    (re.compile(r"\bsuper\s*amoled\b", re.IGNORECASE), "amoled"),
    (re.compile(r"\binfra\s*red\b", re.IGNORECASE), "infrared"),
    (re.compile(r"\bultra\s*violet\b", re.IGNORECASE), "uv"),

    # common e-commerce expressions
    (re.compile(r"\bopen\s+box\b", re.IGNORECASE), "open-box"),
    (re.compile(r"\bheavy\s+duty\b", re.IGNORECASE), "heavy-duty"),
    (re.compile(r"\bquick\s+release\b", re.IGNORECASE), "quick-release"),
    (re.compile(r"\bnon\s+stick\b", re.IGNORECASE), "non-stick"),
    (re.compile(r"\bnon\s+slip\b", re.IGNORECASE), "non-slip"),
    (re.compile(r"\bnon\s+toxic\b", re.IGNORECASE), "non-toxic"),
    (re.compile(r"\bre\s+chargeable\b", re.IGNORECASE), "rechargeable"),
]


# text helpers

def clean_text(raw: Any) -> str:
    """Fix encoding artifacts, decode HTML entities, collapse whitespace."""
    if raw is None:
        return ""
    if isinstance(raw, list):
        text = " ".join(str(x) for x in raw if x)
    elif isinstance(raw, dict):
        text = json.dumps(raw, ensure_ascii=False)
    else:
        text = str(raw)
    text = ftfy.fix_text(text)
    text = html.unescape(text)
    text = re.sub(r"[\t\r\n]+", " ", text)
    return WS_RE.sub(" ", text).strip()


def ascii_fold(text: str) -> str:
    """Map accented or non-ASCII characters to ASCII via unidecode."""
    return unidecode(text)


def apply_patterns(text: str, patterns: List[Tuple[re.Pattern, str]]) -> str:
    """Apply each (regex, replacement) pair to the text in order."""
    for pat, repl in patterns:
        text = pat.sub(repl, text)
    return text


def normalize_units(text: str) -> str:
    return apply_patterns(text, UNIT_PATTERNS)


def normalize_attrs(text: str) -> str:
    return apply_patterns(text, ATTRIBUTE_PATTERNS)
