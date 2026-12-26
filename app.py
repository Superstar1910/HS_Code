from __future__ import annotations

import functools
import hashlib
import io
import math
import re
import types
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="HS & Shipment Pre-Check", page_icon="📦", layout="wide")

# Streamlit deprecated use_container_width in favour of width="stretch" (removal
# announced for after 2025-12-31).  Pick whichever the installed version supports
# so requirements.txt's streamlit>=1.32 floor keeps working.
import inspect as _inspect
_STRETCH: dict[str, Any] = (
    {"width": "stretch"}
    if "width" in _inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)


def _make_word_re(*words: str) -> re.Pattern[str]:
    """Return a compiled whole-word alternation regex for the given keywords.

    Raises ValueError when called with no keywords: the resulting empty
    alternation r'\\b(?:)\\b' would silently match the empty string at every
    word boundary rather than matching nothing, which is almost never intended.
    """
    if not words:
        raise ValueError("_make_word_re() requires at least one keyword")
    return re.compile(r'\b(?:' + '|'.join(re.escape(w) for w in words) + r')\b')

# Common ISO 4217 currency text codes used to build the value-strip pattern.
_ISO_CODES = (
    'AED|AFN|ALL|ARS|AUD|BDT|BGN|BHD|BRL|CAD|CHF|CLP|CNY|COP'
    '|CZK|DKK|EGP|ETB|EUR|GBP|GEL|GHS|HKD|HRK|HUF|IDR|ILS|INR|IQD|IRR'
    '|JOD|JPY|KES|KRW|KWD|LBP|LKR|MAD|MXN|MYR|NGN|NOK|NZD|OMR|PHP|PKR'
    '|PLN|QAR|RON|RSD|RUB|SAR|SEK|SGD|THB|TRY|TWD|TZS|UAH|UGX|USD|UZS'
    '|VND|XAF|XOF|ZAR|ZMW'
)
# Strips currency symbols (£$€¥₹) and ISO 4217 text codes that appear as a
# prefix ("GBP 250", "USD1250") or suffix ("250 EUR", "250USD") in value
# fields exported from ERP/accounting systems.  Start/end anchors are used
# instead of \b so no-space variants like "USD1250" are handled correctly
# (there is no word boundary between a letter and a digit in \b semantics).
_VALUE_STRIP_RE = re.compile(
    r'[£$€¥₹]'
    r'|^(?:' + _ISO_CODES + r')\s*'
    r'|\s*(?:' + _ISO_CODES + r')$',
    re.IGNORECASE,
)

# Pre-compiled alternation patterns for keyword groups used in classification.
_CONFECTIONERY_RE = _make_word_re(
    "chocolate", "chocolates", "biscuit", "biscuits",
    "candy", "candies", "confection", "confections", "confectionery",
    "snack", "snacks", "cookie", "cookies",
    "sweets", "toffee", "toffees", "fudge",
    "lollipop", "lollipops",
    # Additional UK confectionery terms standard-rated at 20% VAT:
    "gummy", "gummies", "marshmallow", "marshmallows",
    "nougat", "nougats", "marzipan", "marzipans", "sherbet", "sherbets", "praline", "pralines",
    "truffle", "truffles", "bonbon", "bonbons",
    "licorice", "liquorice",
    # Caramel is included so that "truffle salt caramel" and similar compound
    # confection names are not incorrectly suppressed by the culinary-truffle
    # guard (which strips truffle words then re-checks for confectionery keywords;
    # without "caramel" the guard would fire and suppress is_confectionery for
    # "truffle salt caramel", routing it to UNCLASSIFIED or wrong 0% VAT).
    "caramel", "caramels",
)
_FASHION_RE = _make_word_re(
    "belt", "belts", "glove", "gloves",
    # mitten/mitt are included so that "leather mittens" and "leather mitts" trigger
    # is_fashion=True and reach the is_fashion and is_leather branch (→ HS 4203.20).
    # Without these, _FASHION_RE would not match and the product would fall to
    # UNCLASSIFIED when the category is blank or "other".
    "mitten", "mittens", "mitt", "mitts",
    "hat", "hats", "brooch", "brooches", "headband", "headbands",
)
_BAG_RE = _make_word_re(
    "bag", "bags", "handbag", "handbags", "purse", "purses",
    "tote", "totes", "clutch", "clutches", "satchel", "satchels",
    "backpack", "backpacks", "rucksack", "rucksacks",
    "briefcase", "briefcases",
    # Wallets and coin purses are personal goods containers (HS 4202),
    # not clothing accessories (HS 6217).  They are intentionally excluded
    # from _FASHION_RE so leather wallets route to the 4202 branch.
    "wallet", "wallets",
    "pouch", "pouches",
    "crossbody", "crossbodies",
    # Hyphenated form is common in supplier descriptions (e.g. "leather cross-body").
    # Without it, products that omit the word "bag" fall through to UNCLASSIFIED.
    "cross-body", "cross-bodies",
)
_FREE_MARKER_RE = re.compile(
    r'\b(?:fragrance|perfume)[-–— ]free\b'                          # fragrance-free, perfume free, etc.
    r'|\b(?:no|without)\s+(?:added\s+)?(?:fragrances?|perfumes?)\b' # no fragrance/fragrances, no added fragrance
    r'|\bunscented\b'                                                # unscented
)
# Restricted pattern for material-field perfume detection.  Deliberately excludes
# bare "fragrance" / "fragrances" because those are the standard INCI ingredient
# names that appear in virtually every fragranced cosmetic material list
# ("aqua, glycerin, fragrance") and would otherwise cause face creams, body
# lotions, and similar beauty products to be misclassified as perfumes.  Only
# compound forms ("fragrance compounds", "fragrance oil") and unambiguous product-
# type terms (perfume, cologne, eau de …) are matched in material fields.
_PERFUME_MATERIAL_RE = re.compile(
    r'\b(?:perfumes?|colognes?|aftershaves?'
    r'|eau[ -]de[ -](?:parfum|toilette|cologne)'
    r'|fragrance\s+(?:compounds?|oils?|bases?|concentrates?)'
    r')\b'
)
# Preceding qualifiers that indicate a synthetic imitation rather than the genuine
# material.  These complement the negative-lookahead approach used in _SILK_RE and
# _LEATHER_RE (which only catch following modifiers like "silk-effect", "leather-look")
# by also catching constructions like "faux leather", "vegan leather", "PU leather",
# "synthetic silk", "bamboo silk" (bamboo viscose) — all of which would otherwise
# pass through the duty-code upgrade branches and attract the wrong (higher) duty rates.
# Novel bio-based leather alternatives (apple, pineapple, mushroom, cactus, cork, bio,
# bamboo, microfibre) are classified as non-leather (HS 4202.29 at 3.7%, not 16%)
# because UK customs does not accept them as "leather" for tariff purposes.
_FAUX_SILK_RE = re.compile(
    r'\b(?:faux|vegan|synthetic|artificial|imitation|fake|bamboo)[-\s]+silks?\b'
    r'|\bman[-\s]?made[-\s]+silks?\b'
)
_FAUX_LEATHER_RE = re.compile(
    r'\b(?:faux|vegan|synthetic|artificial|imitation|fake|pu|polyurethane|eco'
    r'|bio|apple|pineapple|mushroom|cactus|cork|bamboo|microfibre|microfiber)[-\s]+leathers?\b'
)
# "Bonded leather" and "recycled leather" (both HS 4115.10 composition/reconstituted
# leather) are treated as genuine leather by UK customs and attract the same duty rates
# as full-grain leather (HS 4202.21/4202.31 at 16%, HS 4203.29 at 3.7%).  They must NOT
# be suppressed by _FAUX_LEATHER_RE — keeping either there would set is_leather=False and
# under-declare duty by ~12 pp (e.g. routing a recycled leather wallet to HS 4202.29 at
# 3.7% instead of HS 4202.31 at 16%).  "bonded" and "recycled" are omitted from the faux
# alternation; _LEATHER_RE and the segment-level faux/genuine checks handle them correctly.
# Explicit "genuine / real / authentic" qualifiers in the same material segment
# override a co-present faux marker.  This handles supplier material strings that
# list both materials without a separator, e.g. "genuine leather and faux leather
# trim" — the genuine qualifier must win so the item is not misclassified as
# non-leather (and thus under-declared at 3.7% duty instead of 16%).
_GENUINE_LEATHER_RE = re.compile(r'\b(?:genuine|real|authentic)[-\s]+leathers?\b')
_GENUINE_SILK_RE = re.compile(r'\b(?:genuine|real|authentic)[-\s]+silks?\b')
# Matches wallet and coin-purse product types.  Within the leather-bag branch these
# route to HS 4202.31 (leather outer surface, small articles such as wallets and
# coin purses) rather than 4202.21 (handbags), correcting a ~12 pp duty-rate error.
# Coin purse: both hyphenated and spaced forms are matched ("coin-purse", "coin purse").
# Non-leather coin purses (textile/plastic outer) attract 4202.32 instead, but they
# never reach this branch (is_leather is False for them) and route to elif is_bag.
# billfold: American English synonym for a flat wallet (HS 4202.31).
# card holder / cardholder / card case: small articles designed to carry business or
# payment cards are HS 4202.31 small leather articles, not HS 4202.21 handbags.
_WALLET_RE = re.compile(
    r'\bwallets?\b'
    r'|\bcoin[-\s]+purses?\b'
    r'|\bbillfolds?\b'
    r'|\bcardholders?\b'
    r'|\bcard[-\s]+(?:holder|holders|case|cases|wallet|wallets|purse|purses)\b'
)
# Matches gloves and mittens for the HS 4203.20 sub-branch of leather fashion
# accessories.  "glove"/"gloves" are also in _FASHION_RE; the separate pattern
# lets the leather-accessories branch distinguish HS 4203.20 (gloves) from
# HS 4203.29 (other leather accessories such as belts and bandoliers) without
# repeating the regex inline in the classifier function.
_GLOVE_RE = re.compile(r'\bgloves?\b|\bmittens?\b|\bmitts?\b')
_EURO_DECIMAL_RE = re.compile(r',\d{1,2}\Z')
_PERFUME_RE = re.compile(
    r'\b(?:perfumes?|fragrances?|colognes?|aftershaves?'
    r'|eau[ -]de[ -](?:parfum|toilette|cologne))\b'
)
# Non-perfume products whose description may contain "fragrance" as a modifier
# or ingredient name rather than as a product-type term.  Matched against desc
# to suppress false is_perfume signals for candles, diffusers, and fragrance oils,
# which are HS 3406/3307/3302 respectively, not HS 3303 toilet waters.
# The ingredient-context alternatives ("with fragrances", "added fragrances", etc.)
# prevent cosmetic descriptions such as "moisturizing lotion with fragrances" from
# being misclassified as perfume.  The bare "fragrances" term in _PERFUME_RE is
# intentionally broad (a product titled "Fragrances Gift Set" IS a perfume product),
# so suppression is applied here via context rather than by excluding the term from
# _PERFUME_RE itself.  The "with/added/enriched with/infused with" prefixes are
# unambiguous ingredient-list markers that never introduce perfume product names.
_FRAGRANCE_NON_PERFUME_RE = re.compile(
    r'\bfragrances?\s+(?:candle|candles|diffuser|diffusers|oil|oils|lamp|lamps|wax|warmer|warmers)\b'
    r'|\b(?:scented\s+candle|scented\s+candles|reed\s+diffuser|reed\s+diffusers'
    r'|wax\s+melt|wax\s+melts|oil\s+burner|oil\s+burners|aromatherapy\s+diffuser)\b'
    r'|\b(?:enriched\s+with|infused\s+with|with|added)\s+'
    r'(?:(?:natural|synthetic|artificial|floral|fruity|citrus|botanical|herbal)\s+)?fragrances?\b'
)
# Unambiguous perfume product-type terms (eau de parfum/toilette/cologne, aftershave,
# cologne, perfume).  Used to override _FRAGRANCE_NON_PERFUME_RE when it fires on a
# description that also names the product as an actual toilet water: e.g.
# "Eau de Parfum with Fragrance" must classify as HS 3303, not UNCLASSIFIED.
# Bare "fragrances?" is excluded because it is also an INCI ingredient-list word
# and would disable the suppressor on "moisturizing lotion with fragrances".
_STRONG_PERFUME_PRODUCT_RE = re.compile(
    r'\b(?:perfumes?|eau[ -]de[ -](?:parfum|toilette|cologne)|aftershaves?|colognes?)\b'
)
# Pre-compiled patterns to strip polysemous words for culinary vs confection disambiguation.
_TRUFFLE_WORD_RE = re.compile(r'\btruffles?\b')
# "caramel" / "caramels" appear both as chocolate confections and as culinary flavour
# descriptors (e.g. "caramel truffle oil", "caramel sauce").  Used alongside
# _TRUFFLE_WORD_RE in the culinary-truffle guard to suppress is_confectionery when
# the only confectionery signals in a description are "caramel" + "truffle" words and
# a culinary-context term is also present.
_CARAMEL_WORD_RE = re.compile(r'\bcaramels?\b')
# Culinary truffle (Tuber genus fungi) context: species qualifiers ("black truffle",
# "white truffle") or preparation/ingredient terms ("truffle oil", "truffle pasta").
# Used to suppress is_confectionery when "truffle"/"truffles" is the sole confectionery
# signal but the product is clearly a food ingredient, not a chocolate confection.
_TRUFFLE_CULINARY_RE = re.compile(
    r'\b(?:black|white|summer|winter|perigord|burgundy|fresh|dried)\s+truffles?\b'
    r'|\btruffles?\s+(?:oil|oils|sauce|sauces|paste|pastes|salt|shavings?|carpaccio|vinaigrette)\b'
    r'|\btruffles?\b.*\b(?:oil|sauce|paste|risotto|pasta|mushroom|mushrooms)\b'
    r'|\b(?:oil|sauce|paste|risotto|pasta|mushroom|mushrooms)\b.*\btruffles?\b'
)
_SCARF_RE = re.compile(r'\b(?:scarf|scarfs|scarves|shawl|shawls)\b')
# Engineering/woodworking "scarf": a scarf joint / scarf weld / scarf plane is a
# structural splice, not a textile.  These would otherwise route "scarf joint
# cutters" to HS 621490 (textile scarves, 12% duty) with 0.72 confidence.
# Garment-construction "shawl": shawl collar / shawl lapel / shawl neckline are
# structural garment design elements (a folded lapel style), not textile shawls.
# Without this guard a "silk shawl collar blazer" would be misclassified as a
# silk scarf (HS 621410, 8% duty) instead of remaining UNCLASSIFIED for review.
_SCARF_TECHNICAL_RE = re.compile(
    # _SCARF_RE matches scarf|scarfs|scarves, so the technical guard must
    # cover all three forms.  The original scarfs? missed "scarves", leaving
    # descriptions like "scarves joint cutter" to be misclassified as HS 6214
    # textile scarves (12% duty) instead of being suppressed.
    # `cutter|cutters|router|routers|bit|bits` added to the forward alternation:
    # "scarf cutter tool" / "scarf router bit" are woodworking tools and must
    # be suppressed even when the bare noun (without "joint") precedes the tool
    # keyword.  Without this addition "scarf cutter" (no "joint") would pass the
    # guard and be misclassified as HS 621490 (textile scarves, 12% duty).
    # `jointing` added to both forward and reverse alternations: "scarf jointing"
    # is the gerund/present-participle form of the woodworking technique (e.g.
    # "scarf jointing tool", "scarf jointing jig").  The noun form "joint" was
    # already present, but "jointing" is a distinct word token and would otherwise
    # pass the guard, routing "scarf jointing jig" to HS 621490 at 12% duty.
    # `[-\s]+` used instead of `\s+` so hyphenated woodworking forms such as
    # "scarf-joint", "scarf-cutter", and "joint-scarf" are also suppressed.
    # The shawl sub-pattern already used `[-\s]+`; the scarf patterns now match.
    # NOTE: `ring|rings` is absent from BOTH forward and reverse patterns.
    # "ring scarf" / "rings scarf" name a circular textile accessory that IS a
    # genuine scarf and must NOT be suppressed.
    # "scarf ring" is a fashion clasp/holder for scarves (HS 6217 accessory) and
    # must also not be suppressed — including ring|rings in the forward alternation
    # would incorrectly route it to UNCLASSIFIED instead of a textile code.
    r'\b(?:scarf|scarfs|scarves)[-\s]+(?:joint|joints|jointing|weld|welds|cut|cuts|cutter|cutters|plane|planes|router|routers|bit|bits)\b'
    r'|\b(?:joint|joints|jointing|weld|welds|cut|cuts|cutter|cutters|plane|planes|router|routers|bit|bits)[-\s]+(?:scarf|scarfs|scarves)\b'
    r'|\bshawl[-\s]+(?:collar|lapel|neckline|neck)\b'
)
# "Scarf ring" / "scarfs ring" / "scarves ring" / "shawl ring" / "shawls ring" names
# a fashion clasp or holder worn to secure or style a scarf or shawl — it is a
# clothing accessory (HS 6217.90), not a scarf (HS 6214).  All five noun forms are
# matched to stay consistent with _SCARF_RE, which also covers scarf|scarfs|scarves
# and shawl|shawls: a shawl pin/clasp is the same type of accessory as a scarf ring
# and must route to HS 621790, not HS 621490 (scarves, 12% duty).
# Only the "scarf/shawl BEFORE ring/rings" word order is matched: "ring scarf" /
# "ring shawl" names an infinity/circular scarf (a genuine scarf) and must NOT be
# suppressed.
# Unlike _SCARF_TECHNICAL_RE (which also prevents the fashion branch by setting
# _scarf_technical=True and triggering `not _scarf_technical` guards), this pattern
# only suppresses is_scarf, leaving the fashion branch free to fire and route to
# HS 621790.
_SCARF_RING_RE = re.compile(r'\b(?:scarf|scarfs|scarves|shawl|shawls)[-\s]+rings?\b')
# Negative-lookahead excludes compound modifiers such as "silk-effect", "silk-like",
# "leather-look", "leather-feel", etc. which describe synthetic imitations rather
# than the genuine material, preventing false duty-code upgrades for polyester/PU goods.
# s? covers the plural ("silks", "leathers") which appears in supplier-facing material
# fields (e.g. "woven silks", "fine leathers") and bulk CSV exports.
_SILK_RE = re.compile(r'\bsilks?\b(?![-\s]+(?:effect|like|look(?:ing)?|feel|finish|touch|screen|road)\b)')
_LEATHER_RE = re.compile(r'\bleathers?\b(?![-\s]+(?:look(?:ing)?|like|effect|feel|finish|touch)\b)')
# Compiled separator for splitting material fields on commas, semicolons, or
# forward slashes.  Slash-separated compositions (e.g. "leather/suede",
# "50% cotton / 50% polyester") are common in supplier data exports and must
# be split so per-segment faux/genuine-material detection works correctly.
_MAT_SEP_RE = re.compile(r'[,;/]')
# ISO 3166-1 alpha-2: exactly two ASCII letters.  Used to warn operators when the
# origin field contains a country name or non-standard abbreviation (e.g. "Italy",
# "UK", "CHN") rather than the two-letter code required on UK customs declarations.
_ORIGIN_ALPHA2_RE = re.compile(r'^[A-Za-z]{2}$')

# Threshold at or above which items attract additional customs scrutiny
HIGH_VALUE_THRESHOLD = 1000.0

# Valid risk levels
RISK_GREEN = "GREEN"
RISK_AMBER = "AMBER"
RISK_RED = "RED"

# Review queue status values
STATUS_PENDING = "Pending review"
STATUS_APPROVED = "Approved"
STATUS_OVERRIDDEN = "Overridden — pending analyst"

# Columns produced by classify_product — used to drop conflicts before bulk concat
RESULT_COLUMNS = frozenset({"hs6", "uk_code", "confidence", "risk", "duty", "vat", "explanation"})

# Sentinel values used in result rows
ERROR_CODE = "ERROR"
UNCLASSIFIED_CODE = "UNCLASSIFIED"

# Columns pulled from a classified result_df when populating the review queue
# during bulk upload.  Defined at module level as a tuple (immutable constant)
# so the object is created once and cannot be accidentally mutated at call sites.
# Note: pandas treats a bare tuple as a MultiIndex key, so _BULK_QUEUE_COLS_LIST
# (a pre-built list) is used at call sites — building it once here avoids a
# repeated tuple-to-list conversion inside _process_bulk_upload.
_BULK_QUEUE_COLS = ("description", "material", "value", "uk_code", "confidence", "explanation", "risk")
_BULK_QUEUE_COLS_LIST: list[str] = list(_BULK_QUEUE_COLS)

# Maximum number of distinct (desc, material, category, high_value) tuples held in
# the classification cache.  Origin is excluded from the key because classification
# logic is identical regardless of origin — only the explanation note differs, and
# that is appended in the classify_product wrapper outside the cache.  Covers the
# vast majority of real-world SKU catalogues while keeping memory bounded to roughly
# 4 MB worst-case.
_CACHE_MAX_SIZE = 4096

# Hard ceiling on the number of data rows accepted in a single bulk CSV upload.
# Raising this also requires adjusting the nrows sentinel in _process_bulk_upload.
_MAX_BULK_ROWS = 5000

# Valid category values accepted by the classifier.  Empty string is included so
# that rows with a blank category field are treated as "other" (keyword-only
# classification) rather than triggering a spurious unknown-category warning.
# Defined at module level as a frozenset so it is created once at import time and
# is not reallocated on every _process_bulk_upload call.
_VALID_CATEGORIES = frozenset({"fashion_accessories", "bags", "beauty", "food", "other", ""})


def _parse_value(raw: Any) -> tuple[float, str]:
    """Convert raw value to (normalised_float, warning_message).

    The warning is non-empty only when the raw input was absent or invalid
    and has been defaulted to 0.0.
    Handles common CSV formats: "£1,250.00", "$500", "1,000.50",
    "GBP 250", "250 USD", "EUR1250,00", "1,250,000", "£12,345,678.90".
    """
    # bool subclasses int, so float(True)==1.0 would silently produce a misleading
    # £1 value.  np.bool_ is not a subclass of Python bool in any NumPy version
    # (it subclasses np.generic); both are listed explicitly in the isinstance tuple
    # so the guard is correct across all supported NumPy versions.
    if isinstance(raw, (bool, np.bool_)):
        return 0.0, " Warning: declared value was not a number; defaulted to £0 for risk assessment."
    # pd.NaT and pd.NA are not bool, not str, and float() raises TypeError on them.
    # Catch both explicitly so callers get a clear "missing" warning rather than
    # falling through to the generic exception handler which would still return 0.0
    # but with the less informative "could not be parsed" message.
    # pd.NA is the pandas nullable-extension NA (distinct from pd.NaT and np.nan).
    if raw is pd.NaT or raw is pd.NA:
        return 0.0, " Warning: declared value was missing; defaulted to £0 for risk assessment."
    if isinstance(raw, str):
        # Strip currency symbols and ISO 4217 text codes in one pass; strip()
        # afterward removes any whitespace left between the code and the number
        # (e.g. "GBP 250" → "GBP 250" → sub → " 250" → strip → "250").
        s = _VALUE_STRIP_RE.sub('', raw.strip()).strip()
        if not s:
            return 0.0, " Warning: declared value was missing; defaulted to £0 for risk assessment."
        # U+002D (ASCII hyphen-minus) is the common case; also catch U+2212
        # (Unicode MINUS SIGN), U+2013 (EN DASH), and U+2014 (EM DASH), all used
        # by some ERP and spreadsheet exports for negative currency values.  Without
        # these, "−1250", "–1250", or "—1250" would fall through to float() which
        # raises ValueError, producing the generic "could not be parsed" warning
        # rather than the more informative "negative value" warning.
        if s[:1] in ('-', '−', '–', '—'):
            return 0.0, " Warning: declared value was negative; defaulted to £0 for risk assessment."
        # Strip a leading '+' before any structural checks: some ERP systems export
        # positive values with an explicit '+' sign (e.g. "+1,250,000", "+1.250.000",
        # "+1.250,00").  float() natively accepts a leading '+', so stripping it here
        # only affects the isdecimal() and length guards in every branch below — the
        # final parsed numeric value is identical to the unstripped form.
        s = s.lstrip('+')
        # A bare '+' (with no digits) becomes empty after lstrip; treat it as a
        # missing value rather than letting it fall through to float('') and
        # producing the less informative "could not be parsed" message.
        if not s:
            return 0.0, " Warning: declared value was missing; defaulted to £0 for risk assessment."
        # Re-check for a negative sign after stripping the leading '+': a value
        # like '+−250' (ERP '+' prefix followed by Unicode minus U+2212), '+–250'
        # (en dash U+2013), or '+—250' (em dash U+2014) would pass the first
        # negative check above (s[:1] == '+') and reveal the Unicode sign only after
        # lstrip.  float() raises ValueError on these characters, so without this
        # re-check the error path would return "could not be parsed" instead of the
        # more informative "negative value" warning.
        if s[:1] in ('-', '−', '–', '—'):
            return 0.0, " Warning: declared value was negative; defaulted to £0 for risk assessment."
        # Detect European decimal format: comma followed by 1–2 digits at end,
        # with exactly one comma (e.g. "1.250,00" → "1250.00"). The single-comma
        # guard prevents "1,250,00" (two commas, a common typo) from matching the
        # Euro branch and producing the unparseable "1.250.00". Otherwise treat
        # commas as UK/US thousands separators (e.g. "1,250.00" → "1250.00").
        comma_count = s.count(',')
        dot_count = s.count('.')
        if comma_count > 1:
            # Multiple commas are valid as UK/US thousands separators only when
            # every inter-comma group is exactly 3 digits and the leading group
            # is 1–3 digits (e.g. "1,250,000" → 1250000; "1,250,000.50" → 1250000.5).
            # Anything else (e.g. "1,2,345", "1,250,50") is genuinely ambiguous.
            # Without this check, large declared values like "£1,250,000" were
            # silently defaulted to £0, causing HIGH_VALUE_THRESHOLD to be missed
            # and risk ratings to be under-reported.
            _mparts = s.split(',')
            _last_dot = _mparts[-1].find('.')
            _last_base = _mparts[-1][:_last_dot] if _last_dot != -1 else _mparts[-1]
            _last_dec = _mparts[-1][_last_dot + 1:] if _last_dot != -1 else ''
            # The leading '+' was already stripped from s above; lstrip('+') here
            # is a no-op and is kept only as a belt-and-suspenders guard so that
            # this branch remains self-contained if the call site ever changes.
            _mparts0 = _mparts[0].lstrip('+')
            if (
                _mparts0.isdecimal()
                and 1 <= len(_mparts0) <= 3
                and int(_mparts0) != 0   # "0,000,000" is not a valid UK/US large-number format
                and not (len(_mparts0) > 1 and _mparts0[0] == '0')  # "01,xxx,xxx" has a non-standard leading zero
                and all(len(p) == 3 and p.isdecimal() for p in _mparts[1:-1])
                and len(_last_base) == 3
                and _last_base.isdecimal()
                and (_last_dec == '' or _last_dec.isdecimal())
            ):
                # Strip commas; the elif/else chain below is skipped because
                # no elif condition can match when comma_count > 1.
                s = s.replace(',', '')
            else:
                return 0.0, " Warning: declared value format is ambiguous (multiple commas); defaulted to £0 for risk assessment."
        elif dot_count >= 2 and comma_count == 0:
            # European notation: multiple periods as thousands separators with no
            # decimal part (e.g. "1.250.000" → 1250000). A single period is still
            # treated as a decimal point by the UK/US path below.
            # Only strip when every segment is all-digits and exactly 3 chars
            # (except the leading group which may be 1–3 digits); a trailing
            # 2-digit group (e.g. "1.250.00") or any non-digit segment is
            # ambiguous — warn rather than produce a wrong result.
            parts = s.split('.')
            if (
                parts[0].isdecimal()
                and len(parts[0]) <= 3
                and int(parts[0]) != 0   # "0.000.000" is not a valid European thousands format
                and not (len(parts[0]) > 1 and parts[0][0] == '0')  # "01.xxx.xxx" has a non-standard leading zero
                and all(len(p) == 3 and p.isdecimal() for p in parts[1:])
            ):
                s = s.replace('.', '')
            else:
                return 0.0, " Warning: declared value format is ambiguous (mixed dot groups); defaulted to £0 for risk assessment."
        elif comma_count == 1 and _EURO_DECIMAL_RE.search(s):
            # Genuine European decimal format: integer part may contain dots only
            # as thousands separators, where each dot-separated group is exactly
            # 3 digits (e.g. "1.250,00" → 1250.00, "1.250.000,99" → 1250000.99).
            # Reject patterns like "1.2,34" where a dot-before-comma integer part
            # has non-3-digit groups — these are ambiguous and bypass the dot-
            # before-comma guard in the else branch.
            ci = s.index(',')
            integer_part = s[:ci]
            if '.' in integer_part:
                int_segs = integer_part.split('.')
                if not (
                    int_segs[0].isdecimal()
                    and 1 <= len(int_segs[0]) <= 3
                    # Mirror the multi-dot branch guard: "0.250,99" is not a valid
                    # European thousands+decimal format (a leading-zero thousands group
                    # is never emitted by any standard ERP) and must be flagged as
                    # ambiguous rather than silently parsed as 250.99.
                    and int(int_segs[0]) != 0
                    # Mirror the multi-comma and multi-dot branch guards: "01.250,99"
                    # has a non-standard leading zero in the first thousands group
                    # and must also be rejected as ambiguous.
                    and not (len(int_segs[0]) > 1 and int_segs[0][0] == '0')
                    and all(len(p) == 3 and p.isdecimal() for p in int_segs[1:])
                ):
                    return 0.0, " Warning: declared value format is ambiguous (non-standard European notation); defaulted to £0 for risk assessment."
            s = s.replace('.', '').replace(',', '.')
        else:
            # UK/US path: commas are thousands separators.  Warn on two non-standard
            # patterns: (a) dot-before-comma without a recognised Euro decimal suffix
            # (e.g. "1.250,000" — the Euro decimal pattern only catches 1-2 digit
            # tails, so a 3-digit tail like ",000" falls through here); (b)
            # comma-before-dot with a non-3-digit inter-separator group (e.g. "1,50.00").
            if comma_count == 1 and dot_count == 1:
                ci = s.index(',')
                di = s.index('.')
                if di < ci:
                    # Dot precedes comma without a matching Euro decimal suffix — ambiguous.
                    return 0.0, " Warning: declared value format is ambiguous (dot before comma without standard decimal suffix); defaulted to £0 for risk assessment."
                # Leading group must be 1–3 non-zero digits with no leading zero
                # (e.g. "1,250.00" is valid; "1234,567.89" has a 4-digit leading group;
                # "01,250.00" has a leading zero — both are non-standard).
                _leading = s[:ci]
                if not (_leading.isdecimal() and 1 <= len(_leading) <= 3 and int(_leading) != 0
                        and not (len(_leading) > 1 and _leading[0] == '0')):
                    return 0.0, " Warning: declared value format is ambiguous (non-standard digit grouping); defaulted to £0 for risk assessment."
                _inter = s[ci + 1:di]
                if not (len(_inter) == 3 and _inter.isdecimal()):
                    return 0.0, " Warning: declared value format is ambiguous (non-standard digit grouping); defaulted to £0 for risk assessment."
            elif comma_count == 1 and dot_count == 0:
                # Single comma, no decimal point: treat as UK/US thousands separator only
                # when the leading group is 1–3 non-zero digits and the trailing group is
                # exactly 3 digits (e.g. "1,250" → 1250, "12,500" → 12500).  Otherwise
                # warn: "1234,567" has a 4-digit leading group; "1,25" has a 2-digit
                # trailing group — both are non-standard and could be misread.
                ci = s.index(',')
                _leading = s[:ci]
                _trailing = s[ci + 1:]
                if not (
                    _leading.isdecimal()
                    and 1 <= len(_leading) <= 3
                    and int(_leading) != 0
                    and not (len(_leading) > 1 and _leading[0] == '0')  # "01,xxx" is non-standard
                    and _trailing.isdecimal()
                    and len(_trailing) == 3
                ):
                    return 0.0, " Warning: declared value format is ambiguous (non-standard digit grouping); defaulted to £0 for risk assessment."
            elif comma_count == 0 and dot_count == 1:
                # Single dot with exactly 3 decimal digits is ambiguous ONLY when the
                # integer part is non-zero AND has at most 3 digits: "1.250" could be
                # £1.25 (decimal) or £1,250 (European thousands), differing by a factor
                # of 1,000 and potentially flipping a £1,250 item below
                # HIGH_VALUE_THRESHOLD.  When the integer part is "0" ("0.250", "0.999")
                # the European interpretation would require a leading-zero thousands group
                # ("0250"), which no standard ERP uses; treat it unambiguously as a plain
                # decimal (e.g. "0.250" = £0.25).
                # When the integer part has 4+ digits (e.g. "1250.000") the European
                # thousands-separator interpretation is impossible — a single separator
                # can only precede a 3-digit group with a 1-3 digit leading segment
                # (e.g. "1.250", "12.250", "123.250").  Parse these unambiguously.
                # Mirrors the guard in the multi-comma branch (int(_mparts[0]) != 0)
                # and the multi-dot branch (int(parts[0]) != 0).
                di = s.index('.')
                pre_dot = s[:di]
                post_dot = s[di + 1:]
                if (
                    pre_dot.isdecimal()
                    and 1 <= len(pre_dot) <= 3
                    and len(post_dot) == 3
                    and post_dot.isdecimal()
                    and int(pre_dot) != 0
                ):
                    return 0.0, (
                        " Warning: declared value format is ambiguous"
                        " (a single dot followed by exactly 3 digits could be a European"
                        " thousands separator, e.g. '1.250' = £1,250, or a decimal point,"
                        " e.g. '1.250' = £1.25); defaulted to £0 for risk assessment."
                    )
            s = s.replace(',', '')
        cleaned = s
    else:
        cleaned = raw
    try:
        v = float(cleaned)
    except (TypeError, ValueError):
        try:
            # bool() raises ValueError for array-like results (e.g. raw=[250, 300]);
            # that is caught here so the function never propagates an exception.
            is_missing = bool(pd.isna(raw))
        except (TypeError, ValueError):
            is_missing = raw is None
        msg = (
            " Warning: declared value was missing; defaulted to £0 for risk assessment."
            if is_missing
            else " Warning: declared value could not be parsed; defaulted to £0 for risk assessment."
        )
        return 0.0, msg
    if math.isnan(v):
        return 0.0, " Warning: declared value was missing; defaulted to £0 for risk assessment."
    if math.isinf(v):
        return 0.0, " Warning: declared value was non-finite; defaulted to £0 for risk assessment."
    if v < 0.0:
        return 0.0, " Warning: declared value was negative; defaulted to £0 for risk assessment."
    return round(v, 2), ""


def _is_normalised_float(value: Any) -> bool:
    """Return True when value is already a finite, non-negative number.

    Used as a fast-path guard to skip a redundant _parse_value round-trip when
    the caller (e.g. classify_row) has already parsed the value via _parse_value.
    Accepts Python float, int, and numpy numeric types (e.g. np.float64) that are
    coercible to float — but not bool/np.bool_ or str.  bool subclasses int;
    np.bool_ is not a subclass of Python bool (it subclasses np.generic).
    Both are listed explicitly so the guard is correct across all NumPy versions.
    """
    if isinstance(value, (bool, np.bool_, str)):
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v >= 0


def _normalise_value(value: Any) -> float:
    """Convert value to a finite, non-negative float rounded to pence."""
    if _is_normalised_float(value):
        return round(float(value), 2)
    v, _ = _parse_value(value)
    return v


def _safe_str(v: Any) -> str:
    """Convert a value to string, returning empty string for NaN/None."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    # Identity checks are cheaper than the pd.isna() function call; cover the two
    # pandas NA sentinels that are not caught by the None check above.
    if v is pd.NaT or v is pd.NA:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def classify_product(
    description: str,
    material: str,
    origin: str,
    category: str,
    value: float | str | int,
) -> dict[str, Any]:
    """Normalise inputs then delegate to the cached implementation."""
    v = _normalise_value(value)
    # _safe_str handles None, np.nan, pd.NA, and all other non-string types that
    # (x or "") does not: np.nan is truthy, so (np.nan or "") returns np.nan and
    # np.nan.strip() raises AttributeError; pd.NA raises TypeError on boolean eval.
    origin_upper = _safe_str(origin).strip().upper()
    if not origin_upper:
        origin_note = " Warning: country of origin not declared — required for customs clearance."
    elif not _ORIGIN_ALPHA2_RE.match(origin_upper):
        # Non-standard: country name ("Italy"), 3-letter code ("CHN"), or common
        # unofficial abbreviation ("UK" — the ISO code for United Kingdom is "GB").
        origin_note = (
            f" Warning: country of origin '{origin_upper}' does not appear to be a valid"
            " ISO 3166-1 alpha-2 code (two letters, e.g. GB, DE, CN) — verify before submission."
        )
    else:
        origin_note = f" Country of origin: {origin_upper}."
    # Return a shallow copy so callers cannot mutate the lru_cache entry.
    # Origin is handled here (outside the cache) so products from different countries
    # with identical descriptions/materials/categories share the same cache entry.
    result = dict(_classify_product_cached(
        _safe_str(description).strip().lower(),
        _safe_str(material).strip().lower(),
        _safe_str(category).strip().lower(),
        v >= HIGH_VALUE_THRESHOLD,
    ))
    result["explanation"] += origin_note
    return result


@functools.lru_cache(maxsize=_CACHE_MAX_SIZE)
def _classify_product_cached(desc: str, material_lower: str, category_lower: str, high_value: bool) -> types.MappingProxyType:
    # high_value is a bool; using it instead of the raw value means products that
    # share the same description/material/category and the same high-value status
    # hit the same cache entry regardless of exact declared price.  Origin is NOT
    # part of the key — classification logic is identical across origins; only the
    # explanation note differs and that is appended by classify_product after the
    # cache lookup.
    hv_note = " High declared value flagged for additional customs scrutiny." if high_value else ""
    # Pre-computed once so every subsequent `not category_lower` reference is a
    # variable read rather than a Python truthiness evaluation on a string.
    _no_category: bool = not category_lower

    # Pre-compute all keyword flags once to avoid redundant regex evaluation.
    # _SCARF_TECHNICAL_RE excludes engineering/woodworking uses of "scarf" (e.g.
    # "scarf joint cutter") and garment-construction uses of "shawl" (e.g.
    # "shawl collar blazer", "shawl lapel jacket") — neither are textile articles
    # and both must not route to HS 6214 (scarves, 12% duty).
    # _scarf_technical is tracked separately so the is_fashion branches can also
    # guard against it: when a scarf/shawl word was present but suppressed (e.g.
    # "shawl collar blazer" with category="fashion_accessories"), routing to
    # HS 621790 is just as wrong as routing to HS 621410 — the item should remain
    # UNCLASSIFIED for manual review regardless of the category field.
    _scarf_raw = bool(_SCARF_RE.search(desc))
    _scarf_technical = _scarf_raw and bool(_SCARF_TECHNICAL_RE.search(desc))
    # _SCARF_RING_RE matches "scarf ring" / "scarves ring" / "shawl ring" (fashion
    # clasps/holders, HS 6217) but NOT "ring scarf" / "ring shawl" (infinity scarves,
    # HS 6214).  Setting is_scarf=False for these descriptions lets the fashion branch
    # fire (HS 621790) rather than the scarf branch (HS 621490).  _scarf_technical is
    # not set, so the fashion branch is not additionally blocked — the item is a
    # legitimate clothing accessory.
    _scarf_ring = _scarf_raw and bool(_SCARF_RING_RE.search(desc))
    is_scarf = _scarf_raw and not _scarf_technical and not _scarf_ring
    # Material is the authoritative source for composition.  Only fall back to
    # description when the material field was not supplied, so that terms like
    # "silk-effect polyester" or "leather-look PU" in a description do not
    # trigger the silk/leather duty codes when the actual material differs.
    # _FAUX_SILK_RE / _FAUX_LEATHER_RE guard against preceding qualifiers
    # ("faux leather", "vegan leather", "synthetic silk", "PU leather", etc.)
    # which would otherwise pass through _SILK_RE / _LEATHER_RE unchanged and
    # attract the wrong (higher) duty-code branches.
    # Material fields from ERP/supplier systems often list components separated by
    # commas (e.g. "faux silk lining, genuine silk outer shell").  Each segment is
    # checked independently so a faux qualifier in one segment does not suppress a
    # genuine-material signal in another.  The desc fallback keeps whole-string
    # matching since descriptions are free-text, not structured component lists.
    # _GENUINE_LEATHER_RE / _GENUINE_SILK_RE override the faux suppression within a
    # single unseparated segment that mentions both: "genuine leather and faux leather
    # trim" must still be flagged as genuine leather.
    _mat_segs = [_seg for _seg in (s.strip() for s in _MAT_SEP_RE.split(material_lower)) if _seg] if material_lower else []
    if _mat_segs:
        is_silk = False
        is_leather = False
        for _seg in _mat_segs:
            if not is_silk and _SILK_RE.search(_seg):
                if not _FAUX_SILK_RE.search(_seg) or _GENUINE_SILK_RE.search(_seg):
                    is_silk = True
            if not is_leather and _LEATHER_RE.search(_seg):
                if not _FAUX_LEATHER_RE.search(_seg) or _GENUINE_LEATHER_RE.search(_seg):
                    is_leather = True
            if is_silk and is_leather:
                break
    else:
        is_silk = bool(
            _SILK_RE.search(desc) and (
                not _FAUX_SILK_RE.search(desc) or _GENUINE_SILK_RE.search(desc)
            )
        )
        is_leather = bool(
            _LEATHER_RE.search(desc) and (
                not _FAUX_LEATHER_RE.search(desc) or _GENUINE_LEATHER_RE.search(desc)
            )
        )
    # Either "fragrance-free" or "perfume-free" in description or material negates
    # the product being a fragrance/perfume; both flags suppress ALL perfume signals
    # (including cologne, aftershave, eau-de) not just the keyword they name.
    # Description uses the full _PERFUME_RE (including bare "fragrance"/"fragrances"
    # as product-type words).  Material uses the narrower _PERFUME_MATERIAL_RE, which
    # excludes bare "fragrance"/"fragrances" because those are standard INCI ingredient
    # names in cosmetics — matching them would misclassify face creams and body lotions
    # as perfumes.  Compound forms ("fragrance compounds", "fragrance oil") and
    # product-type terms ("eau de parfum", "cologne") are still matched in material.
    # category_lower == "beauty" is intentionally NOT included: it is too broad and
    # would misclassify all cosmetics (face creams, lipstick, etc.) as perfumes.
    _free_marker = bool(
        _FREE_MARKER_RE.search(desc) or (material_lower and _FREE_MARKER_RE.search(material_lower))
    )
    # _FRAGRANCE_NON_PERFUME_RE guards "fragrance candle", "fragrance diffuser",
    # "fragrance oil" etc. from matching the bare "fragrance" alternative in
    # _PERFUME_RE.  These products are HS 3406/3307/3302, not HS 3303 toilet waters.
    # The suppressor is checked against both desc AND material_lower: if
    # _PERFUME_MATERIAL_RE fires solely on the material (e.g. material="fragrance oil
    # concentrate") without a perfume-type word in desc, omitting the material check
    # would leave the suppressor silent and misclassify the item as HS 3303.
    # _FRAGRANCE_NON_PERFUME_RE fires on "with fragrances" (and similar ingredient-list
    # phrases) to prevent cosmetics from being misclassified as perfume.  But if the
    # description also contains an unambiguous perfume product term (eau de parfum,
    # cologne, aftershave, perfume), the suppressor must not override it — otherwise
    # "Eau de Parfum with Fragrance" is incorrectly left as UNCLASSIFIED.
    # The override applies to desc only; material_lower suppressor remains unconditional.
    _frag_non_perfume_desc = bool(_FRAGRANCE_NON_PERFUME_RE.search(desc))
    is_perfume = not _free_marker and bool(
        _PERFUME_RE.search(desc) or (material_lower and _PERFUME_MATERIAL_RE.search(material_lower))
    ) and not bool(
        (_frag_non_perfume_desc and not _STRONG_PERFUME_PRODUCT_RE.search(desc))
        or (material_lower and _FRAGRANCE_NON_PERFUME_RE.search(material_lower))
    )
    # Non-fragrance beauty products (skincare, make-up, etc.) fall here.
    is_cosmetics = category_lower == "beauty" and not is_perfume
    # Only search desc, not material_lower: confectionery keywords such as "caramel",
    # "truffle", and "nougat" appear routinely as colour, texture, or ingredient
    # names in fashion and cosmetics material fields, and checking material_lower
    # would misroute those items to food classification.  desc is the authoritative
    # product-type signal; material_lower records physical composition.
    _conf_match = _CONFECTIONERY_RE.search(desc)
    is_confectionery = bool(_conf_match)
    # Culinary truffle guard: "truffle"/"truffles" is polysemous — it denotes both
    # a chocolate confection (standard-rated at 20% VAT) and Tuber genus fungi
    # (zero-rated food ingredient).  If "truffle"/"truffles" is the FIRST (and
    # potentially only) confectionery keyword and a culinary-context term is also
    # present, re-check whether any other confectionery keyword remains after
    # stripping the truffle words.  If not, suppress is_confectionery to prevent
    # "truffle oil" or "black truffle pasta" from attracting 20% VAT.
    # Secondary branch: "caramel" is also polysemous (confection AND culinary flavour
    # descriptor).  When "caramel" is the leftmost confectionery match (i.e. it appears
    # before "truffle" in the string) the original truffle check is skipped.  The
    # secondary branch handles this case: if the only confectionery signals are
    # "caramel" and "truffle" words, and a culinary-context term is present, suppress
    # is_confectionery.  Example: "caramel truffle oil" → culinary; contrast with
    # "truffle salt caramel" where "truffle" is leftmost and "caramel" survives
    # truffle-stripping, correctly preserving the confection classification.
    if is_confectionery and _TRUFFLE_CULINARY_RE.search(desc):
        _first_conf = _conf_match.group()
        if _first_conf in ('truffle', 'truffles') and not _CONFECTIONERY_RE.search(
            _TRUFFLE_WORD_RE.sub('', desc)
        ):
            is_confectionery = False
        elif _first_conf in ('caramel', 'caramels') and not _CONFECTIONERY_RE.search(
            _TRUFFLE_WORD_RE.sub('', _CARAMEL_WORD_RE.sub('', desc))
        ):
            is_confectionery = False
    is_fashion = category_lower == "fashion_accessories" or bool(_FASHION_RE.search(desc))
    # Pre-computed before is_food: bag-type keywords suppress the confectionery→food
    # path when category is blank — see the is_food definition below.
    _bag_keyword = bool(_BAG_RE.search(desc))
    # Confectionery keywords drive food classification only when the category is
    # blank (no signal) or explicitly "food".  Any non-empty category — whether a
    # known type like "bags"/"beauty" or an unknown bulk-CSV value like "electronics"
    # — is treated as a contradicting signal and suppresses the keyword override.
    # This prevents "chocolate-coloured sofa" (category: furniture) and
    # "chocolate gift bag" (category: bags) from being misclassified as food.
    # When category is blank, genuine-material signals (is_leather, is_silk),
    # fashion-item keywords (is_fashion), scarf/shawl keywords (_scarf_raw), and
    # bag-type keywords (_bag_keyword) also suppress confectionery food classification:
    # colour/texture names like "fudge brown", "toffee", and "chocolate" appear
    # routinely in fashion, textile, and bag product descriptions ("chocolate wallet",
    # "toffee belt", "toffee scarf") and should not override a clear product-type
    # signal.  _SCARF_RE is not a subset of _FASHION_RE (scarves are detected
    # separately), so _scarf_raw must be listed here explicitly to prevent "toffee
    # scarf" / "fudge shawl" with blank category from being routed to food (HS 210690,
    # 0% VAT) instead of scarves (HS 6214, 12% duty).
    # _scarf_raw (not is_scarf) is used here because is_scarf is False when
    # _scarf_technical or _scarf_ring suppresses it.  Using is_scarf would leave a
    # loophole: "chocolate scarf joint cutter" (_scarf_technical=True, is_scarf=False)
    # and "chocolate scarf ring" (_scarf_ring=True, is_scarf=False) would pass the
    # `not is_scarf` guard and be misclassified as food (HS 2106) based solely on a
    # confectionery colour word.  Any scarf/shawl word in the description — whether
    # it names a textile, a woodworking joint, or a clasp — is a non-food signal that
    # must suppress the confectionery→food path.
    # Similarly, _BAG_RE terms such as "wallet" are unambiguous container-product
    # signals that must not be overridden by a confectionery colour descriptor —
    # "chocolate wallet" with blank category must route to the bag branch (HS 4202),
    # not food.  When category="food" is set explicitly, the first path
    # (category_lower == "food") fires regardless of bag keywords, so that
    # "chocolate gift bag" with category="food" still routes to HS 2106 as intended.
    # category="food" always wins regardless of other flags.
    # is_perfume is excluded from the confectionery keyword path: "chocolate
    # perfume", "truffle cologne", "caramel eau de parfum", etc. with a blank
    # category contain confectionery keywords only as scent/flavour descriptors
    # and are perfume products (HS 3303), not food preparations (HS 2106).
    # Without this guard is_food=True suppresses the perfume branch and the
    # item is incorrectly classified as food at the wrong duty/VAT rates.
    is_food = category_lower == "food" or (
        is_confectionery and _no_category
        and not is_leather and not is_silk and not is_fashion and not _scarf_raw
        and not is_perfume
        and not _bag_keyword
    )
    # Bag detection: fashion_accessories, food (explicit), perfume, and beauty
    # override bag keywords.
    # fashion_accessories: "handbag charm" is an accessory, not a bag.
    # food: category="food" sets is_food=True via the first path above regardless
    # of bag keywords, so "chocolate gift bag" (category="food") routes to HS 2106.
    # When category is blank, bag keywords suppress the confectionery→food path
    # (see is_food above), so "chocolate gift bag" with blank category routes to
    # HS 4202 — the operator should set category="food" for actual food items.
    # perfume: "perfume gift bag" is a perfume product, not a travel bag — the same
    # reasoning as the is_food guard applies since elif is_bag fires before elif is_perfume
    # in the classification chain.  "cologne bag" or "eau de parfum gift bag" should route
    # to HS 3303 (perfume), not HS 4202.  Explicit bag-shaped perfume containers (e.g.
    # a perfume bottle in the shape of a bag) are edge-cases that require manual review
    # regardless, so routing to HS 3303 and flagging for analyst review is the safer default.
    # beauty/cosmetics: "face cream gift bag" or "skincare gift bag" with category="beauty"
    # is a cosmetics product (HS 3304, 6.5% duty), not a travel bag (HS 4202, 3.7% duty).
    # Without this guard elif is_bag fires before elif is_cosmetics in the chain and
    # under-declares duty by ~2.8 pp.  Both _bag_by_keyword and _bag_by_category carry
    # this guard; for _bag_by_category it is technically redundant (category_lower=="bags"
    # and "beauty" are mutually exclusive) but is kept for parity and future-proofing.
    # category="bags" only fires when description keywords do not indicate a fashion
    # accessory, preventing items like belts or scarves from being misrouted to bag
    # HS codes due to a miscategorised or imprecise category field.
    # Keyword path does NOT exclude is_fashion: "belt bag" / "clutch bag" descriptions
    # explicitly name a bag and should be classified as such even when a fashion keyword
    # ("belt", "clutch") is also present.  The category path uses the stricter guard
    # (not is_fashion) because category="bags" on an item whose description says only
    # "belt" is likely a data-entry error; the description is the authoritative signal.
    _bag_by_keyword = _bag_keyword and category_lower != "fashion_accessories" and not is_food and not is_perfume and not is_cosmetics
    # `not is_perfume` mirrors the same guard added to _bag_by_keyword: a product
    # with category="bags" but a clear perfume description (e.g. a data-entry error
    # where someone used "bags" for a "cologne gift set") should route to HS 3303,
    # not HS 4202, since elif is_bag fires before elif is_perfume in the chain.
    # `not is_cosmetics` is technically redundant here (category_lower=="bags" and
    # category_lower=="beauty" are mutually exclusive, so is_cosmetics cannot be True
    # when this branch evaluates).  It is kept for parity with _bag_by_keyword and
    # to ensure the guard remains correct if the category set ever expands.
    # `not _scarf_raw` (not `not is_scarf`): mirrors the same guard used in is_food
    # (line 824).  is_scarf is False for two suppressed cases — _scarf_technical
    # (e.g. "scarf joint cutter", a woodworking tool) and _scarf_ring (e.g. "scarf
    # ring", a fashion clasp, HS 6217).  Using `not is_scarf` would allow both to
    # reach _bag_by_category when category="bags", routing a woodworking tool or a
    # fashion clasp to HS 4202 (bags) — a declaration error.  Any scarf/shawl word
    # in the description is a non-bag signal regardless of whether is_scarf was
    # suppressed; _scarf_raw is the correct gate here.  _bag_by_keyword does not
    # carry this guard because an explicit bag keyword in the description ("bag",
    # "wallet", etc.) overrides a co-present scarf modifier.
    _bag_by_category = category_lower == "bags" and not is_fashion and not _scarf_raw and not is_food and not is_perfume and not is_cosmetics
    is_bag = _bag_by_keyword or _bag_by_category

    # Scarf detection: food category overrides scarf keywords for consistency with the
    # is_bag guard above — category="food" is treated as an authoritative product-type
    # signal that suppresses textile classifications, preventing a data-entry error
    # (e.g. category="food" on a "silk scarf" description) from producing HS 6214.
    # is_bag overrides is_scarf: when description keywords name both a bag and a scarf
    # (e.g. "silk scarf print shopper bag", "silk shawl tote") the product is a bag
    # and the scarf word is a modifier.  Without this guard the scarf branch fires
    # first (it precedes is_bag in the elif chain) and misclassifies the item as
    # HS 621410 (silk scarf, 8% duty) instead of HS 4202 (travel goods/bags).
    # `not is_cosmetics` mirrors the `not is_food` and `not is_perfume` guards:
    # category="beauty" (which sets is_cosmetics=True) must always win over a keyword
    # hit on "scarf"/"shawl" in the description — e.g. "silk scarf beauty gift" with
    # category="beauty" is a cosmetics product (HS 3304), not a textile scarf (HS 6214).
    # Without this guard the scarf branch fires before the is_cosmetics branch in the
    # elif chain, producing a ~1.5 pp duty error (8% vs 6.5%) and the wrong code.
    # `not is_leather` mirrors the same guard on the non-silk scarf branch below: a
    # genuine leather scarf straddles HS 4203 and HS 6214; the correct subheading
    # requires a customs classification ruling.  Silently emitting HS 621410 for a
    # silk+leather scarf would be an incorrect declaration, so we fall through to
    # UNCLASSIFIED to route it to the review queue — identical to the non-silk case.
    if is_scarf and is_silk and not is_leather and not is_bag and not is_food and not is_perfume and not is_cosmetics:
        return types.MappingProxyType({
            "hs6": "621410",
            "uk_code": "6214100090",
            "confidence": 0.94,
            "risk": RISK_RED if high_value else RISK_GREEN,
            "duty": "8%",
            "vat": "20%",
            "explanation": "Classified under silk scarves, shawls and similar articles based on material composition and accessory type." + hv_note,
        })
    elif is_bag and is_leather:
        # Wallets and similar small leather articles (HS 4202.31) attract the same
        # 16% duty as handbags (HS 4202.21) but have a distinct commodity code;
        # exporting the handbag code for a wallet is a declaration error.
        _is_wallet = bool(_WALLET_RE.search(desc))
        if _is_wallet:
            return types.MappingProxyType({
                "hs6": "420231",
                "uk_code": "4202310000",
                "confidence": 0.82,
                "risk": RISK_RED if high_value else RISK_AMBER,
                "duty": "16%",
                "vat": "20%",
                "explanation": "Classified under leather wallets, coin purses and similar small leather articles (HS 4202.31); verify precise subheading — non-leather coin purses (textile/plastic outer): 4202.32." + hv_note,
            })
        return types.MappingProxyType({
            "hs6": "420221",
            "uk_code": "4202210000",
            "confidence": 0.82,
            "risk": RISK_RED if high_value else RISK_AMBER,
            "duty": "16%",
            "vat": "20%",
            "explanation": "Classified under leather travel goods and handbags (HS 4202.21); verify specific subheading — leather wallets, coin purses and small articles: 4202.31; non-leather equivalents: 4202.32." + hv_note,
        })
    elif is_bag:
        return types.MappingProxyType({
            "hs6": "420229",
            "uk_code": "4202290000",
            "confidence": 0.65,
            "risk": RISK_RED if high_value else RISK_AMBER,
            "duty": "3.7%",
            "vat": "20%",
            "explanation": "Classified under travel goods, handbags and similar containers (HS 4202); verify material composition for precise subheading — leather surface attracts 4202.21/4202.31 (16% duty)." + hv_note,
        })
    elif is_scarf and not is_bag and not is_leather and not is_food and not is_perfume and not is_cosmetics:
        # Explicit `not is_bag` guard mirrors the silk-scarf branch above.
        # Although the preceding `elif is_bag` arms already prevent this branch
        # from being reached when is_bag is True, the guard is stated explicitly
        # so the intent is self-evident and future chain reordering is safe.
        # `not is_leather` guard added: a genuine leather scarf straddles HS 4203
        # (leather clothing accessories, 3.7% duty) and HS 6214 (textile scarves,
        # 12% duty).  The correct subheading requires a customs classification
        # ruling; silently emitting HS 621490 at 12% would be a declaration error.
        # Falling through to UNCLASSIFIED routes these items to the review queue.
        # `not is_perfume` mirrors the same guard on the silk-scarf branch: a
        # description like "cashmere shawl fragrance" or "silk scarf cologne" that
        # triggers both is_scarf and is_perfume should route to HS 3303 (perfume),
        # not HS 6214 (scarves), because is_scarf fires before is_perfume in the chain.
        # `not is_cosmetics` mirrors the same pattern: category="beauty" must win
        # over a scarf keyword — see the comment on the silk-scarf branch above.
        return types.MappingProxyType({
            "hs6": "621490",
            "uk_code": "6214900000",
            "confidence": 0.72,
            "risk": RISK_RED if high_value else RISK_GREEN,
            "duty": "12%",
            "vat": "20%",
            "explanation": "Classified under scarves, shawls and similar articles (non-silk); verify fibre composition for precise subheading (wool: 621420, synthetic fibres: 621430, other fibres: 621490)." + hv_note,
        })
    elif is_perfume and not is_food:
        # is_food guard required: category="food" must win even when a perfume
        # keyword appears in the description (e.g. "natural fragrances food
        # concentrate").  is_scarf and is_bag already carry explicit not-is_food
        # guards; is_perfume had no such guard and would fire before the is_food
        # branch in the elif chain, mis-assigning HS 3303 / 6.5% duty instead
        # of HS 2106 / food rate.
        return types.MappingProxyType({
            "hs6": "330300",
            "uk_code": "3303001000",
            "confidence": 0.81,
            "risk": RISK_RED if high_value else RISK_AMBER,
            "duty": "6.5%",
            "vat": "20%",
            "explanation": "Classified under perfumes and toilet waters; regulated cosmetics handling required." + hv_note,
        })
    elif is_cosmetics and not is_food:
        # is_food is always False when is_cosmetics is True (is_cosmetics requires
        # category_lower == "beauty", which excludes both the "food" keyword path
        # and the confectionery-keyword path that uses `not category_lower`).
        # The explicit guard is kept for defensive correctness against future changes.
        return types.MappingProxyType({
            "hs6": "330499",
            "uk_code": "3304990000",
            "confidence": 0.68,
            "risk": RISK_RED if high_value else RISK_AMBER,
            "duty": "6.5%",
            "vat": "20%",
            "explanation": "Classified under beauty and make-up preparations; verify specific subheading for product type (e.g. lip, eye, skin care)." + hv_note,
        })
    elif is_food:
        food_vat = "20%" if is_confectionery else "0%"
        # When category="food" triggers without a confectionery keyword the item may
        # still be standard-rated — alert the analyst rather than asserting zero rate.
        vat_note = (
            " Note: confectionery and snack products (e.g. chocolate, biscuits, candy, sweets, toffee, fudge, caramel, snacks)"
            " are standard-rated at 20% VAT in the UK."
            if is_confectionery
            else " Note: verify VAT rate — most food is zero-rated in the UK, but confectionery"
            " (sweets, chocolates, gummies, marshmallows, etc.) is standard-rated at 20%."
        )
        return types.MappingProxyType({
            "hs6": "210690",
            "uk_code": "2106909900",
            "confidence": 0.65,
            "risk": RISK_RED if high_value else RISK_AMBER,
            "duty": "varies",
            "vat": food_vat,
            "explanation": (
                "Classified under miscellaneous food preparations; phytosanitary and food safety checks required."
                + vat_note + hv_note
            ),
        })
    elif is_fashion and is_leather and not is_food and not is_scarf and not _scarf_technical:
        # Clothing accessories of genuine or composition leather fall under HS 4203,
        # not under HS 6217 (textile clothing accessories).  Routing leather belts,
        # gloves, brooches, and headbands to HS 6217 is a ~8 pp duty error (12% vs 3.7%).
        # This branch fires only when is_bag is False (all is_bag arms precede it in the
        # elif chain), so it covers non-bag leather accessories only.
        # Gloves and mittens are HS 4203.20; all other leather clothing accessories
        # (belts, bandoliers, hatbands, etc.) are HS 4203.29.
        # is_food is redundant here (is_food is checked before is_fashion in the chain)
        # but is kept for defensive clarity against future reordering.
        # `not is_scarf` guard: both scarf branches above guard `not is_leather` and fall
        # through to UNCLASSIFIED when is_leather is True, because a genuine leather scarf
        # straddles HS 4203 (leather accessories) and HS 6214 (textile scarves) and requires
        # a customs classification ruling.  Without this guard, category="fashion_accessories"
        # sets is_fashion=True, bypasses both scarf arms, and silently emits HS 4203.29
        # — contradicting the documented intent and potentially under-declaring duty.
        # `not _scarf_technical`: mirrors the same reasoning — a suppressed scarf keyword
        # (e.g. "shawl collar blazer") must fall through to UNCLASSIFIED, not HS 4203.
        # Wallet guard: wallets, coin purses and similar small articles are HS 4202.31
        # (travel goods, 16% duty), not HS 4203.29 (clothing accessories, 3.7% duty).
        # _bag_by_keyword is False here because category="fashion_accessories" suppresses
        # it (keyword bag items in that category are not routed via is_bag), so this branch
        # can fire for a "leather wallet" with an incorrect category, producing a ~12 pp
        # duty under-declaration.  The wallet check below corrects that: when _WALLET_RE
        # matches, route to HS 4202.31 regardless of the category field.
        _is_glove = bool(_GLOVE_RE.search(desc))
        if _is_glove:
            return types.MappingProxyType({
                "hs6": "420320",
                "uk_code": "4203200000",
                "confidence": 0.78,
                "risk": RISK_RED if high_value else RISK_GREEN,
                "duty": "3.7%",
                "vat": "20%",
                "explanation": "Classified under clothing accessories of leather — gloves and mittens (HS 4203.20); verify outer surface is genuine or composition leather." + hv_note,
            })
        _is_wallet = bool(_WALLET_RE.search(desc))
        if _is_wallet:
            return types.MappingProxyType({
                "hs6": "420231",
                "uk_code": "4202310000",
                "confidence": 0.75,
                "risk": RISK_RED if high_value else RISK_AMBER,
                "duty": "16%",
                "vat": "20%",
                "explanation": "Classified under leather wallets, coin purses and similar small leather articles (HS 4202.31); verify precise subheading — non-leather coin purses (textile/plastic outer): 4202.32." + hv_note,
            })
        return types.MappingProxyType({
            "hs6": "420329",
            "uk_code": "4203290000",
            "confidence": 0.75,
            "risk": RISK_RED if high_value else RISK_GREEN,
            "duty": "3.7%",
            "vat": "20%",
            "explanation": "Classified under clothing accessories of leather (HS 4203.29) — belts, bandoliers and similar; verify outer surface is genuine or composition leather." + hv_note,
        })
    elif is_fashion and not is_food and not is_scarf and not _scarf_technical:
        # is_food always takes precedence over is_fashion (e.g. category="food" on a
        # "belt" description must route to HS 2106, not HS 6217).  is_food is checked
        # first in the elif chain above, so this guard is redundant in practice but
        # makes the intent explicit and defends against future chain reordering.
        # `not is_scarf` guard mirrors the same guard on the leather-fashion branch above:
        # a scarf with category="fashion_accessories" must fall through to UNCLASSIFIED,
        # not silently receive HS 621790 (textile accessories).
        # `not _scarf_technical`: a suppressed scarf/shawl keyword (e.g. "shawl collar
        # blazer") must also fall through to UNCLASSIFIED; routing it to HS 621790 is
        # equally wrong regardless of whether is_silk/is_leather is set.
        return types.MappingProxyType({
            "hs6": "621790",
            "uk_code": "6217900000",
            "confidence": 0.70,
            "risk": RISK_RED if high_value else RISK_GREEN,
            "duty": "12%",
            "vat": "20%",
            "explanation": "Classified under other made-up clothing accessories; verify composition for precise subheading." + hv_note,
        })
    else:
        return types.MappingProxyType({
            "hs6": UNCLASSIFIED_CODE,
            "uk_code": UNCLASSIFIED_CODE,
            "confidence": 0.0,
            "risk": RISK_RED if high_value else RISK_AMBER,
            "duty": "TBD",
            "vat": "TBD",
            "explanation": "Insufficient structured data; manual review recommended." + hv_note,
        })


def _confidence_pct(conf) -> int:
    """Return confidence as a clamped integer 0–100, e.g. 94 for 0.94."""
    try:
        return min(100, max(0, round(float(conf) * 100)))
    except (TypeError, ValueError, OverflowError):
        return 0


def _format_confidence(conf) -> str:
    """Return confidence as a clamped percentage string, e.g. '94%'."""
    return f"{_confidence_pct(conf)}%"


def classify_row(row: pd.Series) -> pd.Series:
    """Apply classify_product to a DataFrame row; safe for use with df.apply()."""
    # Parse value before the try/except so val is always defined in the except
    # handler — preserving the correct risk rating even when classify_product
    # raises.  _parse_value is designed never to raise; this is purely defensive.
    val, val_warning = _parse_value(row.get("value"))
    try:
        result = classify_product(
            _safe_str(row.get("description", "")),
            _safe_str(row.get("material", "")),
            _safe_str(row.get("origin", "")),
            _safe_str(row.get("category", "")),
            val,
        )
        if val_warning:
            result["explanation"] += val_warning
        return pd.Series(result)
    except Exception as e:
        row_idx = getattr(row, "name", None)
        # hasattr(__index__) covers Python int and numpy integer scalars.
        # bool and np.bool_ are excluded explicitly: bool subclasses int (so
        # True+1=2 and False+1=1 would produce a misleading "Row 2:"/"Row 1:"
        # prefix), and np.bool_ may expose __index__ depending on NumPy version.
        # Listing both in isinstance handles all supported NumPy versions.
        display_idx = (
            (row_idx + 1)
            if hasattr(row_idx, "__index__") and not isinstance(row_idx, (bool, np.bool_))
            else row_idx
        )
        # Also exclude bool types from the prefix: a bool index (e.g. False/True)
        # satisfies `is not None` but produces a nonsensical "Row False:"/"Row True:"
        # message.  The same isinstance guard that prevents incorrect +1 arithmetic
        # above must suppress the prefix here so the error message is not confusing.
        prefix = f"Row {display_idx}: " if (
            display_idx is not None and not isinstance(display_idx, (bool, np.bool_))
        ) else ""
        msg = f"{prefix}Classification failed: {type(e).__name__}: {str(e)}"
        suffix = val_warning
        msg_budget = max(10, 250 - len(suffix))
        truncated = (msg[:msg_budget - 3] + "...") if len(msg) > msg_budget else msg
        explanation = truncated + suffix
        return pd.Series({
            "hs6": ERROR_CODE,
            "uk_code": ERROR_CODE,
            "confidence": 0.0,
            "risk": RISK_RED if val >= HIGH_VALUE_THRESHOLD else RISK_AMBER,
            "duty": "TBD",
            "vat": "TBD",
            "explanation": explanation,
        })


def _add_to_review_queue(result: dict[str, Any]) -> None:
    """Add a classified item to the review queue if not already present.

    Deduplicates on (description, high_value_flag, uk_code) so that re-clicking
    the button for the same product does not create duplicate queue entries, but
    a genuine reclassification that produces a different code or crosses the
    high-value threshold (and thus a different risk rating) is still added.
    Silently ignores ERROR and UNCLASSIFIED items — callers filter these, but
    this guard prevents accidental queue corruption if called directly.
    """
    # `or UNCLASSIFIED_CODE` coerces None and "" to UNCLASSIFIED_CODE so both
    # absent and explicitly-None uk_code values are caught by the same guard.
    # dict.get() returns None (not the default) when the key is present with
    # value None, which is why the plain default form get("uk_code", UNCLASSIFIED)
    # is insufficient.
    uk_code = result.get("uk_code") or UNCLASSIFIED_CODE
    if uk_code in {ERROR_CODE, UNCLASSIFIED_CODE}:
        return
    raw_val = result.get("value", 0.0)
    safe_val = _normalise_value(raw_val)
    # Use the high-value boolean rather than the raw amount: classification only
    # distinguishes values by whether they meet HIGH_VALUE_THRESHOLD, so two
    # sub-threshold prices for the same product produce the same classification
    # and should map to the same dedup key.
    _desc_str = _safe_str(result.get("description", ""))
    key = (
        _desc_str.strip().lower(),
        safe_val >= HIGH_VALUE_THRESHOLD,
        uk_code,
    )
    if key not in st.session_state["review_keys"]:
        st.session_state["review_keys"].add(key)
        st.session_state["review_items"].append({
            "Product": _desc_str,
            "Material": _safe_str(result.get("material", "")),
            # Store the normalised float so the column sorts numerically and
            # renders consistently regardless of how the raw value was supplied.
            "Value (£)": safe_val,
            "Suggested Code": uk_code,
            "Confidence": _confidence_pct(result.get("confidence", 0.0)),
            "Explanation": _safe_str(result.get("explanation", "")),
            # Use `or` rather than dict.get default so an explicit None value
            # (e.g. a programmatic caller that omits or nulls the risk field)
            # still falls back to RISK_AMBER rather than storing None in the
            # queue, which would cause a rendering error in the data_editor.
            "Risk": result.get("risk") or RISK_AMBER,
            "Status": STATUS_PENDING,
        })


def _apply_bulk_review(new_status: str, audit_event: str, toast_msg: str, toast_icon: str) -> None:
    """Set all pending review-queue items to new_status and log the action."""
    changed = 0
    skipped_unclassified = 0
    for item in st.session_state["review_items"]:
        if item["Status"] == STATUS_PENDING:
            # Defensive guard: _add_to_review_queue already prevents UNCLASSIFIED/ERROR
            # items from entering the queue, so this branch is unreachable in normal
            # operation.  It is kept as a belt-and-suspenders guard against direct
            # session-state mutation bypassing _add_to_review_queue.
            if item.get("Suggested Code", UNCLASSIFIED_CODE) in {UNCLASSIFIED_CODE, ERROR_CODE}:
                skipped_unclassified += 1
                continue
            item["Status"] = new_status
            changed += 1
    if changed > 0:
        ts = datetime.now().isoformat(timespec="microseconds")
        skipped_note = (
            f"; {skipped_unclassified} item(s) skipped (unclassified or errored — require manual code assignment)"
            if skipped_unclassified
            else ""
        )
        st.session_state["audit_log"].append({"Timestamp": ts, "Event": audit_event.format(count=changed) + skipped_note})
        st.toast(toast_msg.format(count=changed), icon=toast_icon)
        st.session_state["_review_edit_version"] += 1
        st.rerun()
    elif skipped_unclassified:
        ts = datetime.now().isoformat(timespec="microseconds")
        st.session_state["audit_log"].append({
            "Timestamp": ts,
            "Event": (
                f"Bulk action attempted: {skipped_unclassified} pending item(s) skipped — "
                "all are unclassified or errored and require manual code assignment before approval."
            ),
        })
        st.toast("No pending items to action — unclassified or errored items require manual code assignment.", icon="ℹ️")
        # No st.rerun() — the review queue display is unchanged, so a rerun would
        # only reset the data_editor widget state unnecessarily.  The audit log
        # entry is persisted in session state and visible on the Audit Trail page.
    else:
        st.toast("No pending items to action — all items have already been approved or overridden.", icon="ℹ️")


def _process_bulk_upload(file_bytes: bytes, filename: str, file_id: tuple[str, str]) -> None:
    """Validate, classify, and store results for a newly uploaded CSV.

    Accepts raw bytes so the function is independent of the UploadedFile
    cursor position and can be called without side-effects on the file object.
    Uses return-on-error instead of st.stop() so the caller can still render
    any previously stored bulk results after a failed upload attempt.
    """
    st.session_state["_bulk_messages"] = []
    # Reset stale results so a failed upload never shows the previous run's data.
    st.session_state["bulk_result"] = None
    # Mark the file as processed immediately. Validation errors are deterministic for
    # a given file (same content → same error), so leaving _bulk_file_id unset would
    # cause _process_bulk_upload to be re-invoked on every subsequent page rerun while
    # the same bad file remains selected.
    st.session_state["_bulk_file_id"] = file_id
    try:
        # Read one extra row so len(df) > _MAX_BULK_ROWS can detect oversized files.
        # keep_default_na=False prevents pandas from silently converting product
        # descriptions and other text fields that happen to spell "NA", "NULL",
        # "N/A", "NaN", etc. to NaN, which would cause those rows to be
        # misclassified as having empty descriptions.  Genuinely missing cells
        # (empty CSV fields) become "" which _safe_str and _parse_value already
        # handle identically to NaN.
        df = pd.read_csv(
            io.BytesIO(file_bytes),
            nrows=_MAX_BULK_ROWS + 1,
            encoding="utf-8-sig",
            encoding_errors="replace",
            keep_default_na=False,
            low_memory=False,
        )
        df.columns = df.columns.str.strip().str.lower()
        # Warn if duplicate column names are present (e.g. "Description" and
        # "DESCRIPTION" normalise to the same string).  Pandas would silently keep
        # both; downstream column selection and .to_dict("records") would then
        # return or discard the wrong copy without any indication.  Warn first so
        # the user can fix the file, then drop the duplicates to continue.
        _dup_cols = df.columns[df.columns.duplicated(keep=False)].unique().tolist()
        if _dup_cols:
            _dup_list = ", ".join(repr(c) for c in sorted(_dup_cols))
            st.session_state["_bulk_messages"].append(("warning", (
                f"Duplicate column name(s) in CSV header (after lowercasing): {_dup_list}. "
                "Keeping the first occurrence of each — later columns with the same name are discarded. "
                "Re-save the file with unique column headers to avoid classification errors."
            )))
        df = df.loc[:, ~df.columns.duplicated(keep="first")]
        # Warn if any cell in the required text columns contains U+FFFD (the Unicode
        # replacement character), which indicates bytes that could not be decoded.
        # Only scan the four classification-relevant columns: scanning all string
        # columns in a wide CSV wastes time on columns that do not affect
        # classification.  Collect all affected columns (rather than short-circuiting
        # on the first) so the warning names every column that needs fixing.
        _text_cols_to_check = [c for c in ("description", "material", "origin", "category") if c in df.columns]
        _cols_with_replacement = [
            c for c in _text_cols_to_check
            if df[c].astype(str).str.contains("\ufffd", regex=False).any()
        ]
        if _cols_with_replacement:
            _col_list = ", ".join(f"'{c}'" for c in _cols_with_replacement)
            st.session_state["_bulk_messages"].append(("warning", (
                f"Some characters in column(s) {_col_list} could not be decoded and have been "
                "replaced with \ufffd. Re-save the file as UTF-8 to ensure accurate "
                "classification."
            )))
    except pd.errors.EmptyDataError:
        st.session_state["_bulk_messages"].append(("error", "The uploaded file is empty — it contains no columns or data."))
        return
    except pd.errors.ParserError:
        st.session_state["_bulk_messages"].append(("error", "CSV format is invalid — check that columns are comma-separated and the file is UTF-8 encoded."))
        return
    except Exception as e:
        st.session_state["_bulk_messages"].append(("error", f"Failed to read file: {type(e).__name__}: {e}"))
        return

    if len(df) > _MAX_BULK_ROWS:
        st.session_state["_bulk_messages"].append(("error", f"CSV exceeds the {_MAX_BULK_ROWS:,}-row limit (more than {_MAX_BULK_ROWS:,} rows detected). Split the file and re-upload."))
        return

    if df.empty:
        st.session_state["_bulk_messages"].append(("error", "The uploaded CSV contains no data rows."))
        return

    required = {"description", "material", "origin", "category", "value"}
    missing = required - set(df.columns)
    if missing:
        st.session_state["_bulk_messages"].append(("error", f"Missing required columns: {', '.join(sorted(missing))}"))
        return

    # Warn if the category column contains values outside the supported set.
    # Unknown values behave identically to "other" — classification falls back to
    # description keywords only — but alerting the user catches common data-entry
    # errors (e.g. "bag" instead of "bags", "fashion" instead of "fashion_accessories").
    # _VALID_CATEGORIES is a module-level frozenset; do not re-define it locally.
    # .astype(str) guards against edge cases where pandas infers the column as a
    # numeric dtype (all-digit category values, e.g. "1", "2") even with
    # keep_default_na=False; for typical string-valued columns it is a no-op.
    _cat_values = df["category"].astype(str).str.strip().str.lower()
    # set() deduplicates in a single O(n) pass; calling .unique() first would
    # allocate an intermediate numpy array for a second O(k) dedup that is redundant.
    _unknown_cats = sorted(set(_cat_values) - _VALID_CATEGORIES)
    if _unknown_cats:
        _unknown_sample = ", ".join(repr(c) for c in _unknown_cats[:5])
        _more = f" … and {len(_unknown_cats) - 5} more" if len(_unknown_cats) > 5 else ""
        st.session_state["_bulk_messages"].append(("warning", (
            f"Unrecognised category value(s) found: {_unknown_sample}{_more}. "
            "These rows will be classified using description keywords only (same as 'other'). "
            "Valid values: fashion_accessories, bags, beauty, food, other."
        )))

    # Warn if pre-existing result columns will be overwritten.
    # Use set intersection so both operands are O(1)-lookup sets rather than
    # iterating RESULT_COLUMNS against a potentially large column index.
    overlapping = sorted(RESULT_COLUMNS & set(df.columns))
    if overlapping:
        st.session_state["_bulk_messages"].append(("warning", f"The following columns from your CSV will be replaced by classification results: {', '.join(overlapping)}"))
    # Drop any pre-existing result columns to avoid duplicate columns after concat.
    input_df = df.drop(columns=overlapping).reset_index(drop=True)
    del df
    try:
        n = len(input_df)
        # chunk_size drives both progress granularity (~100 updates max) and the
        # size of each df.apply() call.  apply() is substantially faster than
        # iterrows() for the same workload because it avoids per-row Series
        # construction overhead; chunking lets us update the progress bar between
        # chunks without reverting to the slower per-row loop.
        chunk_size = max(5, n // 100)
        _row_word = "row" if n == 1 else "rows"
        # Initialise to None so the finally block is always safe even if
        # st.progress() itself raises before the assignment completes.
        _progress = None
        _chunks: list[pd.DataFrame] = []
        try:
            _progress = st.progress(0.0, text=f"Classified 0 of {n} {_row_word}…")
            for _start in range(0, n, chunk_size):
                _end = min(_start + chunk_size, n)
                _chunks.append(
                    input_df.iloc[_start:_end].apply(classify_row, axis=1)
                )
                _progress.progress(_end / n, text=f"Classified {_end} of {n} {_row_word}…")
        finally:
            if _progress is not None:
                _progress.empty()
        # ignore_index=True resets the combined index to 0‥n-1, making the
        # subsequent axis=1 concat with input_df (also 0‥n-1 from reset_index)
        # robust regardless of how each chunk's iloc range was labelled.
        # Defensive guard: _chunks is non-empty whenever n > 0, which is
        # guaranteed by the df.empty check above, but an explicit guard here
        # prevents a cryptic ValueError from pd.concat([]) in case that
        # invariant is ever broken by future refactoring.
        if not _chunks:
            # This path should be unreachable given the df.empty guard above, but
            # is kept as a belt-and-suspenders guard so future refactoring cannot
            # accidentally produce a silent empty-concat failure.
            st.session_state["_bulk_messages"].append(("error", (
                "Classification produced no output rows — the input DataFrame "
                "appears to be empty after pre-processing. "
                "Check that the uploaded file has at least one data row."
            )))
            return
        classified = pd.concat(_chunks, ignore_index=True)
        del _chunks
        result_df = pd.concat([input_df, classified], axis=1)
        del input_df, classified
    except Exception as e:
        st.session_state["_bulk_messages"].append(("error", f"Classification failed: {type(e).__name__}: {e}"))
        return

    # Compute error/unclassified masks once; reused for the summary, the queue
    # filter, and the Bulk Upload page display to avoid redundant column scans.
    _hs6 = result_df["hs6"]
    _is_error = _hs6 == ERROR_CODE
    _is_unclassified = _hs6 == UNCLASSIFIED_CODE

    try:
        error_count = int(_is_error.sum())
        unclassified_count = int(_is_unclassified.sum())
        nrows = len(result_df)
        classified_count = nrows - error_count - unclassified_count
        detail_parts = []
        if classified_count < nrows:
            # Only show the classified sub-count when there are problem rows; if
            # everything succeeded the headline number alone is unambiguous.
            detail_parts.append(f"{classified_count} classified")
        if unclassified_count:
            detail_parts.append(f"{unclassified_count} unclassified")
        if error_count:
            detail_parts.append(f"{error_count} error{'s' if error_count != 1 else ''}")
        summary = f"Processed {nrows} {'row' if nrows == 1 else 'rows'}"
        if detail_parts:
            summary += f" ({', '.join(detail_parts)})"
        # Pre-compute the CSV download bytes once at classification time.
        # Streamlit reruns the entire script on every user interaction, so
        # calling result_df.to_csv().encode() inside st.download_button on
        # each render would be O(n) work per keypress — storing it here
        # ensures the encoding is done once per upload, not once per rerun.
        # NOTE: bulk_result and audit_log are set AFTER to_csv() succeeds so
        # that a MemoryError or encoding failure leaves neither a stale result
        # nor a misleading "Processed N rows" audit entry.
        result_csv_bytes = result_df.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")
        st.session_state["bulk_result"] = {
            "df": result_df,
            "csv_bytes": result_csv_bytes,
            "summary": summary,
            "filename": filename,
            "classified_count": classified_count,
            "error_count": error_count,
            "unclassified_count": unclassified_count,
        }
        st.session_state["audit_log"].append({
            "Timestamp": datetime.now().isoformat(timespec="microseconds"),
            "Event": f"Bulk upload: {summary} from '{filename}'",
        })
    except Exception as e:
        st.session_state["_bulk_messages"].append(("error", f"Failed to summarise classification results: {type(e).__name__}: {e}"))
        return

    queueable_df = result_df[~(_is_error | _is_unclassified)]
    _queue_changed = False
    if not queueable_df.empty:
        try:
            queue_before = len(st.session_state["review_items"])
            for row in queueable_df[_BULK_QUEUE_COLS_LIST].to_dict("records"):
                _add_to_review_queue({
                    "description": _safe_str(row.get("description", "")),
                    "material": _safe_str(row.get("material", "")),
                    "value": row.get("value", 0.0),
                    "uk_code": _safe_str(row.get("uk_code", "")),
                    "confidence": row.get("confidence", 0.0),
                    "explanation": _safe_str(row.get("explanation", "")),
                    "risk": _safe_str(row.get("risk")) or RISK_AMBER,
                })
            _queue_changed = len(st.session_state["review_items"]) > queue_before
        except Exception as e:
            st.session_state["_bulk_messages"].append(("warning", f"Review queue could not be fully populated: {e}"))
    # Invalidate the Review Queue data_editor only when new items were actually
    # added — an unchanged queue does not need the widget reset, which would
    # discard in-progress edits without cause.
    if _queue_changed:
        st.session_state["_review_edit_version"] += 1
    # _bulk_file_id was already set at the top of this function.


@functools.lru_cache(maxsize=256)
def _make_risk_chart(green: int, amber: int, red: int) -> alt.Chart:
    """Build a colour-coded bar chart from risk counts.

    Cached by (green, amber, red) so the Altair spec is not rebuilt on every
    Streamlit rerun when the underlying counts have not changed.  Integer
    arguments are hashable and produce a stable cache key.  lru_cache avoids
    the pickle serialisation overhead that st.cache_data would incur on every
    cache hit for a complex Altair Chart object.
    """
    risk_df = pd.DataFrame(
        {"Risk": [RISK_GREEN, RISK_AMBER, RISK_RED], "Count": [green, amber, red]}
    )
    return (
        alt.Chart(risk_df)
        .mark_bar()
        .encode(
            x=alt.X(
                "Risk:N",
                sort=[RISK_GREEN, RISK_AMBER, RISK_RED],
                title="Risk Level",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("Count:Q", title="Number of Items"),
            color=alt.Color(
                "Risk:N",
                scale=alt.Scale(
                    domain=[RISK_GREEN, RISK_AMBER, RISK_RED],
                    range=["#27ae60", "#f39c12", "#e74c3c"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Risk:N", title="Risk"),
                alt.Tooltip("Count:Q", title="Items", format=","),
            ],
        )
        .properties(height=320)
    )


# Initialise session state keys once so all pages can rely on them existing.
st.session_state.setdefault("review_items", [])
st.session_state.setdefault("review_keys", set())
st.session_state.setdefault("audit_log", [])
st.session_state.setdefault("bulk_result", None)
st.session_state.setdefault("_bulk_file_id", None)
st.session_state.setdefault("_bulk_messages", [])
st.session_state.setdefault("last_result", None)
# Version counter for the Review Queue data_editor key.  Incrementing it forces
# Streamlit to discard the widget's stored edit delta, preventing a stale delta
# from replaying against freshly-updated item statuses after a bulk action rerun.
st.session_state.setdefault("_review_edit_version", 0)
# Single-entry audit CSV cache: a ((log_count, last_timestamp), csv_bytes) tuple or None.
# Replacing the old dynamic _audit_csv_{n} pattern that accumulated one session-
# state key per unique log length and was never evicted, leaking memory on busy
# sessions.
st.session_state.setdefault("_audit_csv_cache", None)
# Tracks whether the "Clear Queue" confirmation UI is currently showing.
# Using a flag rather than a modal so navigation away acts as an implicit cancel.
st.session_state.setdefault("_confirm_clear_queue", False)
# Tracks the page seen on the previous render to detect navigation events.
# Used to cancel the Clear Queue confirmation when the user leaves the page.
st.session_state.setdefault("_last_page", None)
if "seed_logs" not in st.session_state:
    _yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    st.session_state["seed_logs"] = [
        {"Timestamp": f"{_yesterday}T09:12:00.000000", "Event": "SKU123 classified as 6214100090 by system"},
        {"Timestamp": f"{_yesterday}T09:17:00.000000", "Event": "Reviewed by compliance_officer_01"},
        {"Timestamp": f"{_yesterday}T09:18:00.000000", "Event": "Approved and published to product master"},
    ]

st.sidebar.title("HS & Shipment Pre-Check")
page = st.sidebar.radio("Navigate", ["Dashboard", "Classify", "Bulk Upload", "Review Queue", "Audit Trail"])

# Reset the Clear Queue confirmation whenever the user navigates to a different page.
# Without this, clicking "🗑️ Clear Queue" and then navigating away would leave the
# confirmation flag set, so returning to Review Queue would immediately show "Are you
# sure?" even though the user never re-clicked the button.
if st.session_state["_last_page"] != page:
    st.session_state["_confirm_clear_queue"] = False
    st.session_state["_last_page"] = page

if page == "Dashboard":
    st.title("HS & Shipment Pre-Check Dashboard")

    session_items = st.session_state["review_items"]
    session_total = len(session_items)
    # Single pass over session_items to build both status and risk counters.
    status_counts: Counter = Counter()
    risk_counts: Counter = Counter()
    for _item in session_items:
        status_counts[_item["Status"]] += 1
        risk_counts[_item["Risk"]] += 1
    session_pending = status_counts[STATUS_PENDING]
    session_approved = status_counts[STATUS_APPROVED]
    session_overridden = status_counts[STATUS_OVERRIDDEN]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Session SKUs", session_total if session_total else "—")
    c2.metric("Pending Review", session_pending if session_total else "—")
    c3.metric("Approved", session_approved if session_total else "—")
    c4.metric("Overridden", session_overridden if session_total else "—")

    st.caption("Metrics reflect classifications performed in this session.")

    if session_items:
        st.subheader("Session Risk Distribution")
        _risk_chart = _make_risk_chart(
            risk_counts[RISK_GREEN], risk_counts[RISK_AMBER], risk_counts[RISK_RED]
        )
    else:
        st.subheader("Session Risk Distribution (Demo)")
        st.info("No classifications yet this session. The chart below shows illustrative demo data.")
        _risk_chart = _make_risk_chart(9710, 2140, 600)
    # Altair gives each bar the semantically correct risk colour instead of the
    # default Streamlit palette, which renders all bars identically and gives
    # no visual risk signal.  altair is listed as an explicit dependency in
    # requirements.txt (Streamlit made it optional from v1.31 onward).
    st.altair_chart(_risk_chart, **_STRETCH)

elif page == "Classify":
    st.title("Classify Product")

    left, right = st.columns([2, 1])

    with left:
        description = st.text_input("Product Description", "Luxury silk scarf with hand-rolled edges", max_chars=500)
        material = st.text_input("Material Composition", "100% silk", max_chars=200)
        origin = st.text_input("Country of Origin", "IT", max_chars=50)
        category = st.selectbox(
            "Category",
            ["fashion_accessories", "bags", "beauty", "food", "other"],
            help=(
                "Choose the closest category. 'other' relies solely on description keywords and "
                "may return UNCLASSIFIED for food or confectionery items — select 'food' for edible products."
            ),
        )
        value = st.number_input("Declared Value (£)", min_value=0.0, value=250.0, step=0.01)

        if st.button("Run Classification"):
            desc_clean = description.strip()
            if not desc_clean:
                st.warning("Please enter a product description before classifying.")
                # Clear the previous result so the stale card below the warning
                # is not mistaken for the outcome of this (invalid) button press.
                st.session_state["last_result"] = None
            else:
                mat_clean = material.strip()
                orig_clean = origin.strip().upper()
                ts = datetime.now().isoformat(timespec="microseconds")
                try:
                    with st.spinner("Classifying…"):
                        result = classify_product(desc_clean, mat_clean, orig_clean, category, value)
                except Exception as exc:
                    st.session_state["last_result"] = None
                    st.session_state["audit_log"].append({
                        "Timestamp": ts,
                        "Event": f'"{desc_clean}" classification error — {type(exc).__name__}: {exc}',
                    })
                    st.error(f"Classification failed: {exc}")
                else:
                    entry = {
                        "description": desc_clean,
                        "material": mat_clean,
                        "origin": orig_clean,
                        "category": category,
                        "value": value,
                        "timestamp": ts,
                        **result,
                    }
                    st.session_state["last_result"] = entry
                    if result.get("hs6") in {UNCLASSIFIED_CODE, ERROR_CODE}:
                        audit_event = f'"{entry["description"]}" could not be classified — manual code assignment required'
                    else:
                        _add_to_review_queue(entry)
                        audit_event = f'"{entry["description"]}" classified as {entry["uk_code"]} (risk: {entry["risk"]})'
                    st.session_state["audit_log"].append({
                        "Timestamp": entry["timestamp"],
                        "Event": audit_event,
                    })

    with right:
        st.info(
            "Check if your product description is customs-ready before shipment. "
            "Detect missing data, improve descriptions, and reduce shipment rejection risk."
        )

    if st.session_state["last_result"] is not None:
        r = st.session_state["last_result"]
        st.subheader("Classification Result")
        if r["hs6"] == ERROR_CODE:
            st.error(
                "Classification encountered an internal error — see the explanation below. "
                "Refine the product description and retry."
            )
        elif r["hs6"] == UNCLASSIFIED_CODE:
            st.warning(
                "Could not assign an HS code from the information provided. "
                "Refine the product description or manually assign a commodity code before shipment."
            )
        col_hs6, col_code, col_conf = st.columns(3)
        col_hs6.metric("HS6", r["hs6"])
        col_code.metric("UK Commodity Code", r["uk_code"])
        col_conf.metric("Confidence", _format_confidence(r["confidence"]))

        col_risk, col_duty, col_vat = st.columns(3)
        col_risk.metric("Risk", r["risk"])
        col_duty.metric("Duty", r["duty"])
        col_vat.metric("VAT", r["vat"])

        st.write("**Explanation**")
        st.write(r["explanation"])

        st.write("**Audit Snapshot**")
        st.json({
            "product_description": r["description"],
            "material_composition": r["material"],
            "country_of_origin": r["origin"],
            "category": r["category"],
            "value_gbp": r["value"],
            "hs6": r["hs6"],
            "uk_commodity_code": r["uk_code"],
            "confidence": r["confidence"],
            "risk": r["risk"],
            "duty": r["duty"],
            "vat": r["vat"],
            "explanation": r["explanation"],
            "decision_timestamp": r["timestamp"],
        })

elif page == "Bulk Upload":
    st.title("Bulk Upload")
    with st.expander("CSV format guide", expanded=False):
        st.markdown(
            "**Required columns** (header names are case-insensitive):\n\n"
            "| Column | Description | Example |\n"
            "|---|---|---|\n"
            "| `description` | Plain-text product name | `Luxury silk scarf` |\n"
            "| `material` | Fibre / material composition | `100% silk` |\n"
            "| `origin` | ISO 3166-1 alpha-2 country code | `IT` |\n"
            "| `category` | Product category — see valid values below | `bags` |\n"
            "| `value` | Declared customs value in GBP | `250.00` |\n\n"
            "**Valid `category` values:**\n\n"
            "- `fashion_accessories` — belts, gloves, hats, brooches, headbands\n"
            "- `bags` — handbags, totes, backpacks, wallets, purses\n"
            "- `beauty` — skincare, make-up, cosmetics; perfumes/colognes are "
            "auto-detected from the description so `beauty` is fine for them too\n"
            "- `food` — all edible products including confectionery; **required** for "
            "food items — do not use `other` for edible products\n"
            "- `other` — anything else; classification relies solely on description "
            "keywords and **will return UNCLASSIFIED for food or confectionery items** "
            "(e.g. 'chocolate cake' or 'gummy bears' with category `other` will not be "
            "classified as food — use `food` instead)\n\n"
            "> **Tip:** unknown or misspelled category values are treated as `other`.\n\n"
            "**`value` format guide:**\n\n"
            "Declare the customs value in GBP. Common formats are accepted: `250`, "
            "`1250.00`, `£1,250`, `GBP 1250`, `1250 USD`. "
            "Ambiguous formats are rejected and default to £0 — "
            "in particular, a single dot followed by exactly three digits (`1.250`) "
            "cannot be distinguished from European thousands notation (£1,250) vs "
            "a decimal (£1.25) and will trigger a warning; use `1250` or `1250.00` instead."
        )
    uploaded = st.file_uploader(
        "Upload CSV with columns: description, material, origin, category, value",
        type=["csv"],
    )

    if uploaded:
        # Only re-process when the file actually changes; guards against
        # re-classifying (and adding duplicate audit entries) on every rerun.
        # MD5 of file contents is used as the dedup key so two different files
        # with the same name and byte size are still treated as distinct.
        raw_bytes = uploaded.getvalue()
        # usedforsecurity=False is required on FIPS-enabled Python 3.9+ systems.
        # Python 3.8 doesn't accept that kwarg (TypeError); on FIPS Python 3.8 the
        # plain md5() fallback also fails with ValueError, so fall back to SHA-256
        # (always available, including in FIPS mode) purely for file-identity dedup.
        try:
            _hex = hashlib.md5(raw_bytes, usedforsecurity=False).hexdigest()
        except (TypeError, ValueError):
            # TypeError on Python < 3.9 (unknown kwarg); ValueError on FIPS systems.
            _hex = hashlib.sha256(raw_bytes).hexdigest()
        file_id = (uploaded.name, _hex)
        if st.session_state["_bulk_file_id"] != file_id:
            _process_bulk_upload(raw_bytes, uploaded.name, file_id)
    elif st.session_state["_bulk_file_id"] is not None:
        # File was removed — clear messages and results so previous state
        # does not bleed into a fresh upload attempt.
        st.session_state["_bulk_messages"] = []
        st.session_state["bulk_result"] = None
        st.session_state["_bulk_file_id"] = None

    for _level, _msg in st.session_state["_bulk_messages"]:
        if _level == "error":
            st.error(_msg)
        elif _level == "warning":
            st.warning(_msg)
        else:  # "info" or any future level
            st.info(_msg)

    bulk = st.session_state["bulk_result"]
    if bulk is not None:
        result_df = bulk["df"]
        problem_rows = bulk["error_count"] + bulk["unclassified_count"]
        if problem_rows == len(result_df):
            st.error(bulk["summary"])
        elif problem_rows > 0:
            st.warning(bulk["summary"])
        else:
            st.success(bulk["summary"])
        st.dataframe(result_df, **_STRETCH)
        # Use pre-computed bytes stored at classification time to avoid an
        # O(n) to_csv().encode() call on every Streamlit rerun.
        _orig_stem = bulk["filename"].rsplit(".", 1)[0] or bulk["filename"]
        st.download_button(
            "Download Results CSV",
            data=bulk["csv_bytes"],
            file_name=f"{_orig_stem}_classified.csv",
            mime="text/csv",
        )
    elif not uploaded:
        st.caption("Use `sample_products.csv` (included in this repository) to test bulk processing.")

elif page == "Review Queue":
    st.title("Review Queue")

    items = st.session_state["review_items"]

    if items:
        # Single-pass counters for the summary bar shown above the editor.
        _rq_status: Counter = Counter()
        _rq_risk: Counter = Counter()
        for _rq_item in items:
            _rq_status[_rq_item["Status"]] += 1
            _rq_risk[_rq_item["Risk"]] += 1
        _rq_cols = st.columns(5)
        _rq_cols[0].metric("Total", len(items))
        _rq_cols[1].metric("Pending", _rq_status[STATUS_PENDING])
        _rq_cols[2].metric("Approved", _rq_status[STATUS_APPROVED])
        _rq_cols[3].metric("Overridden", _rq_status[STATUS_OVERRIDDEN])
        _rq_cols[4].metric("🔴 High-Risk", _rq_risk[RISK_RED])

        display_cols = ["Product", "Material", "Value (£)", "Suggested Code", "Confidence", "Risk", "Status", "Explanation"]
        review_df = pd.DataFrame(items, columns=display_cols)

        # Editable table: Status column is a dropdown; all other columns are read-only.
        # num_rows="fixed" prevents row deletion/insertion so the zip-based status-sync
        # loop below always compares items[i] against the correct edited row at index i.
        edited_df = st.data_editor(
            review_df,
            column_config={
                "Value (£)": st.column_config.NumberColumn(
                    "Value (£)",
                    format="£%.2f",
                    help="Declared customs value used for classification and risk assessment.",
                ),
                "Confidence": st.column_config.NumberColumn(
                    "Confidence",
                    format="%.0f%%",
                    help="Classification confidence score (0–100%).",
                ),
                "Status": st.column_config.SelectboxColumn(
                    "Status",
                    options=[STATUS_PENDING, STATUS_APPROVED, STATUS_OVERRIDDEN],
                    required=True,
                ),
            },
            disabled=["Product", "Material", "Value (£)", "Suggested Code", "Confidence", "Risk", "Explanation"],
            num_rows="fixed",
            hide_index=True,
            **_STRETCH,
            key=f"review_queue_editor_{st.session_state['_review_edit_version']}",
        )

        # Detect per-row status changes: iterate once, track whether anything changed,
        # then rerun only if needed.  A single O(n) pass avoids the previous approach
        # of a separate O(n) list comparison followed by a second O(n) zip iteration.
        # Guard against a length mismatch between review_df (built from items) and the
        # editor output: num_rows="fixed" prevents the user from inserting or deleting
        # rows, but a Streamlit serialisation edge case could theoretically produce a
        # shorter edited_df.  A silent zip truncation would silently lose status changes
        # for any item beyond the shorter length — detect and report it instead.
        changed = False
        ts = None
        if len(edited_df) != len(review_df):
            st.error(
                "Unexpected row-count mismatch between the review table and the editor output "
                f"({len(review_df)} vs {len(edited_df)}) — please reload the page to resync."
            )
        else:
            for i, (orig_status, new_status) in enumerate(
                zip(review_df["Status"], edited_df["Status"])
            ):
                if orig_status != new_status:
                    if ts is None:
                        ts = datetime.now().isoformat(timespec="microseconds")
                    items[i]["Status"] = new_status
                    st.session_state["audit_log"].append({
                        "Timestamp": ts,
                        "Event": (
                            f"Review Queue: '{items[i]['Product']}' "
                            f"status changed from {orig_status} to {new_status}"
                        ),
                    })
                    changed = True
        if changed:
            st.session_state["_review_edit_version"] += 1
            st.rerun()

        st.write("**Bulk review actions**")
        col1, col2 = st.columns(2)

        if col1.button("Approve All"):
            _apply_bulk_review(
                STATUS_APPROVED,
                "Review Queue: {count} pending item(s) approved in bulk",
                "{count} pending item(s) marked as approved.",
                "✅",
            )

        if col2.button("Override All"):
            _apply_bulk_review(
                STATUS_OVERRIDDEN,
                "Review Queue: {count} pending item(s) flagged for analyst override in bulk",
                "{count} pending item(s) flagged for analyst override.",
                "⚠️",
            )

        # Two-click confirmation prevents accidental queue destruction.
        if st.session_state["_confirm_clear_queue"]:
            st.warning(
                "This will permanently remove all items from the queue. "
                "Click **Confirm** to proceed, or **Cancel** to keep the current queue."
            )
            _ccol1, _ccol2 = st.columns(2)
            if _ccol1.button("Confirm — clear queue", type="primary"):
                cleared_count = len(st.session_state["review_items"])
                st.session_state["review_items"].clear()
                st.session_state["review_keys"].clear()
                st.session_state["_confirm_clear_queue"] = False
                st.session_state["_review_edit_version"] += 1
                ts = datetime.now().isoformat(timespec="microseconds")
                st.session_state["audit_log"].append({
                    "Timestamp": ts,
                    "Event": f"Review Queue cleared: {cleared_count} item(s) removed.",
                })
                st.toast(f"Queue cleared — {cleared_count} item(s) removed.", icon="🗑️")
                st.rerun()
            if _ccol2.button("Cancel"):
                st.session_state["_confirm_clear_queue"] = False
                st.rerun()
        elif st.button("🗑️ Clear Queue", help="Remove all items from the review queue. This cannot be undone."):
            st.session_state["_confirm_clear_queue"] = True
            st.rerun()
    else:
        st.info("No items in the review queue. Classify a product first or use Bulk Upload.")

elif page == "Audit Trail":
    st.title("Audit Trail")

    seed_logs = st.session_state["seed_logs"]

    st.caption(
        "The first three entries are illustrative demo records pre-loaded at session start. "
        "All subsequent entries are real events from this session."
    )

    session_logs = st.session_state["audit_log"]
    all_logs = seed_logs + session_logs
    if all_logs:
        logs = (
            pd.DataFrame(all_logs)
            .sort_values("Timestamp")
            .reset_index(drop=True)
        )
    else:
        logs = pd.DataFrame(columns=["Timestamp", "Event"])
    st.dataframe(logs, **_STRETCH)
    # Cache the CSV bytes so the expensive to_csv().encode() call is not
    # repeated on every Streamlit rerun.  The cache key is (count, last_timestamp)
    # rather than count alone: the timestamp component means a future "clear audit
    # log" feature cannot accidentally serve stale bytes when the new log happens
    # to reach the same entry count as the cleared one.  For append-only logs the
    # count is sufficient, but the second component is a cheap extra guard.
    _audit_len = len(all_logs)
    _audit_last_ts = all_logs[-1]["Timestamp"] if all_logs else ""
    _audit_cache_key = (_audit_len, _audit_last_ts)
    _cached_audit = st.session_state["_audit_csv_cache"]
    if _cached_audit is None or _cached_audit[0] != _audit_cache_key:
        try:
            _audit_csv_bytes = logs.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")
        except Exception as _csv_exc:
            st.error(f"Could not generate audit log download: {type(_csv_exc).__name__}: {_csv_exc}")
            _audit_csv_bytes = None
            # Cache the failure so subsequent reruns with the same log state skip
            # the generation attempt rather than re-raising and re-displaying the error.
            st.session_state["_audit_csv_cache"] = (_audit_cache_key, None)
        else:
            st.session_state["_audit_csv_cache"] = (_audit_cache_key, _audit_csv_bytes)
    else:
        _audit_csv_bytes = _cached_audit[1]
        if _audit_csv_bytes is None:
            # A previous render already showed st.error; use st.warning on subsequent
            # reruns so the user knows the download is unavailable without seeing a
            # repeated error that implies a new failure on each interaction.
            st.warning("Audit log download is unavailable — an error occurred during CSV generation. Reload the page to retry.")
    if _audit_csv_bytes is not None:
        st.download_button(
            "Download Audit Log CSV",
            data=_audit_csv_bytes,
            file_name="audit_log.csv",
            mime="text/csv",
        )

