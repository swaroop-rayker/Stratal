"""Every language the pulled translators know, and finding a text's language by its script
(TRANS-1.1; ADR-0028 Addendum B, OC-28).

* :data:`LANGUAGES` is NLLB-200's 202 language codes, each with the code this app uses, its
  English name (FLORES-200's) and its script. The app's code is the ISO 639-1 code where the
  language has one and only one script in NLLB (``en``, ``hi``, ``mr``, ``ar`` for Modern
  Standard Arabic); otherwise it is NLLB's own (``ace_Arab``, ``kas_Deva``, ``zho_Hans``).
  ``test_TRANS_1_1_the_table_matches_nllb`` checks the codes against the tokenizer's list.
* :func:`detect` (rule B3, amending rule 5) counts a text's letters by script. A script one
  candidate language alone uses gives that language; a shared script gives its default
  (Latin → English, Devanagari → Hindi …), and :func:`shared` says it was a guess.
"""

from collections.abc import Collection
from dataclasses import dataclass

from stratal.core.errors import NoText


@dataclass(frozen=True)
class Language:
    code: str
    nllb: str
    name: str

    @property
    def script(self) -> str:
        """NLLB's script tag: ``Latn``, ``Deva``, ``Hans`` …"""
        return self.nllb.split("_", 1)[1]


def _table(rows: str) -> tuple[Language, ...]:
    found: list[Language] = []
    for line in rows.strip().splitlines():
        nllb, code, name = (part.strip() for part in line.split("|"))
        found.append(Language(code or nllb, nllb, name))
    return tuple(found)


# NLLB code | the app's code (empty: NLLB's) | English name (FLORES-200)
LANGUAGES: tuple[Language, ...] = _table("""
ace_Arab | | Acehnese (Arabic script)
ace_Latn | | Acehnese (Latin script)
acm_Arab | | Mesopotamian Arabic
acq_Arab | | Ta'izzi-Adeni Arabic
aeb_Arab | | Tunisian Arabic
afr_Latn | af | Afrikaans
ajp_Arab | | South Levantine Arabic
aka_Latn | ak | Akan
amh_Ethi | am | Amharic
apc_Arab | | North Levantine Arabic
arb_Arab | ar | Modern Standard Arabic
ars_Arab | | Najdi Arabic
ary_Arab | | Moroccan Arabic
arz_Arab | | Egyptian Arabic
asm_Beng | as | Assamese
ast_Latn | | Asturian
awa_Deva | | Awadhi
ayr_Latn | | Central Aymara
azb_Arab | | South Azerbaijani
azj_Latn | az | North Azerbaijani
bak_Cyrl | ba | Bashkir
bam_Latn | bm | Bambara
ban_Latn | | Balinese
bel_Cyrl | be | Belarusian
bem_Latn | | Bemba
ben_Beng | bn | Bengali
bho_Deva | | Bhojpuri
bjn_Arab | | Banjar (Arabic script)
bjn_Latn | | Banjar (Latin script)
bod_Tibt | bo | Standard Tibetan
bos_Latn | bs | Bosnian
bug_Latn | | Buginese
bul_Cyrl | bg | Bulgarian
cat_Latn | ca | Catalan
ceb_Latn | | Cebuano
ces_Latn | cs | Czech
cjk_Latn | | Chokwe
ckb_Arab | | Central Kurdish
crh_Latn | | Crimean Tatar
cym_Latn | cy | Welsh
dan_Latn | da | Danish
deu_Latn | de | German
dik_Latn | | Southwestern Dinka
dyu_Latn | | Dyula
dzo_Tibt | dz | Dzongkha
ell_Grek | el | Greek
eng_Latn | en | English
epo_Latn | eo | Esperanto
est_Latn | et | Estonian
eus_Latn | eu | Basque
ewe_Latn | ee | Ewe
fao_Latn | fo | Faroese
pes_Arab | fa | Western Persian
fij_Latn | fj | Fijian
fin_Latn | fi | Finnish
fon_Latn | | Fon
fra_Latn | fr | French
fur_Latn | | Friulian
fuv_Latn | | Nigerian Fulfulde
gla_Latn | gd | Scottish Gaelic
gle_Latn | ga | Irish
glg_Latn | gl | Galician
grn_Latn | gn | Guarani
guj_Gujr | gu | Gujarati
hat_Latn | ht | Haitian Creole
hau_Latn | ha | Hausa
heb_Hebr | he | Hebrew
hin_Deva | hi | Hindi
hne_Deva | | Chhattisgarhi
hrv_Latn | hr | Croatian
hun_Latn | hu | Hungarian
hye_Armn | hy | Armenian
ibo_Latn | ig | Igbo
ilo_Latn | | Ilocano
ind_Latn | id | Indonesian
isl_Latn | is | Icelandic
ita_Latn | it | Italian
jav_Latn | jv | Javanese
jpn_Jpan | ja | Japanese
kab_Latn | | Kabyle
kac_Latn | | Jingpho
kam_Latn | | Kamba
kan_Knda | kn | Kannada
kas_Arab | | Kashmiri (Arabic script)
kas_Deva | | Kashmiri (Devanagari script)
kat_Geor | ka | Georgian
knc_Arab | | Central Kanuri (Arabic script)
knc_Latn | | Central Kanuri (Latin script)
kaz_Cyrl | kk | Kazakh
kbp_Latn | | Kabiyè
kea_Latn | | Kabuverdianu
khm_Khmr | km | Khmer
kik_Latn | ki | Kikuyu
kin_Latn | rw | Kinyarwanda
kir_Cyrl | ky | Kyrgyz
kmb_Latn | | Kimbundu
kon_Latn | kg | Kikongo
kor_Hang | ko | Korean
kmr_Latn | ku | Northern Kurdish
lao_Laoo | lo | Lao
lvs_Latn | lv | Standard Latvian
lij_Latn | | Ligurian
lim_Latn | li | Limburgish
lin_Latn | ln | Lingala
lit_Latn | lt | Lithuanian
lmo_Latn | | Lombard
ltg_Latn | | Latgalian
ltz_Latn | lb | Luxembourgish
lua_Latn | | Luba-Kasai
lug_Latn | lg | Ganda
luo_Latn | | Luo
lus_Latn | | Mizo
mag_Deva | | Magahi
mai_Deva | | Maithili
mal_Mlym | ml | Malayalam
mar_Deva | mr | Marathi
min_Latn | | Minangkabau
mkd_Cyrl | mk | Macedonian
plt_Latn | mg | Plateau Malagasy
mlt_Latn | mt | Maltese
mni_Beng | | Meitei (Bengali script)
khk_Cyrl | mn | Halh Mongolian
mos_Latn | | Mossi
mri_Latn | mi | Maori
zsm_Latn | ms | Standard Malay
mya_Mymr | my | Burmese
nld_Latn | nl | Dutch
nno_Latn | nn | Norwegian Nynorsk
nob_Latn | nb | Norwegian Bokmål
npi_Deva | ne | Nepali
nso_Latn | | Northern Sotho
nus_Latn | | Nuer
nya_Latn | ny | Nyanja
oci_Latn | oc | Occitan
gaz_Latn | om | West Central Oromo
ory_Orya | or | Odia
pag_Latn | | Pangasinan
pan_Guru | pa | Eastern Panjabi
pap_Latn | | Papiamento
pol_Latn | pl | Polish
por_Latn | pt | Portuguese
prs_Arab | | Dari
pbt_Arab | ps | Southern Pashto
quy_Latn | | Ayacucho Quechua
ron_Latn | ro | Romanian
run_Latn | rn | Rundi
rus_Cyrl | ru | Russian
sag_Latn | sg | Sango
san_Deva | sa | Sanskrit
sat_Beng | | Santali (Bengali script)
scn_Latn | | Sicilian
shn_Mymr | | Shan
sin_Sinh | si | Sinhala
slk_Latn | sk | Slovak
slv_Latn | sl | Slovenian
smo_Latn | sm | Samoan
sna_Latn | sn | Shona
snd_Arab | sd | Sindhi
som_Latn | so | Somali
sot_Latn | st | Southern Sotho
spa_Latn | es | Spanish
als_Latn | sq | Tosk Albanian
srd_Latn | sc | Sardinian
srp_Cyrl | sr | Serbian
ssw_Latn | ss | Swati
sun_Latn | su | Sundanese
swe_Latn | sv | Swedish
swh_Latn | sw | Swahili
szl_Latn | | Silesian
tam_Taml | ta | Tamil
tat_Cyrl | tt | Tatar
tel_Telu | te | Telugu
tgk_Cyrl | tg | Tajik
tgl_Latn | tl | Tagalog
tha_Thai | th | Thai
tir_Ethi | ti | Tigrinya
taq_Latn | | Tamasheq (Latin script)
taq_Tfng | | Tamasheq (Tifinagh script)
tpi_Latn | | Tok Pisin
tsn_Latn | tn | Tswana
tso_Latn | ts | Tsonga
tuk_Latn | tk | Turkmen
tum_Latn | | Tumbuka
tur_Latn | tr | Turkish
twi_Latn | tw | Twi
tzm_Tfng | | Central Atlas Tamazight
uig_Arab | ug | Uyghur
ukr_Cyrl | uk | Ukrainian
umb_Latn | | Umbundu
urd_Arab | ur | Urdu
uzn_Latn | uz | Northern Uzbek
vec_Latn | | Venetian
vie_Latn | vi | Vietnamese
war_Latn | | Waray
wol_Latn | wo | Wolof
xho_Latn | xh | Xhosa
ydd_Hebr | yi | Eastern Yiddish
yor_Latn | yo | Yoruba
yue_Hant | | Yue Chinese
zho_Hans | | Chinese (Simplified)
zho_Hant | | Chinese (Traditional)
zul_Latn | zu | Zulu
""")

BY_CODE: dict[str, Language] = {language.code: language for language in LANGUAGES}
NLLB_CODES: dict[str, str] = {language.code: language.nllb for language in LANGUAGES}
MEASURED: tuple[str, ...] = ("en", "hi", "kn")
"""OC-24's measured languages: en↔hi and en↔kn have test sets here. The rest are offered."""
RTL_SCRIPTS = frozenset({"Arab", "Hebr"})
"""Right-to-left scripts: SCR-12 sets ``dir="rtl"`` on their text (SCREENS.md v10)."""

SCRIPT_NAMES: dict[str, str] = {
    "Latn": "Latin",
    "Arab": "Arabic",
    "Cyrl": "Cyrillic",
    "Deva": "Devanagari",
    "Beng": "Bengali",
    "Guru": "Gurmukhi",
    "Gujr": "Gujarati",
    "Orya": "Odia",
    "Taml": "Tamil",
    "Telu": "Telugu",
    "Knda": "Kannada",
    "Mlym": "Malayalam",
    "Sinh": "Sinhala",
    "Thai": "Thai",
    "Laoo": "Lao",
    "Tibt": "Tibetan",
    "Mymr": "Myanmar",
    "Geor": "Georgian",
    "Hang": "Hangul",
    "Ethi": "Ethiopic",
    "Khmr": "Khmer",
    "Tfng": "Tifinagh",
    "Grek": "Greek",
    "Armn": "Armenian",
    "Hebr": "Hebrew",
    "Jpan": "Japanese",
    "Hans": "Han",
    "Hant": "Han",
}

# Each script's letters, by Unicode block. Han is one block for Hans and Hant (they cannot
# be told apart by code point); kana marks Japanese.
_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "Latn": ((0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x1E00, 0x1EFF)),
    "Arab": ((0x600, 0x6FF), (0x750, 0x77F), (0x8A0, 0x8FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "Cyrl": ((0x400, 0x52F),),
    "Grek": ((0x370, 0x3FF),),
    "Armn": ((0x530, 0x58F),),
    "Hebr": ((0x590, 0x5FF),),
    "Deva": ((0x900, 0x97F),),
    "Beng": ((0x980, 0x9FF),),
    "Guru": ((0xA00, 0xA7F),),
    "Gujr": ((0xA80, 0xAFF),),
    "Orya": ((0xB00, 0xB7F),),
    "Taml": ((0xB80, 0xBFF),),
    "Telu": ((0xC00, 0xC7F),),
    "Knda": ((0xC80, 0xCFF),),
    "Mlym": ((0xD00, 0xD7F),),
    "Sinh": ((0xD80, 0xDFF),),
    "Thai": ((0xE00, 0xE7F),),
    "Laoo": ((0xE80, 0xEFF),),
    "Tibt": ((0xF00, 0xFFF),),
    "Mymr": ((0x1000, 0x109F),),
    "Geor": ((0x10A0, 0x10FF),),
    "Hang": ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)),
    "Ethi": ((0x1200, 0x139F),),
    "Khmr": ((0x1780, 0x17FF),),
    "Tfng": ((0x2D30, 0x2D7F),),
    "Kana": ((0x3040, 0x30FF),),
    "Han": ((0x3400, 0x4DBF), (0x4E00, 0x9FFF)),
}

DEFAULTS: dict[str, str] = {
    "Latn": "en",
    "Deva": "hi",
    "Arab": "ar",
    "Cyrl": "ru",
    "Beng": "bn",
    "Ethi": "am",
    "Tibt": "bo",
    "Hebr": "he",
    "Mymr": "my",
    "Tfng": "tzm_Tfng",
    "Han": "zho_Hans",
}
"""Rule B3: a shared script's language when nothing else tells (Han: Chinese, Simplified)."""


def name(code: str) -> str:
    """ "Marathi" for ``mr``; an unknown code as it is."""
    found = BY_CODE.get(code)
    return found.name if found is not None else code


def _script_counts(text: str) -> dict[str, int]:
    counts = dict.fromkeys(_RANGES, 0)
    for character in text:
        if not character.isalpha():
            continue
        point = ord(character)
        for script, ranges in _RANGES.items():
            if any(lo <= point <= hi for lo, hi in ranges):
                counts[script] += 1
                break
    # Japanese is kana mixed with Han: any kana makes the Han letters Japanese.
    if counts["Kana"]:
        counts["Kana"] += counts["Han"]
        counts["Han"] = 0
    return counts


def _candidates(script: str, among: Collection[str]) -> list[str]:
    tags = {"Kana": {"Jpan"}, "Han": {"Hans", "Hant"}}.get(script, {script})
    return [code for code in among if code in BY_CODE and BY_CODE[code].script in tags]


def detect(text: str, among: Collection[str] | None = None) -> str:
    """The language of ``text``, by the script that holds most of its letters (rule B3).

    ``among`` limits the answer to those languages (*Fast*'s six, *Auto*'s three): only their
    scripts are counted, as rule 5 did. ``no_text`` when no letter is in a counted script.
    """
    pool: Collection[str] = among if among is not None else BY_CODE.keys()
    counts = _script_counts(text)
    usable = {script: n for script, n in counts.items() if n and _candidates(script, pool)}
    if not usable:
        raise NoText(
            "There are no letters to translate.",
            suggested_action="Type a sentence in a language the engine translates.",
        )
    script = max(usable, key=lambda s: usable[s])
    candidates = _candidates(script, pool)
    default = DEFAULTS.get(script)
    return default if default in candidates else candidates[0]


def shared(code: str, among: Collection[str] | None = None) -> bool:
    """True when other languages (``among`` them) use ``code``'s script, so finding it from the
    script was a guess: the answer then asks to choose *From* (rule B3)."""
    found = BY_CODE.get(code)
    if found is None:
        return False
    pool = among if among is not None else BY_CODE.keys()
    han = {"Hans", "Hant"}
    same = han if found.script in han else {found.script}
    return sum(1 for c in pool if c in BY_CODE and BY_CODE[c].script in same) > 1
