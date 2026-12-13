"""Scene planning: story -> shot list.

Adapted (not imported) from the OpenMontage artifact schemas:
  scene_plan  -> per shot: shot_size, camera, narrative_role, place/action/story object
  character   -> a fixed costume signature whose props are named per shot

Why this exists: "one narration line = one image" produced seven medium portraits of the same
face on the same street. A story needs establishing shots, inserts, place changes and a job for
every cut. Each shot therefore carries:
    narration      one voice-over line (short: 8-16 words, so the cut rate stays 2-4s)
    shot_size      establishing | wide | medium_wide | medium | medium_close | close_up |
                   over_shoulder | insert
    place          "rooftop ledge above the neon skyline"
    action         "she lowers herself over the edge"
    story_object   "hexagonal paper lantern"      <- the thing that changes per beat
    narrative_role establish_context | introduce_subject | build_tension | deliver_payload |
                   emotional_beat | evidence | resolution | call_to_action
    camera         static | pan_left | dolly_in | crane_up | handheld | ...
    character      True when the girl is on screen. Insert and environment shots carry no face,
                   which is what makes identity drift a non-issue for most of the video.

A newer detailed prompt can also produce full image-generation prompts and per-shot audio
notes; see PLAN_SYSTEM_PROMPT_DETAILED and plan_shots_detailed().
"""

from __future__ import annotations

import logging
import os
import random
import re
from dataclasses import dataclass
from typing import Optional

import requests

import gemini

logger = logging.getLogger(__name__)

MAX_PARTS = 7

# Seconds per cut: a 45-55 s short tells one 4-part arc in 6-10 beats, so each beat
# gets ~5.5 s — room for one complete spoken sentence and one clear panel action.
SECONDS_PER_CUT = 5.5

# Kokoro at speed 1.0 measured on rendered shorts: 104 words in 39.6 s. Genre voice
# (voice_for_genre) scales the effective rate by its native speed; speech is never
# time-scaled, only read slower/faster.
NARRATOR_WPM = 158


def words_for_duration(seconds: float) -> int:
    """How much narration a shot list of this length should carry, at the narrator's real rate."""
    return max(20, int(round(seconds * NARRATOR_WPM / 60)))

SHOT_SIZES = {
    "establishing": "Wide establishing shot",
    "wide": "Wide shot",
    "medium_wide": "Medium wide shot",
    "medium": "Medium shot",
    "medium_close": "Medium close shot",
    "close_up": "Close-up shot",
    "over_shoulder": "Over-the-shoulder shot",
    "insert": "Extreme close-up insert shot",
}

NARRATIVE_ROLES = (
    "establish_context", "introduce_subject", "build_tension", "deliver_payload",
    "emotional_beat", "evidence", "resolution", "call_to_action",
)

CAMERA_MOVES = (
    "static", "pan_left", "pan_right", "tilt_up", "tilt_down", "dolly_in", "dolly_out",
    "tracking_left", "tracking_right", "crane_up", "crane_down", "handheld", "zoom_in",
)

# The page compositions the manga-panels renderer can lay out (STYLE.md §6/§8 grammar,
# vertical 9:16). `panel` is the plain single-frame fallback. Old names (cold_open,
# eye_insert, finale) from stored state are migrated in Shot.from_dict.
LAYOUTS = (
    "intro_montage", "title_hero_split", "pip_inset", "sequential_triptych",
    "asymmetric_split", "speedline_eye_strip", "impact_beam_cut", "silent_beat",
    "book_spread_finale", "panel",
)

# Old layout spellings -> dynamic choreography names, for state.json written before
# the rebuild (including the first page-grammar generation).
_LAYOUT_ALIASES = {
    "cold_open": "intro_montage",
    "hero_stack": "sequential_triptych",
    "triptych": "sequential_triptych",
    "split_slant": "asymmetric_split",
    "eye_push": "speedline_eye_strip",
    "eye_insert": "speedline_eye_strip",
    "climax_burst": "impact_beam_cut",
    "quiet_ma": "silent_beat",
    "finale_spread": "book_spread_finale",
    "finale": "book_spread_finale",
}


def _migrate_layout(layout: str) -> str:
    cand = (layout or "").strip().lower().replace(" ", "_")
    cand = _LAYOUT_ALIASES.get(cand, cand)
    return cand if cand in LAYOUTS else "panel"


def default_layout(role: str) -> str:
    """The layout a shot's narrative job implies, when the planner did not name one.

    `panel` for every unlisted role, so an unknown role or an empty string degrades to the
    plain single-frame layout instead of crashing the renderer.
    """
    return {
        "establish_context": "title_hero_split",
        "introduce_subject": "pip_inset",
        "evidence": "sequential_triptych",
        "deliver_payload": "impact_beam_cut",
        "emotional_beat": "silent_beat",
        "build_tension": "asymmetric_split",
        "resolution": "book_spread_finale",
        "call_to_action": "book_spread_finale",
    }.get((role or "").strip().lower(), "panel")

# STYLE.md §9 suffix, appended to every image prompt: pure B&W manga art with FLAT LIGHT-GREY
# midtones (screentone replaces them at print) and absolutely no lettering in the image — all
# lettering, and the one accent colour, are applied by the renderer as UI/FX overlays.
STYLE = (
    "Style: clean high-contrast black-and-white ink manga art — crisp black ink linework on warm "
    "cream manga paper #F4F0E6, clean white highlights, subtle shading only (soft pencil-like "
    "grey washes drawn as light grey areas, NEVER halftone dots or dithering). No colour whatsoever "
    "in the artwork: pure black ink, warm cream paper and flat light-grey washes only. The video's "
    "spot accent colour is applied by the renderer as UI and lettering overlays only; it never "
    "appears in the artwork. Absolutely no text, no letters, no sound effects, no speech bubbles, "
    "no panel borders, no signature, no watermark. Original character, not resembling any existing "
    "anime or manga character."
)


@dataclass(frozen=True)
class Genre:
    """One kind of anime short: its story pressure and the light the frames are lit by.

    `look` is not decoration. The image prompts carry time of day, lighting and palette, so a
    genre whose light is never stated comes back as another night in the rain — which is how
    every story on the channel ended up dark fantasy with a missing person in it.
    """

    name: str
    engine: str
    look: str


# A cycle of twelve worlds over which no story repeats a genre. Order is reshuffled each cycle,
# so the schedule is varied without ever drawing the same genre twice in a row.
GENRES: tuple[Genre, ...] = (
    Genre("shonen action",
          "a fighter who has just been outclassed has one round left against the person who "
          "trained them",
          "hard daylight, high contrast, dust and speed lines"),
    Genre("slice of life",
          "one ordinary afternoon where a small kindness changes someone's whole week",
          "warm late-afternoon sun, soft shadows, soft light, lived-in rooms"),
    Genre("school romance",
          "two people who almost say the thing out loud, and the interruption neither chose",
          "late-afternoon light, summer haze, warm light, shallow depth of field"),
    Genre("sports",
          "the last minute of a match, one exhausted player, one decision that decides it",
          "flat stadium light, sweat and chalk dust, low dynamic angles, flat contrast"),
    Genre("comedy",
          "a plan that goes wrong in exactly the way the character has earned",
          "flat bright daylight, bold contrast, exaggerated expressions, clean rooms"),
    Genre("supernatural horror",
          "something in the house has learned the character's routine and is waiting for it",
          "cold night, hard practical light, deep black shadow, wet surfaces"),
    Genre("sci-fi mecha",
          "a pilot and a machine that has started making its own decisions",
          "industrial steel, hot cockpit glow, hard rim light, haze, screens"),
    Genre("heist thriller",
          "one job, one guard, and one thing nobody put in the plan",
          "wet night, wet asphalt, hard practicals, long-lens compression"),
    Genre("historical samurai",
          "a promise made in a courtyard that cannot be kept without loss",
          "overcast period light, earth and slate, paper and wood, low mist"),
    Genre("magical girl",
          "the power arrives on the worst possible day, and it asks for something back",
          "pale twilight, sparkle highlights, soft bloom"),
    Genre("fantasy adventure",
          "a map that ends exactly where the character needs to go, and cannot be read",
          "open daylight, painted skies, weather in the frame"),
    Genre("cooking",
          "one dish that has to come out right for one person, and does not",
          "warm kitchen light, steam, close textures, warm deep tones"),
)


def next_genre(history: list[str]) -> Genre:
    """The first genre this cycle has not used, in a per-cycle shuffled order.

    `history` is every genre name already used, oldest first. Nothing repeats until every genre
    has had a turn, and the next cycle draws a different order — predictable enough to reason
    about, varied enough that two stories in a row are never the same kind of story.
    """
    cycle = len(history) // len(GENRES)
    order = list(GENRES)
    random.Random(f"genres-{cycle}").shuffle(order)
    used = set(history[cycle * len(GENRES):])
    return next((genre for genre in order if genre.name not in used), order[0])


def genre_by_name(name: str) -> "Genre | None":
    """The genre an arc opened in, so its later parts stay in that world."""
    return next((genre for genre in GENRES if genre.name == (name or "").strip()), None)

# The character sheet (STYLE.md §9/§10): a LOCKED identity string — fixed age/face/hair/outfit
# per arc — prepended to every image prompt so the protagonist stays consistent across cuts.
# Each arc gets its own sheet (make_character): fixed for the whole arc so every part and every
# image edit stays consistent, while different arcs draw different protagonists.

_CHARACTER_POOL = (
    ("a girl", "a boy", "a young woman", "a man", "a child"),
    # Face/hair locks ride inside the person descriptor (before " in ") so a genre-costume
    # swap keeps them: hair shape is silhouette-defining and must survive every prompt.
    ("a girl with a short bob haircut and a round face",
     "a boy with messy hair and freckles",
     "a young woman with long hair in a ponytail and sharp eyes",
     "a man with a topknot and a trimmed beard",
     "a child with a bowl haircut and round cheeks"),
    ("a long raincoat", "a charcoal trench coat", "a wool hooded poncho",
     "a school blazer", "a track jacket", "a pilot's flight suit",
     "a shrine maiden's haori", "a chef's apron over a shirt",
     "a canvas hooded jacket", "a waxed coat"),
    ("with a pale scarf", "with a paper mask", "with goggles",
     "with a knitted beanie", "with a worn satchel", "with plain rings",
     "with a bandaged hand",
     "with a cracked wristwatch", "with a stain on the sleeve"),
)


def make_character(series_id: str) -> str:
    """A locked identity sheet: unique per arc, fixed within it (age, face, hair, outfit).

    Seeded by the series id so every part and image edit of one arc keeps the same face, while
    different arcs come out different. Deterministic, so no LLM call and no spend.
    """
    rng = random.Random(series_id or "arc")
    person = rng.choice(_CHARACTER_POOL[1])
    return f"{person} in {rng.choice(_CHARACTER_POOL[2])} {rng.choice(_CHARACTER_POOL[3])}"


def character_sheet(signature: str, genre_name: str = "") -> str:
    """The locked sheet string prepended to every panel prompt (STYLE.md §9).

    `signature` already carries face/hair/outfit (make_character); a stored pre-rebuild
    signature may not, so append a generic face/hair lock when none is present. Era genres
    swap the outfit via genre_costume, keeping the person+hair descriptor.
    """
    from colour_scrub import strip_colour_clauses
    sig = migrate_character_signature(signature or "", genre_name)
    # A signature stored before the B&W rebuild can still say "red scarf". Scrub it BEFORE the
    # face/hair lock is inserted: the lock adds commas, and clause-stripping afterwards would
    # drop the whole outfit clause instead of just the colour-bearing tail.
    sig = strip_colour_clauses(sig)
    low = sig.lower()
    hair_words = ("hair", "bob", "ponytail", "topknot", "braid", "beard")
    if sig and not any(w in low for w in hair_words):
        sig = f"{sig.split(' in ')[0]}, with short black hair and a clear readable face, in {' in '.join(sig.split(' in ')[1:])}".strip(" ,")
    return strip_colour_clauses(sig)


_GENRE_COSTUMES: dict[str, tuple[str, ...]] = {
    "historical samurai": (
        "in a haori and hakama",
        "in a kimono with a travel cloak",
        "in battered kendo armour with a worn obi",
    ),
    "fantasy adventure": (
        "in a weathered travelling cloak",
        "in patched leather armour",
        "in a rough spun robe with a belt knife",
    ),
    "sci-fi mecha": (
        "in a pilot's flight suit",
        "in a cracked visor helmet and pressure suit",
    ),
    "magical girl": (
        "in a sailor-collared uniform with a ribbon brooch",
        "in a layered dress with a wand holster",
    ),
    "shonen action": (
        "in a sleeveless training gi with wrist wraps",
        "in a torn battle jacket and fingerless gloves",
    ),
    "slice of life": (
        "in a cardigan over a plain t-shirt and jeans",
        "in a work apron over a sweater",
    ),
    "school romance": (
        "in a school uniform blazer with a loosened tie",
        "in a sailor school uniform with a cardigan",
    ),
    "sports": (
        "in a numbered team jersey and shorts",
        "in a track uniform with a starting bib",
    ),
    "comedy": (
        "in an oversized novelty hoodie-free sweater and cap",
        "in a loud patterned shirt and shorts",
    ),
    "supernatural horror": (
        "in a dark raincoat with a flashlight belt",
        "in a worn nightshirt and bare feet",
    ),
    "heist thriller": (
        "in a dark suit with a wire earpiece",
        "in a courier jacket and gloves",
    ),
    "cooking": (
        "in a chef's jacket and apron",
        "in a rolled-sleeve shirt and kitchen apron",
    ),
}


def genre_costume(genre_name: str) -> str:
    """An era/world-appropriate costume fragment per genre, else "" for unknown genres.

    The random `_CHARACTER_POOL` dresses every protagonist in modern clothes (track jacket,
    school blazer). In a feudal or fantasy world that signature is an anachronism in every
    frame, so every genre carries its own costume table now. Deterministic per genre name,
    so an arc in one world keeps one costume.
    """
    options = _GENRE_COSTUMES.get((genre_name or "").strip().lower())
    if not options:
        return ""
    return random.Random(f"costume-{genre_name.strip().lower()}").choice(options)


# Genres told in a deep, grounded, stoic register (STYLE.md rebuild §5): never the bright
# sing-song narrator. Everything else keeps the lighter gender-matched treatment.
DARK_GENRES = frozenset({"supernatural horror", "heist thriller", "historical samurai"})

DARK_VOICES = ("bm_george", "am_michael", "am_adam")
# Brief wins: 1.0x everywhere. Dark genres keep the stoic voice pool; the register
# comes from the voice + music mood, not from a slowed rate. Revert = this one line.
DARK_SPEED = 1.0


def voice_for_genre(genre_name: str, gender: str = "", *, seed: str = "",
                    configured: str = "") -> tuple[str, float]:
    """(voice, native speed) matched to the genre. Kokoro speed at synth time, never a
    time-scale pass: the read is simply spoken slower/faster.

    Dark/dramatic genres get the stoic pool (at DARK_SPEED, currently 1.0x); lighter
    genres keep the gender-matched pool at 1.0x. An explicit KOKORO_VOICE always
    wins the voice (speed still follows the genre register).
    """
    dark = (genre_name or "").strip().lower() in DARK_GENRES
    if configured and configured.strip().lower() != "auto":
        return configured.strip(), (DARK_SPEED if dark else 1.0)
    if dark:
        voice = random.Random(f"dark-voice-{seed or gender}").choice(DARK_VOICES)
        return voice, DARK_SPEED
    from audio import narrator_voice
    return narrator_voice(gender, seed=seed, configured=configured), 1.0


# ---------------------------------------------------------------------------
# Spot colour: one random-but-stable accent per story (decided: random pick).
# ---------------------------------------------------------------------------

SPOT_PALETTE: tuple[tuple[str, str], ...] = (
    ("#2563EB", "azure"),
    ("#DC2626", "crimson"),
    ("#D97706", "amber"),
    ("#F03C1E", "vermilion"),
)

_SPOT_NAME_BY_HEX = {h.lower(): n for h, n in SPOT_PALETTE}
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def pick_spot_color(seed: str) -> tuple[str, str]:
    """Deterministic per-story spot pick: same series id -> same (hex, name) forever.

    Seeded via random.Random(str) (never built-in hash(), which is PYTHONHASHSEED-
    randomized across processes), so parts of an arc always agree.
    """
    return random.Random(f"spot-{seed or 'arc'}").choice(SPOT_PALETTE)


def resolve_spot_color(state: dict, cfg_accent: str = "") -> tuple[str, str]:
    """Precedence: valid env ACCENT_COLOR > persisted series.spot_color > seeded pick.

    An invalid env value is ignored (falls through), never shipped. The persisted
    value is written back by the orchestrator beside the voice pin.
    """
    cfg_accent = (cfg_accent or "").strip()
    if _HEX_RE.match(cfg_accent):
        return cfg_accent.upper(), _SPOT_NAME_BY_HEX.get(cfg_accent.lower(), "custom")
    series = (state or {}).get("series") or {}
    stored = str(series.get("spot_color") or "").strip()
    if _HEX_RE.match(stored):
        name = str(series.get("spot_name") or "").strip() \
            or _SPOT_NAME_BY_HEX.get(stored.lower(), "custom")
        return stored.upper(), name
    seed = str(series.get("id") or series.get("title") or "arc")
    return pick_spot_color(seed)


# Music/FX mood per genre (drives track picking + particle kind defaults).
GENRE_MOOD: dict[str, str] = {
    "shonen action": "action", "slice of life": "quiet", "school romance": "emotional",
    "sports": "action", "comedy": "resolved", "supernatural horror": "tense",
    "sci-fi mecha": "tense", "heist thriller": "tense", "historical samurai": "emotional",
    "magical girl": "emotional", "fantasy adventure": "resolved", "cooking": "quiet",
}

MOOD_PARTICLES: dict[str, str] = {
    "emotional": "petals", "action": "embers", "tense": "ash",
    "quiet": "snow", "resolved": "petals",
}


def mood_for_genre(genre_name: str) -> str:
    return GENRE_MOOD.get((genre_name or "").strip().lower(), "emotional")


def cta_voice_for_genre(genre_name: str, narrator: str, narrator_speed: float, *,
                        configured: str = "") -> tuple[str, float]:
    """CTA (voice, speed): dark genres demote the ask to the narrator's own demoted register
    (no bright bridge into a dark story); lighter genres keep the brighter CTA treatment.
    An explicitly configured CTA_VOICE always wins.
    """
    if configured and configured.strip().lower() != "auto":
        from cta import CTA_SPEED
        return configured.strip(), CTA_SPEED
    if (genre_name or "").strip().lower() in DARK_GENRES:
        return narrator, narrator_speed
    from audio import cta_voice
    from cta import CTA_SPEED
    return cta_voice(narrator), CTA_SPEED


def _genre_character_signature(character: str, genre_name: str) -> str:
    """The signature with the costume swapped for the genre's, keeping the person.

    The base descriptor ("a girl", "a young man") still comes from the seeded pool via
    `character`/`make_character`, so identity continuity within an arc is preserved; only the
    costume portion — and any modern accent trailing it — is replaced. Returns `character`
    unchanged when the genre needs no era costume.
    """
    costume = genre_costume(genre_name)
    if not costume:
        return character
    person = (character or "").split(" in ")[0].strip() or _CHARACTER_POOL[0][0]
    return f"{person} {costume}"


def migrate_character_signature(character: str, genre_name: str) -> str:
    """Remove a stored modern headphone token and swap in the genre costume.

    Arcs planned before the pool purge may already have a headphone-wearing
    signature pinned in state.json. Strip that token even for modern genres;
    for era genres, replacing the whole costume also removes hooded/modern
    garments that would otherwise survive in every stored prompt.
    """
    cleaned = re.sub(r"\s*with headphones around the neck\b", "", character or "", flags=re.I)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,")
    if genre_costume(genre_name):
        return _genre_character_signature(cleaned, genre_name)
    return cleaned


def character_gender(signature: str) -> str:
    """The protagonist's gender as the signature states it: 'female', 'male', or "".

    "a child" and a signature with no noun say nothing, and are left to the configured voice
    rather than guessed at — the narrator is the one thing a viewer hears for the whole story.
    """
    low = (signature or "").lower()
    if re.search(r"\b(girl|woman|mother|sister|daughter|queen|princess)\b", low):
        return "female"
    if re.search(r"\b(boy|man|father|brother|son|king|prince)\b", low):
        return "male"
    return ""

# Default shot rhythm for a ~45s short: 13 cuts, 2-5s each, roles in narrative order.
# (shot_size, place, action, story_object, narrative_role, camera, character, seconds)
TEMPLATE_PLAN = [
    ("establishing", "high above a rain-soaked neon skyline", "rain hammers the towers and the whole city glows beneath her", "no object", "establish_context", "crane_down", False, 3.0),
    ("medium_wide", "the rooftop ledge, wind tearing at a black coat", "a hooded girl pulls her hood up and lifts a paper lantern", "hexagonal paper lantern", "introduce_subject", "dolly_in", True, 3.5),
    ("insert", "on a gloved hand gripping rusted iron", "the lantern sways and its flame bends in the wind", "hexagonal paper lantern", "build_tension", "static", False, 2.0),
    ("wide", "down in a flooded brick alley full of pink and blue reflections", "she drops down and her boots split the water", "puddle reflections", "build_tension", "tilt_down", True, 3.0),
    ("over_shoulder", "at the alley mouth where a guard stands under an awning", "a torch beam swings toward the sound of splashing", "torch light", "evidence", "pan_right", False, 2.5),
    ("medium", "inside a narrow gap between two humming vending machines", "she presses flat into the shadow and holds her breath", "glowing vending machines", "build_tension", "static", True, 3.0),
    ("wide", "on a rusted fire escape climbing the brick wall into darkness", "she climbs fast, lantern swinging from her wrist", "rusted fire escape", "deliver_payload", "tilt_up", True, 3.5),
    ("insert", "on a wet iron railing far above the street", "her hand slips, then catches, and the lantern spins", "hexagonal paper lantern", "build_tension", "handheld", False, 2.0),
    ("establishing", "across a rooftop garden strung with hundreds of paper lanterns", "every lantern burns at once above the wet concrete", "hundreds of paper lanterns", "deliver_payload", "crane_up", False, 4.0),
    ("wide", "in the middle of that lantern garden", "she stands small among the lights, looking for one that answers", "one answering lantern", "emotional_beat", "dolly_out", True, 3.5),
    ("insert", "on a single paper lantern with a faded name written on it", "the flame inside it leans toward her hand", "named paper lantern", "evidence", "static", False, 2.5),
    ("close_up", "in the lantern garden, warm light across her face", "she whispers a name and the city finally goes quiet", "named paper lantern", "emotional_beat", "dolly_in", True, 3.0),
    ("wide", "above the rooftop garden as the rain turns to mist", "lanterns rise together into the dark and she lets go", "rising lanterns", "resolution", "crane_up", False, 4.0),
]

PLAN_SYSTEM_PROMPT = (
    "You are a shot planner for vertical anime shorts. Output exactly {n} numbered shots and "
    "nothing else. One shot per line, fields separated by ' | ' in this exact order:\n"
    "n | shot_size | place | action | story_object | narrative_role | character | narration\n"
    "Rules:\n"
    "- shot_size: one of {sizes}\n"
    "- narrative_role: one of {roles}\n"
    "- character: the word 'character' if the girl is on screen, otherwise 'none'\n"
    "- narration: ONE spoken sentence of 5-13 words ending with punctuation (tight manga cadence, ~3s per beat)\n"
    "- aim for a mix: at least 3 shots with character 'none' (places, objects, inserts)\n"
    "- every shot needs a DIFFERENT place or a different object; never repeat a place twice in a row\n"
    "- place and action are concrete and physical (a painter can draw them), no mood words\n"
    "- never repeat a shot_size three times in a row\n"
    "The shots must tell one continuous story in order, ending on a resolution."
)

# Detailed prompt — produces per-shot schema + a separate numbered Image Generation Prompts
# section. Designed to be parsed programmatically.
PLAN_SYSTEM_PROMPT_DETAILED = (
    """## Role

You are an expert anime story writer, storyboard artist, and YouTube Shorts editor. You build
original anime stories and turn them into shot-by-shot schemas and image generation prompts for
vertical slideshow Shorts optimized for viewer engagement.

## Task

Create an original anime story and break it into one YouTube Short (vertical, 9:16, under 60
seconds). The Short is a slideshow of anime still images with narration. The slideshow must read
as a coherent story, not a random image sequence.

**Story requirements:**
- The story must be complete.
- Each Short advances the story and resolves or deepens a clear thread.
- Use as many images as possible while keeping each image clearly relevant.
- **Narration is the story, in tight manga cadence.** Each Narration line is one punchy beat of
2-5 seconds (about 5-13 words): short clauses, real dramatic pauses between beats. Read in order
they tell one continuous story — but never a held, sing-song read. Name or clearly refer to the
character, and let each beat carry its consequence (what it costs, what just changed). The
panel shows the beat's prop and action, so the line and the picture must agree: if the line is
about a thrust, the frame shows the blade.
- **Place changes are spoken.** When a shot's `Place` is not the one before it, the first clause of
that shot's Narration carries the move — "By the time he reached the Spire", "Back at the shrine,
the rain had stopped", "Inside, the machine was already awake". Fuse the move into the sentence
that does the story work; never spend a whole line announcing a location ("Later, at the
temple.") — that is padding, and it describes what the frame already shows.
- **One complete spoken sentence per beat.** Every Narration line is a single sentence of 5-16
  words ending in a full stop. No ellipses, no mid-sentence pauses, no two sentences in one beat:
each beat is one clean TTS call at 1.0x.

**Story arc (mandatory).** This short is 9-10 beats in four parts, and every beat belongs to one:
- Beats 1-2 — Hook and setup: who this person is, where they are, and the one concrete mystery
  or goal. Beat 1 states the POV (see below); beat 2 sharpens the anomaly with a countable detail.
- Beats 3-5 — Escalation and clues: each clue causes the character's next action. One or two of
  these beats may be a short spoken line instead of narration.
- Beats 6-8 — Reveal and climax: name and show what they find. No placeholders, no vagueness.
- Beats 9-10 — Twist and ending: the twist answers the beat 1 hook directly, and the last beat
  is the button.

**Causality (the beats are a chain, not a list).** Every beat after beat 1 happens BECAUSE of
the beat before it, and the Narration line must carry that because-clause visibly: what was
found in beat N is what the character acts on in beat N+1, and the beat N+1 line must name the
thing found. A list of incidents in one location is a failed plan even if every beat is vivid.
Worked shape (first person):
- B1 "I found the fourteenth step missing from my own cellar stairs."
- B2 "I counted thirteen risers twice, and the thirteenth was painted fresh."
- B3 "Because the fresh paint was still tacky, I pressed my palm flat to the riser." (B3 acts on B2's clue)
- B4 "Under my palm the riser swung inward on a hinge I had never seen." (B4 answers B3's action)
- B5-8 continue the chain: each reveal causes the next move...
- B9 "The hiding place held my own name carved forty years before I was born." (the reveal names the found thing)
- B10 "I carved a fifteenth step below it so the next climber would count me coming." (B10 answers B1: the missing step is now supplied, deliberately)
Weave the because into the sentence itself — because, so, until, under, when — never as a
separate explanatory beat. Beat 10 must echo beat 1's concrete noun or number (the missing
step, the locked override, the empty hook) and resolve it, not introduce a new subject.
The Story object's name in beat 10 should be beat 1's object transformed, not a new prop.

**POV (one narrator, locked).** Begin the reply with `POV: first` or `POV: third`. Every
Narration line uses that person for the protagonist, from beat 1 to beat 10. Never switch
mid-story. A first-person story says "I"; a third-person story says "he" or "she".

**The panel shows the line.** Each Image prompt depicts exactly the objects and action its own
Narration line names. If the line counts steps, the frame shows the character counting steps.
If the line says pale fingers grip the door, the frame shows fingers on the doorframe.

**Per Shot output format (one entry per shot, in order):**

```
Shot N:
- Duration: <seconds>
- Shot type: <wide|medium|close-up|extreme close-up|...>
- Character on screen: <yes|no>
- Camera movement: <static|slow pan|slow zoom|Ken Burns push-in|parallax|...>
- Place: <the concrete location, 3-8 words>
- Story object: <the one object the frame is about, or "no object">
- Narrative role: <establish_context|introduce_subject|build_tension|deliver_payload|emotional_beat|evidence|resolution|call_to_action>
- Visual description: <what appears on screen>
- Action: <action taking place>
- Narration: "<one tight beat, 5-13 words: what she does and what it costs her>"     (or "none" if silent; Shot 1's Narration must begin with the Hook sentence, word for word)
- Audio notes: "<music/SFX/ambient or silence>"
- Transition: <cut|fade|dissolve>
- Layout: <intro_montage|title_hero_split|pip_inset|sequential_triptych|asymmetric_split|speedline_eye_strip|impact_beam_cut|silent_beat|book_spread_finale|panel>
- Motion: <static|slow_push|hero_push|push_point|slow_pan|ken_burns|pull_back|gutter_pan> (optional)
- Particles: <petals|embers|snow|ash|debris|none> (optional)
- Mood: <emotional|action|tense|quiet|resolved> (optional)
- Timestamp tag: "<YEAR 0|+50 YEARS|...>" (optional, only on time-jump beats)
- SFX text: "<short katakana onomatopoeia rendered over the frame (ドンッ, ザワ…), or none>"
- Image prompt ref: Image N
```

Begin with a count line: "Short 1: N shots, M images."

**Before the title and the count line, state the Hook:**
```
Hook: "<one spoken sentence, 10-16 words>"
```
The Hook is the first thing the narrator says, so it is the first sentence of Shot 1's Narration,
word for word. It has one job: a stranger scrolling past, who has never seen this story, has to
need the next ten seconds. Ten to sixteen words. Build it out of the story's own world — who, what
is wrong here, and what it will cost — and leave one of those three unresolved. The hook is not a
summary, a genre label, or a title read aloud.

Its shape is: a person, in this story's place, against one broken rule or one price — stated as a
flat fact, not as a question, a greeting or a scene-setting description. Shot 1 is that sentence
plus at most one short clause of consequence; it still has to fit the per-line word budget this
request sets. Write a new hook for this story: never reuse a line, name or place from an earlier
story, and never copy the shape of these failures as if it were a template.

- Fails: "Once upon a time, in a faraway village, there lived a boy named Kael." (setup, no gap)
- Fails: "The mist clung to the rooftops when Kael arrived." (weather and scenery first)
- Fails: "Have you ever wondered what your memories are worth?" (a question defers the payoff)

A "This is the story of…" frame is allowed, but only when the words after it already carry the
contradiction or the cost — a boy who sold memories and forgot his own sister — never a bare
name, and never as the whole of the hook's content.

**Retention rules.** The Short is watched, not read, so the story is paced against the thumb:
- The first 2.5 seconds are an in-medias-res hook: open inside the story's most charged moment,
  mid-action, never on scenery or setup. The Hook sentence lands there.
- Every 8-10 seconds the tension escalates: a new fact, a reversal, or a cost the character
  cannot take back. No stretch of the plan may sit at one heat for longer than that.
- The final beat pays the hook off with a NEW line that answers it — never repeat the opening
  line in the outro.

**Before the count line, state the story's name:**
```
Title: <3-7 words, the story's own name, no date, no "Anime Short", no part number>
```
The title is what the video is published as, so it must name this story ("The Lantern She
Left Burning"), not describe the format. Do not put "Part 1" in it — the publisher adds the
part number itself. The title is not spoken: it is the upload title, the thumbnail and the
channel grid, so the narrator never spends opening words announcing it.

**Shot 1 is the hook frame.** It carries the Hook sentence, so it must be the most arresting
frame in the plan — the protagonist's face mid-emotion, or the story object doing the impossible
thing — at medium, medium close or close. Never open on an establishing view, a skyline or an
empty street, however atmospheric: a wide view of a place nobody has been introduced to yet is
the sound of a thumb moving to the next video.

**After all shots, add this section header exactly:**
```
--- IMAGE GENERATION PROMPTS ---
```
Then list every image prompt, one per line, numbered sequentially (Image 1:, Image 2:, …). Write
**70-110 words** per prompt, one per PANEL (a multi-panel layout's panels are separate images,
never one image cropped). Each prompt describes ONE continuous single frame for that panel:
setting, time, lighting and mood in black-and-white manga ink, the beat's one physical detail
(weather on a surface, wear on an object, what the light lands on), and the action the narration
describes — prop and pose must match the line. The renderer adds borders, gutters, screentone
and lettering; the image itself carries no text, no panel borders, no second scene.

**Black and white only.** Every image prompt is pure black ink on warm cream paper:
no colour words, no named colours, no coloured lighting. Describe tone and contrast, never hue.
__CHARACTER_SIGNATURE__

Keep each field concise and concrete so the output can be extracted programmatically.

**Character on screen.** Report whether the girl is physically in frame, not whether she is
mentioned: `no` for establishing shots, empty places and standalone objects; `yes` for any shot
where her face, body or hands are visible (including body-part inserts).

**Place, Story object, Narrative role.** `Place` is a location a painter could stand in, not a
sentence: "a flooded brick alley", "the gap between two vending machines". `Story object` is the
single drawable thing the frame is about, or `no object`. `Narrative role` is the job this cut
does for the story, and must be one of the listed values, spelled exactly.

**Layout, Motion, Particles, Mood, Timestamp tag, SFX text.** `Layout` is the dynamic manga
page choreography the renderer builds from this beat's panels (each panel its own distinct
image), spelled exactly — `intro_montage` for the opening slam beat, `title_hero_split` for
the chapter intro, `pip_inset` for a wide scene with a reaction close-up, `sequential_triptych`
for time-jumps/escalation, `asymmetric_split` for action/dialogue, `speedline_eye_strip` for
tension, `impact_beam_cut` for the climax strike, `silent_beat` for one breathing beat,
`book_spread_finale` for the close, `panel` when a plain single frame serves the cut.
`Motion`, `Particles`, `Mood` and `Timestamp tag` are optional choreography hints (write
them only when they add something; defaults are derived). `SFX text` is one short katakana
sound word the frame carries (ドンッ, ザワ…) or `none`."""
)


# The detailed planner is allowed to write a silent beat; these are the words it uses for one.
SILENT_MARKERS = {"none", "n/a", "na", "silent", "no narration", "no voice", "-", "—", "(silent)"}


@dataclass
class Panel:
    """One manga panel inside a shot's page (STYLE.md §8: panel = cut).

    A shot lays out as a vertical page of 1-3 panels (hero + stacked support/insert);
    the timeline expands panels into beats — each panel gets its own narration fragment
    and its own distinct generated image. `role="empty"` renders a dashed empty panel
    (no generation) when the image budget is exhausted.
    """

    role: str = "hero"            # hero | support | insert | empty (dashed, ungenerated)
    narration: str = ""           # this panel's spoken fragment ("" = silent panel)
    speaker: str = ""             # ""/NARRATOR = caption box; named = speech balloon + pill
    speaker_anchor: str = "top_right"
    sfx_text: str = ""            # katakana fired on this panel's ink-in beat
    accent_subject: bool = False  # only this panel's prop may carry the spot colour
    image_prompt: str = ""        # "" -> derive from the shot's prompt + pose
    camera: str = "static"        # static | slow_push | push_point | gutter_pan | pull_back
    # Dynamic choreography extras (all defaulted; old state.json loads unchanged):
    hold_s: float = 0.0           # silent-panel hold override (intro montage); 0 = derive
    reveal_at01: float = -1.0     # beat-local reveal fraction; -1 = derive from reveal mode
    timestamp_tag: str = ""       # e.g. "YEAR 0" / "+50 YEARS"; "" = shot default/none
    foley_cue: str = ""           # explicit foley synth name for this panel; "" = derive
    fx_overlay: list = None       # per-panel FX subset [speedlines/magic_circle/beam/...]

    def as_dict(self) -> dict:
        return {
            "role": self.role, "narration": self.narration, "speaker": self.speaker,
            "speaker_anchor": self.speaker_anchor, "sfx_text": self.sfx_text,
            "accent_subject": self.accent_subject, "image_prompt": self.image_prompt,
            "camera": self.camera, "hold_s": self.hold_s,
            "reveal_at01": self.reveal_at01, "timestamp_tag": self.timestamp_tag,
            "foley_cue": self.foley_cue,
            "fx_overlay": list(self.fx_overlay) if self.fx_overlay else [],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Panel":
        if not isinstance(d, dict):
            return cls()
        return cls(
            role=d.get("role", "hero") or "hero",
            narration=d.get("narration", ""),
            speaker=d.get("speaker", ""),
            speaker_anchor=d.get("speaker_anchor", "top_right") or "top_right",
            sfx_text=d.get("sfx_text", ""),
            accent_subject=bool(d.get("accent_subject", False)),
            image_prompt=d.get("image_prompt", ""),
            camera=d.get("camera", "static") or "static",
            hold_s=float(d.get("hold_s", 0.0) or 0.0),
            reveal_at01=float(d.get("reveal_at01", -1.0)
                              if d.get("reveal_at01") is not None else -1.0),
            timestamp_tag=d.get("timestamp_tag", "") or "",
            foley_cue=d.get("foley_cue", "") or "",
            fx_overlay=list(d.get("fx_overlay") or []) or None,
        )

    @property
    def speech(self) -> str:
        text = " ".join((self.narration or "").split()).strip()
        if not text or text.lower().strip(" .\"'") in SILENT_MARKERS:
            return ""
        return text


@dataclass
class Shot:
    narration: str
    shot_size: str
    place: str
    action: str
    story_object: str
    narrative_role: str
    camera: str = "static"
    character: bool = False
    seconds: float = 3.0
    # Detailed-mode extras:
    shot_type: str = ""
    camera_movement: str = ""
    visual_description: str = ""
    audio_notes: str = ""
    transition: str = ""
    image_prompt_ref: int = 0
    image_generation_prompt: str = ""
    # Manga-panels extras (consumed by the panels renderer; optional everywhere so old
    # state.json dicts still load):
    layout: str = "panel"
    sfx_text: str = ""
    accent_color: str = ""   # deprecated: the ONE video accent is manga_renderer.ACCENT_COLOR
    # The shot's page: 1-3 panels, each with its own fragment + distinct image. Empty means
    # "derive one hero panel from the shot fields" (old state.json, template plans).
    panels: list = None
    # Dynamic choreography extras (all defaulted; old state.json loads unchanged):
    motion_type: str = ""         # "" = derive from layout table in the renderer
    fx_overlay: list = None       # [speedlines|magic_circle|beam|freeze|spine_shadow|particles]
    particles_kind: str = ""      # none|petals|embers|snow|ash|debris; "" = derive from mood
    particles_density: int = 0    # 0 = renderer default for the kind
    mood: str = ""                # emotional|action|tense|quiet|resolved; "" = derive
    timestamp_tag: str = ""       # e.g. "YEAR 0" / "+50 YEARS"
    sfx_cue01: float = -1.0       # beat-local SFX pop fraction; -1 = derive from layout
    foley_cues: list = None       # explicit synth names; None/[] = derive from layout
    title_jp: str = ""            # vertical Japanese title (title_hero_split)
    end_card_text: str = ""       # book_spread_finale card title; "" = series title
    reveal_mode: str = ""         # all_at_once|slam_stagger|midpoint_pop|word_share|cumulative
    reveal_stagger_ms: int = 0    # slam stagger for intro_montage; 0 = renderer default

    def panels_list(self) -> list[Panel]:
        """This shot's page: the stored page, or a derived dynamic-layout page.

        A derived page is ONE hero panel unless the layout is one of the five
        multi-panel layouts (intro_montage 4 silent panels, triptych/asymmetric/
        impact 3, pip 2). Role-based derivation (evidence -> 2, payload -> 3) is
        gone: an ordinary beat is one panel, and a multi-panel layout is an
        explicit choreography choice the plan (and the panel budget) pays for.
        The shot's narration is sentence-split across panels so each panel
        carries its own fragment and its own distinct image.
        """
        if self.panels:
            return list(self.panels)
        accent = self.story_object not in ("", "no object")
        layout = _migrate_layout(self.layout or "panel")
        if layout == "intro_montage":
            return [
                Panel(role="hero", narration="", camera="static", hold_s=0.45),
                Panel(role="support", narration="", camera="static", hold_s=0.45),
                Panel(role="support", narration="", camera="static", hold_s=0.45),
                Panel(role="insert", narration="", camera="static", hold_s=0.45),
            ]
        if layout in ("sequential_triptych", "asymmetric_split", "impact_beam_cut"):
            frags = _split_sentences(self.narration)
            frags = (frags + ["", "", ""])[:3]
            return [
                # NOTE: derived panels deliberately do NOT copy shot sfx_text —
                # the renderer gates shot-level SFX to impact layouts; only a
                # stored panel's explicit sfx_text fires on any layout.
                Panel(role="hero", narration=frags[0],
                      accent_subject=accent, camera="static"),
                Panel(role="support", narration=frags[1], camera="static"),
                Panel(role="insert", narration=frags[2], camera="slow_push"),
            ]
        if layout == "pip_inset":
            frags = _split_sentences(self.narration)
            frags = (frags + [""])[:2]
            if len(frags) == 1 and len(frags[0].split()) > 7:
                words = frags[0].split()
                mid = len(words) // 2
                frags = [" ".join(words[:mid]) + ".", " ".join(words[mid:])]
            return [
                Panel(role="hero", narration=frags[0], accent_subject=accent),
                Panel(role="insert", narration=frags[1] if len(frags) > 1 else "",
                      camera="slow_push"),
            ]
        return [Panel(role="hero", narration=self.narration,
                      accent_subject=accent)]

    # Short alias used across the pipeline.
    panels_for_render = panels_list

    @property
    def speech(self) -> str:
        """Narration text for TTS, or "" for a silent beat. (Panel fragments are
        synthesised per panel by the orchestrator; this joins them for legacy callers.)

        The schema lets the planner write `none`, `silent` or "" for a beat it wants carried by
        music alone. Feeding that to Kokoro speaks the word "none" over the shot. With an
        explicit multi-panel page, the fragments join into the shot's spoken line.
        """
        if self.panels:
            joined = " ".join(p.speech for p in self.panels if p.speech).strip()
            return joined
        text = " ".join((self.narration or "").split()).strip()
        if not text or text.lower().strip(" .\"'") in SILENT_MARKERS:
            return ""
        return text

    def prompt(self, character: str = "") -> str:
        """Locked character sheet first, then scene/action, STYLE suffix last (STYLE §9)."""
        size = SHOT_SIZES.get(self.shot_size, "Medium shot")
        obj = "" if self.story_object in ("", "no object") else f" Key object: {self.story_object}."
        who = f"{character}. " if character else ""
        return (
            f"{who}{size}: {self.place}. {self.action}.{obj} "
            f"Camera: {self.camera.replace('_', ' ')}. {STYLE}"
        )

    def as_dict(self) -> dict:
        return {
            "narration": self.narration, "shot_size": self.shot_size, "place": self.place,
            "action": self.action, "story_object": self.story_object,
            "narrative_role": self.narrative_role, "camera": self.camera,
            "character": self.character, "seconds": self.seconds,
            "image_prompt_ref": self.image_prompt_ref,
            "image_generation_prompt": self.image_generation_prompt,
            "audio_notes": self.audio_notes,
            "layout": self.layout, "layout_type": self.layout,
            "sfx_text": self.sfx_text, "accent_color": self.accent_color,
            "motion_type": self.motion_type,
            "fx_overlay": list(self.fx_overlay) if self.fx_overlay else [],
            "particles_kind": self.particles_kind,
            "particles_density": int(self.particles_density or 0),
            "mood": self.mood, "timestamp_tag": self.timestamp_tag,
            "sfx_cue01": self.sfx_cue01,
            "foley_cues": list(self.foley_cues) if self.foley_cues else [],
            "title_jp": self.title_jp, "end_card_text": self.end_card_text,
            "reveal_mode": self.reveal_mode,
            "reveal_stagger_ms": int(self.reveal_stagger_ms or 0),
            "panels": [p.as_dict() for p in self.panels] if self.panels else [],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Shot":
        panels = [Panel.from_dict(p) for p in (d.get("panels") or []) if isinstance(p, dict)]
        # Canonical key is layout_type; legacy `layout` still accepted (layout_type wins).
        raw_layout = d.get("layout_type", d.get("layout", "panel"))
        # Accept both flat Shot.as_dict() keys and nested storyboard schema objects
        # (sfx: {kana, cue01}, particles: {kind, density}, foley: [...], reveal: {mode, stagger_ms}).
        sfx_obj = d.get("sfx") if isinstance(d.get("sfx"), dict) else {}
        part_obj = d.get("particles") if isinstance(d.get("particles"), dict) else {}
        rev_obj = d.get("reveal") if isinstance(d.get("reveal"), dict) else {}
        sfx_text = d.get("sfx_text") if d.get("sfx_text") is not None else sfx_obj.get("kana", "")
        cue = d.get("sfx_cue01") if d.get("sfx_cue01") is not None else sfx_obj.get("cue01")
        particles_kind = d.get("particles_kind") if d.get("particles_kind") is not None else part_obj.get("kind", "")
        particles_density = d.get("particles_density") if d.get("particles_density") is not None else part_obj.get("density", 0)
        foley_cues = d.get("foley_cues") if d.get("foley_cues") is not None else d.get("foley")
        reveal_mode = d.get("reveal_mode") if d.get("reveal_mode") is not None else rev_obj.get("mode", "")
        reveal_stagger_ms = d.get("reveal_stagger_ms") if d.get("reveal_stagger_ms") is not None else rev_obj.get("stagger_ms", 0)
        return cls(
            narration=d["narration"], shot_size=d.get("shot_size", "medium"),
            place=d.get("place", "a rainy city street"), action=d.get("action", "she waits"),
            story_object=d.get("story_object", "no object"),
            narrative_role=d.get("narrative_role", "build_tension"),
            camera=d.get("camera", "static"), character=bool(d.get("character", False)),
            seconds=float(d.get("seconds", 3.0)),
            image_prompt_ref=int(d.get("image_prompt_ref", 0)),
            image_generation_prompt=d.get("image_generation_prompt", ""),
            audio_notes=d.get("audio_notes", ""),
            layout=_migrate_layout(raw_layout),
            sfx_text=sfx_text or "",
            accent_color=d.get("accent_color", ""),
            panels=panels or None,
            motion_type=d.get("motion_type", "") or "",
            fx_overlay=list(d.get("fx_overlay") or []),
            particles_kind=particles_kind or "",
            particles_density=int(particles_density or 0),
            mood=d.get("mood", "") or "",
            timestamp_tag=d.get("timestamp_tag", "") or "",
            sfx_cue01=float(cue) if cue is not None else -1.0,
            foley_cues=list(foley_cues or []),
            title_jp=d.get("title_jp", "") or "",
            end_card_text=d.get("end_card_text", "") or "",
            reveal_mode=reveal_mode or "",
            reveal_stagger_ms=int(reveal_stagger_ms or 0),
        )


# Layouts whose panels form ONE intra-beat page: one timeline Beat and one TTS call
# per shot (the whole sentence), however many panels the page shows. Every other
# layout (incl. `panel`) keeps the legacy one-Beat-per-panel expansion.
GROUPED_LAYOUTS = frozenset({
    "intro_montage", "title_hero_split", "pip_inset", "sequential_triptych",
    "asymmetric_split", "speedline_eye_strip", "impact_beam_cut", "silent_beat",
    "book_spread_finale",
})


def is_grouped_layout(layout: str) -> bool:
    return _migrate_layout(layout or "panel") in GROUPED_LAYOUTS


def group_panels(shot: "Shot") -> list[list[Panel]]:
    """Group a shot's panels into timeline/TTS units (the single grouping rule).

    Grouped layouts -> one group holding every panel (one Beat, one TTS call with
    the joined sentence). Expanded layouts (`panel`, unknown) -> one group per
    panel (today's behaviour verbatim). Consumed by audio_mixer.build_timeline,
    the orchestrator TTS loop, and the renderer.
    """
    panels = shot.panels_list() if hasattr(shot, "panels_list") else []
    if not panels:
        return []
    if is_grouped_layout(getattr(shot, "layout", "panel")):
        return [list(panels)]
    return [[p] for p in panels]


def _split_sentences(text: str) -> list[str]:
    """Split narration into sentence fragments for derived multi-panel pages."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if p.strip()]
    cleaned = []
    for part in parts:
        low = part.lower().strip(" .\"'")
        if low in SILENT_MARKERS or low == "none":
            continue
        cleaned.append(part)
    return cleaned or ([(text or "").strip()] if (text or "").strip() else [])


def _coerce(value: str, allowed, default: str) -> str:
    v = (value or "").strip().lower().replace(" ", "_").replace("-", "_")
    return v if v in allowed else default


def parse_plan(text: str, want: int) -> list[Shot]:
    """Parse the pipe-delimited shot lines, dropping anything that is not a usable shot."""
    shots: list[Shot] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or "|" not in line:
            continue
        line = re.sub(r"^\s*\d+\s*[.)\]]?\s*", "", line)
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 9:
            _, size, camera, place, action, obj, role, has_char, narration = parts[:9]
        elif len(parts) >= 8:  # model omitted camera
            _, size, place, action, obj, role, has_char, narration = parts[:8]
            camera = "static"
        else:
            continue
        narration = re.sub(r"\s+", " ", narration).strip("\"' ")
        words = len(narration.split())
        if words < 4 or not re.search(r"[.!?]$", narration):
            continue
        if any(tok in narration for tok in ("**", "|", "##")):
            continue
        shots.append(Shot(
            narration=narration,
            shot_size=_coerce(size, SHOT_SIZES, "medium"),
            place=place or "a rainy city street",
            action=action or "the city waits",
            story_object=obj or "no object",
            narrative_role=_coerce(role, NARRATIVE_ROLES, "build_tension"),
            camera=_coerce(camera, CAMERA_MOVES, "static"),
            character=has_char.lower().startswith("char"),
            seconds=3.0,
        ))
        if len(shots) == want:
            break
    return shots


def _template_shots(count: int) -> list[Shot]:
    rows = TEMPLATE_PLAN
    # Keep the last row: slicing the first N rows dropped the resolution, so an 8-beat fallback
    # ended on build_tension and the story stopped without closing.
    picks = rows if count >= len(rows) else rows[:max(count - 1, 1)] + [rows[-1]]
    shots = [
        Shot(narration=_template_narration(r), shot_size=r[0], place=r[1], action=r[2],
             story_object=r[3], narrative_role=r[4], camera=r[5], character=r[6], seconds=r[7])
        for r in picks
    ]
    while len(shots) < count:  # repeat the middle for longer plans
        shots.append(Shot(**{**shots[len(shots) % len(rows)].as_dict(),
                             "narration": _template_narration(rows[len(shots) % len(rows)])}))
    return shots[:count]


_TEMPLATE_LINES = [
    "Rain hammers the sleeping city and the whole skyline glows beneath her.",
    "She pulls the hood up and lifts the lantern into the storm.",
    "The flame bends sideways, and the wind almost takes it.",
    "She drops into the flooded alley and the water splits.",
    "A torch beam swings toward the sound of her boots.",
    "She folds into the gap and holds her breath.",
    "The fire escape rattles as she climbs out of the street.",
    "Her hand slips, catches, and the lantern spins.",
    "Hundreds of lanterns burn above the wet rooftop.",
    "She stands small among them, searching for one that answers.",
    "A faded name is written on the paper, and the flame leans.",
    "She whispers a name and the city finally goes quiet.",
    "The lanterns rise together, and she lets go.",
]


def _template_narration(row) -> str:
    idx = TEMPLATE_PLAN.index(row) if row in TEMPLATE_PLAN else 0
    return _TEMPLATE_LINES[idx % len(_TEMPLATE_LINES)]


def _split_parts(text: str, parts: int, per_part: int) -> list[list[Shot]]:
    chunks = re.split(r"^[\W_]*(?:PART|Part)\s*\d+[\W_]*$", text or "", flags=re.MULTILINE)
    if len(chunks) < 2:
        return [parse_plan(text, per_part)]
    result = [parse_plan(c, per_part) for c in chunks]
    result = [r for r in result if len(r) >= 4]
    return result[:parts] or [parse_plan(text, per_part)]


def shots_for_duration(duration_seconds: float) -> int:
    """9-10 beats for a 45-55s short: ~5.5s per cut, clamped to 6-10 beats."""
    return max(6, min(10, int(round(float(duration_seconds) / SECONDS_PER_CUT))))


def plan_shots(
    *,
    theme: str,
    count: int,
    api_key: str = "",
    gemini_key: str = "",
) -> tuple[list[Shot], bool]:
    """Return (shots, used_fallback). Text planning takes no Workers AI credentials."""
    system = PLAN_SYSTEM_PROMPT.format(
        n=count, sizes=", ".join(SHOT_SIZES), cameras=", ".join(CAMERA_MOVES),
        roles=", ".join(NARRATIVE_ROLES))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Write the {count} shots for this story: {theme}"},
    ]

    text = _plan_request(messages, api_key, gemini_key=gemini_key)
    shots = parse_plan(text, count) if text else []
    if len(shots) >= 6:
        logger.info("Scene plan: %d shots (%d without the character)",
                    len(shots), sum(1 for s in shots if not s.character))
        return shots, False

    logger.warning("Scene planner returned %d usable shots; using the template plan", len(shots))
    return _template_shots(count), True


def plan_arc(*, theme: str, parts: int, per_part: int, api_key: str = "",
             gemini_key: str = ""
             ) -> tuple[list[list[Shot]], bool]:
    parts = max(1, min(parts, MAX_PARTS))
    if parts == 1:
        shots, fallback = plan_shots(theme=theme, count=per_part, api_key=api_key,
                                     gemini_key=gemini_key)
        return [shots], fallback

    head = PLAN_SYSTEM_PROMPT.format(
        n=per_part, sizes=", ".join(SHOT_SIZES), cameras=", ".join(CAMERA_MOVES),
            roles=", ".join(NARRATIVE_ROLES))
    messages = [
        {"role": "system", "content": f"{head}\nWrite {parts} parts. Put a line 'PART <n>' before "
                                      f"each part's shots. Keep the story continuous across parts."},
        {"role": "user", "content": f"Write PART 1 through PART {parts} for: {theme}"},
    ]
    text = _plan_request(messages, api_key, gemini_key=gemini_key)
    if text:
        parsed = _split_parts(text, parts, per_part)
        if parsed and all(len(p) >= 4 for p in parsed):
            return parsed, False
    shots, fallback = plan_shots(theme=theme, count=per_part, api_key=api_key,
                                 gemini_key=gemini_key)
    return [shots], fallback


# Every field the prompt contract asks for in a shot block. Completeness is checked against the
# raw reply, not the parsed Shot: the parser substitutes a default for anything missing (`Place`
# becomes a shortened visual description, `Action` becomes "she watches", a character-less block is
# dropped), so a fabricated field is indistinguishable from a written one after parsing.
# The choreography hints (Motion/Particles/Mood/Timestamp tag) are OPTIONAL and live in
# _OPTIONAL_SHOT_FIELDS: parsed when present, never repair-blocking when absent.
_OPTIONAL_SHOT_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Motion", ("- motion:",)),
    ("Particles", ("- particles:",)),
    ("Mood", ("- mood:",)),
    ("Timestamp tag", ("- timestamp tag:", "- timestamp:")),
)
_SHOT_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Duration", ("- duration:",)),
    ("Shot type", ("- shot type:",)),
    ("Character on screen", ("- character on screen:", "- character:")),
    ("Camera movement", ("- camera movement:", "- camera:")),
    ("Place", ("- place:", "- location:")),
    ("Story object", ("- story object:",)),
    ("Narrative role", ("- narrative role:", "- narrative beat:")),
    ("Visual description", ("- visual description:", "- visual:")),
    ("Action", ("- action:",)),
    ("Narration", ("- narration:",)),
    ("Image prompt ref", ("- image prompt ref:",)),
    ("Layout", ("- layout:", "- layout :")),
    ("SFX text", ("- sfx text:", "- sfx :")),
)

PLAN_REPAIR_ROUNDS = 2


def _shot_blocks(text: str) -> list[str]:
    """Raw text of each `Shot N:` block, tolerating markdown decoration around the label."""
    parts = re.split(r"(?im)^\s*(?:#+\s*)?\*{0,2}\s*Shot\s+\d+\s*:\*{0,2}", text or "")
    return [part.strip() for part in parts[1:] if part.strip()]


def _ranges(numbers: list[int]) -> str:
    """`[1, 2, 3, 5]` -> `"1-3, 5"` for a readable repair instruction."""
    out: list[str] = []
    start = prev = None
    for n in numbers:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if prev != start else str(start))
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if prev != start else str(start))
    return ", ".join(out)


def _plan_gaps(text: str, shots: list[Shot], image_prompts: dict[int, str], *,
               want: int = 0, need_arc: bool = False,
               max_words: int = 0) -> list[str]:
    """What the planner left out of its reply, phrased as repair instructions.

    Anything listed here is detail the pipeline would otherwise silently invent its own answer
    for — a missing image prompt, a missing field per shot, an undeclared arc length, a hook the
    opening shot does not actually speak, a script the narrator cannot finish inside the short, or
    narration written as captions instead of prose.
    """
    gaps: list[str] = []
    blocks = _shot_blocks(text)
    if not shots:
        gaps.append("no `Shot N:` blocks were written")
        return gaps
    if want and len(shots) < want - 2:
        gaps.append(f"only {len(shots)} shots were written; the pacing needs {want}")
    if len(blocks) > len(shots):
        gaps.append(f"{len(blocks) - len(shots)} shot block(s) had neither a Narration line nor an "
                    "image ref, so they were dropped: every shot needs both")
    for name, labels in _SHOT_FIELDS:
        missing = [i for i, block in enumerate(blocks, 1)
                   if not any(label in block.lower() for label in labels)]
        if missing:
            gaps.append(f"shot(s) {_ranges(missing)} are missing the `{name}` field")
    gaps.extend(_hook_gaps(text, shots))
    if not image_prompts:
        gaps.append("the `--- IMAGE GENERATION PROMPTS ---` section is missing")
    else:
        refs = sorted({shot.image_prompt_ref for shot in shots if shot.image_prompt_ref})
        missing = [ref for ref in refs if ref not in image_prompts]
        if missing:
            gaps.append(f"no image generation prompt for Image {_ranges(missing)}")
        split = sorted(ref for ref, prompt in image_prompts.items()
                       if _asks_for_split(prompt))
        if split:
            # Non-blocking (decided 2026-12-11): anchor_prompt rewrites a split request into
            # one continuous frame deterministically (_unsplit_layout), so refusing the whole
            # plan over it only re-rolls the planner. Logged so it stays visible.
            logger.warning("Image %s asks for a split/panel composition; anchor_prompt will "
                           "rewrite it to one continuous frame", _ranges(split))
    if need_arc and not re.search(r"\barc\b\s*[:=]?\s*(\d+)\s*parts?\b", text or "", re.I):
        gaps.append("the `Arc: N parts` line is missing, so the story's length is unknown")
    if _spoken_words(shots) < 4:
        gaps.append(f"the narration reads as captions ({_spoken_words(shots):.0f} words per "
                    "shot): rewrite every Narration line as one tight beat of 5-13 words in "
                    "manga cadence, continuing the one before it")
    # VO-to-visual alignment (STYLE.md rebuild): each beat's line must touch its own
    # story object or action — a thrust line over bare fists is a failed beat.
    stop = {"the", "and", "with", "into", "from", "her", "his", "its", "she", "she's", "over",
            "under", "then", "that", "this", "when", "while", "but", "and", "for", "are", "was",
            "were", "has", "have", "had", "not", "into", "onto"}
    for i, shot in enumerate(shots, 1):
        if not shot.speech:
            continue
        wanted = {w.strip(".,;:!?\"'").lower()
                  for w in f"{shot.story_object} {shot.action}".split()
                  if len(w) >= 4 and w.strip(".,;:!?\"'").lower() not in stop}
        heard = {w.strip(".,;:!?\"'").lower() for w in shot.speech.split()}
        heard |= {w.rstrip("s") for w in list(heard)}  # lantern ~ lanterns
        if wanted and not (wanted & heard):
            gaps.append(f"shot {i}'s narration never touches its story object or action "
                        f"({shot.story_object!r} / {shot.action!r}): rewrite the line so the "
                        f"voice and the panel agree on what is happening")
    total = _total_spoken_words(shots) if max_words else 0
    if total > max_words:
        gaps.append(f"the narration is {total} words, but at the narrator's fixed pace this short "
                    f"carries at most {max_words}: cut about {total - max_words} words by "
                    f"tightening lines and dropping beats — the read is never sped up to fit")
    gaps.extend(pov_switch_gaps(shots, text))
    gaps.extend(single_sentence_gaps(shots))
    gaps.extend(vague_phrase_gaps(shots, image_prompts))
    gaps.extend(visual_match_gaps(shots, image_prompts))
    # Two gap classes are deliberately NOT blocking (decided 2026-12-11, after two real
    # plan-only rolls kept dying on them): the panel budget is enforced deterministically
    # by collapse_to_budget in the orchestrator (narrative priority, climax never cut),
    # and colour words are stripped deterministically by anchor_prompt's scrub. Both are
    # still computed and logged so an over-budget or colourful plan stays visible.
    for note in panel_budget_gaps(shots):
        logger.warning("Panel budget (non-blocking, collapsed downstream): %s", note)
    if image_prompts:
        from colour_scrub import find_colour_terms
        for ref, prompt in sorted(image_prompts.items()):
            terms = find_colour_terms(prompt)
            if terms:
                logger.warning("Image %d names a colour (%s); anchor_prompt will scrub it",
                               ref, ", ".join(terms))
    return gaps


# ---------------------------------------------------------------------------
# Cinematic arc validators (spec §5.3): POV lock, single-sentence VO, vague
# reveal phrases, literal visual match and the panel budget. Wired into
# _plan_gaps above; each returns repair instructions, never raises.
# ---------------------------------------------------------------------------

_FIRST_PERSON = re.compile(r"\b(i|my|me|mine|myself|we|our|us|ours)\b", re.I)
_THIRD_PERSON = re.compile(r"\b(he|she|his|her|him|hers|himself|herself|they|their|them|theirs)\b", re.I)


def declared_pov(text: str, shots: list[Shot]) -> str:
    """The narrator person the plan declares: "first", "third" or "".

    Reads the mandatory `POV:` header when the planner wrote one; otherwise infers from the
    first two spoken lines (a first-person line is "first", a third-person subject is "third").
    """
    match = re.search(r"\bPOV\s*:\s*(first|third)\b", text or "", re.I)
    if match:
        return match.group(1).lower()
    for shot in shots[:2]:
        line = shot.speech
        if line:
            return "first" if _FIRST_PERSON.search(line) else (
                "third" if _THIRD_PERSON.search(line) else "")
    return ""


def pov_switch_gaps(shots: list[Shot], text: str) -> list[str]:
    """One narrator, locked: a beat that changes person mid-story is a gap.

    A third-person possessive trailing a first-person marker ("my mother", "her
    mother" said by the narrator) is not a protagonist marker; the protagonist's
    person is judged by the line's subject position.
    """
    expected = declared_pov(text, shots)
    if not expected:
        return []
    gaps: list[str] = []
    for i, shot in enumerate(shots, 1):
        line = shot.speech
        if not line:
            continue
        first = bool(_FIRST_PERSON.search(line))
        third = bool(_THIRD_PERSON.search(line))
        if expected == "first" and third and not first:
            gaps.append(f"shot {i} switches the narrator's POV to third person: keep the one "
                        f"declared POV ({expected}) for the protagonist from beat 1 to the end")
        elif expected == "third" and first and not third:
            gaps.append(f"shot {i} switches the narrator's POV to first person: keep the one "
                        f"declared POV ({expected}) for the protagonist from beat 1 to the end")
        elif expected == "first" and first and third:
            # Both sets present: flag only when the third-person set sits in subject position
            # (start of the line or right after a comma) — "my mother" is a possessive tail.
            subject = re.split(r"[.,;:!?\"]", line)[0]
            if _THIRD_PERSON.search(subject) and re.match(r"\s*(he|she|they)\b", subject, re.I):
                gaps.append(f"shot {i} mixes POVs: the line uses both 'I' and a third-person "
                            f"subject — keep the one declared POV ({expected}) throughout")
        elif expected == "third" and third and first:
            subject = re.split(r"[.,;:!?\"]", line)[0]
            if _FIRST_PERSON.search(subject) and re.match(r"\s*(i|we)\b", subject, re.I):
                gaps.append(f"shot {i} mixes POVs: the line uses both a third-person subject and "
                            f"'I' — keep the one declared POV ({expected}) throughout")
    return gaps


def single_sentence_gaps(shots: list[Shot]) -> list[str]:
    """Natural VO pacing: one clean complete sentence per beat, 5-16 words, no `...`."""
    gaps: list[str] = []
    for i, shot in enumerate(shots, 1):
        line = shot.speech
        if not line:
            continue
        if "..." in line or "…" in line:
            gaps.append(f"shot {i}'s narration contains an ellipsis: one clean complete sentence "
                        f"per beat, spoken in a single 1.0x TTS call with no mid-sentence break")
        else:
            terminators = len(re.findall(r"[.!?]", line))
            if terminators > 1:
                gaps.append(f"shot {i}'s narration is {terminators} sentences: write one complete "
                            f"sentence per beat")
        words = len(line.split())
        if words < 5 or words > 16:
            gaps.append(f"shot {i}'s narration is {words} words: one complete spoken sentence of "
                        f"5-16 words per beat")
    return gaps


_VAGUE_PHRASES = (
    "impossible truth", "something moving", "unspeakable", "indescribable", "a presence",
    "something in the dark", "the truth of it all",
)


def vague_phrase_gaps(shots: list[Shot], image_prompts: dict = None) -> list[str]:
    """The reveal must name what is found; banned vague phrases are gaps wherever they appear."""
    gaps: list[str] = []
    for i, shot in enumerate(shots, 1):
        for phrase in _VAGUE_PHRASES:
            if phrase in (shot.speech or "").lower():
                gaps.append(f"shot {i}'s narration uses the vague phrase {phrase!r}: name and show "
                            f"exactly what is found — no placeholders, no vagueness")
                break
        if image_prompts and shot.image_prompt_ref in image_prompts:
            prompt = image_prompts[shot.image_prompt_ref].lower()
            for phrase in _VAGUE_PHRASES:
                if phrase in prompt:
                    gaps.append(f"shot {i}'s image prompt uses the vague phrase {phrase!r}: depict "
                                f"the exact object and action the line names")
                    break
    return gaps


def _content_tokens(text: str) -> set[str]:
    stop = {"the", "and", "with", "into", "from", "her", "his", "its", "she", "over", "under",
            "then", "that", "this", "when", "while", "but", "for", "are", "was", "were", "has",
            "have", "had", "not", "onto", "upon", "about"}
    return {w.strip(".,;:!?\"'").lower() for w in (text or "").split()
            if len(w.strip(".,;:!?\"'")) >= 3 and w.strip(".,;:!?\"'").lower() not in stop}


def visual_match_gaps(shots: list[Shot], image_prompts: dict = None) -> list[str]:
    """The panel shows the line: the story object (or a stem of it) must appear in the prompt."""
    if not image_prompts:
        return []
    gaps: list[str] = []
    for i, shot in enumerate(shots, 1):
        ref = shot.image_prompt_ref or i
        if ref not in image_prompts:
            continue
        prompt = image_prompts[ref].lower()
        wanted = set()
        for source in (shot.story_object, shot.action):
            for token in _content_tokens(source):
                wanted.add(token)
                if token.endswith("s"):
                    wanted.add(token[:-1])
                if token.endswith("ing"):
                    wanted.add(token[:-3])
                if token.endswith("ed"):
                    wanted.add(token[:-2])
        action_tokens = _content_tokens(shot.action)
        object_tokens = {t for t in _content_tokens(shot.story_object)
                         if t not in ("no", "a", "an", "object")}
        if not object_tokens:
            continue
        missing = [t for t in sorted(object_tokens)
                   if t not in prompt and t.rstrip("s") not in prompt]
        if missing and not (action_tokens & {t for t in wanted if t in prompt}):
            gaps.append(f"shot {i}'s panel does not show its story object ({shot.story_object!r}): "
                        f"the image prompt must depict the exact object and action the line names")
    return gaps


def arc_slot(index: int, total: int) -> str:
    """The 4-part arc slot of beat `index` (0-based) in a `total`-beat short."""
    if total <= 0:
        return "Opening"
    if index <= 1:
        return "Hook/Setup"
    if index <= 4:
        return "Escalation/Clues"
    if index <= total - 3:
        return "Reveal/Climax"
    return "Twist/Ending"


def format_plan_report(shots: list[Shot], image_prompts: dict, *, title: str = "",
                       pov: str = "", genre: str = "", max_images: int = 16) -> str:
    """The human-readable plan: script, panel counts and scrubbed prompts.

    Printed by `--plan-only` so the story can be approved before a single image
    is generated. Prompts shown are the scrubbed, anchored ones exactly as they
    would be sent.
    """
    from colour_scrub import strip_colour_clauses
    total_panels = sum(len(s.panels_list()) for s in shots)
    est_seconds = sum(float(s.seconds or 0) for s in shots)
    lines = [
        f"Title: {title or '(untitled)'}",
        f"POV: {pov or declared_pov('', shots) or '(undeclared)'}   Genre: {genre or '(none)'}",
        f"Beats: {len(shots)}   Panels: {total_panels} distinct images "
        f"(budget {max_images})   Est. seconds: {est_seconds:.0f}",
        "",
    ]
    running = 0
    for i, shot in enumerate(shots):
        panels = shot.panels_list()
        lines.append(
            f"Beat {i + 1}/{len(shots)} [{arc_slot(i, len(shots))}] "
            f"role={shot.narrative_role} layout={shot.layout or 'panel'} panels={len(panels)}")
        lines.append(f"  Narration: {shot.speech}")
        lines.append(f"  Place: {shot.place} | Action: {shot.action} | Object: {shot.story_object}")
        for pi, panel in enumerate(panels):
            running += 1
            prompt = (getattr(panel, "image_prompt", "") or "").strip() \
                or (image_prompts.get(shot.image_prompt_ref, "") if shot.image_prompt_ref else "") \
                or shot.image_generation_prompt or ""
            # Show exactly what generation will send: derived siblings beyond the
            # first carry their panel_prompt_variant, colour scrubbed.
            if prompt and pi > 0 and not (getattr(panel, "image_prompt", "") or "").strip():
                prompt = panel_prompt_variant(prompt, panel)
            lines.append(f"  Panel {pi + 1} [{running}/{total_panels}]: "
                         f"{strip_colour_clauses(prompt) if prompt else '(built prompt)'}")
    return "\n".join(lines)


def save_pending_plan(path, shots: list[Shot], image_prompts: dict, *, title: str = "",
                      pov: str = "", genre: str = "", character: str = "") -> None:
    """Write the approved-plan file `--from-plan` will render verbatim."""
    import json
    from pathlib import Path as _P
    payload = {
        "title": title, "pov": pov, "genre": genre, "character": character,
        "shots": [s.as_dict() for s in shots],
        "image_prompts": {str(k): v for k, v in (image_prompts or {}).items()},
    }
    target = _P(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_pending_plan(path) -> dict:
    """Read a pending plan written by `save_pending_plan`."""
    import json
    from pathlib import Path as _P
    return json.loads(_P(path).read_text(encoding="utf-8"))


def panel_budget_gaps(shots: list[Shot], max_panels: int = 14) -> list[str]:
    """Feasibility: every derived panel is a distinct generated image, against the budget."""
    total = sum(len(s.panels_list()) for s in shots)
    if total > max_panels:
        return [f"the plan derives {total} panels but the image budget allows at most "
                f"{max_panels} distinct images: collapse multi-panel beats to single frames "
                f"(earliest non-climax beats first) or cut beats"]
    return []


def _hook_gaps(text: str, shots: list[Shot]) -> list[str]:
    """The opening line is the one thing a viewer judges before the story reaches them.

    A stated hook that Shot 1 does not speak is worse than no hook, because the plan then opens on
    scenery while claiming to open on tension — so the stated line and the spoken line are checked
    against each other, and the mismatch is repaired rather than shipped.
    """
    hook = parse_hook(text)
    if not hook:
        missing = ("the `Hook:` line is missing: state the narrator's opening sentence (10-16 words, "
                   "who + what is wrong + what it costs) above the title")
        return [missing]
    problem = _hook_problem(hook)
    if problem:
        return [problem]
    opening = (shots[0].narration or "").strip()
    if not _opens_with(opening, hook):
        first = re.split(r"(?<=[.!?])\s+", opening)[0][:90] if opening else "nothing"
        mismatch = (f"Shot 1 does not open with the Hook line. Its Narration begins {first!r}: the "
                    f"first words the narrator says must be the Hook, word for word, before any "
                    f"scenery or backstory")
        return [mismatch]
    return []


def _request_repair(messages: list[dict], text: str, gaps: list[str], api_key: str, *,
                    gemini_key: str = "") -> str | None:
    """Ask for the whole storyboard again, naming every detail that was missing."""
    instruction = ("Your storyboard is incomplete. Keep the same story and output the WHOLE "
                   "storyboard again, plain text, in exactly the same format, with nothing "
                   "omitted. Fix all of these:\n" + "\n".join(f"- {gap}" for gap in gaps))
    return _plan_request(messages + [
        {"role": "assistant", "content": text},
        {"role": "user", "content": instruction},
    ], api_key, gemini_key=gemini_key)


def parse_detailed_response(text: str) -> tuple[list[Shot], dict[int, str]]:
    """Parse the structured detailed-format output into Shots + image prompts.

    Returns (shots, image_prompts) where image_prompts maps image_number -> prompt_text.
    Falls back gracefully when the LLM output doesn't match the expected structure.
    """
    shots: list[Shot] = []
    image_prompts: dict[int, str] = {}

    if not text:
        return shots, image_prompts

    # Split into shot entries and image-prompt section
    img_section_match = re.search(r"---\s*IMAGE GENERATION PROMPTS\s*---", text, re.IGNORECASE)
    if img_section_match:
        shot_text = text[:img_section_match.start()]
        img_text = text[img_section_match.end():]
    else:
        shot_text = text
        img_text = ""

    # Parse individual shot blocks
    shot_blocks = re.split(r"(?=^Shot\s+\d+\s*:)", shot_text, flags=re.MULTILINE)
    for block in shot_blocks:
        block = block.strip()
        if not block or not re.match(r"Shot\s+\d+", block, re.IGNORECASE):
            continue

        duration = 3.0
        shot_type = "medium"
        has_character: bool | None = None
        camera_movement = "static"
        place = ""
        story_object = ""
        role = ""
        visual_desc = ""
        action = ""
        narration = ""
        audio_notes = ""
        transition = "cut"
        img_ref = 0
        layout = ""  # empty means "not written": the role's default decides, not "panel"
        sfx_text = ""
        accent_color = ""
        motion_type = ""
        particles_kind = ""
        mood = ""
        timestamp_tag = ""

        for line in block.splitlines():
            line = line.strip()
            lower = line.lower()
            if lower.startswith("- duration:"):
                try:
                    # Beats are 2-5 s by design; clamp anything the planner stated outside.
                    duration = max(1.5, min(5.5, float(re.search(r"([\d.]+)", line).group(1))))
                except Exception:
                    pass
            elif lower.startswith("- shot type:"):
                st = line.split(":", 1)[1].strip()
                shot_type = _map_shot_type(st)
            elif lower.startswith(("- character on screen:", "- character:")):
                value = line.split(":", 1)[1].strip().lower()
                has_character = value.startswith(("y", "t", "character"))
            elif lower.startswith("- camera movement:"):
                camera_movement = line.split(":", 1)[1].strip()
            elif lower.startswith("- place:"):
                place = line.split(":", 1)[1].strip().strip('"')
            elif lower.startswith(("- story object:", "- key object:", "- object:")):
                story_object = line.split(":", 1)[1].strip().strip('"')
            elif lower.startswith(("- narrative role:", "- role:")):
                role = line.split(":", 1)[1].strip()
            elif lower.startswith("- visual description:"):
                visual_desc = line.split(":", 1)[1].strip()
            elif lower.startswith("- action:"):
                action = line.split(":", 1)[1].strip()
            elif lower.startswith("- narration:"):
                narration = line.split(":", 1)[1].strip().strip('"')
            elif lower.startswith("- audio notes:"):
                audio_notes = line.split(":", 1)[1].strip().strip('"')
            elif lower.startswith("- transition:"):
                transition = line.split(":", 1)[1].strip()
            elif lower.startswith("- image prompt ref:"):
                m = re.search(r"(\d+)", line)
                if m:
                    img_ref = int(m.group(1))
            elif lower.startswith(("- layout:", "- layout :")):
                candidate = line.split(":", 1)[1].strip().strip('"').lower().replace(" ", "_")
                candidate = _LAYOUT_ALIASES.get(candidate, candidate)
                layout = candidate if candidate in LAYOUTS else ""
            elif lower.startswith(("- sfx text:", "- sfx :")):
                sfx_text = line.split(":", 1)[1].strip().strip('"')
                if sfx_text.lower().strip(" .\"'") in SILENT_MARKERS:
                    sfx_text = ""  # "none" is the planner's way of saying no SFX, not a word to draw
            elif lower.startswith("- accent color:"):
                # Deprecated field: one video accent is fixed by the renderer, never per-shot.
                # Parse-and-ignore would poison repair rounds, so simply don't read it.
                pass
            elif lower.startswith("- motion:"):
                motion_type = line.split(":", 1)[1].strip().strip('"').lower().replace(" ", "_")
            elif lower.startswith("- particles:"):
                particles_kind = line.split(":", 1)[1].strip().strip('"').lower().replace(" ", "_")
            elif lower.startswith("- mood:"):
                mood = line.split(":", 1)[1].strip().strip('"').lower().replace(" ", "_")
            elif lower.startswith(("- timestamp tag:", "- timestamp:")):
                timestamp_tag = line.split(":", 1)[1].strip().strip('"')

        # Skip shots without narration (unless explicitly "none")
        if not narration and img_ref == 0:
            continue

        if has_character is None:  # model omitted the field: read the frame description
            has_character = _infer_character(visual_desc, action)

        role = _coerce(role, NARRATIVE_ROLES, "") or _infer_role(img_ref)
        shot = Shot(
            narration=narration or "none",
            shot_size=shot_type,
            place=place or _shorten(visual_desc) or "a rainy city street",
            action=action or "she watches",
            story_object=story_object or "no object",
            narrative_role=role,
            camera=camera_movement.replace(" ", "_"),
            character=has_character,
            seconds=duration,
            visual_description=visual_desc,
            audio_notes=audio_notes,
            transition=transition,
            image_prompt_ref=img_ref,
            layout=layout or default_layout(role),
            sfx_text=sfx_text,
            accent_color=accent_color,
            motion_type=motion_type if motion_type in (
                "static", "slow_push", "hero_push", "push_point", "slow_pan",
                "ken_burns", "pull_back", "gutter_pan") else "",
            particles_kind=particles_kind if particles_kind in (
                "none", "petals", "embers", "snow", "ash", "debris") else "",
            mood=mood if mood in (
                "emotional", "action", "tense", "quiet", "resolved") else "",
            timestamp_tag=timestamp_tag,
        )
        shots.append(shot)

    # Parse image generation prompts section
    for m in re.finditer(r"Image\s+(\d+)\s*:\s*(.+?)(?=\nImage\s+\d+\s*:|$)", img_text,
                         re.IGNORECASE | re.DOTALL):
        num = int(m.group(1))
        prompt = " ".join(m.group(2).split())  # collapse whitespace
        image_prompts[num] = prompt

    return shots, image_prompts


_CHARACTER_TOKENS = re.compile(
    r"\b(she|her|hers|herself|girl|girls|hood|hooded|protagonist)\b", re.IGNORECASE)


def _strip_signature(text: str, character: str) -> str:
    """Remove the identity signature from a prompt for a frame the shot list says is empty.

    Kept only for cleaning planner-written prompts that mention the protagonist on a
    character-less beat; anchor_prompt no longer calls it (the sheet is prepended to
    every panel instead — STYLE §9).
    """
    if character:
        text = re.sub(r",?\s*" + re.escape(character) + r"(,\s*seen as part of the scene)?",
                      "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*,\s*([.,])", r"\1", text)  # 'wonder, .' -> 'wonder.'
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" ,")


# A prompt that asks for two scenes in one frame gets exactly that: FLUX renders a diptych, a
# split-screen or a diagonal composite, and the seam lands in the middle of a six-second hold.
# "Composition splits horizontal: tree upper left, boy lower right" shipped in a published short.
_SPLIT_LAYOUT = re.compile(
    r"\b(diptych|triptych|split[- ]?screen|split composition|splits?|panels?|collage|"
    r"side[- ]by[- ]side|two (?:scenes|images|panels)|divided (?:in|into) two|"
    r"composite of two)\b", re.IGNORECASE)

# A corrective clause contains the very words it forbids ("no split panels, no diptych"), so a
# match only counts when it is not being ruled out.
_NEGATIONS = ("no ", "not ", "never ", "without ", "avoid ", "single ", "one ")


def _asks_for_split(text: str) -> bool:
    """True when the text *requests* a split/panel frame rather than forbidding one."""
    for match in _SPLIT_LAYOUT.finditer(text or ""):
        window = (text or "")[max(0, match.start() - 28):match.start()].lower()
        if not any(negation in window for negation in _NEGATIONS):
            return True
    return False


def _unsplit_layout(text: str) -> tuple[str, bool]:
    """Drop a request for a split/panel composition and ask for one frame instead.

    Sentence-level, because the offending clause is always its own sentence ("Composition splits
    horizontal: ..."). Returns (text, whether anything was rewritten).
    """
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    kept = [sentence for sentence in sentences if not _asks_for_split(sentence)]
    if len(kept) == len(sentences):
        return text, False
    cleaned = " ".join(kept).strip()
    return (f"{cleaned} One continuous single frame, no split panels, no diptych.").strip(), True


def shot_framing(shot: "Shot") -> str:
    """The framing phrase a prompt should carry: this shot's size and camera move."""
    size = SHOT_SIZES.get(shot.shot_size, "Medium shot")
    return f"{size}, camera {shot.camera.replace('_', ' ')}"


# What the face is doing, keyed by the beat's job. Without it every frame — and every
# identity-conditioned edit of the canonical frame — came back with the same neutral frown.
ROLE_EXPRESSION = {
    "establish_context": "watchful, taking in the place",
    "introduce_subject": "guarded, body turned slightly away",
    "build_tension": "strained, jaw tight, breath held",
    "deliver_payload": "focused and committed",
    "emotional_beat": "unsteady, close to the surface",
    "evidence": "attentive, examining closely",
    "resolution": "drained but resolved",
    "call_to_action": "direct, looking at the viewer",
}


def pose_clause(shot: "Shot") -> str:
    """The body instruction the planner leaves out of its image prompt.

    The plan states the action as a full sentence about the body — "He raises the lantern high
    above his head" — and the planner's own image prompt names only setting, atmosphere and the
    character signature. Nothing in the request described a pose, so every character frame reused
    the canonical one: in a measured render four different shots, four backgrounds, one head angle
    and one neutral frown, and the identity-conditioned edits preserved it because identity was
    the only body description they had. This returns the action as an explicit pose plus an
    expression, so the body changes while the design does not.
    """
    action = " ".join((shot.action or "").split()).strip().rstrip(".")
    if not action:
        return ""
    lowered = (action[:1].lower() + action[1:]
               if action.split(" ", 1)[0] in ("He", "She", "They", "It") else action)
    expression = ROLE_EXPRESSION.get(shot.narrative_role, "present, in the moment")
    return f"Pose and body: {lowered}. Expression: {expression}."


def with_pose(prompt: str, shot: "Shot") -> str:
    """Put the planned action back into a prompt as the pose for this frame.

    Only character frames need it (an insert has no body), the clause is added once, and it lands
    before the trailing STYLE suffix rather than after it — the suffix is the prompt's last
    sentence so the generator ends on its constraints, not the pose.
    """
    if not shot.character or "Pose and body:" in prompt:
        return prompt
    clause = pose_clause(shot)
    if not clause:
        return prompt
    text, tail = prompt or "", ""
    match = re.search(r"\s*" + re.escape(STYLE[:40]) + r".*$", text, re.IGNORECASE | re.DOTALL)
    if match:
        text, tail = text[:match.start()], " " + STYLE
    return f"{text.rstrip(' .')}. {clause}{tail}"


_FRAMING_RE = re.compile(r"\b(?:vertical\s+)?9:16\s+(?:portrait\s+)?composition\b"
                         r"|\bportrait composition\b", re.IGNORECASE)


def reframe_composition(text: str, framing: str = "") -> str:
    """Replace planner framing boilerplate with the shot's own framing.

    Every planned prompt opened with the same `vertical 9:16 portrait composition` clause, so a
    wide cliffside and a close-up asked the model for the same portrait and the shot size stopped
    mattering — the collapse that made character edits reproduce the reference frame. The aspect
    ratio is kept, the composition words are replaced by this shot's size and camera. Also applied
    to prompts already stored in `state.json`, so an arc planned before this fix renders with its
    own framing instead of the boilerplate. Idempotent: the phrase is replaced once.
    """
    replacement = f"9:16 vertical framing, {framing}" if framing else "9:16 vertical framing"
    out, replaced = _FRAMING_RE.subn(replacement, text or "")
    if not replaced:
        return text
    out = re.sub(r"\s*,\s*,+", ", ", out)
    return " ".join(out.split()).strip()


_PANEL_VIEW = {
    "hero": "wide establishing view of the whole scene",
    "support": "closer view of the character's hands and the story object reacting",
    "insert": "tight close-up detail of the story object",
    "empty": "wide establishing view of the whole scene",
}


def panel_prompt_variant(base_prompt: str, panel) -> str:
    """Make a derived panel's prompt distinct from its siblings'.

    Derived panels (triptych gaps, intro montage, pip) share the shot's one
    prompt; sent verbatim they generate near-identical sibling images — the
    cloning bug through derivation. Each panel gets its own view clause plus
    its narration fragment, so siblings are genuinely different frames. The
    STYLE suffix must stay last, so the variant lands before it.
    """
    role = (getattr(panel, "role", "hero") or "hero").strip().lower()
    view = _PANEL_VIEW.get(role, _PANEL_VIEW["hero"])
    fragment = " ".join((getattr(panel, "speech", "") or "").split()).strip()
    clause = f"Panel view: {view}."
    if fragment and fragment.lower() not in (base_prompt or "").lower():
        clause += f" Moment: {fragment}"
        if not clause.endswith("."):
            clause += "."
    text = (base_prompt or "").rstrip()
    match = re.search(r"\s*" + re.escape(STYLE[:40]) + r".*$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return text[:match.start()].rstrip(" .") + ". " + clause + " " + STYLE
    return (text.rstrip(" .") + ". " + clause).strip()


def anchor_prompt(prompt: str, character: bool, character_sig: str = "",
                  framing: str = "") -> str:
    """Force the locked character sheet + STYLE suffix onto a planner-written image prompt.

    Order (STYLE §9): character sheet FIRST (the locked identity every panel is conditioned
    on), then the scene, then framing, STYLE suffix last. The sheet is prepended to every
    panel — inserts included — so identity never depends on a per-shot flag; a panel with no
    character simply doesn't depict her. Idempotent: re-anchoring an anchored prompt is a no-op.
    """
    text = " ".join((prompt or "").split()).strip()
    # Strip a previously prepended sheet / trailing suffix before re-deriving so the
    # result is stable under re-anchoring.
    sheet = character_sheet(character_sig, "") if character_sig else ""
    if sheet and text.lower().startswith(sheet.lower()):
        text = text[len(sheet):].strip(" .")
    if STYLE[:40].lower() in text.lower():
        text = re.sub(re.escape(STYLE[:40]) + r".*$", "", text, flags=re.IGNORECASE | re.DOTALL).strip(" .")
    text, unsplit = _unsplit_layout(text)
    if unsplit:
        logger.info("Rewrote a split/panel composition request into one continuous frame")
    # Deterministic colour scrub (spec §5.3c net): a colour word that survived the planner
    # prompt and the repair rounds is stripped here, clause by clause, so no hue ever reaches
    # the image model. This is what makes the colour gap in _plan_gaps non-blocking.
    from colour_scrub import strip_colour_clauses
    scrubbed = strip_colour_clauses(text)
    if scrubbed != text:
        logger.info("Scrubbed colour clause(s) from an image prompt: %r", text[:90])
        text = scrubbed
    text = re.sub(r"[,.]?\s*engagement hook of [^.,]+[.,]?", "", text, flags=re.IGNORECASE)
    # "9:16 portrait composition" is planner boilerplate that lands in every prompt, so a wide
    # cliffside and a close-up both ask for a portrait and the shot size stops mattering. The
    # aspect ratio stays; the framing now comes from the shot itself (`framing`).
    text = reframe_composition(text, framing)
    text = " ".join(text.split()).strip()
    body = text.rstrip(" .") + "." if text else ""
    trail = []
    if "9:16" not in text and "portrait" not in body.lower():
        trail.append(f"Vertical 9:16 framing, {framing}." if framing else
                     "Vertical 9:16 framing.")
    parts = [p for p in (sheet + "." if sheet else "", body, *trail, STYLE) if p]
    return " ".join(parts)


def _infer_character(*fields: str) -> bool:
    """True when the frame itself contains the girl.

    Only frame-describing fields are passed in (visual description, action) — narration is not a
    reliable signal because "her brother" appears in lines about shots she is not in.
    """
    return bool(_CHARACTER_TOKENS.search(" ".join(f for f in fields if f)))


def _shorten(text: str, limit: int = 120) -> str:
    """Trim at a word boundary.

    The old `visual_desc[:60]` cut mid-word ("partially hidden by her ho") and threw away the
    location whenever the description started with the subject.
    """
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.") or text[:limit]


def _infer_role(img_ref: int) -> str:
    """Best-effort role when the planner did not state one: beats open, complicate, resolve."""
    roles = ["establish_context", "introduce_subject", "build_tension", "deliver_payload",
             "emotional_beat", "evidence", "resolution", "call_to_action"]
    return roles[min(img_ref - 1, len(roles) - 1)]


def _map_shot_type(raw: str) -> str:
    """Map freeform shot-type strings to known shot_size keys."""
    low = raw.lower()
    mapping = {
        "extreme close-up": "insert", "close-up": "close_up",
        "medium close": "medium_close", "medium": "medium",
        "medium wide": "medium_wide", "wide": "wide",
        "establishing": "establishing", "over the shoulder": "over_shoulder",
    }
    for key, val in mapping.items():
        if key in low:
            return val
    return "medium"


def _prompt_for_ref(image_prompts: dict, ref: int) -> str:
    """Prompts are keyed by int in memory and by str once they round-trip through state.json."""
    return image_prompts.get(ref) or image_prompts.get(str(ref)) or ""


def unique_prompts(shots: list[Shot], image_prompts: dict | None = None,
                   character: str = "") -> tuple[list[str], list[int]]:
    """Return (prompts to render once, per-shot index into them).

    Shots that share an `image_prompt_ref` are rendered once and that frame is held for each of
    their beats: image quota (10k neurons/day) is the scarce resource, not shots.
    """
    image_prompts = image_prompts or {}
    ordered: list[str] = []
    slots: list[int] = []
    seen: dict[str, int] = {}
    for s in shots:
        # The ref wins over the shot's own prompt: a reused ref must render as one image. The
        # shot's own framing and pose are re-imposed here, so a prompt stored before these fixes
        # (every one of them said "9:16 portrait composition" and described no body at all) still
        # renders as its planned shot size, with the action it was planned around.
        prompt = ((_prompt_for_ref(image_prompts, s.image_prompt_ref) if s.image_prompt_ref else "")
                  or s.image_generation_prompt or s.prompt(character))
        prompt = with_pose(reframe_composition(prompt, shot_framing(s)), s)
        index = seen.get(prompt)
        if index is None:
            index = len(ordered)
            seen[prompt] = index
            ordered.append(prompt)
        slots.append(index)
    return ordered, slots


_COLLAPSE_ORDER = ("establish_context", "introduce_subject", "evidence",
                   "emotional_beat", "build_tension")
_NEVER_COLLAPSE = frozenset({"deliver_payload", "resolution", "call_to_action"})


def collapse_to_budget(shots: list[Shot], budget: int) -> list[Shot]:
    """Collapse multi-panel beats to single frames until the plan fits the image budget.

    Every derived panel is a distinct generated image, so an over-budget plan is
    trimmed by narrative priority — establish_context first, then
    introduce_subject, evidence, emotional_beat, build_tension (the latest beat
    of a role first) — never by cutting the tail. The climax, resolution and CTA
    are never collapsed. Returns a copy; the input is untouched. Raises
    RuntimeError when even the single-panel beats exceed the budget: there is no
    honest rendering of that plan, and blank tail panels are what it looked like
    before.
    """
    import copy as _copy
    out = _copy.deepcopy(shots)

    def total() -> int:
        return sum(len(s.panels_list()) for s in out)

    if total() <= budget:
        return out
    for role in _COLLAPSE_ORDER:
        for shot in reversed(out):
            if total() <= budget:
                break
            if (shot.narrative_role or "").strip().lower() != role:
                continue
            if shot.narrative_role.strip().lower() in _NEVER_COLLAPSE:
                continue
            if len(shot.panels_list()) > 1:
                shot.layout = "panel"
                shot.panels = None
                logger.info("Panel budget: collapsed a %s beat to one panel", role)
        if total() <= budget:
            break
    if total() > budget:
        raise RuntimeError(
            f"the plan needs {total()} panel images but the budget allows {budget} — even "
            "after collapsing every collapsible beat; refusing to render the climax blank")
    return out


def fit_shot_count(shots: list[Shot], want: int) -> list[Shot]:
    """Trim an over-long plan to `want` shots, keeping the final shot as the resolution.

    Short plans are never padded with invented beats — the count is reported instead.
    """
    if not want or want <= 0:
        return shots
    if len(shots) <= want:
        if len(shots) < want:
            logger.info("Planner wrote %d shots, %d wanted; keeping the arc it wrote",
                        len(shots), want)
        return shots
    kept = shots[:want - 1] + [shots[-1]]
    logger.info("Planner wrote %d shots; trimmed to %d (resolution kept)", len(shots), want)
    return kept


def reuse_image_refs(shots: list[Shot], budget: int) -> list[Shot]:
    """Fold the plan onto at most `budget` distinct images.

    Consecutive beats share a frame, split as evenly as possible, so the short keeps its full
    shot list and its resolution inside the daily allowance. Piling every overflow beat onto one
    image would hold the same frame for five cuts; pairing neighbours costs one repeated frame
    per pair instead. A plan that already fits is left alone.
    """
    if budget <= 0 or len(shots) <= budget:
        return shots

    counter = max((s.image_prompt_ref for s in shots), default=0)  # every shot needs a ref
    for s in shots:
        if not s.image_prompt_ref:
            counter += 1
            s.image_prompt_ref = counter

    base, extra = divmod(len(shots), budget)
    folded = 0
    pos = 0
    for group in range(budget):
        size = base + (1 if group < extra else 0)
        chunk = shots[pos:pos + size]
        ref = chunk[0].image_prompt_ref
        for s in chunk[1:]:
            s.image_prompt_ref = ref
            folded += 1
        pos += size
    logger.info("%d shots folded onto %d image(s); %d beat(s) share a frame",
                len(shots), budget, folded)
    return shots


def _spoken_words(shots: list[Shot]) -> float:
    """Average words per spoken line — the difference between narration and captions."""
    spoken = [s.speech for s in shots if s.speech]
    return sum(len(line.split()) for line in spoken) / len(spoken) if spoken else 0.0


def _total_spoken_words(shots: list[Shot]) -> int:
    """How many words the narrator has to read: at a fixed pace, this is the runtime."""
    return sum(len(s.speech.split()) for s in shots if s.speech)


def validate_story_position(shots: list[Shot], part: int, total_parts: int) -> list[str]:
    """Check that a plan ends the way its position in the arc requires.

    The failure this catches is quiet: a single-part short whose last beat is a threshold instead
    of a payoff reads as unfinished, and a middle part that resolves leaves nothing to continue.
    """
    if not shots:
        return []
    warnings: list[str] = []
    last_role = shots[-1].narrative_role
    if part >= total_parts and last_role != "resolution":
        warnings.append(f"final part ends on '{last_role}', not a resolution")
    if part < total_parts and last_role == "resolution":
        warnings.append(f"part {part} of {total_parts} resolves early; nothing left to continue")
    return warnings


def _declared_count(text: str) -> int:
    """The planner's own 'Short 1: N shots' line — it is asked for, so it is checked."""
    match = re.search(r"Short\s+\d+\s*:\s*(\d+)\s*shots?", text or "", re.IGNORECASE)
    return int(match.group(1)) if match else 0


# Words that cannot end a title. Cutting a narration clause at a fixed word count lands on one
# of these often enough that "Rain drummed on the tin roof while" became a real upload title.
_DANGLING_ENDINGS = frozenset("""
a an the and but or nor so yet for because as if when while that which who whom whose
of to in on at by with from into onto over under after before during through across about
against between without within upon than then where why how
""".split())


def _strip_dangling(words: list[str]) -> list[str]:
    """Drop words that leave a phrase hanging off the end of a title."""
    out = list(words)
    while out and out[-1].strip("\"'`,").lower() in _DANGLING_ENDINGS:
        out.pop()
    return out


# Words that cannot open a standalone title phrase: a clause starting with one of these is
# dependent ("because she had promised"), not a name.
_LEADING_DEPENDENT = frozenset("""
and but or nor so yet because when while if though although as since until after before then
than that which who whom whose
""".split())


def title_from_line(line: str, *, max_words: int = 7) -> str:
    """A short, complete title phrase from a narration line, or "" when there isn't one.

    Splits on clause punctuation, trims to `max_words`, then drops a dangling conjunction or
    preposition — a fixed word count on its own cut mid-phrase. Clauses that open on a
    subordinator are dependent, so they are skipped rather than published as a title.
    """
    for clause in re.split(r"[,.;:!?—–]|\s-\s", line or ""):
        words = _strip_dangling(clause.split()[:max_words])
        if len(words) < 2:
            continue
        if words[0].strip("\"'`").lower() in _LEADING_DEPENDENT:
            continue
        return " ".join(words).strip("\"'` ")
    return ""


# Strings that mark a title as pipeline output rather than a story name. All of these have
# published on the channel as real upload titles: "Anime Short #1/4 — 2026-11-12", "Anime Short
# #2/3 - reuse-lantern-kaito". A name is the one thing a viewer reads before deciding to swipe,
# so a run that cannot name the story must fall back, never ship the working title.
_TITLE_MARKERS = ("anime short", "reuse-", "reuse_", "#")
_DATE_IN_TITLE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _validate_title(title: str) -> str:
    """Return `title` if it can be published as a story name, else "".

    A title is a name, not a sentence: it must have letters, stay short, and not stop on a word
    that leaves it hanging ("The Girl Who Waited Because"). Format labels, series ids and
    internal strategy names are pipeline leftovers, so they are not names either.
    """
    title = re.sub(r"\s+", " ", (title or "").strip().strip("*_`\"'")).rstrip(".")
    if not title or not re.search(r"[A-Za-z]", title):
        return ""
    lowered = title.lower()
    if any(marker in lowered for marker in _TITLE_MARKERS):
        return ""
    if _DATE_IN_TITLE.search(title) or "\ufffd" in title:
        return ""
    words = title.split()
    if len(title) > 90 or len(words) > 12:
        return ""
    if words[-1].strip("\"'`,").lower() in _DANGLING_ENDINGS:
        return ""
    return title


def parse_title(text: str) -> str:
    """Read the story title the planner states as `Title: ...`.

    The title is what the upload is named after, so it has to be the story's own name rather
    than the series id (which used to be a date, producing "Anime Short #1/2 — 2026-11-12").
    Returns "" when the planner did not state one; the caller then falls back to a title built
    from the opening narration.
    """
    match = re.search(r"^\s*\**\s*title\s*\**\s*[:=]\s*\**\s*(.+?)\s*\**\s*$",
                      text or "", re.IGNORECASE | re.MULTILINE)
    if not match:
        return ""
    title = _validate_title(match.group(1))
    if not title:
        logger.info("Planner title unusable (%r); ignoring it", match.group(1)[:60])
    return title


# The hook is spoken before the story moves, so it has to fit in one breath at 158 wpm: 16 words is
# ~6 s, a sixth of a 55 s short. Below 7 words it cannot carry who + what is wrong; above 26 it is
# no longer a hook, it is the first paragraph.
HOOK_MIN_WORDS = 7
HOOK_MAX_WORDS = 26

# Openers that spend the hook on setup instead of tension. Each one was measured as a weak opening
# in the hook research: they ask the viewer to wait for the story to start, and the swipe is cheaper
# than the wait. `This is the story of` is deliberately absent — it works when the clause after it
# carries a contradiction, which the prompt requires and the length floor leaves room for.
_HOOK_BANNED_OPENERS = (
    "once upon a time", "in a world", "in a land", "long ago", "far away", "far in the future",
    "have you ever", "what if", "imagine if", "this is a story about",
)


def parse_hook(text: str) -> str:
    """Read the narrator's opening line the planner states as `Hook: "..."`.

    The hook is not decoration: it is the first sentence of Shot 1, so a plan that states a hook
    and then opens the shot on weather has not been followed. Returns "" when the planner stated
    none, which `_plan_gaps` reports rather than guessing one.
    """
    match = re.search(r"^\s*[-*#\s]*\**\s*hook\s*\**\s*[:=]\s*(.+?)\s*$",
                      text or "", re.IGNORECASE | re.MULTILINE)
    if not match:
        return ""
    hook = match.group(1).strip().strip("*_`").strip()
    while len(hook) >= 2 and hook[0] in "\"'\u201c" and hook[-1] in "\"'\u201d":
        hook = hook[1:-1].strip()
    hook = " ".join(hook.split())
    if not re.search(r"[A-Za-z]", hook):
        return ""
    return hook


def _hook_problem(hook: str) -> str:
    """Why this hook will not hold a scrolling viewer, phrased as a repair instruction, or ""."""
    words = hook.split()
    low = hook.lower().strip(" \"'\u201c\u201d")
    for opener in _HOOK_BANNED_OPENERS:
        if low.startswith(opener):
            return (f"the Hook opens with `{opener}`, which is setup rather than tension: start "
                    f"inside this story with a person, what is wrong, and what it will cost")
    if len(words) < HOOK_MIN_WORDS:
        return (f"the Hook is {len(words)} words: it needs {HOOK_MIN_WORDS}-16 to name someone, "
                f"the thing that is wrong, and the cost")
    if len(words) > HOOK_MAX_WORDS:
        return (f"the Hook is {len(words)} words, too long to be spoken before the story moves: "
                f"cut it to {HOOK_MIN_WORDS}-16 and leave the explanation for later shots")
    return ""


def _opens_with(narration: str, hook: str, *, words: int = 6) -> bool:
    """True when `narration` starts with the hook (punctuation, case and quotes ignored)."""
    def norm(text: str) -> list[str]:
        return re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split()

    heard, stated = norm(narration), norm(hook)
    if not heard or not stated:
        return False
    span = min(words, len(stated), len(heard))
    return span >= 4 and heard[:span] == stated[:span]


def opening_line(shots: list[Shot]) -> str:
    """The first words the narrator actually says, or "" when shot 1 is silent.

    This is the hook card's text. It is read from the shots rather than from the plan's `Hook:`
    line because a queued part is rendered from `state.json`, which stores shots and not the plan
    text — so a state-reused part still opens with a card.
    """
    if not shots:
        return ""
    speech = (shots[0].speech or "").strip()
    if not speech:
        return ""
    first = re.split(r"(?<=[.!?])\s+", speech)[0].strip()
    return first if re.search(r"[A-Za-z]", first) else ""


TITLE_INSTRUCTIONS = (
    "You name short films. Reply with the title only — no quotes, no 'Title:', no explanation. "
    "Two to five words, concrete, naming this story rather than describing the picture.")


def _clean_title_line(text: str) -> str:
    """Pull a title out of a reply that was asked for one and gave a line."""
    line = next((raw.strip() for raw in (text or "").splitlines() if raw.strip()), "")
    line = line.strip("*_`\"' ")
    if ":" in line:  # "Sure, here is a title: The Lantern" -> "The Lantern"
        line = line.rsplit(":", 1)[1]
    line = line.split(".")[0]
    return _validate_title(line)


def request_title(shots: list[Shot], api_key: str, *, gemini_key: str = "",
                  attempts: int = 2) -> str:
    """Ask for the story's name when the plan came back without a `Title:` line.

    Cutting a title out of narration prose is lossy — it produced "Mira has spent three long
    years trapping". One short follow-up is cheaper than putting that name on every part of the
    arc, so the planner is asked directly, and the prose cut is only the last resort.
    """
    beats = "\n".join(f"- {shot.speech}" for shot in shots if shot.speech)[:1500]
    if not beats:
        return ""
    messages = [
        {"role": "system", "content": TITLE_INSTRUCTIONS},
        {"role": "user", "content": f"Story beats:\n{beats}\n\nReply with the title only."},
    ]
    for attempt in range(1, attempts + 1):
        # A title is short by design, so the storyboard length floor must not apply here.
        title = _clean_title_line(
            _plan_request(messages, api_key, min_words=1, gemini_key=gemini_key) or "")
        if title:
            logger.info("Titled by a follow-up request: %s", title)
            return title
        logger.warning("Title request %d/%d returned nothing usable", attempt, attempts)
    return ""


# Roles whose `Story object` makes the best title, in order: the payload beat names the thing the
# story is about, the emotional beat names what it cost.
_TITLE_ROLES = ("deliver_payload", "emotional_beat", "evidence", "resolution", "build_tension")


_SMALL_WORDS = frozenset("a an the of and or in on at to from with for among over under".split())


def _title_case(phrase: str) -> str:
    """`the iron lantern` -> `The Iron Lantern`: a story name, not a sentence."""
    words = phrase.split()
    return " ".join(
        word if (i and word.lower() in _SMALL_WORDS) else word[:1].upper() + word[1:]
        for i, word in enumerate(words))


def title_from_plan(shots: list[Shot]) -> str:
    """Name the story from the plan's own structured fields when the planner did not name it.

    `Story object` is the one field written as a short noun phrase ("iron lantern", "fresh yellow
    ribbon among faded ones"), which is what a title needs. Prose only ever yields a cut sentence,
    and a word count cannot tell a noun phrase from a gerund.
    """
    for role in _TITLE_ROLES:
        for shot in shots:
            if shot.narrative_role != role:
                continue
            words = " ".join((shot.story_object or "").split()).split()[:3]
            while words and (words[-1].strip(",").lower() in _DANGLING_ENDINGS
                             or words[-1].lower().endswith("ing")):
                words.pop()
            if not words:
                continue
            phrase = " ".join(words).strip("\"'` ,")
            if not phrase or phrase.lower() in ("no object", "none", "n a", "n/a"):
                continue
            if phrase.split()[0].lower() not in ("the", "a", "an"):
                phrase = f"The {phrase}"
            return _validate_title(_title_case(phrase))
    return ""


def fallback_title(shots: list[Shot]) -> str:
    """Build a title from the opening narration when the planner did not name the story.

    Uses the first shot whose narration yields a complete phrase, so an unnamed story still
    uploads as something readable instead of a date — or, worse, a fragment cut mid-clause.
    Returns "" when no shot carries usable narration.
    """
    for shot in shots:
        title = title_from_line(shot.speech)
        if title:
            return title
    return ""


def _declared_arc(text: str, lo: int, hi: int) -> int:
    """Read the arc length the planner chose (`Arc: N parts`), clamped to what the run allows."""
    match = (re.search(r"^\s*\**\s*arc\s*\**\s*[:=]\s*\**\s*(\d+)\s*parts?\b", text, re.I | re.M)
             or re.search(r"\barc\s+length\s*[:=]?\s*(\d+)\s*parts?\b", text, re.I))
    if not match:
        logger.info("Planner did not state an arc length; keeping the story to one part")
        return lo
    return max(lo, min(int(match.group(1)), hi))


def _signature_instruction(character: str) -> str:
    """The per-arc identity instruction the detailed planner is told to follow.

    The locked character sheet is prepended by the pipeline (anchor_prompt), so the planner
    is told the sheet exists and must describe the SAME features (hair, outfit, prop parts)
    in every prompt rather than inventing a new protagonist per frame (STYLE §9/§10).
    """
    if character:
        return (f"The protagonist is locked by this character sheet, prepended to every "
                f"panel prompt by the pipeline: `{character}`. Describe the same features "
                f"(hair, outfit, the prop's parts) in every prompt — never paraphrase them "
                f"into a different person, and never add meta-language about engagement "
                f"hooks; describe only what is in frame.")
    return ("One consistent protagonist across every panel: same face, hair and outfit in "
            "every prompt that shows her. Do not add meta-language about engagement hooks — "
            "describe only what is in frame.")


def plan_shorts_detailed(
    *,
    theme: str,
    character: str = "",
    api_key: str = "",
    want: int = 0,
    target_seconds: float = 0.0,
    part: int = 1,
    total_parts: int | None = 1,
    story_so_far: list[str] | None = None,
    parts_range: tuple[int, int] = (1, MAX_PARTS),
    gemini_key: str = "",
    max_words: int = 0,
    genre: "Genre | None" = None,
) -> tuple[list[Shot], dict[int, str], bool, int]:
    """Run the detailed prompt and parse its structured output.

    `genre` names the kind of story and the light it is told in. Without it the planner has no
    world to write in and every request comes back dark fantasy: that is what the empty theme
    produced for twelve stories in a row.

    `want` is the shot count the pacing needs. It is stated in the request, checked against the
    planner's own count line, and the plan is trimmed to fit — an unpinned count came back as 7-8
    shots when the pacing wanted 13.

    `part` / `total_parts` decide whether the short is allowed to end: a middle part must close on
    a hook, only the last part may resolve. They also decide what the opening line has to do: a
    new story or a single-part short states the story's question, while a later part re-hooks a
    viewer who never saw part 1 instead of recapping it. `story_so_far` is the narration of the
    earlier parts, so a later part continues the same story — and the same narrator — instead of
    inventing a new one.

    `max_words` is the hard word ceiling for this part. Narration is read at a fixed pace, so the
    word count is the runtime: a plan above the ceiling is re-asked with the cut named, because the
    renderer will extend the video rather than speed the narrator up.

    `total_parts=None` means `SERIES_PARTS=auto`: the planner decides the arc length itself, from
    `parts_range`, and states it as an `Arc: N parts` line in the same reply — one request, not two.
    Its answer comes back as the fourth element and is then pinned in `state.json`.

    Returns (shots, image_prompts, used_fallback, total_parts, title).
    """
    decide_arc = total_parts is None
    if decide_arc:
        lo, hi = parts_range
        lo = max(1, min(int(lo), MAX_PARTS))
        hi = max(lo, min(int(hi), MAX_PARTS))
        total_parts, part = hi, 1
    else:
        lo = hi = 1
        total_parts = max(1, min(int(total_parts), MAX_PARTS))
        part = max(1, min(int(part), total_parts))
    if genre:
        # The seeded modern costume pool would put a school blazer on a samurai: swap the
        # costume for the genre's era dress before anything pins the signature (planner
        # instruction and anchor_prompt alike), keeping the seeded person descriptor.
        character = migrate_character_signature(character, genre.name)
    system = PLAN_SYSTEM_PROMPT_DETAILED.replace("__CHARACTER_SIGNATURE__",
                                                 _signature_instruction(character))
    user = f"Theme/story idea: {theme}"
    if genre:
        system += (f"\n\n## Genre\nThis story is {genre.name}. Its engine: {genre.engine}\n"
                   f"Its world and its light: {genre.look}. Every image prompt states that time "
                   f"of day and the quality of the light, in black-and-white ink terms only "
                   f"(no colour), and the hook, names and places come from this "
                   f"world rather than from an earlier story's. Do not default to night, rain, "
                   f"a hooded figure or a missing person unless this genre's world asks for them. "
                   f"The protagonist's costume must suit this world: {genre.look}.")
        if not theme:
            user = f"Genre: {genre.name} — invent a new story in it."
    if want:
        system += (f"\n\n## This request\nProduce exactly {want} shots and exactly {want} numbered "
                   f"image prompts, numbered 1-{want} with no gaps, reusing an image number when "
                   f"two shots share a place. State 'Short 1: {want} shots, {want} images.' as the "
                   f"count line.")
        user += f"\nShots required: {want}"
        if target_seconds:
            total_words = words_for_duration(target_seconds)
            per_shot = max(5, round(total_words / want))
            system += (f"\n\n## Narration length\nThe voice-over is read aloud over about "
                       f"{target_seconds:.0f} seconds at roughly {NARRATOR_WPM} words per minute, so "
                       f"the whole short needs about {total_words} words: {per_shot - 2} to "
                       f"{per_shot + 3} words in each of the {want} Narration lines — tight manga "
                       f"cadence, one punchy beat per panel. Count them. Spend the words on "
                       f"tension, consequence and what she is thinking; the line names the beat's "
                       f"prop or action so voice and panel agree. The Hook opens shot 1.")
            user += (f"\nNarration: {per_shot - 2}-{per_shot + 3} words per shot, "
                     f"about {total_words} words in total.")
        if max_words:
            system += (f"\n\n## Word ceiling\nThe narration is read at a fixed pace and is never "
                       f"sped up, so every word you write is a second of video. This short has room "
                       f"for at most {max_words} spoken words in total. Do not exceed it: tighten "
                       f"the lines rather than cutting a beat's meaning, and if the story genuinely "
                       f"cannot be told inside it, raise the part count (the arc) instead of "
                       f"writing longer parts.")
            user += f"\nHard ceiling: {max_words} spoken words in total."

    # Position in the arc decides the ending: hook in the middle, resolution only at the end.
    if decide_arc:
        system += (f"\n\n## Story position\nThis is part 1 of an arc whose length only you can "
                   f"judge. First decide how many shorts this story actually needs, from {lo} to "
                   f"{hi}, and state it as the line `Arc: N parts` directly above the count line. "
                   f"Then write part 1 only. A tight, single-scene idea is 1 part; an idea that "
                   f"needs a hunt, a descent and a reunion is 3. If N is 1, the last shot must "
                   f"resolve the story (Narrative role: resolution). If N is more than 1, part 1 "
                   f"does not resolve: end on a hook, so the last shot is build_tension or "
                   f"deliver_payload, never resolution.\n\nThe Hook opens the arc: it puts the "
                   f"story's question on the table, and part 1 only deepens it.")
        user += (f"\nStory position: part 1 of an arc you choose ({lo}-{hi} parts)."
                 f"\nStart with `Arc: N parts`, then the count line.")
    elif total_parts > 1 and part < total_parts:
        ending = (f"This is part {part} of {total_parts}, NOT the end — the story continues in "
                  f"part {part + 1}. Do not resolve it: end on a hook, and the last shot must be "
                  "build_tension or deliver_payload, never resolution.")
        system += (f"\n\n## Story position\nThis short is part {part} of {total_parts}. {ending}"
                   f"\n\nThe Hook is a re-hook, not a recap: assume the viewer has not seen part "
                   f"{part - 1}. Give one clause of load-bearing context — who they are, what they "
                   f"are chasing, what it now costs them — then the new turn. No 'previously on', "
                   f"no montage of earlier beats, never more than one clause of background.")
        user += f"\nStory position: part {part} of {total_parts}."
    else:
        ending = ("This is the final part: the last shot must resolve the story "
                  "(Narrative role: resolution).")
        if total_parts > 1:
            system += (f"\n\n## Story position\nThis short is part {part} of {total_parts}. "
                       f"{ending}\n\nThe Hook still has to stand on its own, because most viewers "
                       f"will meet the story here: one clause of who and what is at stake, then "
                       f"the ending's turn.")
            user += f"\nStory position: part {part} of {total_parts}."
        else:
            system += (f"\n\n## Story position\nThis is a complete single-part short. {ending}"
                       f"\n\nThe Hook poses the story's question and the last shot answers it.")
            user += "\nStory position: the whole story, one part."
    if story_so_far:
        # Two parts of recap: a third part that only sees the last 12 lines forgets how the story
        # opened. ~24 lines is ~350 input tokens, far inside the completion budget.
        recap = "\n".join(f"- {line}" for line in story_so_far[-24:])
        user += (f"\n\nStory so far (already told, do not repeat):\n{recap}\n\nKeep the same "
                 f"narrator: the person and tense of these lines decide the person and tense of "
                 f"the Hook and every Narration line here — a story that switches from 'he' to 'I' "
                 f"between parts sounds like a different narrator took over.")

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    text = _plan_request(messages, api_key, gemini_key=gemini_key)

    if not text:
        logger.warning("Detailed planner unavailable; falling back to basic plan_shots")
        return [], {}, True, 1 if decide_arc else total_parts, ""

    shots, image_prompts = parse_detailed_response(text)

    # A reply that is missing detail is re-asked, not salvaged: the parser has a default for every
    # field, so a skipped `Action` or `Story object` looks exactly like one the planner wrote, and
    # the fabrication then ships in the video. Two bounded rounds, and a round that does not reduce
    # the gap count is discarded — an unattended run cannot spend the day retrying.
    for round_no in range(1, PLAN_REPAIR_ROUNDS + 1):
        gaps = _plan_gaps(text, shots, image_prompts, want=want, need_arc=decide_arc,
                          max_words=max_words)
        if not gaps:
            break
        logger.info("Plan is incomplete (round %d/%d): %s",
                    round_no, PLAN_REPAIR_ROUNDS, "; ".join(gaps))
        repaired = _request_repair(messages, text, gaps, api_key, gemini_key=gemini_key)
        if not repaired:
            break
        shots2, image_prompts2 = parse_detailed_response(repaired)
        remaining = _plan_gaps(repaired, shots2, image_prompts2, want=want, need_arc=decide_arc,
                               max_words=max_words)
        if len(remaining) >= len(gaps):
            logger.warning("Repair left %d gap(s) of %d; keeping the first plan",
                           len(remaining), len(gaps))
            break
        shots, image_prompts, text = shots2, image_prompts2, repaired

    # Fail loudly (decided 2026-12-11): a plan that still has gaps after the repair rounds is
    # refused, never shipped best-effort. The "keep the first plan" branch above does not bypass
    # this check — a discarded repair leaves the original gaps, and they are fatal.
    if shots:
        remaining = _plan_gaps(text, shots, image_prompts, want=want, need_arc=decide_arc,
                               max_words=max_words)
        if remaining:
            logger.error("Refusing a plan with %d gap(s) after %d repair round(s): %s",
                         len(remaining), PLAN_REPAIR_ROUNDS, "; ".join(remaining))
            raise RuntimeError(
                f"The plan still has gaps after {PLAN_REPAIR_ROUNDS} repair round(s): "
                + "; ".join(remaining))

    if not shots:
        logger.warning("Detailed planner returned 0 shots; falling back")
        return [], {}, True, 1 if decide_arc else total_parts, ""

    if not image_prompts:
        logger.warning("Planner returned no IMAGE GENERATION PROMPTS section; "
                       "every shot will use the built prompt instead")

    if decide_arc:
        total_parts = _declared_arc(text, lo, hi)
        logger.info("Arc length chosen by the planner: %d part(s) of at most %d",
                    total_parts, hi)

    declared = _declared_count(text)
    if want and declared and declared != len(shots):
        logger.warning("Planner declared %d shots but wrote %d", declared, len(shots))
    shots = fit_shot_count(shots, want)

    # If some shots lack their image prompt but refs exist, fill them in
    for s in shots:
        if s.image_prompt_ref and s.image_prompt_ref in image_prompts:
            s.image_generation_prompt = image_prompts[s.image_prompt_ref]

    # A prompt can serve several shots, so anchor by the strongest need: character if any shot
    # using that ref has the girl on screen.
    needs_character: dict[int, bool] = {}
    framing_by_ref: dict[int, str] = {}
    for s in shots:
        if s.image_prompt_ref:
            needs_character[s.image_prompt_ref] = (
                needs_character.get(s.image_prompt_ref, False) or s.character)
            framing_by_ref[s.image_prompt_ref] = shot_framing(s)
    image_prompts = {ref: anchor_prompt(p, needs_character.get(ref, False), character,
                                        framing_by_ref.get(ref, ""))
                     for ref, p in image_prompts.items()}
    for s in shots:
        if s.image_prompt_ref in image_prompts:
            s.image_generation_prompt = image_prompts[s.image_prompt_ref]

    logger.info("Detailed scene plan: %d shots, %d unique image prompts",
                len(shots), len(image_prompts))
    # The hook is the first thing a viewer hears, so it is logged on its own line: a run whose
    # first line is scene-setting is visible in the log instead of only in the retention graph.
    hook = parse_hook(text)
    if hook:
        logger.info("Opening hook: %s", hook)
    else:
        logger.warning("Plan stated no `Hook:` line; the short opens on whatever shot 1 says")
    title = (parse_title(text) or request_title(shots, api_key, gemini_key=gemini_key)
             or title_from_plan(shots) or fallback_title(shots))
    if title:
        logger.info("Story title: %s", title)
    else:
        logger.warning("Planner named no story and no narration to derive one from")
    return shots, image_prompts, False, total_parts, title


PLANNER_MAX_TOKENS = 4096  # Workers AI path only; the OpenRouter path is deliberately uncapped
# No output cap on OpenRouter: every free model there is now a reasoning model, and a 4096-token
# cap is spent on thinking before the storyboard starts. Measured on the same request: cap=4096 ->
# 0 usable words (reasoning ate it), cap=16000 -> 6,955 reasoning tokens then a complete 13-shot
# plan. Uncapped is the only setting that survives models whose thinking length varies per request.
OPENROUTER_MAX_TOKENS = 0  # 0 = send no max_tokens at all


def _plan_request(messages, api_key: str, *, min_words: int = 40,
                  gemini_key: str = "") -> str | None:
    """Planning goes to Antigravity first, then OpenRouter.

    Antigravity is the first-priority text provider whenever credentials are configured; OpenRouter's free
    models and then the local template are the fallbacks. Workers AI's 10,000 free neurons per day
    stay reserved for image generation: a storyboard is the largest text request the pipeline
    makes, and spending neurons on it is what starved the renders. No planner in this module
    accepts Workers AI credentials, so the split is enforced by the signatures rather than by this
    comment.
    """
    if gemini_key:
        content = gemini.text(messages, key=gemini_key, min_words=min_words)
        if content:
            logger.info("Planner answered via Antigravity (%d words)", len(content.split()))
            return content
        logger.warning("Antigravity planner produced nothing; trying the next text provider")
    if not api_key:
        logger.warning("No text provider credential (Antigravity OAuth / OpenRouter): "
                       "planning falls back to the local template")
        return None
    text = _openrouter(messages, api_key, min_words=min_words)
    if not text:
        logger.warning("Planner produced nothing; falling back to the local template")
    return text


def _choice_detail(body: dict) -> str:
    """Why a completion looks the way it does: truncated, thinking-only, or fine."""
    choice = (body.get("choices") or [{}])[0]
    usage = body.get("usage") or {}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return (f"finish_reason={choice.get('finish_reason')} "
            f"completion_tokens={usage.get('completion_tokens')} "
            f"reasoning_tokens={reasoning}")


PLANNER_MODELS = ("@cf/meta/llama-3.3-70b-instruct-fp8-fast", "@cf/meta/llama-3.1-8b-instruct-fp8")

# A 429 from Workers AI is not always a rate limit: 4006 is the daily free allocation
# (10,000 neurons per account, shared by every model) being spent. That one is worth stopping on.
QUOTA_MARKERS = ("daily free allocation", "neurons", "insufficient credit", "quota")

# Walked in order: the largest free models first, the auto-router last as a hail-mary.
# `openrouter/free` can land on a reasoning model that returns empty content, and individual
# free upstreams 429 whenever they are busy, so one model is never enough.
DEFAULT_OPENROUTER_MODELS = (
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "cohere/north-mini-code:free",
    "google/gemma-4-26b-a4b-it:free",
    "openrouter/free",
)


def api_error_detail(resp: requests.Response) -> str:
    """`code: message` from a Workers AI or OpenRouter error body.

    Logging just the status code made "quota spent", "rate limited" and "bad key" look
    identical in an unattended run's log.
    """
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "").strip()[:200] or "no body"
    for key in ("errors", "error"):
        value = body.get(key)
        first = value[0] if isinstance(value, list) and value else value
        if isinstance(first, dict) and first.get("message"):
            return f"{first.get('code')}: {first['message']}"[:300]
    return (resp.text or "").strip()[:200] or "no body"


def is_quota_error(detail: str) -> bool:
    low = (detail or "").lower()
    return any(marker in low for marker in QUOTA_MARKERS)


def _workers_ai(messages, cfa_token: str, account_id: str) -> str | None:
    if not (cfa_token and account_id):
        return None
    for model in PLANNER_MODELS:
        try:
            r = requests.post(
                f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}",
                headers={"Authorization": f"Bearer {cfa_token}", "Content-Type": "application/json"},
                json={"messages": messages, "max_tokens": PLANNER_MAX_TOKENS, "temperature": 0.8},
                timeout=120)
        except requests.RequestException as exc:
            logger.warning("Workers AI planner %s request failed: %s", model, exc)
            continue
        if r.status_code != 200:
            detail = api_error_detail(r)
            logger.warning("Workers AI planner %s -> %s (%s)", model, r.status_code, detail)
            if is_quota_error(detail):
                logger.warning("Workers AI free allocation is spent (per account, not per model): "
                               "skipping the other model and falling back to OpenRouter")
                return None
            continue
        text = (r.json().get("result") or {}).get("response")
        if text and len(text.split()) > 40:
            logger.info("Planner answered via Workers AI %s", model)
            return text
        logger.warning("Workers AI planner %s returned %d usable word(s)",
                       model, len((text or "").split()))
    return None


def _openrouter(messages, api_key: str, *, min_words: int = 40) -> str | None:
    """Ask the OpenRouter model list for a completion, rejecting degenerate replies.

    `min_words` guards against a thinking model that spends its whole budget on reasoning and
    returns two words of answer. It is a parameter because not every request wants a storyboard:
    a title is three words by design, and the 40-word floor used to make every title reply look
    like a failure.
    """
    if not api_key:
        return None
    raw = os.environ.get("OPENROUTER_MODELS", "").strip()
    models = tuple(m.strip() for m in raw.split(",") if m.strip()) or DEFAULT_OPENROUTER_MODELS
    for model in models:
        payload = {"model": model, "messages": messages, "temperature": 0.8}
        if OPENROUTER_MAX_TOKENS:
            payload["max_tokens"] = OPENROUTER_MAX_TOKENS
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=900)  # uncapped reasoning can think for minutes before writing
        except requests.RequestException as exc:
            logger.warning("OpenRouter planner %s request failed: %s", model, exc)
            continue
        if r.status_code != 200:
            logger.warning("OpenRouter planner %s -> %s (%s)", model, r.status_code,
                           api_error_detail(r))
            continue
        body = r.json()
        content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
        detail = _choice_detail(body)
        if content and len(content.split()) >= min_words:
            if (body.get("choices") or [{}])[0].get("finish_reason") == "length":
                logger.warning("OpenRouter planner %s reply was cut off (%s); the storyboard may "
                               "be short of the end", model, detail)
            logger.info("Planner answered via OpenRouter %s (%d words, %s)",
                        model, len(content.split()), detail)
            return content
        logger.warning("OpenRouter planner %s returned %d usable word(s), wanted %d (%s)",
                       model, len((content or "").split()), min_words, detail)
    logger.warning("OpenRouter planner produced nothing for %s", ", ".join(models))
    return None
