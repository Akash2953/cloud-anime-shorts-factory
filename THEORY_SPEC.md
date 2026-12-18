# Anime Theory Swipe File & Script Spec (Manga Panels Pipeline)

## Target Niche
- Primary Fandom (first 10 uploads): Jujutsu Kaisen (source threads: r/Jujutsushi, r/JuJutsuKaisen)
- Source: `reddit_theories.py` fetches the configured subreddits (`SUBREDDITS = ["Jujutsushi"]`,
  expandable — OnePiece, BlackClover, DrStone, ChainsawMan, ShingekiNoKyojin, Naruto, …; override
  with `REDDIT_SUBREDDITS`) via public top.json with proper User-Agent, filters high-upvote
  canon-contradiction lore (skips memes, fanart, shipping, tier-lists, what-ifs), dedupes by id
  and normalized topic key across `data/used_theories.json` + `state.json` titles, never repeats
  a topic, and falls back to a 24-topic curated bank when Reddit is down/403.
- The script LLM returns a structured `visual_subject` {anime_title, character_name,
  character_visual_spec, evidence_visual_spec} for ANY series; Beat 1 is injected as
  "Original seinen manga illustration of {character_name} from {anime_title}, {character_visual_spec}"
  framed with generous headroom (full head/hair/eyes in the upper third; `crop_zoom` defaults
  `pan_y=-0.35`). Beats 2–4 append "NO unrelated characters or random human faces — focus strictly
  on the symbolic object, eyes, hands, seal, or environment from {anime_title}" plus the canonical
  evidence object lock ("Canonical evidence appearance: {evidence_visual_spec}") so symbolic panels
  draw the exact source object (e.g. golden eight-handled ritual dharma wheel) instead of a generic
  stand-in; named IP is stripped from those prompts.
- Runtime: 40–45 seconds (95–115 spoken words)
- Core Angle: Canon-Contradiction Theory (NOT "What If" fanfic, NOT shipping, NOT power-scaling lists)


## Proven Title Patterns (pick 1 per Short, < 60 chars)
1. The Impossible Claim: "[Character] Was NEVER [Canon Assumption]"
   - Example: "Sukuna Was NEVER One Person" (3.59x median)
2. The Question (Lore Paradox): "Why Did [Character] [Contradict Canon Detail]?"
   - Example: "Why Is Byakuya's Grave in Ishigami Village?" (3.45x median)
3. The Hidden Origin: "What Was [Character]'s Real [Power/Identity] Before [Event]?"
   - Example: "What Was Asta's True Magic Before He Lost It?" (10.83x median)


## 5-Beat Script Structure (42s target)
- Beat 1 (0–3.5s, Frame-1 Flash): Direct-address open loop in 9–11 words — "You missed why [Subject] was never [Assumption] in Chapter [N]?" (bare declaratives score WEAK in the yt hook scorer: ADDRESS/CURIOSITY floors).
- Beat 2 (3.2–13s): Give the exact canon detail everyone missed (chapter/arc clue).
- Beat 3 (13–24.5s): Walk through the Reddit theory's core deduction as punchy spoken lore.
  Ban essay-outline filler ("Step one:", "Step two:", "examine...", "notice...").
- Beat 4 (24.5–37.5s): Drop the twist / implication that reframes a major scene + 3 rapid punchlines.
- Beat 5 (37.5–42s): End on a 1-line debate trigger ("Did Gege plan this from Chapter 1, or is this a reach?") + TO BE CONTINUED card.


## Visual Rule for Manga Panels (hybrid)
- Never scrape anime screenshots or raw manga scans; never name copyrighted characters in image prompts.
- Panel 1 (hook): original, heavily stylized seinen manga character illustration — recognizable iconic
  silhouette, markings, outfit, pose — crisp 1-bit black G-pen ink, dense Ben-Day halftone dot
  screentones, warm cream paper `#F4F0E6`, flat unshaded vermilion `#DA291C` spot accents only.
  Forbid soft airbrush glow, gradients, text, and speech bubbles in the artwork.
- Panels 2–5: symbolic evidence panels (objects, hands, masks, architecture, diagrams, one wide
  16:9 `speedline_eye_strip`) in the exact same style, `character=false`.
- Every generated PNG passes `halftone_manga_filter()` (PIL/NumPy): luminance snapped into 1-bit ink
  `#101012` + 45° Ben-Day halftone on `#F4F0E6` cream; saturated red snapped flat to `#DA291C`.

## Choreography & Audio (KOMA ONE)
- 1080×1920 @ 30fps: hexagonal shutter iris opener with red AF-lock brackets and a right-leaning hero
  panel; progressive-build page (slam A → B1 + real third panel → mid pair → slanted C);
  strip-stack + circular spotlight page; 2×2 contact sheet + `speedline_eye_strip` slam; 3×3
  contact-sheet burst on the punchlines; finale card-flip into an open two-page book spread
  (spine shading, page numbers, source credit, `つづく / TO BE CONTINUED`). Every page, finale
  included, is stretched from an 8% headroom to a common floor at y≈1766 (0.92·1920) — full-bleed
  within the safe canvas, no blank bottom; there is no empty `...` placeholder panel.
  Page grammar follows panel weight (`_beat_weights`, 1=dominant/2=supporting/3=filler, ranked from
  script punctuation, line length, hook and the pre-spread punch): dominant middle beats get a wide
  row-filling panel + two slivers and a face-tight crop; filler middle beats get four narrow
  staggered strips. Hook, burst and spread pages stay authored. Manga convention: large panels
  carry emotional weight, narrow strips read fast.
- One caption system only: bold 2–4 word captions on a crisp ink box at y 1150–1380 (1080×1920)
  with the punch word in `#DA291C`. No white stroke over dark art, no boxed narration card, and no
  speech bubbles (the finale bubble duplicated the caption). Short diegetic corner tags inside the top
  corner of panels only (`CLUE // 01`, `r/JUJUTSUSHI`, …). Katakana SFX stamps (`ドンッ`, `ゴゴゴ`,
  `ドクン`, `バシッ`, `ギロッ`, `ピピッ`) on cut timestamps.
- No two tiles share image+crop: layout offsets cycle through generated images and crop variants
  (upper-third face bias for character panels, zoomed/off-center details for the rest).
- `つづく TO BE CONTINUED` appears only in the final ~0.8s, after the last voiceover line.
- Canon grounding (hard): scripts may cite only chapters/scenes present in the THEORY SOURCE block —
  never invent a chapter number, place or scene (the hallucinated "Chapter 53 healing tunnel" is the
  cautionary tale; corrected canon: Mahito/Mechamaru Binding Vow, Chapters 79–80). Panels 2+ show the
  recognizable named evidence, never abstract filler objects.
- TTS pronunciation (audio only, captions unchanged): the script LLM returns a per-script
  `tts_pronunciation_map` for its proper nouns, merged over the base dictionary
  (Gege→Geh-geh, Mahito→Mah-hee-toh, Mechamaru→Meh-kah-mah-roo, Kokichi→Koh-kee-chee, Muta→Moo-tah,
  Shibuya→Shee-boo-yah, Kenjaku→Ken-jah-koo, Gojo→Goh-joh, Sukuna→Soo-koo-nah, Luffy→Loo-fee, …).
  Delivery: deep mystery narrator (`Mystery` → `bm_george` / Edge `en-GB-RyanNeural`, mature
  `af_nicole` for female), calm ominous storyteller tone, Kokoro speed 1.1 with 0.12s pauses.
- Audio: D-minor mystery score (low drone, dark pad, sparse celesta motif with echo, slow
  heartbeat) at −19.5 dB under voice RMS with envelope sidechain ducking, soft limiter.
  No beat-change foley / taiko grid on theory shorts.
