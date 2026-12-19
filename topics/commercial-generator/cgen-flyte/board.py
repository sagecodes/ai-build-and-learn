"""The storyboard: everything a spot is made from, as plain JSON.

Flyte-free on purpose: the pipeline, the Gradio studio and the host CLI all import it.

A board is the ONLY input to `produce`, and every generated piece is cached on the
part of the board it depends on:

    a shot     prompt + style + seconds + seed (+ size)     -> re-renders alone
    the voice  every line + voice + delivery + seed         -> one cheap task (~1 min)
    the music  brief + bpm + total length + seed            -> one task (~1 min)

So refining is: change one thing, produce again, and only that thing renders. Shot
order and titles are NOT in any cache key, so reordering or renaming is free.

Fictional brands only.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

WORDS_PER_SECOND = 2.6       # a brisk announcer; used to warn when a line won't fit
VO_LEAD_IN = 0.35            # seconds into a shot before its line starts
NO_DIALOGUE = "No dialogue, no narration, no on-screen text."


@dataclass
class Shot:
    title: str
    seconds: float
    prompt: str                 # what LTX sees (the style bible is appended)
    vo: str = ""                # the voiceover line over this shot ("" = none)
    seed: int = 7

    def video_key(self, board: "Board") -> str:
        return _h(self.prompt, board.style, round(float(self.seconds), 2), self.seed,
                  board.width, board.height)


@dataclass
class Board:
    brand: str
    logline: str
    style: str                  # the "style bible", appended to every shot prompt
    music: str                  # ACE-Step caption for an instrumental bed
    shots: list[Shot]
    bpm: int = 0                # 0 = let the model choose
    music_seed: int = 7
    voice: str = "Ryan"
    voice_style: str = "Warm, confident TV commercial announcer, upbeat and friendly."
    voice_seed: int = 7
    ambience: float = 0.0       # level of LTX's own per-shot sound under the mix
    music_level: float = 0.55
    width: int = 960
    height: int = 544

    # ── derived ──────────────────────────────────────────────────────────────
    @property
    def planned_seconds(self) -> float:
        return sum(float(s.seconds) for s in self.shots)

    @property
    def music_seconds(self) -> int:
        """Whole seconds so a small shot-length tweak doesn't re-render the music."""
        return int(math.ceil(self.planned_seconds)) + 1

    def full_prompt(self, s: Shot) -> str:
        return f"{s.prompt} {self.style} {NO_DIALOGUE}".strip()

    def voice_key(self) -> str:
        return _h([s.vo for s in self.shots], self.voice, self.voice_style, self.voice_seed)

    def music_key(self) -> str:
        return _h(self.music, self.bpm, self.music_seconds, self.music_seed)

    def warnings(self) -> list[str]:
        out = []
        if not self.shots:
            out.append("no shots")
        for i, s in enumerate(self.shots, 1):
            if not s.prompt.strip():
                out.append(f"shot {i} has no prompt")
            if not 1 <= float(s.seconds) <= 8:
                out.append(f"shot {i}: {s.seconds}s is outside LTX's 1-8s range")
            need = vo_seconds(s.vo)
            if need > float(s.seconds) - VO_LEAD_IN:
                out.append(f"shot {i} ({s.title}): the line needs ~{need:.1f}s but the shot is "
                           f"{s.seconds}s; it will spill into the next shot")
        if self.planned_seconds > 60:
            out.append(f"{self.planned_seconds:.0f}s is long for one spot")
        return out

    # ── JSON ─────────────────────────────────────────────────────────────────
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> "Board":
        d = json.loads(text)
        d["shots"] = [Shot(**s) for s in d.get("shots", [])]
        return cls(**d)


def vo_seconds(line: str) -> float:
    words = len(line.split())
    return words / WORDS_PER_SECOND if words else 0.0


def _h(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def plan(prev: Board | None, cur: Board) -> dict:
    """What a produce run will actually render, compared with the last produced board.

    Cache keys mirror the task inputs, so this is what Flyte's cache will decide.
    """
    seen = {s.video_key(prev) for s in prev.shots} if prev else set()
    new = [i for i, s in enumerate(cur.shots, 1) if s.video_key(cur) not in seen]
    return {
        "shots_new": new,
        "shots_cached": [i for i in range(1, len(cur.shots) + 1) if i not in new],
        "voice_new": prev is None or prev.voice_key() != cur.voice_key(),
        "music_new": prev is None or prev.music_key() != cur.music_key(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Concepts. Video prompts describe picture and natural sound only; the words now
# come from the voiceover track, and the music from ACE-Step.
# ─────────────────────────────────────────────────────────────────────────────

_RUNNER = "a young woman with short black curly hair in a teal track jacket and orange running shoes"
_SLEEPER = "a man with a short grey beard in striped blue pajamas"
_SAUCE = "a cheerful bald man with a thick red beard in a Hawaiian shirt"
_HOUSEWIFE = "a 1950s housewife with a blonde victory-roll hairdo in a pink polka dot dress"
_CAT = "a grey tabby cat in a tiny white astronaut suit"

CONCEPTS: dict[str, Board] = {
    "kite": Board(
        brand="Kite Running Shoes",
        logline="Every street is a runway when your feet barely touch it.",
        style=("High-energy sports commercial, punchy contrast, teal and orange grade, "
               "dynamic tracking camera."),
        music=("Driving electronic sports anthem, punchy four-on-the-floor kick, pulsing synth "
               "bass, bright arpeggios, building energy, instrumental."),
        bpm=128,
        voice="Vivian",
        voice_style="Energetic, breathy female sports announcer, confident and motivating.",
        shots=[
            Shot("lace", 3, "Close-up of hands pulling the laces tight on a bright orange running "
                            "shoe with no logo on a concrete step at sunrise.",
                 vo="Some mornings ask for more."),
            Shot("launch", 4, f"{_RUNNER.capitalize()} bursts off a city stoop and sprints down an "
                              "empty street at sunrise, the camera tracking low beside her feet.",
                 vo="So give them everything."),
            Shot("bridge", 4, f"Wide shot: {_RUNNER} crosses a long steel bridge over a river in "
                              "morning mist, rhythmic footsteps on the deck."),
            Shot("stairs", 4, f"{_RUNNER.capitalize()} takes a long flight of stone stairs two at a "
                              "time, the camera rising with her.",
                 vo="Lighter. Faster. Further."),
            Shot("summit", 4, f"At the top of the stairs, {_RUNNER} stops, hands on hips, the city "
                              "skyline glowing behind her, and grins at the camera."),
            Shot("tagline", 4, "Product hero shot: one plain orange running shoe with no logo, no "
                               "stripes and no branding marks, rotating slowly on a dark reflective "
                               "surface with a rim light.",
                 vo="Kite. Barely touch the ground."),
        ],
    ),
    "nimbus": Board(
        brand="Nimbus Cloud Pillow",
        logline="Sleep like the sky does.",
        style=("Dreamy surreal TV commercial, soft pastel lavender and moonlight blue palette, "
               "slow floating camera, gentle hazy glow."),
        music=("Soft dreamy lullaby, warm felt piano, airy ambient synth pads, music box "
               "twinkles, slow and calm, instrumental."),
        bpm=70,
        voice="Serena",
        voice_style="Soft, slow, soothing whisper, like reading a bedtime story.",
        shots=[
            Shot("yawn", 4, f"{_SLEEPER.capitalize()} yawns and switches off a bedside lamp in a "
                            "cosy bedroom at night.",
                 vo="Long day?"),
            Shot("sink", 4, f"{_SLEEPER.capitalize()} lays his head on a plump white pillow that "
                            "puffs up like a cloud and slowly swallows him, a soft whoosh.",
                 vo="Let it go."),
            Shot("float", 5, f"{_SLEEPER.capitalize()} floats asleep on a fluffy white cloud high "
                             "above a moonlit city, drifting slowly.",
                 vo="Nimbus is filled with something softer than feathers."),
            Shot("sheep", 4, "Fluffy white sheep leap one by one over a glowing crescent moon in a "
                             "starry lavender sky, each landing with a soft boing."),
            Shot("morning", 4, f"Morning: {_SLEEPER} wakes in his bed in warm sunlight, stretches, "
                               "and smiles, birds chirping.",
                 vo="And wake up somewhere better."),
            Shot("tagline", 4, "Product hero shot: a plump white pillow resting on a small cloud "
                               "against a pastel sky.",
                 vo="Nimbus. Sleep like the sky does."),
        ],
    ),
    "dragonbreath": Board(
        brand="Dragonbreath Hot Sauce",
        logline="Handle with oven mitts.",
        style=("Comedic TV commercial, saturated summer colours, handheld documentary camera, "
               "bright backyard daylight."),
        music=("Upbeat surf rock, twangy reverb electric guitar, driving drums, playful and "
               "fiery, instrumental."),
        bpm=150,
        voice="Uncle_Fu",
        voice_style="Deep, gravelly, dramatic movie-trailer voice with a hint of mischief.",
        shots=[
            Shot("bbq", 4, "A sunny backyard barbecue party, friends laughing around a grill, "
                           "burgers sizzling loudly.",
                 vo="Every barbecue has one."),
            Shot("bottle", 3, "Extreme close-up: a red glass bottle with a dragon on the label tips "
                              "and one thick drop of glowing red hot sauce falls onto a chicken wing.",
                 vo="One drop."),
            Shot("bite", 4, f"{_SAUCE.capitalize()} bites the chicken wing and freezes, his eyes "
                            "going wide, his face turning bright red."),
            Shot("fire", 4, f"Close-up on {_SAUCE}: he opens his mouth and a huge jet of orange "
                            "flame shoots out of his mouth like a dragon, his friends jumping back.",
                 vo="That's all it takes."),
            Shot("cheer", 4, f"His friends burst out laughing and cheer, raising their drinks, as "
                             f"{_SAUCE} grins with smoke curling from his ears."),
            Shot("tagline", 4, "Product hero shot: the red dragon hot sauce bottle on a wooden "
                               "picnic table, small flames flickering behind it.",
                 vo="Dragonbreath. Handle with oven mitts."),
        ],
    ),
    "clank": Board(
        brand="Clank 3000 Robot Vacuum",
        logline="The future cleans itself!",
        style=("Shot on 1950s Technicolor film, full frame, pastel mint and pink kitchen, "
               "film grain and slight flicker, live action."),
        music=("Cheerful 1950s big band jingle, bouncy swing brass, walking upright bass, "
               "playful xylophone, instrumental."),
        bpm=160,
        voice="Ryan",
        voice_style="Excited 1950s radio announcer, fast, theatrical and over the top.",
        shots=[
            Shot("kitchen", 4, f"{_HOUSEWIFE.capitalize()} gasps at a messy kitchen floor covered "
                               "in cereal.",
                 vo="Tired of mess, ladies?"),
            Shot("unbox", 4, f"{_HOUSEWIFE.capitalize()} lifts a shiny round chrome robot vacuum "
                             "with blinking lights out of a box, sparkles and a ding.",
                 vo="Meet the Clank 3000!"),
            Shot("zoom", 4, "The round chrome robot vacuum zooms across a checkered kitchen floor "
                            "eating the cereal, beeping happily.",
                 vo="It hunts crumbs so you don't have to."),
            Shot("cat", 4, "Live action: a real fluffy orange cat runs across the kitchen floor, "
                           "chased by the round chrome robot vacuum."),
            Shot("ride", 4, "The fluffy orange cat rides on top of the round chrome robot vacuum "
                            "like a king, calmly circling the clean kitchen.",
                 vo="Even the cat approves."),
            Shot("tagline", 4, f"{_HOUSEWIFE.capitalize()} smiles at the camera beside the chrome "
                               "robot vacuum.",
                 vo="Clank 3000. The future cleans itself!"),
        ],
    ),
    "orbit": Board(
        brand="Orbit Kibble",
        logline="Food for the curious cat.",
        style=("Cinematic sci-fi TV commercial, clean white space station interior and deep "
               "starfield, cool blue rim light, slow weightless camera."),
        music=("Soaring cinematic orchestral score, gentle strings, French horn melody, sense "
               "of wonder, slow build, instrumental."),
        bpm=80,
        voice="Vivian",
        voice_style="Calm, warm female narrator, a little playful, like a nature documentary.",
        shots=[
            Shot("station", 4, "Exterior: a sleek white space station orbiting the blue planet "
                               "Earth with white clouds and oceans, sunlight glinting off its panels.",
                 vo="Two hundred miles above us,"),
            Shot("float", 4, f"Inside the space station cabin, {_CAT} floats weightlessly in front "
                             "of a round window that shows Earth outside.",
                 vo="one explorer is getting hungry."),
            Shot("kibble", 4, "Close-up inside the cabin: crunchy brown kibble pieces float out of a "
                              "silver pouch and drift slowly through the air in zero gravity."),
            Shot("snack", 4, f"Inside the cabin, {_CAT} swims through the air and snaps up a "
                             "floating kibble piece, crunching happily.",
                 vo="Crunchy, savoury, and weightless."),
            Shot("window", 5, f"Inside the cabin, {_CAT} curls up purring against the round window "
                              "as Earth slowly turns below."),
            Shot("tagline", 4, "Product hero shot: a large silver pouch of cat food filling the "
                               "frame, floating in front of the Earth among the stars.",
                 vo="Orbit. Food for the curious cat."),
        ],
    ),
    "ember-oak": Board(
        brand="Ember & Oak Coffee",
        logline="A grey morning turns golden with the first sip.",
        style=("Cinematic TV commercial, shallow depth of field, warm amber and oak-brown colour "
               "grade, soft morning light, 35mm film look."),
        music=("Warm gentle acoustic piano and soft strings, hopeful morning feel, slowly "
               "brightening, instrumental."),
        bpm=84,
        voice="Ryan",
        voice_style="Warm, calm, intimate male voice, like a friend talking over coffee.",
        shots=[
            Shot("open", 4, "Rain streaks down an apartment window at dawn, the city blue and grey "
                            "beyond it, a quiet hum of traffic.",
                 vo="Some mornings start grey."),
            Shot("grind", 3, "Extreme close-up: dark roasted coffee beans tumble into a burr "
                             "grinder, the crackle and whirr of grinding."),
            Shot("pour", 4, "Close-up: rich espresso streams from a machine into a white ceramic "
                            "cup, steam curling up, a soft hiss.",
                 vo="Slow roasted over oak fire."),
            Shot("sip", 5, "A tired woman with long dark brown hair in a grey sweater at a kitchen "
                           "table lifts the cup and takes a first sip; her eyes open and she "
                           "smiles as warm sunlight breaks through the window behind her."),
            Shot("street", 4, "A woman with long dark brown hair in a grey sweater steps out of a "
                              "brownstone into a bright sunny street holding a travel cup and walks "
                              "toward the camera smiling.",
                 vo="Then everything turns golden."),
            Shot("tagline", 5, "Product hero shot: a kraft-paper coffee bag stands on a wooden table "
                               "beside a steaming cup in golden light.",
                 vo="Ember and Oak. Wake up to something better."),
        ],
    ),
}


def concept(name: str) -> Board:
    """A fresh copy (callers mutate boards)."""
    return Board.from_json(CONCEPTS[name].to_json())


# ─────────────────────────────────────────────────────────────────────────────
# The writer: a master prompt -> a draft board, by an LLM (pipeline.write_board).
# These helpers are Flyte- and torch-free so the studio can validate drafts too.
# ─────────────────────────────────────────────────────────────────────────────

def writer_messages(brief: str, n_shots: int, seconds: int, voices: tuple[str, ...]) -> list[dict]:
    example = concept("kite")
    example.shots = example.shots[:3]
    rules = f"""You are a TV commercial director writing a storyboard for AI generators.
Return ONLY one JSON object, no prose, no markdown fences. Fields:
  brand, logline: a FICTIONAL brand (never a real company) and its one-line idea
  style: a "style bible" appended to every video prompt: look, colour grade, camera, era
  music: a caption for an INSTRUMENTAL music bed: genre, instruments, mood, tempo feel.
         End it with "instrumental".
  bpm: integer tempo for the music
  voice: one of {list(voices)} (Vivian, Serena, Ono_Anna, Sohee are female)
  voice_style: one sentence telling the voice actor how to deliver the lines
  shots: exactly {n_shots} objects {{"title","seconds","prompt","vo"}}
Rules for shots:
  - seconds are 3 to 5 each and add up to about {seconds}
  - prompt describes ONE continuous camera shot: subject, action, setting, camera move,
    and natural sounds. No dialogue, no narration, no on-screen text, no logos.
  - a recurring character gets the SAME full description (age, hair, clothes) in every
    shot they appear in, word for word: the video model has no memory between shots
  - say where things are ("inside the cabin, in front of the window"), and write gags as
    the literal image ("flames shoot out of his open mouth")
  - vo is the voiceover line over that shot, or "" for none. Keep each line under
    2.4 words per second of its shot. About half the shots should have a line.
  - the last shot is a product hero shot and its vo is the brand name plus the tagline
Example of the format (3 shots, for a different brief):
{example.to_json()}"""
    return [{"role": "system", "content": rules},
            {"role": "user", "content": f"Brief: {brief}\nWrite the {n_shots}-shot storyboard JSON now."}]


def board_from_llm(text: str, voices: tuple[str, ...]) -> Board:
    """Parse and sanitise an LLM draft. Raises ValueError if there is no usable JSON."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    # raw_decode stops at the end of the FIRST object: the model sometimes repeats it.
    d, _ = json.JSONDecoder().raw_decode(text[start:])
    shots = []
    for s in d.get("shots") or []:
        if not isinstance(s, dict) or not str(s.get("prompt", "")).strip():
            continue
        try:
            secs = float(s.get("seconds", 4))
        except (TypeError, ValueError):
            secs = 4.0
        shots.append(Shot(title=str(s.get("title") or f"shot{len(shots) + 1}")[:24],
                          seconds=min(max(secs, 2.0), 8.0), prompt=str(s["prompt"]).strip(),
                          vo=str(s.get("vo") or "").strip(), seed=7))
    if not shots:
        raise ValueError("the draft has no usable shots")
    voice = str(d.get("voice") or "Ryan")
    try:
        bpm = int(float(d.get("bpm") or 0))
    except (TypeError, ValueError):
        bpm = 0
    return Board(brand=str(d.get("brand") or "Untitled"), logline=str(d.get("logline") or ""),
                 style=str(d.get("style") or ""), music=str(d.get("music") or ""),
                 shots=shots[:8], bpm=bpm if 40 <= bpm <= 220 else 0,
                 voice=voice if voice in voices else "Ryan",
                 voice_style=str(d.get("voice_style") or Board.voice_style))
