"""Briefs for ACE Music V1 Flash: a description (caption) plus optional tagged lyrics.

Flash reads exactly two strings (acemusic/lm/contract.py):

    # Caption
    {description}

    # Lyric
    {lyrics}

and writes its own PLAN from them (bpm, key, metre, duration, language, and a
rewritten caption) before any music. Caption plus lyrics may be at most 4,096
characters. Section tags take an arrangement note after a plain hyphen:
`[Chorus - Full Band, Stacked Harmonies]`. That is how the training lyrics were
tagged, so it is the most direct per-section control the model has.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 4096


@dataclass(frozen=True)
class Brief:
    key: str
    title: str
    caption: str
    lyrics: str = ""
    duration: float | None = None   # None: the model's plan picks a length that fits the lyrics
    # Plan overrides. Words in the caption are only suggestions to the plan; these write
    # the value into it directly. The first Bill Harding run asked for a "power ballad"
    # in words and got 136-143 bpm arena rock, which is why they exist.
    bpm: float | None = None
    keyscale: str | None = None        # "B♭ major", "F# minor"
    timesignature: str | None = None   # beats per bar: "3", "4", "6"

    def overrides(self) -> dict:
        return {k: v for k, v in (("bpm", self.bpm), ("keyscale", self.keyscale),
                                  ("timesignature", self.timesignature)) if v is not None}


def normalize_lyrics(text: str) -> str:
    """Make hand-typed lyrics look like the training lyrics.

    Only the tag separator changes: an en or em dash inside a [section tag] becomes the
    plain " - " the examples use. Sung lines are left exactly as written, stretched
    vowels and all ("BIIIIILL", "featurrrrrre"), because the model sings what is written.
    """
    def fix(m: re.Match) -> str:
        return "[" + re.sub(r"\s*[–—]\s*", " - ", m.group(1)) + "]"

    lines = [re.sub(r"\[([^\]]*)\]", fix, ln).strip() for ln in text.strip().splitlines()]
    return "\n".join(lines)


BILL_HARDING_LYRICS = """\
[Verse 1]
Some men dream of fortune,
Some men dream of fame,
Bill Harding dreams of neural nets,
And finishing his game.

He's an AI Solutions Engineer,
A master of his trade,
Solving problems no one knew they had,
With problems AI made.

[Pre-Chorus]
The sun goes down, the workday ends,
But Bill is just beginning,
He's got a thousand lines of code,
And a servo motor spinning!

[Chorus – powerful soaring vocals]
BIIIIILL HARDING!
Building the future tonight!
Teaching machines to think like a man,
Teaching an arm to grab things right!

BIIIIILL HARDING!
With a fire that never dies!
An engineer by day, a game dev by night,
With a robot arm slowly coming to life!

[Verse 2]
He said he'd make a little game,
Something simple, something small,
Now he's building custom physics,
And hasn't slept at all.

Just one more feature, one more fix,
One more enemy to fight,
He swears that it's almost finished,
Since 2019.

[Pre-Chorus]
Why would you ever buy a thing,
When you can build your own?
For seven times the retail price,
And six long months alone!

[Chorus]
BIIIIILL HARDING!
Building the future tonight!
Teaching machines to think like a man,
Teaching an arm to grab things right!

BIIIIILL HARDING!
With a fire that never dies!
An engineer by day, a game dev by night,
With a robot arm slowly coming to life!

[Bridge – emotional piano and soft vocals]
All he ever wanted...
Was a robot that could pour a beer.
But the inverse kinematics...
Have consumed another year.

And when they ask him why he does it,
Why he spends his nights this way,
He gazes at the broken servo...
And quietly says...

"It's actually pretty cool."

[Incredible 30-second guitar solo]

[Final Chorus – massive key change]
BIIIIILL HARDING!
Lord of the unfinished things!
Master of artificial intelligence,
And whatever tomorrow brings!

BIIIIILL HARDING!
Let the heavens hear your name!
May your models converge,
May your robot emerge,
And someday may you publish that game!

[Outro – choir and fading electric guitar]
Three great passions...
One mortal man...
Two human arms...
And another one he built by hand.

Bill Harding...

Bill Harding...

It's not a bug, it's a featurrrrrre!
"""

BRIEFS: dict[str, Brief] = {
    b.key: b
    for b in [
        Brief(
            key="bill-harding",
            title="Bill Harding (an '80s power ballad)",
            caption="Epic '80s power rock ballad, soaring vocals, unnecessarily emotional guitar solos",
            lyrics=BILL_HARDING_LYRICS,
        ),
        # A short instrumental: the cheapest end-to-end check that all three workers
        # come up, about a minute of GPU once they are warm.
        Brief(
            key="smoke",
            title="Smoke test (30s instrumental)",
            caption="Upbeat synthwave instrumental, analog bass, gated reverb drums",
            duration=30,
        ),
    ]
}


def get_brief(key: str) -> Brief:
    if key not in BRIEFS:
        raise KeyError(f"unknown brief {key!r}; known: {', '.join(BRIEFS)}")
    b = BRIEFS[key]
    lyrics = normalize_lyrics(b.lyrics)
    if len(b.caption) + len(lyrics) > MAX_CHARS:
        raise ValueError(f"{key}: caption + lyrics is {len(b.caption) + len(lyrics)} chars, limit {MAX_CHARS}")
    from dataclasses import replace
    return replace(b, lyrics=lyrics)


# ── The genre tour ───────────────────────────────────────────────────────────────
#
# One brief per world, each with lyrics written for it, so every song is judged as
# itself rather than as a timbre swap of one shared lyric (that experiment lives in
# the ACE-Step demo's genre-swap). Durations are set so the whole tour renders in about
# 20 minutes on warm workers; delete `duration` on any of them to let the plan choose.
# Mostly about life on the Spark, because a lyric you already know is the fastest
# intelligibility test there is.

GENRES: list[Brief] = [
    Brief(
        key="bill-harding-ballad",
        title="Bill Harding, slowed to a real ballad (68 bpm pinned)",
        caption=("Epic '80s power rock ballad, slow and sweeping, soaring male vocals, "
                 "piano and clean guitar verses, huge drums on the chorus, "
                 "unnecessarily emotional guitar solos"),
        lyrics=BILL_HARDING_LYRICS,
        bpm=68,
        keyscale="D♭ major",
    ),
    Brief(
        key="country-gpu",
        title="Honky-tonk: My GPU Done Left Me",
        caption=("Classic barroom honky-tonk country, shuffling drums, walking upright bass, "
                 "crying pedal steel, fiddle answering the vocal, twangy male baritone, "
                 "tight harmonies on the hook"),
        duration=150,
        lyrics="""\
[Intro – Fiddle and Pedal Steel]

[Verse 1 – Male Baritone, Shuffle Groove]
Woke up this mornin', the fans were runnin' slow,
My tensors were empty and my loss had nowhere to go,
She used to hold my weights, every single bit,
Now she's throwin' out of memory and I can't handle it.

[Chorus – Full Band, Stacked Harmonies]
My GPU done left me for a bigger batch size,
Took my CUDA cores and a little piece of my pride,
I'm sittin' at the terminal, the cursor blinkin' blue,
Lord, I'd swap my truck tonight for ninety-six gigs of you.

[Pedal Steel Solo]

[Verse 2 – Fiddle Fills]
I bought her a heatsink, I bought her a brand-new fan,
I pinned all her versions just as careful as I can,
But a pod down in the cluster came and stole her heart away,
Now she's runnin' someone else's job and I just sit and pay.

[Chorus – Full Band, Stacked Harmonies]
My GPU done left me for a bigger batch size,
Took my CUDA cores and a little piece of my pride,
I'm sittin' at the terminal, the cursor blinkin' blue,
Lord, I'd swap my truck tonight for ninety-six gigs of you.

[Outro – Slow Down, Steel Guitar Tail]
Ninety-six gigs of you.
""",
    ),
    Brief(
        key="boombap-leak",
        title="Boom-bap: Memory Leak",
        caption=("'90s East Coast boom-bap hip hop, dusty sampled jazz piano loop, hard swung drums, "
                 "vinyl crackle, upright bass, confident male rapper with tight rhythmic flow, "
                 "turntable scratches on the hook"),
        duration=130,
        bpm=90,
        lyrics="""\
[Intro – Vinyl Crackle, Piano Loop]
Yeah... check it.

[Verse 1 – Male Rap, Tight Flow]
It started real quiet, just a couple of gigs,
A storage daemon chillin', mindin' its biz,
Then forty in the heap and it never gave it back,
Like a homie with your lighter and your last snack pack.
I checked the dashboard, said the box was fine,
But the free column lied to me every single time,
Page cache sittin' heavy like it owned the place,
CUDA tried to wake up, got memory in its face.

[Hook – Scratches, Group Vocals]
Memory leak! (leak!) slowly creepin' in the night,
Memory leak! (leak!) everything was runnin' right,
Restart the pod, watch the numbers drop,
Memory leak, and it don't ever stop.

[Verse 2 – Male Rap, Double-Time]
Rollout restart, now the heap is clean,
Smoothest thirty seconds that I've ever seen,
Data on the volume so I'm safe and sound,
But I know in a week it'll be comin' back around.

[Hook – Scratches, Group Vocals]
Memory leak! (leak!) slowly creepin' in the night,
Memory leak! (leak!) everything was runnin' right,
Restart the pod, watch the numbers drop,
Memory leak, and it don't ever stop.

[Outro – Piano Loop Fades]
""",
    ),
    Brief(
        key="gospel-converge",
        title="Gospel: Let It Converge",
        caption=("Joyful Black gospel, Hammond B3 organ, driving piano, hand claps, "
                 "powerful female lead vocal with melismatic runs, full call-and-response choir, "
                 "builds to an ecstatic modulation"),
        duration=160,
        lyrics="""\
[Intro – Hammond Organ Swell]

[Verse 1 – Female Lead, Piano Only]
I've been training through the night,
Watching numbers in the dark,
Every epoch I would pray,
Lord, just let me see a spark.

[Pre-Chorus – Choir Hums, Drums Enter]
And the loss was climbing higher,
And my learning rate was wrong,
But I lowered it by ten,
And I found the strength to carry on.

[Chorus – Full Choir, Call and Response]
Let it converge! (let it converge!)
Let the gradient come down! (come down!)
Let it converge! (let it converge!)
Every minimum be found!
I won't overfit, no, no,
I will generalize, oh yes,
Let it converge, let it converge,
And the validation set be blessed!

[Bridge – Hand Claps, Choir Answering]
Can I get a lower loss? (lower loss!)
Can I get a stable run? (stable run!)
Can I get a checkpoint saved? (checkpoint saved!)
Before the morning sun!

[Final Chorus – Key Change Up, Ecstatic]
Let it converge! (let it converge!)
Let the gradient come down! (come down!)
Let it converge! (let it converge!)
Every minimum be found!
Let it converge, let it converge,
And the validation set be blessed!
""",
    ),
    Brief(
        key="synthpop-latency",
        title="Synth-pop: Low Latency Love",
        caption=("Glossy 1980s synth-pop, bright analog synth arpeggios, gated reverb snare, "
                 "slap bass, breathy female lead vocal, dreamy backing vocals, "
                 "nostalgic and danceable, big sing-along chorus"),
        duration=140,
        lyrics="""\
[Intro – Arpeggiated Synths, Gated Drums]

[Verse 1 – Breathy Female Vocal]
Every time you call my name,
It takes a while to reach me,
Packets lost in the rain,
Your voice is breaking up on me.

[Pre-Chorus – Synth Pads Rise]
So plug me in, plug me in,
Leave the Wi-Fi far behind,

[Chorus – Full Synths, Backing Vocals]
Low latency love,
No more waiting on the line,
Low latency love,
Your heart is beating in real time,
Ooh, ooh, low latency love,
Wire me straight into your mind.

[Verse 2 – Slap Bass Groove]
Thirty milliseconds felt like years,
Every frame a little late,
Now you ping and I appear,
No more buffering, no more wait.

[Chorus – Full Synths, Backing Vocals]
Low latency love,
No more waiting on the line,
Low latency love,
Your heart is beating in real time,
Ooh, ooh, low latency love,
Wire me straight into your mind.

[Outro – Arpeggios Fade]
Real time, real time...
""",
    ),
    Brief(
        key="shanty-weights",
        title="Sea shanty: Haul the Weights",
        caption=("Rousing traditional sea shanty, a cappella group of rough male voices, "
                 "stomping feet and wooden thumps on the beat, concertina joins later, "
                 "call-and-response, sung in a tavern"),
        duration=120,
        lyrics="""\
[Verse 1 – Solo Male Voice]
Oh the model's on the Hub, me boys, two hundred gig or more,
(Haul away, haul the weights!)
We'll pull it down by morning light and stack it on the floor,
(Haul away, haul the weights!)

[Chorus – Full Crew, Stomping]
So haul, boys, haul, and let the bytes come in,
The download's at ninety-one and the disk is wearing thin,
Haul, boys, haul, till the shards are all aboard,
And we'll run it on the Spark tonight and praise the mighty Lord!

[Verse 2 – Solo Male Voice, Concertina Enters]
The connection stalled at midnight and the captain he did swear,
(Haul away, haul the weights!)
We killed it and we started it, the progress still was there,
(Haul away, haul the weights!)

[Chorus – Full Crew, Stomping]
So haul, boys, haul, and let the bytes come in,
The download's at ninety-one and the disk is wearing thin,
Haul, boys, haul, till the shards are all aboard,
And we'll run it on the Spark tonight and praise the mighty Lord!
""",
    ),
    Brief(
        key="punk-mymachine",
        title="Punk: Works On My Machine",
        caption=("Fast snotty '77-style punk rock, buzzsaw distorted guitars, pounding drums, "
                 "shouted gang vocals, sneering male lead, raw garage production, "
                 "under two minutes of pure energy"),
        duration=95,
        bpm=180,
        lyrics="""\
[Intro – Count-In, Full Band]
One, two, three, four!

[Verse 1 – Sneering Male Vocal]
Pushed it on a Friday, didn't run the test,
Shipped it to production, now it's all a mess,
Pager's screamin' at me, two a.m. again,
I don't need your logs, man, I already know the end.

[Chorus – Gang Vocals]
It works on my machine! (my machine!)
It works on my machine! (my machine!)
I don't care about your cluster,
Your container or your scene,
It works on my machine!

[Verse 2 – Faster]
Pinned it in the lockfile, pinned it in the code,
Something in the image went and changed the whole road,
Version drift is creepin', floating like a ghost,
Greater-than-or-equal is the thing I hate the most.

[Chorus – Gang Vocals]
It works on my machine! (my machine!)
It works on my machine! (my machine!)
I don't care about your cluster,
Your container or your scene,
It works on my machine!

[Outro – Feedback, Crash]
""",
    ),
    Brief(
        key="cumbia-spanish",
        title="Cumbia (Spanish): La Máquina Que Baila",
        caption=("Colombian cumbia, accordion lead, güira and congas, steady cumbia bass, "
                 "warm male vocal in Spanish, festive call-and-response, "
                 "dance hall party atmosphere"),
        duration=140,
        lyrics="""\
[Intro – Accordion Riff]

[Verse 1 – Male Vocal in Spanish]
En el laboratorio hay una máquina,
Que de noche se pone a soñar,
Aprendió con millones de ejemplos,
Y ahora sólo quiere bailar.

[Chorus – Call and Response]
Baila, baila, la máquina baila, (¡baila!)
Con sus redes neuronales al compás,
Baila, baila, la máquina baila, (¡baila!)
Y la cumbia no la deja descansar.

[Accordion Solo]

[Verse 2 – Male Vocal in Spanish]
Le enseñaron a caminar despacio,
Con sus pasos de robot sin pensar,
Pero el ritmo le llegó al corazón,
Y ya nadie la puede parar.

[Chorus – Call and Response]
Baila, baila, la máquina baila, (¡baila!)
Con sus redes neuronales al compás,
Baila, baila, la máquina baila, (¡baila!)
Y la cumbia no la deja descansar.

[Outro – Accordion and Güira Fade]
¡Wepa!
""",
    ),
    Brief(
        key="jazz-instrumental",
        title="Jazz trio (instrumental): Late Night Checkpoint",
        caption=("Instrumental late-night jazz piano trio, brushed drums, walking upright bass, "
                 "lyrical piano melody with bluesy improvisation, warm intimate club recording, "
                 "swing feel"),
        duration=120,
        lyrics="""\
[Intro – Solo Piano Rubato]

[Head – Trio Swing, Brushes]

[Piano Solo – Bluesy Improvisation]

[Bass Solo – Walking Upright Bass]

[Head Out – Trio, Gentle Ending]
""",
    ),
]

BRIEFS.update({b.key: b for b in GENRES})
GENRE_SUITE = [b.key for b in GENRES]
