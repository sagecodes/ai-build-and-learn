"""Scenes for the LTX-2.5 showcase.

Two suites, each testing one thing LTX-2.5 claims:

  duration : same settings, num_frames LEFT UNSET. The duration head reads the
             caption and picks a clip length. Prompts run from an instant (a balloon
             pops) to a slow process (a candle burning down), so if the head works
             the bar chart in the report should climb roughly in prompt order.
  audio    : fixed 5s clips whose sound is the point: speech, a beat, a foley hit,
             ambience. Audio and video come out of ONE joint denoise, so the test
             is sync (does the hit land on the frame where the hand strikes).
"""

from __future__ import annotations

DURATION = [
    ("pop", "Close-up: a red balloon is pricked by a pin and pops instantly, "
            "shreds of rubber flying outward. A sharp bang."),
    ("slam", "A wooden front door slams shut in a hallway, the frame shudders, "
             "a picture on the wall rattles once."),
    ("pour", "A barista pours steamed milk into a cup of espresso, drawing a leaf pattern "
             "in the foam, soft cafe chatter in the background."),
    ("walk", "A woman in a yellow raincoat walks the full length of a rainy city street "
             "at night, neon signs reflecting in puddles, rain pattering on her hood."),
    ("sunset", "A long, unhurried shot of the sun sinking below the ocean horizon, "
               "the sky turning from orange to deep purple, gentle waves lapping the shore."),
]

AUDIO = [
    ("speech", "A news anchor in a studio looks into the camera and says clearly: "
               "\"Good evening. Tonight, the robots learned to dance.\" Studio lighting."),
    ("drums", "A drummer on a dim stage plays a steady rock beat on a drum kit, "
              "sticks hitting the snare and hi-hat in time, spotlight from above."),
    ("glass", "Slow motion: a wine glass falls off a marble counter and shatters on a "
              "tiled kitchen floor, glass shards scattering, a crisp shattering sound."),
    ("forest", "A misty forest at dawn, birds singing, a stream trickling over rocks, "
               "sunbeams slanting through the trees, the camera drifting slowly forward."),
]

SUITES = {"duration": DURATION, "audio": AUDIO}
