# Crew voice lines

Generated with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0),
22.05 kHz mono 16-bit. `blue/` = ship_0 (voice `am_michael`, US), `red/` = ship_1
(voice `bm_george`, UK). Which line plays when is decided in `viewer/sfx.py`
(`voice_schedule`): one line per side every 3 game seconds at most, most
important event first (sinking > incoming torpedo > fire/damage > hits >
contact > "Torpedo away!" > "Fire!"). "Torpedo in the water!" is said by the
side an enemy torpedo first comes within the 100 px detection range of;
"Vampire, vampire!" when an enemy missile shows up in a side's sight (once per
raid: again only after no enemy missile was in sight), "Splash one!" when its
own interceptor shoots a missile down (every other time "Nice try!").
Torpedo warnings use the eye range (100 px) or the ship's sonar range (cruiser
300 px).

Taunts 嘴炮 (Kira's idea): "Is that all you've got?" when hit with more than
half the HP left (alternating with "We're hit!", priority 3), "Nice try!" when
the own CIWS or interceptor kills an enemy shell / missile (priority 3),
"Just a scratch!" the first time HP drops below 40 % (priority 5), "GG, easy."
instead of "Enemy ship sunk!" when the winner still has more than half its HP.
Phonemes were checked for every word
(US: `vˈæmpˌIəɹ`, UK: `vˈampIə` — nothing dropped; taunts: `ˌɪz ðˈæt ˈɔl juv ɡˈɑt?`,
`nˈIs tɹˈI!`, `ʤˈʌst ɐ skɹˈæʧ!`, `ʤˌiʤˈi, ˈizi.` — "GG" is spoken "gee-gee").

| file | line |
|---|---|
| spotted | Enemy contact! |
| fire | Fire! |
| hit_enemy | Direct hit! |
| hit_taken | We're hit! |
| on_fire | Fire on board! Damage control! |
| engine | Engine damaged! |
| rudder | Rudder stuck! |
| turret | Turret stuck! |
| radar | Radar down! |
| flooding | We're taking on water! |
| critical | Hull critical! |
| enemy_sunk | Enemy ship sunk! |
| abandon | Abandon ship! |
| magazine | Enemy magazine detonated! |
| torpedo_warn | Torpedo in the water! |
| torpedo_away | Torpedo away! |
| missile_away | Missile away! |
| vampire | Vampire, vampire! |
| splash_one | Splash one! |
| taunt_hit | Is that all you've got? |
| nice_try | Nice try! |
| just_scratch | Just a scratch! |
| gg_easy | GG, easy. |

## Fleet mode (wpd: 语音怎么没了)

Fleet replays: only the defending fleet talks, each ship with its own voice and
a call sign first — `blue/` Goz (狗子号, am_michael), `red/` Little Goz (小狗子号,
bm_george), `corgi/` Corgi (柯基号, am_puck), `kibble/` Kibble (狗粮袋子号,
bf_emma), `kitty/` Kitty (猫猫号, af_heart); `callsign.wav` in each ("Goz" is
spelled "Gauze" for the phonemizer: `ɡˈɔz`). New lines: `wave_cleared` "Wave
cleared!", `nuke_warn` "Nuclear launch detected!". `sfx.fleet_voice_schedule`:
ONE line at a time (clip length at the playback speed + 0.4 s), urgent lines
(nuke warning > sinking > wave cleared / magazine > torpedo / vampire) wait up to
8 game s for a free slot, routine "Fire!" at most every 20 game s per ship.
