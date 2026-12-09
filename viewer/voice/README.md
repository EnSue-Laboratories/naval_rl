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
own interceptor shoots a missile down. Phonemes were checked for every word
(US: `vˈæmpˌIəɹ`, UK: `vˈampIə` — nothing dropped).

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
