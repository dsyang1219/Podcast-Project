# Coverage agenda of the shows

What the shows talk about, measured on the frozen random chunk sample behind the ideology scoring (152,152 chunks of about 750 characters, 40 per show-quarter round-robin across episodes, 18,798 episodes, 219 shows, 1,087 show-years 2018-2026). Every chunk coded once by gpt-5.4-mini into the Comparative Agendas Project major topics used by the pairwise scale (government operations split into elections 20a, scandals 20b, other 20c) plus six non-policy codes that the discovery step (results/agenda_discovery.md) showed the CAP list needs for podcast talk: general politics without a policy domain (P), media criticism (M), entertainment and religion (E), banter and personal life (B), ads and housekeeping (A), other (X). Codebook: data/output/agenda/codebook.md. Script step4_ideology/agenda.py. These are shares of sampled content with episodes weighted about equally, not shares of minutes.

The ideological passages the pairwise scale is built from are a different sample: text selected for taking a position. Their topic profile (the 'argued' column, from the compare step's CAP codes) is what the shows argue about; the coverage column is what they spend their time on.

## Topic shares, all shows pooled

| code | topic | coverage | argued |
|---|---|---|---|
| 1 | Macroeconomics | 2.1% | 3.7% |
| 2 | Civil rights and liberties | 4.0% | 10.5% |
| 3 | Health | 3.2% | 4.2% |
| 4 | Agriculture | 0.2% | 0.2% |
| 5 | Labor and employment | 0.8% | 1.3% |
| 6 | Education | 1.7% | 1.8% |
| 7 | Environment and climate | 1.3% | 1.5% |
| 8 | Energy | 0.9% | 1.3% |
| 9 | Immigration and refugees | 2.7% | 4.6% |
| 10 | Transportation | 0.4% | 0.4% |
| 12 | Law and crime | 6.2% | 8.9% |
| 13 | Social welfare | 0.7% | 1.8% |
| 14 | Housing and community development | 0.8% | 1.2% |
| 15 | Banking, finance, domestic commerce | 1.8% | 2.5% |
| 16 | Defense and the military | 2.8% | 4.2% |
| 17 | Technology, science, communications | 3.5% | 4.6% |
| 18 | Foreign trade | 0.8% | 1.4% |
| 19 | International affairs | 11.5% | 18.8% |
| 20a | Elections and campaigns | 11.7% | 10.4% |
| 20b | Scandals, investigations, impeachment | 5.1% | 3.6% |
| 20c | Other government operations | 6.0% | 10.0% |
| 21 | Public lands and water | 0.2% | 0.2% |
| 23 | Culture, arts, religion as culture | 6.3% | 3.0% |
| P | General politics (figures, parties, norms) | 7.5% | |
| M | Media criticism | 3.2% | |
| E | Entertainment, sport, religion | 2.8% | |
| B | Banter and personal life | 2.5% | |
| A | Ads and housekeeping | 8.8% | |
| X | Other | 0.4% | |

## Grouped, mean over show-years

| group | share |
|---|---|
| policy | 57.5% |
| elections and scandals | 16.9% |
| politics without policy | 10.8% |
| entertainment and personal | 5.4% |
| ads and housekeeping | 9.5% |

## Left versus right (125 liberal and 69 conservative shows by the direction score's side; show means over years, Welch t)

| code | topic | liberal | conservative | R minus L | se | p |
|---|---|---|---|---|---|---|
| elections and scandals | elections and scandals | 18.7% | 14.5% | -4.2% | 1.5% | 0.007 |
| 19 | International affairs | 13.5% | 11.1% | -2.4% | 1.9% | 0.213 |
| 20a | Elections and campaigns | 13.0% | 10.7% | -2.3% | 1.4% | 0.089 |
| 20c | Other government operations | 6.8% | 4.8% | -2.0% | 0.7% | 0.004 |
| 20b | Scandals, investigations, impeachment | 5.7% | 3.8% | -1.9% | 0.7% | 0.005 |
| P | General politics (figures, parties, norms) | 8.2% | 7.0% | -1.3% | 0.8% | 0.098 |
| 7 | Environment and climate | 1.3% | 0.7% | -0.6% | 0.3% | 0.061 |
| A | Ads and housekeeping | 8.9% | 8.4% | -0.5% | 0.9% | 0.535 |
| ads and housekeeping | ads and housekeeping | 9.3% | 8.9% | -0.4% | 0.9% | 0.602 |
| 14 | Housing and community development | 0.9% | 0.6% | -0.3% | 0.2% | 0.179 |
| 5 | Labor and employment | 0.7% | 0.5% | -0.3% | 0.1% | 0.027 |
| 8 | Energy | 0.9% | 0.7% | -0.2% | 0.4% | 0.647 |
| 18 | Foreign trade | 1.0% | 0.9% | -0.1% | 0.2% | 0.459 |
| 13 | Social welfare | 0.7% | 0.6% | -0.1% | 0.1% | 0.318 |
| 21 | Public lands and water | 0.2% | 0.1% | -0.1% | 0.0% | 0.091 |
| politics without policy | politics without policy | 11.1% | 11.0% | -0.1% | 0.9% | 0.939 |
| 10 | Transportation | 0.4% | 0.4% | -0.0% | 0.1% | 0.753 |
| 16 | Defense and the military | 3.0% | 3.0% | +0.0% | 0.5% | 0.918 |
| X | Other | 0.4% | 0.5% | +0.1% | 0.1% | 0.187 |
| 4 | Agriculture | 0.2% | 0.3% | +0.1% | 0.1% | 0.075 |
| 12 | Law and crime | 5.9% | 6.2% | +0.3% | 1.0% | 0.788 |
| 1 | Macroeconomics | 2.1% | 2.4% | +0.4% | 0.4% | 0.372 |
| 15 | Banking, finance, domestic commerce | 1.6% | 2.0% | +0.4% | 0.4% | 0.351 |
| 2 | Civil rights and liberties | 3.7% | 4.1% | +0.5% | 0.5% | 0.357 |
| E | Entertainment, sport, religion | 2.2% | 2.8% | +0.6% | 0.5% | 0.206 |
| 17 | Technology, science, communications | 2.9% | 3.6% | +0.7% | 0.5% | 0.171 |
| 3 | Health | 2.7% | 3.5% | +0.9% | 0.4% | 0.023 |
| B | Banter and personal life | 2.2% | 3.2% | +0.9% | 0.5% | 0.046 |
| 6 | Education | 1.2% | 2.2% | +1.0% | 0.2% | 0.000 |
| 9 | Immigration and refugees | 2.8% | 3.9% | +1.1% | 0.4% | 0.006 |
| M | Media criticism | 2.9% | 4.0% | +1.2% | 0.4% | 0.008 |
| entertainment and personal | entertainment and personal | 4.4% | 6.0% | +1.6% | 0.8% | 0.050 |
| policy | policy | 56.5% | 59.7% | +3.2% | 1.9% | 0.106 |
| 23 | Culture, arts, religion as culture | 4.3% | 8.2% | +3.9% | 1.4% | 0.007 |

## Agenda and position (1,053 show-years with a pairwise position)

| quantity | Spearman with position | with distance from midpoint |
|---|---|---|
| policy | +0.05 | +0.01 |
| elections and scandals | +0.02 | -0.08 |
| politics without policy | -0.09 | +0.06 |
| General politics (figures, parties, norms) | -0.15 | +0.03 |
| Media criticism | +0.09 | +0.09 |
| entertainment and personal | +0.03 | +0.11 |
| ads and housekeeping | +0.04 | +0.04 |
| hhi | -0.14 | -0.23 |
| hhi_policy | -0.12 | -0.21 |
| Immigration and refugees | +0.20 | +0.18 |
| Civil rights and liberties | -0.03 | +0.12 |
| International affairs | +0.02 | +0.04 |
| Law and crime | +0.08 | +0.00 |
| Macroeconomics | +0.14 | +0.04 |

Liberal-side shows near the midpoint (position above -0.20, 381 show-years) against those at or beyond -0.40 (113 show-years): politics-without-policy share 9.4% vs 13.8%; elections and scandals 19.9% vs 13.1%; policy 57.1% vs 58.5%.


Highest **politics without policy** share, 2024-2026 (shows with at least 60 sampled chunks a year): Rev Left Radio 33%; Countdown with Keith Olbermann 31%; Know Your Enemy 30%; The Remnant with Jonah Goldberg 28%; THE WEEKEND SHOW 26%; I Don't Speak German 26%; The Dishcast with Andrew Sullivan 24%; The Pete Quiñones Show 22%.

Highest **elections and scandals** share, 2024-2026 (shows with at least 60 sampled chunks a year): Nobody Knows Anything 60%; Hacks On Tap 52%; What's The Plan? with Leah Greenberg and Ezra Levin 51%; Politically Georgia 47%; The 11th Hour with Ali Velshi 44%; Perino on Politics 38%; Politix 38%; Runaway Country with Alex Wagner 35%.

Highest **policy** share, 2024-2026 (shows with at least 60 sampled chunks a year): Glenn Diesen - Greater Eurasia Podcast 97%; Antiwar News With Dave DeCamp 94%; The Inside Story Podcast 94%; War on the Rocks 94%; Russian Roulette 90%; The Foreign Affairs Interview 90%; The President’s Inbox 90%; Volts 90%.

Highest **entertainment and personal** share, 2024-2026 (shows with at least 60 sampled chunks a year): No Gods No Mayors 32%; The Arena 21%; I Don't Speak German 21%; The New Yorker Radio Hour 21%; The Michael Berry Show 19%; TRUE ANON TRUTH FEED 16%; Hood Politics with Prop 15%; The Dishcast with Andrew Sullivan 14%.

Highest **ads and housekeeping** share, 2024-2026 (shows with at least 60 sampled chunks a year): Trump's Terms 32%; The Moment with Jorge Ramos and Paola Ramos 25%; The Smerconish Podcast 25%; The Warning with Steve Schmidt 25%; Tangle 23%; The Buck Sexton Show 23%; Hood Politics with Prop 23%; Mission Implausible 22%.

## Figures

- figures/agenda_left_right.png: conservative minus liberal coverage share by topic, 95% CI.
- figures/agenda_vs_position.png: politics-without-policy share against pairwise position.
- figures/agenda_composition.png: grouped composition by side and year.

## Validation status

The gold sheet (data/output/agenda/gold_sheet.csv, 300 simple-random chunks) is not yet coded. Per-code precision and recall, chance-corrected agreement, and the design-based correction of the pooled and by-side shares (`agenda.py dsl`) follow once it is.

