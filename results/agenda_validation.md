# Agenda codes: validation and corrected shares

Gold sample: 300 simple-random chunks from the frozen 152,152-chunk sample, hand-coded blind (gold_primary), then adjudicated (gold_final): on the 104 segments where the blind code differed from the model majority the coder saw the three model codes and kept or changed her call. Production labels are gpt-5.4-mini; gpt-5.4 and gpt-5.5 coded the same 300 segments with the same prompt.

## Agreement with the coder

| model | gold | exact | kappa (28 codes) | kappa (5 groups) | kappa (policy vs non) |
|---|---|---|---|---|---|
| gpt-5.4-mini (production) | blind | 54.3% | 0.51 | 0.53 | 0.50 |
| gpt-5.4-mini (production) | adjudicated | 77.3% | 0.76 | 0.75 | 0.71 |
| gpt-5.4 | blind | 57.7% | 0.54 | 0.59 | 0.59 |
| gpt-5.4 | adjudicated | 85.3% | 0.84 | 0.86 | 0.83 |
| gpt-5.5 | blind | 52.7% | 0.49 | 0.53 | 0.52 |
| gpt-5.5 | adjudicated | 85.3% | 0.84 | 0.86 | 0.82 |

Between models (fine kappa): gpt-5.4-mini (production) vs gpt-5.4 0.75; gpt-5.4-mini (production) vs gpt-5.5 0.68; gpt-5.4 vs gpt-5.5 0.78.

Blind vs adjudicated coder: exact 65.3%, kappa 0.63; group kappa 0.66.

Of the 104 changed codes, 76% moved to the production model's code and 100% to a code one of the three models gave; the rest are fresh codes.

## Per code, adjudicated gold, production model

| code | topic | gold n | precision | recall | naive share | DSL share | se |
|---|---|---|---|---|---|---|---|
| 1 | Macroeconomics | 4 | 0.75 | 0.75 | 2.1% | 2.1% | 0.5% |
| 2 | Civil rights and liberties | 9 | 0.83 | 0.56 | 4.0% | 5.0% | 0.7% |
| 3 | Health | 13 | 0.87 | 1.00 | 3.2% | 2.6% | 0.5% |
| 4 | Agriculture | 1 | 1.00 | 1.00 | 0.2% | 0.2% | 0.0% |
| 5 | Labor and employment | 1 | 0.00 | 0.00 | 0.8% | 0.8% | 0.5% |
| 6 | Education | 6 | 0.80 | 0.67 | 1.7% | 2.0% | 0.6% |
| 7 | Environment and climate | 6 | 1.00 | 0.67 | 1.3% | 2.0% | 0.5% |
| 8 | Energy | 1 | 1.00 | 1.00 | 0.9% | 0.9% | 0.0% |
| 9 | Immigration and refugees | 8 | 1.00 | 0.88 | 2.7% | 3.1% | 0.3% |
| 10 | Transportation | 2 | 1.00 | 1.00 | 0.4% | 0.4% | 0.0% |
| 12 | Law and crime | 12 | 0.69 | 0.75 | 6.2% | 5.8% | 0.9% |
| 13 | Social welfare | 4 | 0.80 | 1.00 | 0.7% | 0.3% | 0.3% |
| 14 | Housing and community development | 2 | 0.50 | 0.50 | 0.8% | 0.8% | 0.5% |
| 15 | Banking, finance, domestic commerce | 8 | 0.64 | 0.88 | 1.8% | 0.8% | 0.7% |
| 16 | Defense and the military | 7 | 1.00 | 0.86 | 2.8% | 3.1% | 0.3% |
| 17 | Technology, science, communications | 8 | 0.78 | 0.88 | 3.5% | 3.1% | 0.6% |
| 18 | Foreign trade | 3 | 0.75 | 1.00 | 0.8% | 0.5% | 0.3% |
| 19 | International affairs | 33 | 0.86 | 0.94 | 11.5% | 10.5% | 0.9% |
| 20a | Elections and campaigns | 26 | 0.65 | 0.85 | 11.7% | 9.0% | 1.3% |
| 20b | Scandals, investigations, impeachment | 23 | 0.79 | 0.65 | 5.1% | 6.4% | 1.2% |
| 20c | Other government operations | 10 | 0.73 | 0.80 | 6.0% | 5.7% | 0.7% |
| 21 | Public lands and water | 0 | 0.00 | 0.00 | 0.2% | -0.2% | 0.3% |
| 23 | Culture, arts, religion as culture | 6 | 0.55 | 1.00 | 6.3% | 4.6% | 0.7% |
| P | General politics (figures, parties, norms) | 36 | 0.73 | 0.67 | 7.5% | 8.5% | 1.5% |
| M | Media criticism | 7 | 0.71 | 0.71 | 3.2% | 3.2% | 0.7% |
| E | Entertainment, sport, religion | 16 | 0.93 | 0.81 | 2.8% | 3.4% | 0.7% |
| B | Banter and personal life | 14 | 0.75 | 0.43 | 2.5% | 4.5% | 1.1% |
| A | Ads and housekeeping | 34 | 0.86 | 0.74 | 8.8% | 10.5% | 1.2% |
| X | Other | 0 | 0.00 | 0.00 | 0.4% | 0.0% | 0.3% |

## Per group, adjudicated gold, production model

| group | gold n | precision | recall | naive share | DSL share | se | blind-gold DSL share |
|---|---|---|---|---|---|---|---|
| policy | 144 | 0.86 | 0.92 | 58.0% | 54.4% | 1.9% | 47.0% |
| elections and scandals | 49 | 0.75 | 0.82 | 16.8% | 15.4% | 1.6% | 11.1% |
| politics without policy | 43 | 0.72 | 0.67 | 10.7% | 11.7% | 1.7% | 16.7% |
| entertainment and personal | 30 | 0.91 | 0.67 | 5.3% | 8.0% | 1.1% | 11.3% |
| ads and housekeeping | 34 | 0.87 | 0.76 | 9.2% | 10.5% | 1.2% | 13.9% |
