# Topic coding head to head: two codebooks, five prompting methods, two models

300 simple-random gold chunks, hand-coded blind (gold_primary) and adjudicated (gold_final). Our codebook: CAP + six podcast codes, prompt v2. Penn codebook: the Media Bias Detector's 36 topics with its published topic prompt, 'news article' replaced by 'podcast transcript segment'. Penn labels are scored through a crosswalk at a common five-group level (policy; elections; government and politicians; culture and entertainment; no home). Exemplars: one confirmed gold chunk per code from the other folds (5-fold); pools in data/output/agenda/factorial_pools.json.

## Agreement with the coder

| model | codebook | method | n | fine kappa blind | fine kappa adj | common kappa blind | common kappa adj | common exact | NONE rate |
|---|---|---|---|---|---|---|---|---|---|
| gpt-5.4-mini | ours | v1 production | 300 | 0.51 | 0.76 | 0.56 | 0.77 | 67% | 0% |
| gpt-5.4-mini | ours | zero | 300 | 0.51 | 0.69 | 0.55 | 0.71 | 66% | 0% |
| gpt-5.4-mini | ours | zero_none | 300 | 0.52 | 0.67 | 0.58 | 0.69 | 68% | 0% |
| gpt-5.4-mini | ours | context | 300 | 0.53 | 0.70 | 0.57 | 0.73 | 67% | 0% |
| gpt-5.4-mini | ours | exemplar | 300 | 0.47 | 0.65 | 0.53 | 0.69 | 65% | 0% |
| gpt-5.4-mini | ours | relative | 300 | 0.24 | 0.29 | 0.30 | 0.35 | 47% | 0% |
| gpt-5.4-mini | penn | zero | 300 | - | - | 0.44 | 0.48 | 59% | 0% |
| gpt-5.4-mini | penn | zero_none | 300 | - | - | 0.44 | 0.51 | 58% | 3% |
| gpt-5.4-mini | penn | context | 300 | - | - | 0.38 | 0.45 | 54% | 0% |
| gpt-5.4-mini | penn | exemplar | 300 | - | - | 0.46 | 0.47 | 60% | 0% |
| gpt-5.4-mini | penn | relative | 300 | - | - | 0.41 | 0.44 | 56% | 0% |
| gpt-5.4 | ours | zero | 300 | 0.54 | 0.74 | 0.58 | 0.78 | 68% | 0% |
| gpt-5.4 | ours | zero_none | 300 | 0.54 | 0.75 | 0.59 | 0.79 | 69% | 0% |
| gpt-5.4 | ours | context | 300 | 0.53 | 0.72 | 0.59 | 0.77 | 69% | 0% |
| gpt-5.4 | ours | exemplar | 300 | 0.55 | 0.74 | 0.61 | 0.80 | 71% | 0% |
| gpt-5.4 | ours | relative | 300 | 0.27 | 0.34 | 0.36 | 0.44 | 51% | 0% |
| gpt-5.4 | penn | zero | 300 | - | - | 0.44 | 0.52 | 58% | 0% |
| gpt-5.4 | penn | zero_none | 300 | - | - | 0.42 | 0.50 | 57% | 3% |
| gpt-5.4 | penn | context | 300 | - | - | 0.40 | 0.47 | 55% | 0% |
| gpt-5.4 | penn | exemplar | 300 | - | - | 0.41 | 0.51 | 56% | 0% |
| gpt-5.4 | penn | relative | 300 | - | - | 0.44 | 0.52 | 59% | 0% |

## Expected versus realized: common-level shares, blind gold against each zero-shot codebook

| group | gold | ours gpt-5.4-mini | penn gpt-5.4-mini | ours gpt-5.4 | penn gpt-5.4 |
|---|---|---|---|---|---|
| policy | 32% | 38% | 42% | 34% | 42% |
| elections | 7% | 10% | 7% | 8% | 9% |
| government and politicians | 27% | 27% | 28% | 28% | 27% |
| culture and entertainment | 18% | 8% | 23% | 11% | 21% |
| no home | 16% | 16% | 1% | 19% | 1% |

## Where the coder's content lands, zero-shot, gpt-5.4-mini

| codebook | gold group | n | kept in group | top destinations |
|---|---|---|---|---|
| ours | policy | 96 | 79% | 19 24%, 3 12%, 12 6%, 20b 6% |
| ours | elections | 20 | 65% | 20a 65%, 20b 15%, P 5%, A 5% |
| ours | government and politicians | 82 | 63% | P 35%, 20b 16%, 20a 15%, 20c 12% |
| ours | culture and entertainment | 53 | 43% | E 21%, P 17%, B 15%, 23 8% |
| ours | no home | 49 | 67% | A 55%, M 12%, 15 8%, P 6% |
| penn | policy | 96 | 76% | War and International Conflict 16%, Foreign Policy 11%, Economy 7%, Immigration 7% |
| penn | elections | 20 | 55% | Elections 55%, Politician 15%, Democracy 5%, Education 5% |
| penn | government and politicians | 82 | 66% | Trump Administration 28%, Democracy 16%, Politician 13%, Biden Administration 9% |
| penn | culture and entertainment | 53 | 72% | Culture and Lifestyle - Other 23%, Arts and Entertainment 19%, Religion 17%, Health and Wellness 8% |
| penn | no home | 49 | 0% | Culture and Lifestyle - Other 16%, Business 16%, Trump Administration 12%, Arts and Entertainment 10% |

Fine level, Penn zero-shot destinations of our non-issue codes:

| gold code | n | Penn destinations |
|---|---|---|
| A Ads and housekeeping | 36 | Culture and Lifestyle - Other 17%, Business 17%, Health and Wellness 14%, Arts and Entertainment 11% |
| B Banter and personal life | 22 | Culture and Lifestyle - Other 36%, Politician 9%, Health and Wellness 9%, Technology 9% |
| M Media criticism | 5 | Trump Administration 60%, Technology 20%, War and International Conflict 20% |
| P General politics (figures, parties, norms) | 53 | Trump Administration 26%, Democracy 23%, Politician 11%, Elections 8% |
| 20b Scandals, investigations, impeachment | 16 | Trump Administration 44%, Politician 19%, Elections 6%, Environment 6% |
| 20c Other government operations | 13 | Biden Administration 23%, Economy 15%, Politician 15%, War and International Conflict 15% |
| 23 Culture, arts, religion as culture | 13 | Culture and Lifestyle - Other 23%, Religion 15%, Health and Wellness 15%, Trump Administration 15% |
| E Entertainment, sport, religion | 18 | Arts and Entertainment 50%, Religion 39%, Culture and Lifestyle - Other 6%, Sports - Other 6% |
| X Other | 8 | Culture and Lifestyle - Other 25%, Business 25%, Healthcare 12%, Education 12% |

## Penn zero-shot topic distribution on podcast chunks

| Penn topic | category | share |
|---|---|---|
| Trump Administration | Politics | 12.7% |
| Culture and Lifestyle - Other | Culture and Lifestyle | 7.0% |
| War and International Conflict | Politics | 7.0% |
| Elections | Politics | 6.7% |
| Politician | Politics | 6.7% |
| Arts and Entertainment | Culture and Lifestyle | 6.0% |
| Democracy | Politics | 5.3% |
| Foreign Policy | Politics | 4.7% |
| Business | Business and Economy | 4.7% |
| Health and Wellness | Culture and Lifestyle | 4.7% |
| Economy | Business and Economy | 4.0% |
| Biden Administration | Politics | 3.7% |
| Crime | Politics | 3.3% |
| Technology | Science and Technology | 3.3% |
| Religion | Culture and Lifestyle | 3.3% |
| Immigration | Politics | 3.3% |
| Environment | Politics | 2.7% |
| Education | Politics | 2.7% |
| Healthcare | Politics | 2.3% |
| Guns | Politics | 1.0% |
| Taxes | Politics | 1.0% |
| Reproductive Rights | Politics | 1.0% |
| LGBTQ | Politics | 0.7% |
| Celebrity | Culture and Lifestyle | 0.7% |
| Sports - Other | Sports | 0.7% |
| Sports - Football | Sports | 0.3% |
| Disasters | Disaster and Incidents | 0.3% |
| Incidents | Disaster and Incidents | 0.3% |

## Figure

figures/agenda_factorial.png: left, common-level kappa against the blind gold by prompting method, both codebooks and models; right, expected (gold) against realized shares at the common level for each zero-shot codebook (gpt-5.4).
