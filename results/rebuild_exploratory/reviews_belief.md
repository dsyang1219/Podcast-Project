# Belief and behaviour language in Apple reviews against the rebuilt exposures

10,014 coded reviews (local Qwen3-32B, codebook step7_audience/7_reviews/prompts/belief.md), 116 shows with >= 20 coded reviews. Outcome = percentage of a show's reviews in the category; slope in percentage points per SD of exposure; WLS by sqrt(n), HC1; controls side, solo host, log episodes per week, and one-sidedness in the second specification. BH q within exposure x specification over the seven categories; **bold** = q < .10. Exploratory.

Share of all coded reviews in each category: show changed my mind / opened my eyes 2.6%, I learned / understand better 17.2%, tells the truth others hide / trust it over the media 10.2%, did something because of the show 4.7%, the host speaks to me / people like me 0.8%, agrees with the show's politics 16.7%, disagrees with the show's politics 19.8%.

## Address alone

| category | mean % | frozen all-speech (paper) | all speech, full corpus | host only | listener-directed |
|---|---|---|---|---|---|
| show changed my mind / opened my eyes | 2.6 | **+0.83 (0.001)** | **+0.81 (0.002)** | +0.60 (0.053) | **+1.22 (0.000)** |
| I learned / understand better | 17.6 | **-3.10 (0.003)** | **-3.27 (0.001)** | -2.04 (0.219) | -0.30 (0.854) |
| tells the truth others hide / trust it over the media | 10.4 | +0.65 (0.571) | +0.62 (0.578) | +0.67 (0.547) | **+2.37 (0.048)** |
| did something because of the show | 4.7 | +0.21 (0.542) | +0.19 (0.588) | -0.25 (0.515) | +0.47 (0.272) |
| the host speaks to me / people like me | 0.6 | **+0.49 (0.000)** | **+0.48 (0.001)** | +0.13 (0.357) | **+0.29 (0.036)** |
| agrees with the show's politics | 16.8 | **+2.14 (0.033)** | **+2.09 (0.041)** | +0.64 (0.568) | **+3.50 (0.003)** |
| disagrees with the show's politics | 19.8 | -1.92 (0.149) | -1.93 (0.148) | -0.64 (0.575) | -1.63 (0.183) |
| mean star rating (1-5) | 4.0 | +0.08 (0.215) | +0.08 (0.228) | +0.01 (0.867) | +0.13 (0.098) |

## Address net of one-sidedness

| category | mean % | frozen all-speech (paper) | all speech, full corpus | host only | listener-directed |
|---|---|---|---|---|---|
| show changed my mind / opened my eyes | 2.6 | +0.45 (0.191) | +0.42 (0.229) | +0.43 (0.227) | **+1.01 (0.001)** |
| I learned / understand better | 17.6 | **-3.56 (0.001)** | **-3.80 (0.000)** | -1.74 (0.315) | +0.51 (0.777) |
| tells the truth others hide / trust it over the media | 10.4 | -1.20 (0.278) | -1.28 (0.225) | -0.17 (0.874) | +0.91 (0.463) |
| did something because of the show | 4.7 | -0.63 (0.256) | -0.68 (0.246) | -0.63 (0.207) | -0.25 (0.490) |
| the host speaks to me / people like me | 0.6 | **+0.40 (0.010)** | **+0.39 (0.015)** | +0.07 (0.622) | +0.21 (0.168) |
| agrees with the show's politics | 16.8 | -0.67 (0.515) | -0.80 (0.450) | -0.71 (0.541) | +1.12 (0.355) |
| disagrees with the show's politics | 19.8 | -0.13 (0.913) | -0.11 (0.929) | -0.13 (0.906) | -0.76 (0.551) |
| mean star rating (1-5) | 4.0 | -0.01 (0.819) | -0.02 (0.756) | -0.01 (0.806) | +0.10 (0.224) |

## One-sidedness alongside (net of address), host-only exposure

| category | one-sidedness pts per SD (p) |
|---|---|
| show changed my mind / opened my eyes | +0.82 (0.087) |
| I learned / understand better | -1.43 (0.264) |
| tells the truth others hide / trust it over the media | +4.01 (0.000) |
| did something because of the show | +1.81 (0.047) |
| the host speaks to me / people like me | +0.27 (0.063) |
| agrees with the show's politics | +6.46 (0.000) |
| disagrees with the show's politics | -2.41 (0.054) |
| mean star rating | +0.11 (0.052) |
