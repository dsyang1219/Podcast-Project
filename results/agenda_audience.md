# Coverage agenda and the audience

Pooled maximal Kettering match, 1200 listeners in 63 shows (Y1 + Y2), same frame, controls and inference as the education probes (party dummies, attention, age, share of named shows leaning right, year; cluster = show; CR2 p with Satterthwaite df, wild cluster bootstrap p). Exposure = mean over named shows of the show's agenda share (show mean over coded years, standardised over the 219 corpus shows: b is per corpus SD). Agenda shares from step4_ideology/agenda.py on the random chunk sample; not yet validated against the gold sheet. Script step7_audience/9_education_probes/agenda_audience.py.

## Show-level correlations among the matched shows (n = 63)

| | one-sidedness | address | right | es | pwp | policy | hhi | 20b | M | P | ads | ents |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| es | +0.01 | -0.01 | -0.27 | +1.00 | -0.09 | -0.60 | +0.29 | +0.44 | -0.15 | +0.00 | -0.13 | -0.40 |
| pwp | +0.28 | +0.11 | +0.04 | -0.09 | +1.00 | -0.44 | -0.37 | -0.05 | +0.69 | +0.80 | -0.30 | +0.23 |
| policy | -0.14 | -0.32 | +0.03 | -0.60 | -0.44 | +1.00 | -0.04 | -0.21 | -0.39 | -0.27 | -0.20 | -0.28 |
| hhi | -0.50 | -0.34 | -0.25 | +0.29 | -0.37 | -0.04 | +1.00 | -0.06 | -0.26 | -0.30 | +0.22 | -0.24 |
| 20b | +0.11 | -0.01 | -0.27 | +0.44 | -0.05 | -0.21 | -0.06 | +1.00 | -0.09 | +0.01 | +0.07 | -0.40 |
| M | +0.24 | +0.19 | +0.19 | -0.15 | +0.69 | -0.39 | -0.26 | -0.09 | +1.00 | +0.10 | +0.03 | +0.29 |
| P | +0.17 | -0.01 | -0.11 | +0.00 | +0.80 | -0.27 | -0.30 | +0.01 | +0.10 | +1.00 | -0.43 | +0.07 |
| ads | -0.06 | +0.17 | +0.13 | -0.13 | -0.30 | -0.20 | +0.22 | +0.07 | +0.03 | -0.43 | +1.00 | +0.06 |
| ents | +0.02 | +0.40 | +0.27 | -0.40 | +0.23 | -0.28 | -0.24 | -0.40 | +0.29 | +0.07 | +0.06 | +1.00 |

## Pre-specified outcomes, pooled Y1 + Y2 (b per corpus SD of the agenda share; CR2 p / wild p)

| exposure | outcome | alone | net of one-sidedness | net of one-sidedness + address | N / shows |
|---|---|---|---|---|---|
| elections and scandals share | election distrust | -0.032 (0.73/0.72) | -0.084 (0.13/0.15) | -0.084 (0.13/0.12) | 1194 / 63 |
| elections and scandals share | institutional cynicism | -0.037 (0.47/0.47) | -0.064 (0.17/0.14) | -0.064 (0.17/0.14) | 1197 / 63 |
| elections and scandals share | education | +0.173 (0.22/0.34) | +0.220 (0.01/0.01) | +0.220 (0.01/0.01) | 1198 / 63 |
| politics without policy (general politics + media criticism) | election distrust | +0.108 (0.21/0.23) | +0.011 (0.87/0.88) | +0.011 (0.87/0.88) | 1194 / 63 |
| politics without policy (general politics + media criticism) | institutional cynicism | +0.053 (0.45/0.52) | +0.005 (0.94/0.93) | +0.005 (0.94/0.93) | 1197 / 63 |
| politics without policy (general politics + media criticism) | education | -0.219 (0.01/0.02) | -0.161 (0.03/0.06) | -0.161 (0.03/0.04) | 1198 / 63 |
| policy share | election distrust | -0.011 (0.94/0.94) | +0.035 (0.67/0.66) | +0.035 (0.67/0.64) | 1194 / 63 |
| policy share | institutional cynicism | +0.014 (0.89/0.90) | +0.037 (0.63/0.59) | +0.037 (0.63/0.63) | 1197 / 63 |
| policy share | education | +0.019 (0.90/0.91) | -0.019 (0.87/0.86) | -0.019 (0.87/0.86) | 1198 / 63 |
| agenda concentration (HHI) | election distrust | -0.100 (0.66/0.65) | +0.106 (0.45/0.44) | +0.106 (0.45/0.48) | 1194 / 63 |
| agenda concentration (HHI) | institutional cynicism | -0.039 (0.80/0.80) | +0.063 (0.67/0.69) | +0.063 (0.67/0.67) | 1197 / 63 |
| agenda concentration (HHI) | education | +0.007 (0.97/0.97) | -0.172 (0.37/0.37) | -0.172 (0.37/0.35) | 1198 / 63 |
| scandals and investigations alone | election distrust | +0.261 (0.03/0.01) | +0.069 (0.57/0.57) | +0.069 (0.57/0.62) | 1194 / 63 |
| scandals and investigations alone | institutional cynicism | +0.089 (0.44/0.47) | -0.029 (0.81/0.81) | -0.029 (0.81/0.84) | 1197 / 63 |
| scandals and investigations alone | education | -0.230 (0.06/0.05) | -0.079 (0.46/0.44) | -0.079 (0.46/0.43) | 1198 / 63 |
| media criticism alone | election distrust | +0.044 (0.36/0.36) | +0.068 (0.16/0.21) | +0.068 (0.16/0.19) | 1194 / 63 |
| media criticism alone | institutional cynicism | +0.052 (0.24/0.18) | +0.064 (0.11/0.10) | +0.064 (0.11/0.12) | 1197 / 63 |
| media criticism alone | education | -0.142 (0.09/0.06) | -0.162 (0.01/0.01) | -0.162 (0.01/0.01) | 1198 / 63 |
| general politics alone | election distrust | +0.104 (0.34/0.40) | -0.043 (0.71/0.63) | -0.043 (0.71/0.65) | 1194 / 63 |
| general politics alone | institutional cynicism | +0.032 (0.75/0.82) | -0.047 (0.65/0.57) | -0.047 (0.65/0.62) | 1197 / 63 |
| general politics alone | education | -0.178 (0.08/0.09) | -0.090 (0.38/0.39) | -0.090 (0.38/0.37) | 1198 / 63 |
| ads and housekeeping | election distrust | +0.044 (0.73/0.73) | +0.098 (0.12/0.17) | +0.098 (0.12/0.14) | 1194 / 63 |
| ads and housekeeping | institutional cynicism | +0.026 (0.71/0.72) | +0.053 (0.26/0.29) | +0.053 (0.26/0.28) | 1197 / 63 |
| ads and housekeeping | education | -0.076 (0.51/0.56) | -0.123 (0.14/0.18) | -0.123 (0.14/0.17) | 1198 / 63 |
| entertainment and personal | election distrust | -0.299 (0.02/0.01) | -0.131 (0.19/0.20) | -0.131 (0.19/0.20) | 1194 / 63 |
| entertainment and personal | institutional cynicism | -0.157 (0.11/0.12) | -0.075 (0.47/0.48) | -0.075 (0.47/0.47) | 1197 / 63 |
| entertainment and personal | education | +0.158 (0.27/0.26) | +0.005 (0.97/0.96) | +0.005 (0.97/0.96) | 1198 / 63 |

## One-sidedness net of each agenda share (does the agenda explain the one-sidedness link?)

| agenda control | election distrust | cynicism | education |
|---|---|---|---|
| none | +0.332 (0.00) | +0.164 (0.04) | -0.275 (0.01) |
| elections and scandals share | +0.347 (0.00) | +0.176 (0.02) | -0.313 (0.00) |
| politics without policy (general politics + media criticism) | +0.327 (0.00) | +0.162 (0.05) | -0.197 (0.03) |
| policy share | +0.337 (0.00) | +0.169 (0.03) | -0.278 (0.01) |
| agenda concentration (HHI) | +0.348 (0.00) | +0.174 (0.08) | -0.302 (0.02) |
| scandals and investigations alone | +0.293 (0.01) | +0.181 (0.01) | -0.231 (0.02) |
| media criticism alone | +0.341 (0.00) | +0.173 (0.02) | -0.296 (0.00) |
| general politics alone | +0.360 (0.00) | +0.195 (0.01) | -0.218 (0.05) |
| ads and housekeeping | +0.355 (0.00) | +0.177 (0.04) | -0.304 (0.01) |
| entertainment and personal | +0.300 (0.00) | +0.146 (0.09) | -0.274 (0.01) |

## Address on education, net of one-sidedness and each agenda share

| agenda control | address b (CR2 p / wild p) | agenda b (CR2 p) |
|---|---|---|
| none | -0.212 (0.00/0.00) | |
| elections and scandals share | -0.159 (0.01/0.00) | +0.220 (0.01) |
| politics without policy (general politics + media criticism) | -0.173 (0.01/0.00) | -0.161 (0.03) |
| media criticism alone | -0.174 (0.01/0.00) | -0.162 (0.01) |
| scandals and investigations alone | -0.210 (0.00/0.01) | -0.079 (0.46) |
| general politics alone | -0.232 (0.01/0.00) | -0.090 (0.38) |
| elections-and-scandals + politics-without-policy | -0.139 (0.03/0.01) | |

## By survey year, net of one-sidedness

| exposure | outcome | Y1 | Y2 |
|---|---|---|---|
| elections and scandals share | election distrust | -0.056 (0.39) | -0.101 (0.14) |
| elections and scandals share | institutional cynicism | -0.009 (0.87) | -0.112 (0.16) |
| elections and scandals share | education | +0.155 (0.12) | +0.278 (0.01) |
| politics without policy (general politics + media criticism) | election distrust | -0.008 (0.93) | +0.029 (0.64) |
| politics without policy (general politics + media criticism) | institutional cynicism | -0.015 (0.85) | +0.025 (0.72) |
| politics without policy (general politics + media criticism) | education | -0.100 (0.24) | -0.203 (0.03) |
| policy share | election distrust | -0.011 (0.89) | +0.089 (0.45) |
| policy share | institutional cynicism | -0.014 (0.86) | +0.088 (0.46) |
| policy share | education | -0.077 (0.52) | +0.029 (0.85) |
| agenda concentration (HHI) | election distrust | +0.206 (0.18) | +0.060 (0.78) |
| agenda concentration (HHI) | institutional cynicism | +0.146 (0.40) | +0.039 (0.84) |
| agenda concentration (HHI) | education | -0.215 (0.14) | -0.184 (0.52) |

## Exploratory scan over the pooled items, net of one-sidedness (BH within exposure; items at q < .10)

**elections and scandals share**: 0 of 43 items at q < .10
**politics without policy (general politics + media criticism)**: 0 of 43 items at q < .10
**policy share**: 0 of 43 items at q < .10
**agenda concentration (HHI)**: 0 of 43 items at q < .10

## Wider net

**Year-1-only items, net of one-sidedness (BH within exposure):**
- elections and scandals share: 0 of 12 at q < .10; smallest p: voting (Y1) +0.15 (p 0.139); crime concern (Y1) -0.12 (p 0.231)
- politics without policy (general politics + media criticism): 0 of 12 at q < .10; smallest p: more power to presidents (Y1) -0.09 (p 0.060); protest (Y1) +0.00 (p 0.214)
- policy share: 0 of 12 at q < .10; smallest p: voting (Y1) -0.17 (p 0.078); cannot afford basics (Y1) -0.15 (p 0.220)
- agenda concentration (HHI): 0 of 12 at q < .10; smallest p: donating (Y1) +0.18 (p 0.047); extreme people should not vote (Y1) +0.33 (p 0.115)

**Pooled items, agenda alone (no one-sidedness control; BH within exposure):**
- elections and scandals share: 0 of 43 at q < .10; smallest p: trust people's role +0.15 (p 0.007); political attention +0.08 (p 0.093); church attendance (higher=never) +0.08 (p 0.108)
- politics without policy (general politics + media criticism): 0 of 43 at q < .10; smallest p: democracy doing well -0.15 (p 0.012); people like me valued -0.12 (p 0.013); life ladder now -0.14 (p 0.016)
- policy share: 0 of 43 at q < .10; smallest p: trust courts +0.14 (p 0.028); rich-poor gap -0.12 (p 0.041); democracy best form -0.11 (p 0.050)
- agenda concentration (HHI): 0 of 43 at q < .10; smallest p: life ladder now +0.30 (p 0.034); trust faith leaders +0.24 (p 0.040); leaders should NOT compromise -0.36 (p 0.042)

**Behavioral traces and composition, net of one-sidedness:**
| exposure | sources named | names a mainstream outlet | age | household income | political attention |
|---|---|---|---|---|---|
| elections and scandals share | +0.030 (0.15) | +0.125 (0.09) | +0.670 (0.86) | -0.011 (0.80) | +0.066 (0.06) |
| politics without policy (general politics + media criticism) | +0.015 (0.50) | +0.029 (0.66) | +0.842 (0.76) | -0.084 (0.04) | -0.021 (0.55) |
| policy share | -0.027 (0.38) | -0.200 (0.04) | -3.308 (0.23) | +0.079 (0.18) | -0.032 (0.59) |
| agenda concentration (HHI) | +0.034 (0.23) | +0.198 (0.18) | +10.134 (0.02) | -0.062 (0.53) | +0.029 (0.76) |

## Show-level outcomes across the corpus (n = 194 shows with a chart record): partial correlation with each agenda share, controlling for lean (R dummy) and one-sidedness

| outcome | elections and scandals share | politics without policy (general politics + media criticism) | policy share | agenda concentration (HHI) | media criticism alone |
|---|---|---|---|---|---|
| log mean chart rank (lower = better) (n 194) | -0.18 (0.01) | +0.04 (0.54) | +0.21 (0.00) | +0.15 (0.04) | -0.01 (0.93) |
| chart persistence (n 194) | +0.15 (0.04) | -0.02 (0.81) | -0.18 (0.01) | -0.16 (0.02) | +0.04 (0.53) |
| log Apple reviews (n 128) | +0.11 (0.21) | -0.11 (0.20) | -0.18 (0.04) | -0.11 (0.23) | +0.14 (0.12) |
| mean rating (n 128) | -0.08 (0.38) | +0.22 (0.01) | +0.05 (0.59) | +0.20 (0.02) | -0.08 (0.39) |
| share of 1-star reviews (n 128) | +0.02 (0.80) | -0.24 (0.01) | +0.00 (0.97) | -0.18 (0.05) | +0.09 (0.31) |
| log episodes per week (n 194) | -0.05 (0.46) | -0.13 (0.06) | +0.05 (0.49) | -0.02 (0.77) | -0.01 (0.90) |
| episode minutes (n 194) | -0.12 (0.09) | +0.29 (0.00) | +0.00 (0.96) | -0.07 (0.30) | +0.10 (0.16) |
| ad share (MFTE) (n 194) | +0.12 (0.08) | -0.19 (0.01) | -0.27 (0.00) | -0.10 (0.17) | -0.05 (0.53) |
| outrage (n 194) | +0.07 (0.32) | +0.25 (0.00) | -0.11 (0.12) | +0.01 (0.86) | +0.31 (0.00) |
| address (n 194) | +0.14 (0.05) | -0.04 (0.58) | -0.42 (0.00) | -0.23 (0.00) | +0.18 (0.01) |
