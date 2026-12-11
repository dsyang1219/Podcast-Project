# Host versus guest on the pairwise scale (existing verdicts, no new model calls)

Passages tagged by host word share from the diarized segments: passage_roles.csv. Role = host (share >= 0.8), guest (<= 0.2, guests and regulars), mixed otherwise. Comparisons whose show passages are both host or guest are kept (115,036 of 171,680), after dropping show-years built from fewer than 3 episodes as in the whole-show fit; each show becomes two entities, show:host and show:guest, fitted on the same 91-senator ruler. Entities with fewer than 16 judgments or fewer than 3 episodes are dropped.

## 2018-2021

- 22,688 show comparisons; 83 host and 85 guest entities; 75 shows with both after dropping 0 with a degenerate role position (SE > 0.5 or |position| > 1.6); reliability 0.95; senators vs NOMINATE rho 0.84.
- Host minus guest, NOMINATE units: mean +0.056 (SE of mean 0.027), median +0.076; liberal shows +0.054 (n 54), conservative shows +0.061 (n 21).
- |host| minus |guest| (distance from the Senate midpoint): mean -0.022; shows whose host is further out than their guests: 45%.
- Shows with gap more than 2 SE from zero: 15% (8 host right of guests, 3 host left).
- Host vs whole-show position: Spearman 0.90; guest vs whole-show: 0.88; host vs guest: 0.72.

## 2022-2024

- 33,259 show comparisons; 133 host and 133 guest entities; 116 shows with both after dropping 2 with a degenerate role position (SE > 0.5 or |position| > 1.6); reliability 0.95; senators vs NOMINATE rho 0.81.
- Host minus guest, NOMINATE units: mean +0.019 (SE of mean 0.026), median +0.003; liberal shows +0.004 (n 77), conservative shows +0.048 (n 39).
- |host| minus |guest| (distance from the Senate midpoint): mean +0.017; shows whose host is further out than their guests: 53%.
- Shows with gap more than 2 SE from zero: 24% (14 host right of guests, 14 host left).
- Host vs whole-show position: Spearman 0.89; guest vs whole-show: 0.86; host vs guest: 0.70.

## 2025-2026

- 31,722 show comparisons; 168 host and 179 guest entities; 154 shows with both after dropping 3 with a degenerate role position (SE > 0.5 or |position| > 1.6); reliability 0.94; senators vs NOMINATE rho 0.79.
- Host minus guest, NOMINATE units: mean +0.034 (SE of mean 0.026), median +0.035; liberal shows +0.043 (n 95), conservative shows -0.016 (n 53).
- |host| minus |guest| (distance from the Senate midpoint): mean -0.005; shows whose host is further out than their guests: 47%.
- Shows with gap more than 2 SE from zero: 19% (18 host right of guests, 11 host left).
- Host vs whole-show position: Spearman 0.84; guest vs whole-show: 0.90; host vs guest: 0.70.

## all

- 88,048 show comparisons; 180 host and 183 guest entities; 171 shows with both after dropping 1 with a degenerate role position (SE > 0.5 or |position| > 1.6); reliability 0.97; senators vs NOMINATE rho 0.81.
- Host minus guest, NOMINATE units: mean +0.027 (SE of mean 0.019), median +0.000; liberal shows +0.005 (n 107), conservative shows +0.036 (n 58).
- |host| minus |guest| (distance from the Senate midpoint): mean +0.022; shows whose host is further out than their guests: 49%.
- Shows with gap more than 2 SE from zero: 21% (23 host right of guests, 13 host left).
- Host vs whole-show position: Spearman 0.88; guest vs whole-show: 0.93; host vs guest: 0.79.

Largest host-left-of-guests gaps:

- The Hugh Hewitt Show: Highly Concentrated: host +0.08, guests +1.11, gap -1.02 (SE 0.32; guest passages from 11 episodes, largest 19%)
- The Foreign Affairs Interview: host -0.61, guests +0.09, gap -0.69 (SE 0.26; guest passages from 56 episodes, largest 6%)
- The Joy Reid Show: host -0.65, guests -0.25, gap -0.40 (SE 0.14; guest passages from 23 episodes, largest 12%)
- The Keith Edwards Show: host -0.16, guests +0.22, gap -0.38 (SE 0.15; guest passages from 16 episodes, largest 14%)
- Destiny: host -0.05, guests +0.30, gap -0.36 (SE 0.15; guest passages from 23 episodes, largest 11%)
- Fox Across America w/ Jimmy Failla: host +0.60, guests +0.91, gap -0.31 (SE 0.10; guest passages from 40 episodes, largest 8%)
- The Conversation with Dasha Burns: host -0.21, guests +0.09, gap -0.30 (SE 0.23; guest passages from 134 episodes, largest 2%)
- What's The Plan? with Leah Greenberg and Ezra Levin: host -0.63, guests -0.34, gap -0.29 (SE 0.26; guest passages from 4 episodes, largest 50%)

Largest host-right-of-guests gaps:

- Bulwark Takes: host +0.64, guests -0.32, gap +0.96 (SE 0.26; guest passages from 15 episodes, largest 15%)
- The Lars Larson Show Pacific Northwest Podcast: host +0.79, guests -0.10, gap +0.90 (SE 0.27; guest passages from 4 episodes, largest 33%)
- American Conservative University: host +1.43, guests +0.62, gap +0.82 (SE 0.32; guest passages from 35 episodes, largest 10%)
- UNGOVERNED: host +0.65, guests -0.14, gap +0.79 (SE 0.33; guest passages from 4 episodes, largest 36%)
- Radio Atlantic: host +0.44, guests -0.14, gap +0.59 (SE 0.24; guest passages from 110 episodes, largest 6%)
- Slate News: host +0.42, guests -0.16, gap +0.57 (SE 0.29; guest passages from 145 episodes, largest 3%)
- The Victor Davis Hanson Show: host +0.55, guests +0.03, gap +0.51 (SE 0.18; guest passages from 7 episodes, largest 21%)
- Hawk Podcasts: host -0.06, guests -0.53, gap +0.47 (SE 0.18; guest passages from 10 episodes, largest 22%)

Caveats on the guest entities. A guest position is whoever was not the host: co-hosts labelled as recurring voices, interviewees, and in a few cases a substitute reader. Letters from an American is the clear case: its guest passages are President Biden (one 2022 interview, which was also that show-year's only episode and is now dropped), Antony Blinken, and Michael Moss reading Richardson's own letters while she travelled in 2025, so the remaining guest position is partly her text in another voice. Entities drawing on fewer than 3 episodes are dropped; the episode counts above show how concentrated the rest are.

Ted Cruz, same ruler: Verdict guest +0.80 (SE 0.10); Verdict host +0.78 (SE 0.04); Senate floor +0.49 (SE 0.04); roll-call DW-NOMINATE +0.78.

