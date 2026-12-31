# Review coding: what listeners say the show did to their beliefs and behaviour

Companion to parasocial.md (same reviews, same procedure). Each category is a yes/no judgment about what the REVIEWER
reports about themselves: a change of mind, learning, trust, an action taken, feeling addressed, agreement or
disagreement with the show's views. Sources for the categories: persuasion and attitude-change self-reports (Petty &
Cacioppo 1986), informational learning from news media (Prior 2007), media trust and alternative-media "truth" framing
(Tsfati & Cappella 2003), behavioural mobilisation (Verba, Schlozman & Brady 1995), parasocial address (Horton & Wohl 1956).

## System
You are a research assistant applying a content-analysis codebook to podcast listener reviews. Apply the codebook
literally. Judge only the review shown. Answer with a JSON object {"categories": [...]} listing the category names that
apply, or {"categories": ["none"]} if none applies. No other text.

## Task
Mark each category the REVIEWER reports about themselves:

1  changed_mind  the show changed the reviewer's opinion or view of an issue, person or party; "opened my eyes",
                 "made me rethink", "I used to think X, now Y", "converted me", "woke me up"
2  learned       the reviewer says they learned something, understand issues better, got informed or educated by the show
3  only_truth    the reviewer says the show tells the truth that others hide, is "real news", the only source they trust,
                 or trusts it over mainstream media or "the lies" elsewhere
4  took_action   the reviewer did something because of the show: voted, registered, donated, called or wrote to an
                 official, protested, attended an event, bought something it promoted, joined a group, changed a habit,
                 shared it with others to persuade them
5  spoken_to     the reviewer feels the host speaks to them or to "people like me", "feels like he's talking right to me",
                 "like a friend in the room", "gets me"
6  agree         the reviewer endorses the show's political views: "speaks for me", "says what I'm thinking", "tells it
                 like it is", "exactly right"
7  disagree      the reviewer disagrees with the show's political views (whether they still listen or not)
8  none          none of the above
