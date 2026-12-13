# Agenda discovery: what the CAP list misses in podcast talk

Embedding clusters of the 152,152 random chunks (all-mpnet-base-v2, PCA 64 dims, k-means k=100), each named by gpt-5.4-mini from 12 sample chunks and its distinctive words, and mapped to the CAP list used by the pairwise scale or declared to have no CAP home. Script step4_ideology/agenda.py.

## Clusters with no CAP home (8 clusters, 8.0% of chunks)

| share | n | political | label | CAP | proposed category | description |
|---|---|---|---|---|---|---|
| 1.3% | 2,001 | 17% | Podcast ad reads | NONE | advertising | These segments are mostly promotional ad reads and sponsorship copy for financial services, software, telecom, VPN, and Bitcoin products rather than policy discussion. |
| 1.2% | 1,781 | 76% | political commentary banter | NONE | host banter and commentary | A grab bag of podcast intros and banter that touch on current political news, culture war stories, and show promotion rather than one sustained policy discussion. |
| 1.1% | 1,704 | 11% | mental health and self-help | NONE | mental health and self-help | The speakers discuss psychology, neuroplasticity, distraction, mental illness, self-improvement, and related personal advice rather than government policy. |
| 1.1% | 1,656 | 18% | Food and beverage ads | NONE | advertising | Mostly reads as podcast ad reads and casual food-product chatter about protein drinks, sodas, bread, milk, and dog food rather than substantive political discussion. |
| 1.0% | 1,536 | 98% | Marxist revolutionary theory | NONE | ideology and revolutionary politics | The segments discuss Marxist, socialist, and anti-colonial revolutionary theory and historical debates about class struggle, parties, and state power. |
| 1.0% | 1,464 | 96% | Presidential biographies and leadership | NONE | political biography and historical commentary | Segments discuss historical presidents and political figures, comparing their leadership, character, and influence on American politics rather than a specific policy dispute. |
| 0.7% | 1,122 | 62% | Podcast ads and banter | NONE | advertising and show banter | The segments are mostly sponsor reads, podcast network promos, and casual host-to-guest banter with a few incidental political references. |
| 0.6% | 963 | 96% | American civic nationalism | NONE | civic identity and democratic norms | Segments debate America’s identity, democracy, citizenship, patriotism, constitutional values, and responses to political violence and polarization. |

## Clusters that fit a CAP code only partly (21 clusters, 22.4% of chunks)

| share | n | political | label | CAP | proposed category | description |
|---|---|---|---|---|---|---|
| 1.8% | 2,681 | 20% | Podcast credits and ads | 23 | advertising and podcast housekeeping | These segments are mostly show intros/outros, credits, promotion, patron appeals, and ad reads rather than substantive policy discussion. |
| 1.4% | 2,118 | 95% | Political podcast banter | 20a |  | These segments are mostly podcast intros, host banter, sponsor reads, and panel chatter about current political news and candidates rather than substantive policy discussion. |
| 1.4% | 2,078 | 10% | Mixed podcast banter and ads | 23 |  | The segments are mostly podcast banter, storytelling, sponsorship reads, and sports or entertainment chatter rather than sustained policy discussion. |
| 1.3% | 1,924 | 100% | Trump and political commentary | 20a | media/political commentary | The segments mostly feature hosts debating Donald Trump’s character, actions, support base, and broader implications for American politics and institutions. |
| 1.2% | 1,824 | 39% | Show sign-offs and banter | 23 |  | These segments are mostly podcast closings, host-to-guest banter, subscription promos, and light personal chatter rather than substantive policy discussion. |
| 1.2% | 1,800 | 95% | Media and Trump commentary | 20a | media criticism | The segments mostly feature podcast hosts reacting to political-media clips and personalities, especially Trump, Biden, Harris, Fox News, and commentators, with lots of banter and criticism rather than policy analysis. |
| 1.1% | 1,699 | 98% | party polarization and rhetoric | 20a | culture war and identity politics | The speakers debate partisan labels, ideological framing, and how Democrats, Republicans, libertarians, and the online left talk about each other and about Trump-era politics. |
| 1.1% | 1,682 | 97% | Trump-era political commentary | 20b | media criticism and political commentary | The segments mostly debate Trump and his allies, including scandals, credibility attacks, appointments, pardons, press relations, and political strategy. |
| 1.1% | 1,663 | 90% | Trump money and influence | 15 | government scandals and influence peddling | The segments discuss Trump and associates making money, soliciting donations, and using political power for financial gain, with recurring references to corruption and influence peddling. |
| 1.1% | 1,627 | 96% | Protest politics and extremism | 20c | culture war and identity politics | The segments debate protests, Antifa, white supremacist marches, Jan. 6, and accusations of authoritarianism while framing political unrest and protesters as threats or symbols in partisan conflict. |
| 1.1% | 1,607 | 95% | FBI and intelligence controversies | 20b | conspiracy and distrust of institutions | The segments debate FBI, CIA, and other intelligence-agency conduct, classified information, counterintelligence, and government coverups or failures in investigations. |
| 1.0% | 1,589 | 80% | culture war commentary | 2 | culture war and identity politics | The speakers riff on controversies over offensive language, anti-Semitism, race, satire, and public shaming while debating how political and media elites police speech. |
| 1.0% | 1,567 | 75% | political podcast ads and promos | 17 | advertising and podcast promotion | These segments mostly promote, credit, and cross-advertise political podcasts and media outlets while doing brief host banter and listener outreach. |
| 1.0% | 1,471 | 67% | Economic inequality and capitalism | 1 | political economy and class debate | The segments debate capitalism, growth, inequality, class conflict, work, and alternative economic paradigms, often from a left-leaning or anti-capitalist perspective. |
| 0.9% | 1,405 | 100% | Trump authoritarianism and polarization | 20a | culture war and identity politics | The segments discuss Donald Trump’s authoritarian style, attacks on opponents, and the deep political polarization and distrust he creates. |
| 0.9% | 1,391 | 94% | government operations and oversight | 20c |  | The segments center on podcast conversation about public service, congressional oversight, open government, democratic norms, and assorted political interview banter rather than a single substantive policy fight. |
| 0.9% | 1,384 | 13% | Advertising and promo reads | 15 | advertising | These segments are mostly podcast ad reads and sponsor promos for consumer products and services, with a small amount of show banter and one brief political-news transition. |
| 0.8% | 1,271 | 79% | government tech and data access | 17 | government and tech controversy | The segments mostly discuss government systems, data access, surveillance tools, and tech-company or agency controversies, with several ad or unrelated aside interruptions. |
| 0.8% | 1,212 | 89% | liberalism and conservatism debate | 23 |  | The speakers are discussing political philosophy—especially liberalism, conservatism, civic duty, constitutionalism, and the moral foundations of American political life. |
| 0.8% | 1,161 | 100% | Trump foreign policy and scandals | 19 | government scandals and investigations | Segments debate Trump-era national security and foreign policy actions while also discussing investigations, leaks, prosecutions, and alleged political corruption around his administration. |
| 0.6% | 955 | 78% | China chip strategy | 19 | technology industrial policy | The segments debate U.S. semiconductor policy, including subsidies, export controls, decoupling from China, and competition over advanced chips and AI infrastructure. |

## Clusters that fit a CAP code (71 clusters, 69.5% of chunks)

| share | n | political | label | CAP | proposed category | description |
|---|---|---|---|---|---|---|
| 1.8% | 2,667 | 96% | Trump-Russia and Epstein probes | 20b |  | These segments discuss high-profile investigations and scandals involving Trump, Biden, Epstein, the FBI, and DOJ document release fights. |
| 1.6% | 2,359 | 100% | Trump prosecutions and trials | 20b |  | The segments discuss Donald Trump’s criminal cases, indictments, gag orders, appeals, and legal jeopardy, often in the context of election interference and classified documents. |
| 1.5% | 2,343 | 99% | Immigration and asylum debate | 9 |  | The speakers argue over illegal immigration, asylum, deportations, sanctuary cities, refugee limits, and border enforcement under Trump and Biden. |
| 1.5% | 2,284 | 73% | Court trials and prosecutions | 12 |  | The segments discuss criminal cases, grand juries, judges, evidence, plea deals, and trial procedure, often in the context of high-profile prosecutions. |
| 1.4% | 2,150 | 99% | Supreme Court abortion politics | 2 |  | The segments debate Supreme Court rulings, Dobbs and abortion litigation, judicial legitimacy, and the conservative legal movement. |
| 1.4% | 2,120 | 79% | COVID vaccine debate | 3 |  | The segments debate COVID vaccines, boosters, variants, testing, public health guidance, and vaccine skepticism or promotion. |
| 1.3% | 1,994 | 25% | celebrity and pop culture banter | 23 |  | The segments are mostly casual podcast banter about celebrities, TV, music, comedy, and entertainment anecdotes rather than policy or public affairs. |
| 1.3% | 1,920 | 79% | gender and abortion rights | 2 |  | The speakers debate transgender identity, gender ideology, same-sex rights, and abortion access, often in a culture-war frame about bodies, identity, and control. |
| 1.3% | 1,911 | 99% | Trump legal probes | 20b |  | The segments debate Trump-related prosecutions, Justice Department conduct, special counsel cases, and congressional efforts to attack or defend those investigations. |
| 1.3% | 1,910 | 33% | AI policy and risk | 17 |  | The speakers are mostly discussing AI model development, open source versus closed source systems, safety risks, and the economics and infrastructure of frontier AI labs. |
| 1.3% | 1,904 | 65% | Police shootings and crime | 12 |  | These segments debate and narrate violent incidents involving police, shootings, arrests, and related criminal justice issues, often with commentary about video evidence and excessive force. |
| 1.2% | 1,900 | 100% | Election polling and campaigns | 20a |  | Segments discuss polls, turnout, primary and general election dynamics, candidate strategy, and Trump/Biden/Harris race coverage. |
| 1.2% | 1,890 | 16% | Therapy and personal growth | 23 |  | These segments are interview-style conversations about personal life stories, therapy, family roles, emotional healing, and career identity rather than policy debate. |
| 1.2% | 1,869 | 90% | Race and racism debate | 2 |  | The segments debate racism, Black–white relations, microaggressions, Black Lives Matter, criminal justice, and related claims about identity and discrimination. |
| 1.2% | 1,846 | 96% | China foreign policy and tensions | 19 |  | Hosts and guests discuss China’s strategic rivalry with the United States and its neighbors, including Taiwan, trade, decoupling, South China Sea, and Beijing’s global influence. |
| 1.2% | 1,840 | 92% | media bias and journalism | 17 |  | The segments debate partisan media bias, newsroom credibility, and accusations that outlets like Fox, NPR, CNN, and the New York Times are shaping or distorting political narratives. |
| 1.2% | 1,836 | 100% | campaigns and candidate strategy | 20a |  | The segments mostly discuss electoral races, candidate positioning, polling, ads, endorsements, and campaign tactics across several states. |
| 1.2% | 1,799 | 53% | Literary and intellectual biography | 23 |  | The segments are mostly podcast conversations about books, writers, philosophers, and intellectual histories, often discussing an author's style, influence, or biography rather than public policy. |
| 1.1% | 1,682 | 100% | Kamala campaign talk | 20a |  | The segments mostly debate Kamala Harris’s candidacy, campaign message, debate performance, electability, and comparisons to other candidates in the Democratic primary or general election. |
| 1.1% | 1,664 | 98% | Trump politics and campaign strategy | 20a |  | The segments mainly discuss Donald Trump’s behavior, campaign messaging, candidate positioning, and reactions to his attacks or debate strategy, with some side references to policy issues. |
| 1.1% | 1,658 | 100% | Congressional negotiations and procedure | 20c |  | The segments discuss Senate and House maneuvering over major bills, filibusters, votes, leadership pressure, and congressional procedure around passing legislation. |
| 1.1% | 1,646 | 78% | Inflation and interest rates | 1 |  | The segments debate inflation, interest rates, quantitative easing, markets, and how monetary policy affects prices, jobs, and the broader economy. |
| 1.1% | 1,608 | 100% | Biden campaign criticism | 20a |  | Segments criticize Joe Biden’s age, competence, debate performance, and political viability while discussing how Democrats and Republicans are positioning around him. |
| 1.0% | 1,584 | 98% | Supreme Court constitutional debate | 20c |  | The segments discuss constitutional interpretation, Supreme Court rulings, amendments, and related legal doctrines such as severability, preemption, and birthright citizenship. |
| 1.0% | 1,560 | 100% | Ukraine war diplomacy | 19 |  | The segments debate U.S. and European policy toward Russia’s war on Ukraine, including sanctions, negotiations, military aid, NATO implications, and Putin’s intentions. |
| 1.0% | 1,555 | 32% | Film and entertainment talk | 23 |  | The segments are mostly hosts and guests chatting about movies, film criticism, trailers, and cultural reactions to entertainment rather than policy or current affairs. |
| 1.0% | 1,551 | 8% | Religious sermons and devotion | 23 |  | Segments from sermons and devotional talks about Christ, the Holy Spirit, saints, feast days, and Orthodox/Catholic spirituality rather than public policy. |
| 1.0% | 1,544 | 99% | Ukraine war analysis | 19 |  | Segments analyze battlefield developments, military capabilities, and international support in the Russia-Ukraine war, with discussion of casualties, ammunition, tanks, air defense, and propaganda or historical framing. |
| 1.0% | 1,517 | 96% | crime and policing policy | 12 |  | Segments debate public safety, policing tactics, criminal justice responses, and crime in cities, often arguing over arrests, deterrence, and use of the National Guard or federal agents. |
| 1.0% | 1,509 | 43% | Culture and celebrity talk | 23 |  | The speakers mostly banter about actors, TV and film characters, musicians, and media personalities, with a few tangents into scandal coverage and public commentary. |
| 1.0% | 1,505 | 99% | Redistricting and election politics | 20a |  | The segments discuss gerrymandering, redistricting fights, and related partisan election strategy in various states. |
| 1.0% | 1,470 | 100% | Trump immunity and court power | 20c |  | The segments debate Supreme Court rulings, presidential immunity, executive power, and how courts can constrain or fail to constrain Trump and other presidents. |
| 0.9% | 1,445 | 33% | Catholic theology debates | 23 |  | The speakers are debating Catholic doctrine and biblical interpretation, especially papal authority, Eucharist, discernment, and evangelical apologetics. |
| 0.9% | 1,443 | 100% | Democratic Party strategy | 20a |  | Panel-style political commentary about Democrats' messaging, party leadership, electoral coalitions, and how the party should reposition itself to win elections. |
| 0.9% | 1,432 | 99% | Congressional Trump politics | 20c |  | The segments mostly recap breaking Washington and campaign-political news about Trump, congressional maneuvering, shutdowns, nominations, and party strategy, with some ad and banter interludes. |
| 0.9% | 1,402 | 100% | Democratic campaign strategy | 20a |  | Segments discuss how Democrats and progressive groups win elections through mobilization, messaging, candidate quality, turnout, and party organizing. |
| 0.9% | 1,392 | 99% | Trump and democracy | 20a |  | The speakers debate Trump, MAGA Republicans, and threats to American democracy, focusing on elections, party strategy, and voter mobilization. |
| 0.9% | 1,389 | 99% | Israel-Gaza war debate | 19 |  | Segments discuss the Israel-Hamas war, Gaza devastation, ceasefires, hostages, occupation, and related regional fighting in the West Bank and Lebanon. |
| 0.9% | 1,380 | 100% | Health care politics | 3 |  | The segments debate Medicaid, Medicare, Obamacare, and other health coverage policies, usually criticizing Republican cuts and arguing over Democratic messaging. |
| 0.9% | 1,374 | 100% | Israel-Gaza diplomacy debate | 19 |  | Segments discuss the Israel-Hamas war, hostage and ceasefire negotiations, Netanyahu’s strategy, and U.S. involvement in Gaza and the broader Israeli-Palestinian conflict. |
| 0.9% | 1,368 | 99% | U.S. foreign policy and alliances | 19 |  | The speakers debate American grand strategy, alliances, intervention, and the U.S. role in conflicts and power balancing abroad. |
| 0.9% | 1,356 | 100% | Iran nuclear conflict | 19 |  | These segments debate U.S.-Iran tensions, possible strikes, nuclear negotiations, sanctions, proxy attacks, and regional escalation involving Israel, the Houthis, and the Strait of Hormuz. |
| 0.9% | 1,341 | 29% | Prescription drug ads | 3 |  | Most segments are pharmaceutical advertisements or drug safety disclaimers promoting treatments like ZepBound, GLP-1 pills, Botox for chronic migraine, and related medical products. |
| 0.9% | 1,332 | 71% | Military and veteran policy | 16 |  | The speakers discuss the U.S. military, veterans, counterinsurgency, military leadership, and criticism of defense policy and treatment of service members. |
| 0.9% | 1,314 | 69% | Social media and platform censorship | 17 |  | The segments debate how social media algorithms, censorship, verification, and monetization shape political speech and public discourse. |
| 0.9% | 1,312 | 100% | Party strategy and leadership | 20a |  | The segments discuss election strategy, candidate scandals, congressional leadership battles, and party maneuvering in the House and Senate. |
| 0.9% | 1,301 | 95% | Foreign conflict and militias | 19 |  | These segments discuss wars, militias, massacres, and state responses in places like Lebanon, Sudan, Kashmir, Syria, Mali, Afghanistan, and Indonesia, often through commentary on violence and international involvement. |
| 0.8% | 1,279 | 98% | Israel antisemitism debate | 19 |  | Segments debate pro-Palestine protest slogans, anti-Zionism versus antisemitism, and accusations about Israel-related rhetoric on campuses and in public discourse. |
| 0.8% | 1,268 | 78% | Christian nationalism debate | 23 |  | The speakers are քննարկing evangelical identity, Christianity in public life, secularization, and Christian nationalism as a cultural and political movement. |
| 0.8% | 1,260 | 80% | Immigration and nativism | 9 |  | The segments debate immigration, national identity, nativism, and assimilation, often contrasting immigrants with Americans and tying border politics to war and colonial history. |
| 0.8% | 1,253 | 95% | Taxes and federal spending | 1 |  | The segments debate taxes, federal spending, stimulus checks, Social Security financing, corporate taxes, and other budgetary revenue issues. |
| 0.8% | 1,246 | 97% | Russia-Ukraine foreign affairs | 19 |  | The segments discuss Russia’s war with Ukraine, Putin’s strategy, regional security dynamics, and related international affairs involving neighboring states and Western responses. |
| 0.8% | 1,217 | 97% | Energy transition politics | 8 |  | The segments discuss U.S. energy policy debates around hydrogen, carbon capture, wind and solar tax credits, fossil fuels, and the Biden/Trump administrations' climate and energy choices. |
| 0.8% | 1,197 | 100% | Voting rules and election administration | 20a |  | The segments debate voter ID, mail ballots, early voting, ballot counting, election integrity, and other rules and procedures that affect how elections are run. |
| 0.8% | 1,178 | 99% | Iran war and Middle East policy | 19 |  | The segments debate U.S. military and diplomatic strategy toward Iran and related conflicts, including the Strait of Hormuz, Yemen, Afghanistan, Syria, and broader war powers. |
| 0.8% | 1,173 | 74% | Housing and homelessness | 14 |  | The segments discuss shelter overcrowding, homelessness, affordable housing, and how governments and institutions are responding to housing insecurity and related social services. |
| 0.8% | 1,165 | 100% | Election fraud disputes | 20a |  | The segments debate election integrity, ballot counting, certification fights, and claims of fraud or irregularities surrounding Trump-era and current elections. |
| 0.7% | 1,141 | 98% | Iran war and foreign policy | 19 |  | The segments debate U.S. policy toward Iran and broader wartime foreign policy, including Trump, Bush-era national security officials, and hawkish versus skeptical views on military escalation. |
| 0.7% | 1,127 | 98% | Trump power politics | 20a |  | These segments discuss Donald Trump’s campaign, inner-circle strategy, personnel choices, and how his potential administration would wield power and affect Republican politics. |
| 0.7% | 1,125 | 100% | Trump foreign policy and wars | 19 |  | The segments debate Donald Trump’s foreign policy decisions, especially Ukraine, Iran, China, Turkey, and Middle East negotiations, with commentary on his dealmaking and interventionism. |
| 0.7% | 1,100 | 68% | Energy transition and hydrogen | 8 |  | These segments discuss low-carbon energy technologies like hydrogen, carbon management, renewables, and fossil-fuel infrastructure, debating their costs, emissions, and role in decarbonization policy. |
| 0.7% | 1,094 | 81% | Labor unions and worker power | 5 |  | The speakers debate unions, worker bargaining power, strikes, public-sector organizing, and labor policy around employees and contractors. |
| 0.7% | 1,082 | 100% | 2024 election and candidates | 20a |  | Segments debate the Biden-Trump matchup, campaign strategy, debate performance, candidate strength, and who is most likely to win the election. |
| 0.7% | 1,080 | 33% | Energy and grid tech | 8 |  | These segments discuss solar, batteries, smart inverters, grid interconnection, transmission lines, and related energy infrastructure and EV technology. |
| 0.7% | 1,049 | 89% | Nuclear war and arms control | 16 |  | The segments discuss nuclear weapons, missile interception, testing, stockpiles, and the political and legal issues surrounding war powers and arms control. |
| 0.7% | 1,032 | 100% | Trump tariffs and trade | 18 |  | Segments debate Donald Trump’s tariffs, their economic effects, and whether they are a bargaining tactic or a lasting protectionist trade policy. |
| 0.7% | 994 | 100% | shutdown negotiations | 20c |  | Podcast hosts and guests discuss Trump-era congressional bargaining over government funding, border wall demands, reconciliation, and shutdown tactics. |
| 0.6% | 976 | 97% | New York political scandals | 20b |  | The segments mainly discuss New York City and state political figures, especially Eric Adams, Rudy Giuliani, Kathy Hochul, and Trump, in the context of scandals, indictments, investigations, and power struggles. |
| 0.6% | 962 | 97% | Venezuela crisis and repression | 19 |  | These segments discuss Venezuela’s political collapse, repression of opposition figures, Maduro’s rule, and related international ties involving the U.S., Cuba, and other foreign actors. |
| 0.5% | 827 | 60% | Climate and energy debate | 7 |  | Segments discuss climate change impacts, climate skepticism, environmental risks, and arguments about nuclear power and energy transitions. |
| 0.5% | 815 | 61% | criminal intent and culpability | 12 |  | The speakers discuss criminal law concepts like mens rea, intent, responsibility, prosecution standards, and punishment in cases ranging from attempted crimes to prison reform and violent offenses. |

## Proposed categories, pooled

| proposed | chunks | share | clusters |
|---|---|---|---|
|  | 8,623 | 5.7% | 5 |
| culture war and identity politics | 6,320 | 4.2% | 4 |
| advertising | 5,041 | 3.3% | 3 |
| advertising and podcast housekeeping | 2,681 | 1.8% | 1 |
| media/political commentary | 1,924 | 1.3% | 1 |
| media criticism | 1,800 | 1.2% | 1 |
| host banter and commentary | 1,781 | 1.2% | 1 |
| mental health and self-help | 1,704 | 1.1% | 1 |
| media criticism and political commentary | 1,682 | 1.1% | 1 |
| government scandals and influence peddling | 1,663 | 1.1% | 1 |
| conspiracy and distrust of institutions | 1,607 | 1.1% | 1 |
| advertising and podcast promotion | 1,567 | 1.0% | 1 |
| ideology and revolutionary politics | 1,536 | 1.0% | 1 |
| political economy and class debate | 1,471 | 1.0% | 1 |
| political biography and historical commentary | 1,464 | 1.0% | 1 |
| government and tech controversy | 1,271 | 0.8% | 1 |
| government scandals and investigations | 1,161 | 0.8% | 1 |
| advertising and show banter | 1,122 | 0.7% | 1 |
| civic identity and democratic norms | 963 | 0.6% | 1 |
| technology industrial policy | 955 | 0.6% | 1 |

## CAP codes, pooled over clusters with good or partial fit

| CAP | chunks | share |
|---|---|---|
| 20a Elections, campaigns, parties and candidates (CAP  | 29,261 | 19.2% |
| 23 Culture, arts, entertainment, religion as culture | 20,806 | 13.7% |
| 19 International affairs and foreign aid (diplomacy,  | 20,785 | 13.7% |
| 20b Government scandals, impeachment, investigations a | 11,202 | 7.4% |
| 20c Other government operations (bureaucracy, appointm | 10,156 | 6.7% |
| 17 Technology, science, space and communications (int | 7,902 | 5.2% |
| 2 Civil rights, minority issues, civil liberties (di | 7,528 | 4.9% |
| 12 Law, crime and family issues (policing, courts, cr | 6,520 | 4.3% |
| 3 Health (health care, insurance, drugs, public heal | 4,841 | 3.2% |
| 1 Macroeconomics (taxes, budget, inflation, interest | 4,370 | 2.9% |
| 9 Immigration and refugees | 3,603 | 2.4% |
| 8 Energy | 3,397 | 2.2% |
| 15 Banking, finance and domestic commerce (business r | 3,047 | 2.0% |
| 16 Defense and the military (armed forces, veterans,  | 2,381 | 1.6% |
| 14 Community development and housing | 1,173 | 0.8% |
| 5 Labor and employment (unions, wages, workplace) | 1,094 | 0.7% |
| 18 Foreign trade (tariffs, trade agreements) | 1,032 | 0.7% |
| 7 Environment and climate | 827 | 0.5% |
