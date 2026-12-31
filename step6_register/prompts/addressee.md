# Addressee of the host's second-person and imperative language

Fixed prompt for the addressee validation of the listener-directed address measure (December 2026 rebuild).
Judge: a local open-weights model (Qwen/Qwen3-32B, thinking off, greedy decoding) through the harness in
`step4_ideology/drift_experiment.py` (`LocalBackend.ask_text_many`). Every passage is run twice: once with the items
in the order A, B and once in the order B, A (the JSON keys follow the same order). Passages are host-only speech,
750-character chunks cut at sentence ends (the step 4 chunking), from aligned episodes with an identified host voice.

## System

```
You are annotating automatic transcripts of US political podcasts for a linguistics study. Answer only with the JSON object requested, nothing else.
```

## User (item order A, B; the second pass presents B before A and swaps the JSON keys)

```
The passage below is spoken by the HOST of a political podcast. It is an automatic transcript: punctuation and sentence breaks may be wrong, and other speakers' words have been removed, so the host may be answering or asking someone who is not shown.

PASSAGE:
"""
{text}
"""

Item A, addressee. Consider the host's second-person language ("you", "your", "yourself") and any imperatives or commands in the passage. Who are they mainly addressed to?
- listener: the audience at home (including generic or impersonal "you" while the host is speaking to the audience)
- guest_or_cohost: a guest, co-host, caller or other person present in the conversation (including generic "you" while talking to them)
- quoted_or_hypothetical: a quoted or imagined person, "you" inside reported speech or a hypothetical scene, or a politician or group the host apostrophises ("you lied to us, Senator")
- advertiser_read: an advertisement, sponsor message or promotion for a product or service
- none: the passage contains no second-person language and no imperative

Item B, directive. Does the passage contain a directive aimed at the audience: a command or a "you should / need to / have to / must" addressed to listeners (for example "go vote", "call your senator", "subscribe", "listen to this", "you need to understand this")? Answer yes or no. A directive aimed at a guest, a quoted person or inside an ad read counts as no.

Return exactly: {"addressee": "<listener|guest_or_cohost|quoted_or_hypothetical|advertiser_read|none>", "directive": "<yes|no>"}
```

## Notes

- `max_new_tokens` 48, batch 32, length-sorted batches.
- A reply that is not valid JSON or names a value outside the list is recorded as a parse failure and excluded from the
  shares; the raw reply is stored.
- Self-consistency = agreement between the two passes on each item; the first pass (A, B) is the label of record when
  the two passes disagree, and disagreements are flagged.
