---
title: Conversation structure
description: "Turns, clarification and repair, dialogue acts, state tracking, and evaluation."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/17 Tools и Agents/00a Структура диалога.md"
translation_status: current
canonical_revision: "bc8b8ec819ce2b2eec180e910445fb99ef31d65a12031fbd1d1174c55b4d5d91"
translation_reviewed: "2026-11-22"
last_updated: 2026-11-22
last_verified: 2026-11-22
reference_terms:
  - label: "Turns, dialogue acts, and adjacency pairs"
    anchor: dialogue-turns
  - label: "Grounding and repair in conversation"
    anchor: dialogue-grounding
  - label: "Intents, requested slots, and dialogue state"
    anchor: dialogue-state
  - label: "Dialogue state tracking and TripPy's three copy sources"
    anchor: dialogue-trippy
  - label: "Joint goal accuracy and task success"
    anchor: dialogue-evaluation
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/26.pdf
  - https://aclanthology.org/2021.naacl-main.62/
  - https://aclanthology.org/2020.sigdial-1.4/
  - https://aclanthology.org/2020.nlp4convai-1.13/
previous: "[[00 Учебник/16 Multimodal Models/64h Единая мультимодальная последовательность и Chameleon]]"
next: "[[00 Учебник/17 Tools и Agents/00 Agent Harness и Context Engineering — карта модуля]]"
---

“Find a train from Perm to Kazan on Thursday.” Two turns
later, the traveler says, “Friday, not Thursday.” The last
utterance gives the new day but leaves out the route. The
history contains both days, so the system has to recognize
that the second one replaces the first. The response depends
on what the traveler did with those words.

<a id="dialogue-turns"></a>

## How one turn sets up the next

A turn can be a single word or several sentences. In voice
conversation a brief pause need not end it. If the system
answers after “A ticket to…,” it can miss the destination;
if it waits through every hesitation, the conversation slows
down. Detecting when a turn ends is called *endpointing*.
It is separate from recognizing words. A speech system can
stop synthesis when the user interrupts, but a quick “uh-huh”
may be an invitation to keep speaking rather than an interruption.

A dialogue act describes what an utterance does. “Does Friday
work?” asks for confirmation, while “Friday works” can give
it. “Can you check the schedule?” often asks the listener
to check, not merely to report whether they can. A schedule
assistant might distinguish requesting a search, clarifying
a constraint, informing, proposing, and accepting an offer.
One turn can contain several acts: “Yes, Friday. And which
station?” confirms the day and asks a new question.

Questions set up answers, and proposals set up acceptance
or rejection. These *adjacency pairs* need not be adjacent.
A request for a train can be followed by “From where?” and
“From Perm,” then by an answer about trains. The original
request stays open during the clarification.

<a id="dialogue-grounding"></a>

## Grounding and repair

“Right, from Perm to Kazan” shows the route the system
understood. “Right” alone can acknowledge the request
without revealing whether it heard the right city.
*Grounding* is how the speakers establish enough shared
understanding to proceed. Repeating a detail can be useful
when a mistake is costly; echoing every sentence is not
necessary.

“Yes” confirms a day after “Does Friday work?” It answers
a different question after “Shall I book the ticket?”
A system can keep the object of the confirmation instead
of recording a single approval flag for the conversation.
Otherwise it can mistake agreement on the day for agreement
to an action that was never proposed.

“Friday, not Thursday” repairs a constraint. “Friday also
works” can add an option. If the difference is unclear,
the system can ask instead of guessing. The same applies
to offers: a time the system mentioned does not become
the user's choice merely because it appears in the history.

<a id="dialogue-state"></a>

## What to carry across turns

In a constrained task, a state can hold an intent, named
values (*slots*), and information the user has requested.
A train-search service can track the origin, destination,
and day. The intent `find_trains` can stay the same during
both a clarification and a correction.

| User turn | Update |
| --- | --- |
| “Find a train from Perm to Kazan on Thursday.” | Set origin, destination, and day. |
| “Friday, not Thursday.” | Replace the day and keep both cities. |
| “And which station does it leave from?” | Add a station inquiry; keep the route and day. |

Asking for the departure station does not supply its name
or change the origin city. Perm remains a search constraint;
a station name should come from a result. “Any station”
explicitly expresses no preference, which differs from
waiting to learn what the user wants.

Cao and Zhang's figure shows the same separation in a
restaurant search. The schema at the top defines intents
and fields. The state at the bottom carries city and cuisine
forward, adds an alcohol constraint on the second turn,
and records the third turn's questions about music and
address under `req_slots`. Those questions ask about the
restaurant; they do not add search constraints.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/conversation-structure-2026-11-22/cao-schema-dst-fig1.png|Cao and Zhang: a restaurant schema, three turns, and their states. City and cuisine carry forward; live music and street address enter requested slots rather than constraints.]]

*Jie Cao and Yi Zhang, [A Comparative Study on Schema-Guided Dialogue State Tracking](https://aclanthology.org/2021.naacl-main.62/), [Figure 1](https://aclanthology.org/2021.naacl-main.62.pdf#page=1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete figure from the paper.*

A categorical field can have a finite list of values, like
a yes/no flag for live music. An address cannot normally
be selected from a list that covers all future services.
A model can extract a phrase, normalize it to the service's
format, or reuse an existing value. Natural-language schema
descriptions can help with a new service, but the model
still has to tell apart similar fields such as departure
day and arrival day.

<a id="dialogue-trippy"></a>

## Where the value comes from

*Dialogue state tracking* (DST) predicts the state from the
history. TripPy feeds BERT the current user utterance, the
preceding system utterance, and earlier turns. The figure
shows the representations leaving BERT. A classifier uses
`[CLS]` to choose how to update a slot. A separate head
scores token positions for the two ends of a span.

TripPy can copy a value from three places:

- `span`: the value is in the text, as with “Friday.” The
  tracker finds both boundaries and can normalize the value.
- `inform`: the user refers to a value given by the system.
  A user can accept a departure offered at 18:40 without
  repeating the time.
- `refer`: the value is already in a different state slot.
  “Get a taxi to the same station” can refer back to a
  station recorded earlier.

With `none` the update leaves the old value alone; it does
not erase Friday. `dontcare` records that any value will do.
Removing a constraint or switching to a different task needs
its own representation; it cannot be inferred from the
absence of a new mention alone.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/conversation-structure-2026-11-22/heck-trippy-fig2.png|TripPy architecture: BERT encodes the turn and history. Slot gates at left select an update, and token heads at right score span start and end positions.]]

*Michael Heck et al., [TripPy: A Triple Copy Strategy for Value Independent Neural Dialog State Tracking](https://aclanthology.org/2020.sigdial-1.4/), [Figure 2](https://aclanthology.org/2020.sigdial-1.4.pdf#page=4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete diagram from the paper.*

One language model can track state and choose an action,
but those decisions can fail separately. The state may
correctly say Friday and the search still returns no trains.
Or the assistant may produce a plausible description of
Thursday's trains after searching with the wrong day. In
the first case it should report the empty result or ask
about alternatives. In the second, the state needs correction.

<a id="dialogue-evaluation"></a>

## Correct slots and successful conversations

Use the three turns above and score three constraints:
origin, destination, and day. Suppose the tracker keeps
Thursday on turn two, then recovers on turn three. Eight
of the nine individual values match. Only two of the three
whole states match. *Joint goal accuracy* (JGA) requires
an exact match of the full set of constraints, giving
$2/3$ here rather than $8/9$. Real benchmark comparisons
depend on normalization, the slots included, and annotation
version. The MultiWOZ 2.2 authors show how annotation
corrections change the reference states.

<details>
<summary>Check the update and both state metrics</summary>

~~~python
first = {"origin": "Perm", "destination": "Kazan", "day": "Thu"}
corrected = {**first, "day": "Fri"}
gold = [first, corrected, corrected]
pred = [first, first, corrected]  # misses the correction for one turn

joint = sum(p == g for p, g in zip(pred, gold))
slot = sum(p[k] == g[k] for p, g in zip(pred, gold) for k in g)
assert (joint, slot) == (2, 8)
print("joint goal: 2/3; fixed-slot accuracy: 8/9")
~~~

</details>

State accuracy does not say whether the assistant answered
the question, carried out an agreed action, or asked when
it needed clarification. It also misses excessive confirmation,
a dropped turn, and a wrong search result. The next chapter
tracks those decisions from the user's request through a
tool call and its result.

## Sources

- Daniel Jurafsky and James H. Martin, [Conversation and its Structure](https://web.stanford.edu/~jurafsky/slp3/26.pdf), Sections 26.1–26.2: turns, acts, common ground, clarification, and tag sets.
- [Cao and Zhang, A Comparative Study on Schema-Guided Dialogue State Tracking](https://aclanthology.org/2021.naacl-main.62/), Section 2 and Figure 1: service schema and states across turns.
- [Heck et al., TripPy](https://aclanthology.org/2020.sigdial-1.4/), Sections 3.1–3.8 and Figure 2: update classification, span boundaries, and slot memories.
- [Zang et al., MultiWOZ 2.2](https://aclanthology.org/2020.nlp4convai-1.13/), Sections 3–5: annotation corrections, slot schema, and DST evaluation.

**Previous:** [[00 Учебник/16 Multimodal Models/64h Единая мультимодальная последовательность и Chameleon|Chameleon: text and images in one sequence]].
**Next:** [[00 Учебник/17 Tools и Agents/00 Agent Harness и Context Engineering — карта модуля|How agents use tools]].
