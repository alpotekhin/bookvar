---
title: Conversation structure
description: "Dialogue acts, state tracking, choosing an action, and evaluating a conversation about a train."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/17 Tools и Agents/00a Структура диалога.md"
translation_status: current
canonical_revision: "1c1551f2c5c7feabae07887d7ccebb28aeb7ee061bbf3258bfba95c36ae11c74"
translation_reviewed: "2026-12-08"
last_updated: 2026-12-08
last_verified: 2026-12-08
reference_terms:
  - label: "Turns, dialogue acts, and adjacency pairs"
    anchor: dialogue-turns
  - label: "Grounding and repair in conversation"
    anchor: dialogue-grounding
  - label: "Intents, requested slots, and dialogue state"
    anchor: dialogue-state
  - label: "Dialogue state tracking and TripPy's three copy sources"
    anchor: dialogue-trippy
  - label: "Dialogue policy and action selection"
    anchor: dialogue-policy
  - label: "Confirmation under uncertainty"
    anchor: dialogue-confirmation
  - label: "Joint goal accuracy and task success"
    anchor: dialogue-evaluation
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/26.pdf
  - https://web.stanford.edu/~jurafsky/slp3/K.pdf
  - https://aclanthology.org/2020.acl-demos.19/
  - https://aclanthology.org/P18-1203/
  - https://doi.org/10.1109/JPROC.2012.2225812
  - https://aclanthology.org/2021.naacl-main.62/
  - https://aclanthology.org/2020.sigdial-1.4/
  - https://aclanthology.org/2020.nlp4convai-1.13/
previous: "[[00 Учебник/16 Multimodal Models/64h Единая мультимодальная последовательность и Chameleon]]"
next: "[[00 Учебник/17 Tools и Agents/00 Agent Harness и Context Engineering — карта модуля]]"
---

“Find a train from Perm to Kazan on Thursday.” The traveler
then says, “Friday, not Thursday.” The second utterance gives
the new day; the first supplies the route. Before querying the
timetable, the system has to replace Thursday with Friday and
keep both cities. Those three fields are part of its dialogue state.

<a id="dialogue-turns"></a>

## Turns and dialogue acts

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
- `inform`: the user accepts a value from the preceding system
  turn. A traveler can accept an 18:40 departure without repeating
  the time. TripPy copies the value from a separate memory of
  what the system offered.
- `refer`: the value is already in a different state slot.
  “Get a taxi to the same station” can refer back to a
  station recorded earlier.

In the authors' example, the user specifies the city center, so TripPy
can fill `restaurant-area` from the text. The system names a restaurant;
that name enters `restaurant-name` when the user accepts the offer.
Later the user asks for a hotel in the same area. TripPy can copy
`restaurant-area` into `hotel-area` even though the new utterance
does not contain the word “center.”

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/conversation-structure-2026-11-22/heck-trippy-fig1.png|A restaurant and hotel conversation from MultiWOZ. The table traces updates: center comes from the user's words, the restaurant name from the assistant's offer, and the hotel area from the restaurant slot.]]

*Michael Heck et al., [TripPy, Figure 1](https://aclanthology.org/2020.sigdial-1.4.pdf#page=1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original figure and labels from the [authors' PDF](https://arxiv.org/pdf/2005.02877v4#page=1).*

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

<a id="dialogue-policy"></a>

## How the system chooses its next action

“Friday, not Thursday” changes the day in the state. The
system can now ask again, confirm Friday, or look up the
timetable. The **dialogue policy** chooses an action and its
arguments from the current state. A response can realize
`confirm(day=Fri)` as “Friday, right?” or “Did you mean
Friday?” By contrast, `search(Perm, Kazan, Fri)` queries the
timetable and returns data rather than an utterance.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/dialogue-policy-2026-11-30/peng-dialogue-manager-fig2.png|NLU sends a semantic frame to the state tracker. Dialogue Policy takes the state and chooses an action, and NLG turns that into an utterance. At left, a world model supports training.]]

*Baolin Peng, Xiujun Li, Jianfeng Gao, Jingjing Liu, and Kam-Fai Wong,
[Deep Dyna-Q, Figure 2](https://aclanthology.org/P18-1203.pdf#page=3),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The PDF crop preserves the diagram and its original labels.*

In the dialogue manager on the right, the state tracker
updates the state from a new utterance, and the policy
chooses an action. `NLG` turns it into words. If the tracker
keeps Thursday, correct the state. If it records Friday
but the system books a ticket instead of searching, the
policy made the wrong choice. If the search returns one
station and the answer names another, the error occurred
after the search, when generating the response.

A simple policy can check rules in order. If the traveler
gives both cities and the day at once, there is no need to
ask for them separately. If the day is missing, ask for it
and keep the route:

| State | Action |
| --- | --- |
| No day specified | `request(day)` |
| The day is uncertain | `confirm(day=Fri)`, if Friday is plausible |
| Route and day are known; this query has not been sent | `search` with those constraints |
| The user asks for the station of a particular train | `inform(station)` using the result for that train |

“Yes” after `request(day)` does not specify a day; after
`confirm(day=Fri)` it confirms Friday. The state therefore
has to keep the open question and its arguments as well
as the slot values. “No, Saturday” changes the date.
The Friday search may still be running when the traveler changes
the date. Before using its result, the application checks the query
against the current state and looks up Saturday instead. If there
are no trains on Saturday, it can suggest another day and wait for
the traveler to agree.

<a id="dialogue-confirmation"></a>

### When to ask for clarification

If the day is clear but the origin is missing, confirmation
can be implicit: “On Friday. Where are you leaving from?”
This avoids a separate yes/no turn. If the recording
could say either Thursday or Friday, an explicit question
is useful. If there is no plausible day to confirm, ask
the traveler to repeat it. [Jurafsky and Martin, § K.1.3](https://web.stanford.edu/~jurafsky/slp3/K.pdf#page=6)
give examples of each choice.

Suppose the traveler has settled on Friday or Thursday and
will not change the day during clarification. Friday has
probability $p=0.70$. A wrong search costs
6 units for correcting the answer and searching again.
A question costs 1. If an answer resolves all uncertainty,
searching for Friday at $p=0.70$ has expected loss
$6(1-p)=1.8$, so it is cheaper to ask. At $p=0.95$ the
expected loss is 0.3, and it is cheaper to search. The threshold
in this model comes from

$$
6(1-p)\le 1 \quad\Longleftrightarrow\quad p\ge 5/6.
$$

The threshold depends on the costs and how well $p$
estimates the chance of recognizing the right day.
Confidence in the date cannot substitute for the traveler's
agreement to buy a particular ticket.

The confirmatory answer can also be misheard. Let `+`
mean the system heard “yes” to Friday, and suppose
$P(+\mid\mathrm{Fri})=0.95$ and $P(+\mid\mathrm{Thu})=0.10$.
With the same prior of 0.70, Bayes' rule gives

$$
\begin{aligned}
P(\mathrm{Fri}\mid +)&=\frac{0.70\cdot0.95}{0.70\cdot0.95+0.30\cdot0.10}\\
&\approx 0.957 .
\end{aligned}
$$

Hearing “no” instead lowers the probability of Friday to
about 0.115. If we search Friday after “yes” and Thursday
after “no,” there are two ways to be wrong: Thursday with
a misheard “yes” or Friday with a misheard “no.” The total
error probability is $0.30\cdot0.10+0.70\cdot0.05=0.065$.
The question and residual risk cost $1+6\cdot0.065=1.39$,
still less than 1.8. In a real conversation, “no” need not
mean Thursday: the traveler might give a third day or
abandon the search.

In a partially observable model (POMDP), the system sees
utterances but not the traveler's true goal. It updates a
distribution over possible states after each observation.
Only the day is uncertain here, and asking a different
question changes what the system will observe next.
[Young et al.](https://doi.org/10.1109/JPROC.2012.2225812)
separate updating that distribution from selecting an action.

### Learning a policy

If a dataset records states and operator actions, a
classifier can learn to predict the operator's action.
For example, it can learn to ask for the day when it is
missing and search when the slots are filled. This copies
the recorded choices; it does not test whether fewer
questions would have worked.
[ConvLab-2, § 2.2.4](https://aclanthology.org/2020.acl-demos.19.pdf#page=3)
supports imitation, rules, and reinforcement learning
for the same component of the system.

Reinforcement learning scores consequences across the
conversation. If success earns 10 and each question
costs 1, two successful conversations with one and two
questions earn 9 and 8. A fast search for the wrong
day does not count as a success. Deep Dyna-Q learns
action values from rewards and next states. The
`World Model` in the diagram simulates user responses
for additional training steps. If a simulator answers
unclear questions too readily, a policy can score better
in simulation than with real users.

<a id="dialogue-evaluation"></a>

## State accuracy and task success

Use the three turns above and score three constraints:
origin, destination, and day. Suppose the tracker keeps
Thursday on turn two, then recovers on turn three. Eight
of the nine individual values match. Only two of the three
whole states match. *Joint goal accuracy* (JGA) requires
an exact match of the full set of constraints, giving
$2/3$ here rather than $8/9$. Real benchmark comparisons
depend on normalization, the slots included, and annotation
version. [MultiWOZ 2.2, Figure 1](https://aclanthology.org/2020.nlp4convai-1.13.pdf#page=3)
shows one example: the 2.1 annotation already contains a restaurant
name at a turn where the user has specified only cuisine and price
range. Under JGA, a tracker that correctly leaves the name blank
would be marked wrong. Version 2.2 removes the premature value
from the reference state.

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
a dropped turn, and a wrong search result. For the train example,
check that the query after the correction uses Friday, the station
belongs to the requested train, and confirming the date does not
start a purchase. The next chapter
tracks those decisions from the user's request through a
tool call and its result.

## Sources

- Daniel Jurafsky and James H. Martin, [Conversation and its Structure](https://web.stanford.edu/~jurafsky/slp3/26.pdf), Sections 26.1–26.2: turns, acts, common ground, clarification, and tag sets.
- Jurafsky and Martin, [Frame-Based Dialogue Systems](https://web.stanford.edu/~jurafsky/slp3/K.pdf), Sections K.1.3–K.1.4: action choice, two forms of confirmation, and wording a response.
- Qi Zhu et al., [ConvLab-2](https://aclanthology.org/2020.acl-demos.19/), Sections 2.2.4–2.2.5: rules, learned policies, and natural language generation.
- Steve Young, Milica Gašić, Blaise Thomson, and Jason D. Williams, [POMDP-Based Statistical Spoken Dialog Systems](https://doi.org/10.1109/JPROC.2012.2225812): belief updates and action choice.
- Baolin Peng et al., [Deep Dyna-Q](https://aclanthology.org/P18-1203/), Sections 2.1–2.2 and Figure 2: learning from real and simulated turns.
- [Cao and Zhang, A Comparative Study on Schema-Guided Dialogue State Tracking](https://aclanthology.org/2021.naacl-main.62/), Section 2 and Figure 1: service schema and states across turns.
- [Heck et al., TripPy](https://aclanthology.org/2020.sigdial-1.4/), Sections 3.1–3.8 and Figures 1–2: a MultiWOZ dialogue, update classification, span boundaries, and slot memories.
- [Zang et al., MultiWOZ 2.2](https://aclanthology.org/2020.nlp4convai-1.13/), Sections 3–5: annotation corrections, slot schema, and DST evaluation.

**Previous:** [[00 Учебник/16 Multimodal Models/64h Единая мультимодальная последовательность и Chameleon|Chameleon: text and images in one sequence]].
**Next:** [[00 Учебник/17 Tools и Agents/00 Agent Harness и Context Engineering — карта модуля|How agents use tools]].
