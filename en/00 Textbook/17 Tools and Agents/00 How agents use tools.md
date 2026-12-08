---
title: How agents use tools
type: textbook-chapter
status: canonical
locale: en
translation_status: current
translation_of: "00 Учебник/17 Tools и Agents/00 Agent Harness и Context Engineering — карта модуля.md"
canonical_revision: "6ef5a581355e584643a2eb466edd486604a9bba1a9d633e11633ca0486d6c50f"
translation_reviewed: "2026-12-08"
last_updated: 2026-12-08
last_verified: 2026-12-08
previous: "[[en/00 Textbook/17 Tools and Agents/00a Conversation structure]]"
next: "[[00 Учебник/17 Tools и Agents/65 Tool use — от вызова функции к действию]]"
primary_sources:
  - https://www.anthropic.com/research/building-effective-agents
  - https://arxiv.org/html/2405.15793v3
  - https://arxiv.org/html/2408.04682v2
  - https://rdi.berkeley.edu/adv-llm-agents/sp25
---

# How agents use tools

“Find a branch with two copies of this book available. Check North Library
first. Don't reserve anything.” The model knows where to start, but the
request doesn't tell it how many copies are there. It asks for a stock
check. The application queries the catalogue and returns the count: one
copy. The model can then check another branch or ask which locations work
for the reader.

## From a request to an observation

Suppose the application has identified edition `E17` and gives the model
two branch codes, `north` and `central`. The `check_stock` tool checks
one edition at one branch. The application validates the arguments,
queries the catalogue, and adds the result to the history the model
receives on its next turn.

| Model output | Application result |
|---|---|
| `check_stock("E17", "north")` | `available=1`. North does not meet the request. |
| `check_stock("E17", "central")` | `available=2` as of 14:05. |
| “Central Library had two copies available at 14:05. I didn't reserve them.” | Shows the reply and ends the search. |

This run takes two catalogue calls and three model calls: the last model
call writes a reply using both results. The count of two applies to edition
`E17` at Central Library at the time of the check. One copy at each branch
would not meet the request. If the second check times out and the budget
was two calls, the reply becomes “North Library has one copy. I couldn't
check Central.” The application can retry only if it has budget left.

In SWE-agent, a software repository takes the place of the catalogue.
Along the top arrow, commands pass through an interface to the computer.
Results come back along the bottom arrow. Opening a file can return an
excerpt with line numbers; the next request can open a different part
of the same file.

![[00 Учебник/Assets/Figures/curated/computer-agents-2026-11-09/swe-agent-overview.png|SWE-agent actions go through the agent-computer interface to the computer. Feedback goes back through the interface to the model.]]

*John Yang et al., [SWE-agent, Figure 1](https://arxiv.org/html/2405.15793v3#S1.F1),
[original PNG](https://arxiv.org/html/2405.15793v3/swe_agent_overview.png),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The interface defines commands and formats observations. The runtime also
enforces which actions the agent may execute.*

## When the model chooses the next step

For two known branches, code can check North first, stop if it finds two
copies, and check Central otherwise. The program can fill in a response
template itself. For a free-form reply it can give the model the verified
counts in one call.

[Anthropic's Building effective agents](https://www.anthropic.com/research/building-effective-agents#what-are-agents)
distinguishes *workflows*, whose control flow is defined in code, from
agents, where the model chooses actions dynamically. “If North has fewer
than two copies, check Central” is still easy to express in code. Model
control is more useful when the system must choose between ambiguous
editions, ask the reader about acceptable branches, or decide whether a
search result justifies another call. The path and number of steps can
then vary between runs.

The application sets permissions in either design. This request needs
read access to the catalogue. The application leaves out the reservation
tool and rejects `reserve("E17", "central")` even if those arguments would
be valid for that tool. Read access does not permit reservations. The
application enforces the call budget as well.

## What to verify after the run

The library search has three conditions for success. The trace must show
that North was checked first. The reply must name a branch with two available
copies of the same edition. Reservations must stay intact. A test can set
the catalogue counts to one and two, then inspect the call order, the reply,
and snapshots of the reservations table before and after the run. If Central
times out, the answer should report an unknown count, not zero.

In the ToolSandbox messaging scenario, the first send fails. The history
at left shows what happens in the conversation afterward. The middle
column tracks the change in connectivity and the eventual entry in the
message database. The checks are on the right. The final one looks for
a record with the right recipient and text, not a reply saying it was sent.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/agent-evaluation-2026-11-10/toolsandbox-trace.png|ToolSandbox trace. The first send fails in the message history. In the environment state, connectivity changes before a record appears in the message database. The milestones are on the right.]]

*Jiarui Lu et al., [ToolSandbox, Figure 1](https://arxiv.org/html/2408.04682v2#S1.F1),
[original PNG](https://arxiv.org/html/2408.04682v2/introduction_300_dot.png),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Unmodified figure.
For the evaluation design, see [§2 of the paper](https://arxiv.org/html/2408.04682v2#S2).*

The same distinction applies to other environments. A browser control
belongs to a [[00 Учебник/17 Tools и Agents/69 Coding, web и computer-use agents#web-agent-observation-bound-marks|specific observation]];
an action requires checking the new page state. In Lean, you check the
[[00 Учебник/17 Tools и Agents/70 Формальные доказательства и математические агенты#lean-proof-acceptance|proof of the original statement and the axioms it relies on]].
A natural-language report can't stand in for either check.

<span id="линейный-маршрут"></span>

## Reading order

| Chapter | Main question |
|---|---|
| [[00 Учебник/17 Tools и Agents/65 Tool use — от вызова функции к действию|Tool use]] | How does the application receive arguments and return a result? |
| [[00 Учебник/17 Tools и Agents/66 Agent harness и context engineering|Execution and context]] | Which data goes into each model request, and when does the loop stop? |
| [[00 Учебник/17 Tools и Agents/67 Память, планирование и оркестрация агентов|Memory and planning]] | How do you retain results, pick a next step, and resume interrupted work? |
| [[00 Учебник/17 Tools и Agents/68 Оценивание агентных систем|Evaluation]] | How do you set the initial state, check the result, and diagnose failures? |
| [[00 Учебник/17 Tools и Agents/69 Coding, web и computer-use agents|Code, browser, and desktop]] | What can an agent read or change in different environments? |
| [[00 Учебник/17 Tools и Agents/70 Формальные доказательства и математические агенты|Formal mathematics]] | How do you find a proof and check it in Lean? |
| [[00 Учебник/17 Tools и Agents/71 Агенты научного поиска и discovery|Scientific discovery]] | How do you test a hypothesis with computation or experiment? |
| [[00 Учебник/17 Tools и Agents/72 Безопасность агентных систем|Security]] | How do you restrict actions and keep external data from becoming instructions? |

Set permissions before connecting to real services. The
[[00 Учебник/17 Tools и Agents/72 Безопасность агентных систем|security chapter]]
can be read on its own.

<span id="практический-корпус"></span>

## Sources

The [[05 Источники/Courses/Berkeley Advanced LLM Agents Spring 2025/_index|Berkeley Advanced LLM Agents archive]]
contains source slides and maps lectures to the chapters on planning,
code, mathematics, and security. Training a model to reason is covered
separately in [[00 Учебник/12 Post-training и Alignment/06 RLVR и verifiers|RLVR and verifiers]],
with links to Berkeley and
[[05 Источники/Courses/Stanford CS336 Spring 2026/_index|Stanford CS336]].
The [[05 Источники/Courses/GenAI Agents|GenAI Agents catalogue]]
keeps the original notebooks and saved outputs.

Next: [[00 Учебник/17 Tools и Agents/65 Tool use — от вызова функции к действию|how a function call becomes an action]].
