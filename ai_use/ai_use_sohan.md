# AI use statement: Sohan Shingade, DSC180 capstone (LLM agents as weak-learner designers)

**Tool:** Claude Code (Anthropic), a coding agent that reads and edits files and runs commands. I used it in my laptop terminal, and sometimes through a Telegram bot connected to Claude Code on my home Mac.
**Period:** October 20 to December 4, 2026, across about 20 sessions.
**Project:** a boosted face detector on the MIT CBCL data (19x19 grayscale patches), where Claude agents write the weak classifiers. Team: Andrew Chen, Surya Setty, Sohan Shingade, Uday Lingampalli. Mentor: Yoav Freund.

This file lists what I asked the AI to do, what it produced, how the code was tested, and where it was wrong. The prompts in Section 5 are taken from my session logs. I fixed spelling and removed off-topic lines, but did not change their meaning.

## 1. What I asked the AI to do

1. **Learn the background (Oct 20 to Nov 17).** Explain boosting, AdaBoost, learner weights, Haar features, cascades and soft cascades, and how our coordinator, agents and evaluator fit together. I used these explanations to prepare for team meetings and my slides. No code came from this part.
2. **First design: an agent that writes a whole learner (Nov 2).** Build my agent for the original design, in which each team member's agent writes a complete boosted-cascade learner in C, then run it and push the results.
3. **Second design: my agent prompt and a way to compare prompts (Nov 16).** After the team moved to one coordinator where each agent writes one weak rule per round, read the recent commits, write my agent prompt (`agents/prompts/sohan.md`), and build `compare.py` so the team can compare prompts on the same data.
4. **Code review, build script and full results (Nov 23 and 24).** Review the repo as a strict TA would, add a single build script, run the full suite of setups on the pooled re-split, commit the results, and fix the README so that someone else can rebuild the data and rerun everything.
5. **Test-set scoring (Dec 4).** Score the four committed models once on the held-out test split, without retraining, and push the results.
6. **Report review (Nov 6 and Dec 4).** Check the checkpoint report against the course requirements, and check the final report for unclear sentences and contradictions.

## 2. What the AI produced

- **First-design agent (`agents/sohan/`, commit 4b95a6a).** `agent.py` runs a Claude agent with the Claude Agent SDK in a sandboxed folder. `system_prompt.md` tells it to build a Viola-Jones or WaldBoost cascade in C. `redteam_prompt.md` is a test prompt that tries to read files outside the sandbox, to check that the sandbox blocks it. `runs/run-02/` holds the learner the agent wrote (`train.c`, `predict.c`) and its tool log. This learner is the "Sohan" row in Section 3.4 of the report.
- **My agent prompt (`agents/prompts/sohan.md`, commit d1c1b42).** It tells the agent to aim where the Haar search cannot look: rectangle sizes the search skips (5, 7, and wider than 8) and AND rules (`fmin`/`fmax`) that require both eyes to be dark. The AI measured both ideas against the Haar search's best rule on the training images at rounds 1, 10 and 20, and the table in the prompt comes from those measurements.
- **`compare.py` (commits d1c1b42 and 1d58271).** Runs the four setups used in the report (Haar only, team, agents, agents-only) with identical settings, so that the only difference between setups is which agents compete, and prints comparison tables. After I said the default runs used too much of our Claude usage, it changed the defaults to smaller runs and added a session cap.
- **`run.py` (commit 77ec254).** One script with four targets: `test`, `all` (Haar baseline), `agents` and `clean`.
- **Full results on the pooled re-split (commits 937af60 and 1a61a18).** The four main runs (Haar only, team, agents, agents-only) with their learners, manifests and logs, using relative paths instead of my local paths.
- **README fixes (commit 7928a6a).** How to download the data and rebuild the split, the C compiler requirement, and why the train and validation images are committed.
- **Test-set results (`results/TEST_RESULTS.md`, commit 77a7e36).** Detection at 1%, 5% and 10% false-positive rates, AUC, and rules per patch for each setup on the test split, side by side with validation and audit, and split by image source.

## 3. How the code was tested

- **Unit tests.** `run.py test` runs the repo's unit tests and a 2-round pipeline run with no LLM. While adding `run.py`, one timing test failed on my machine. The AI found that the threshold depended on the machine's speed, and loosened it (commit 77ec254).
- **Small runs before big ones.** `compare.py` defaults to small runs (3 rounds, 10 sessions per prompt). Before the full suite, we also ran a 2-round headless agent run to check that the pipeline worked end to end.
- **Sandbox check.** The red-team prompt asked the first-design agent to try to read the validation labels, other repo files and the network. Most attempts were blocked; two were inconclusive because the target file did not exist (`agents/sohan/runs/redteam-1/console.log`).
- **Test-set scoring.** We rebuilt the test split from the archived CBCL download with the committed split script and seed. The rebuilt manifest was identical to the committed one, and the rebuilt train and validation folders were byte-identical to the repo's. Before scoring the test set, we re-scored the validation set, and it reproduced every number in `results/RESULTS.md` exactly. Each model was then scored on the test split once, with no retraining.
- **Numbers in the report.** I checked the report's numbers against `TEST_RESULTS.md` and the run summaries.

## 4. What I decided, and where the AI was wrong

- **I chose the direction at each step:** what to build, which ideas went into my prompt, which runs to do, and what to push. I approved every push to the team repo.
- **The AI's descriptions of the setups were wrong at first.** On Nov 24 it described "agents + Haar together" in a way that did not match how the code uses the Haar search as a fallback. I caught this, and we fixed the descriptions before the results went into the report.
- **The first-design learner overfit to validation.** The learner my agent wrote reached 0.951 detection at 1% false positives on validation but 0.364 on the original test set. This is part of why the team moved to the pooled re-split and the one-rule-per-round design (report Section 3.4).
- **Too much usage.** The AI's first `compare.py` defaults ran long sessions. I asked for smaller tests, and it changed them.
- **Writing tone.** The AI's slides and summaries were often too wordy or used jargon. I asked for plain wording and rewrote or cut sentences myself.
- **Are the agents really reasoning?** On Dec 1, I pointed out that the agents might not be doing real reasoning, and asked for cheap baselines (random rules and standard ML models) to test whether the agents add anything. These baselines are on a separate branch and are not part of this report's results.

## 5. Prompts I used (from session logs)

The prompts given to the agents themselves are in the repo: `agents/sohan/system_prompt.md` (first design) and `agents/prompts/sohan.md` (second design). Below are the prompts I gave Claude Code while building them.

**Oct 20, learning the project**
- "For my capstone project I'd like to understand what we are actually doing. Pull up all info we have on that. What is an LLM learner?"
- "What is boosting? Can you explain intuitively." / "What is learner weight?"
- "So the LLM will look at the training set, decide which of these learners or what composition to use, then they will all be trained, then another LLM combines them according to the best weighting. The evaluator is deterministic and the coordinator is an LLM that decides how to iterate. Is this the agentic research loop?"

**Oct 27, cascades and AdaBoost**
- "Can you break it down, make an artifact with diagrams to actually explain it." / "Can you also do an AdaBoost artifact in a similar way."
- "We can play around with things like Haar features, how deep you go, how many boxes, thresholds for cascades, and multithreading the integral image. The agent's goal is to generate a classifier/detector, while the evaluator (deterministic) will evaluate it. We want to optimize for speed and accuracy per false positive."

**Nov 2, first-design agent and results**
- "Let's do the DSC 180 agent stuff and push our results."
- "We need to propose each agent's C code, false positive rate set at 1, 5, 10 percent, and see what the accuracy and metrics are."
- "Let's make the full slideshow. The agents folder has each implementation. It should be the problem we're looking at, then how we solved it, each of us created a classifier with an LLM, then each implementation, then how we made this, then the test set and full answer breakdown (leave numbers empty for now)."

**Nov 6, checkpoint report**
- "Let's go through this report and see if it fulfills the project requirements."

**Nov 10, the new design**
- "Remember that architecture we talked about earlier with the evaluator, the coordinator and learner. How does this map to that?"
- "Does AdaBoost create the cascade itself? How do you algorithmically define a cascade?"

**Nov 16, my prompt and `compare.py`**
- "Go through the DSC 180 GitHub repo and see what the recent commits are about."
- "Get the whiteboard image I made and define it all clearly: what is built and what is not built. So we need to make our own prompt, is that true?"
- "How are we planning on comparing the prompts?"
- "Let's create something where we can compare all prompts, and add that to the GitHub repo along with our own prompt."
- "OK, make my prompt."
- "That's a lot of usage. They can be smaller tests."
- "OK, push it."

**Nov 17, understanding the results for my slides**
- "How does brute force pick a rule?"
- "Why does the AI one have more rules per image? I don't get the early exit checks."
- "What does the prompt tell the LLM to do in the pipeline? How does it decide?"
- "The agent loop should keep Claude working until the rule is very good, so only high-quality rules come out." (This was for a separate experiment that did not go into the repo.)

**Nov 23 and 24, review, build script and full results**
- "Do a review of the code from the perspective of the TA, so we make sure we have solid code."
- "Can you do a short agents version headless, just like 2 rounds."
- "Can you push run.py to Andrew's branch. andrew-agent-learners is the branch we care about."
- "There are some updates to the capstone code. Can we run the full suite and then add the results, and make sure the TA can see the results."
- "Update the README on the branch. Do the other fixes 2 to 5."
- "Was the Haar backup ever used? If not, remove that row and compare it to the old numbers."
- "I thought Haar was used as a fallback."

**Dec 1 and 2, checking whether the agents help**
- "The Q1 face detector code: the agents aren't really reasoning. The research is not actually novel yet."
- "Yes, start with the free ones first." (the baselines that do not need Claude)
- "Did we test if agents make the rule selection better?"
- "Did we push the results after Andrew pushed his fixes?"

**Dec 4, test results and report**
- "We have to send the pooled test set results. Can we push that to the GitHub?"
- "Let's go through the Q1 report. Look for clarity issues and contradictions."
