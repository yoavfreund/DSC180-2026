# AI use statement: Andrew Chen, DSC180 capstone (LLM agents as weak-learner designers)

**Tool:** Claude Code (Anthropic), a coding agent that reads and edits files and runs commands. I used it in the terminal on my Mac.
**Period:** October 10 to December 4, 2026, in 12 sessions.
**Project:** a boosted face detector on the MIT CBCL data (19x19 grayscale patches). Claude agents write the weak classifiers. Team: Andrew Chen, Surya Setty, Sohan Shingade, Uday Lingampalli. Mentor: Yoav Freund.

This file lists what I asked the AI to do, what it produced, how we tested the code, and where the AI was wrong. The prompts in Section 5 come from my session logs. I fixed the spelling and removed off-topic lines. I did not change the meaning.

## 1. What I asked the AI to do

1. **Learn the project (Oct 10).** Explain the repo and the first class deck.
2. **Data split and evaluator (Oct 30 to Nov 1).** Split the CBCL training set into `train/` and `validate/`. Design an evaluator that stops data leaks. Pick the false-positive (FP) rates for the report.
3. **First design: an agent that writes a whole learner (Nov 1 to 3).** Build and run my agent. Require a Viola-Jones or WaldBoost cascade. Compare my agent with Surya's. Score all agents on the test set, with train and prediction times.
4. **Coordinator design (Nov 9 to 12).** Explain a teammate's ChatGPT coordinator. Score two of its runs on the test set. Map our repo onto Yoav's diagram.
5. **My branch, `andrew-agent-learners` (Nov 14 and 15).** Build the design that the team discussed with Yoav. Each agent writes one C weak rule per round. The coordinator picks the rule with the most progress per nanosecond. Add Docker, an 8-image preview and training-image copies (flip, rotate, zoom, shift). Run my agent against the Haar search for 30 rounds.
6. **Team prompts and the main run (Nov 16 and 17).** Review my teammates' prompts. Add the agents-only setup to `compare.py`. Analyze the smoke test. Change my prompt (`agents/prompts/andrew.md`). Give me the Docker commands. Start the slides for our presentation.
7. **Re-split (Nov 23).** Pool the CBCL train and test sets and split them again at random, as Yoav asked. Move the work onto the team branch `q1-face-detector`. Review it before the push.
8. **Writing.** Draft my weekly reflection answers (Nov 1 and Nov 15) and this file (Dec 4).

## 2. What the AI produced

- **Data split and evaluator (commits `9bc8d5c` and `866a150`).** A 15% validation split. Staging with neutral file names, so that names do not show the label. A shared C evaluator (`eval/`) that reports detection and precision at fixed FP rates.
- **First-design agent (`agents/andrew/` on branch `harness-validation`).** A Claude Agent SDK agent that writes a learner in C. Guard hooks and a sandbox stop it from reading files outside its work folder. The AI later added a step where the agent revises its learner after a validation call.
- **The agent-learner pipeline (commit `2851f98` and later).** The coordinator, the C harness and its helpers, and the agent tools (`scan`, `try_rules`, `submit_rule`). Also the Haar search, the bar ladder and the audit holdout. Later it added a stop after two skipped rounds, a weight cap and the training-image copies.
- **Docker (`Dockerfile`, `compose.yaml`).** One image, so that runs act the same on Mac and Windows.
- **My agent prompt (`agents/prompts/andrew.md`).** Templates for two Haar features in one rule, symmetry and texture. Since Nov 17 it makes the agent call `try_rules` before it submits.
- **`compare.py` changes (commits `a1078ab` and `9215757`).** An agents-only setup with no Haar fallback, and a session cap per prompt. A stop when Claude sessions fail. FP rates of 1%, 5% and 10%.
- **Re-split (`make_split.py`, `split_manifest.tsv`, commit `2747684`).** Stratified by class and by source, with a fixed seed. Identical images stay in the same split.
- **Review of my detector work (commit `4d1a7e4`).** A review of my native detector, cascade and per-source scoring before the push. It found and fixed one bug (see Section 4).
- **Explanations and diagrams.** A pipeline map for the team and diagrams of the scan templates. Analyses of the 30-round run and the smoke test. A first draft of the slides.

## 3. How we tested the code

- **Unit tests.** Before the Nov 24 push, 77 unit tests passed. `run.py test` also passed. It runs a 2-round pipeline with no LLM.
- **Evaluator.** The AI tested the shared evaluator against mock classifiers with known answers.
- **Small runs before big ones.** We ran a 2-round smoke test (28 Claude sessions) before the main run. The AI also compiled every template in the four prompts offline. It checked that each one stays at or under 1,000 fills and gives no NaN.
- **Rescoring check.** After the FP rates changed to 1%, 5% and 10%, the AI scored the smoke-test models again. The 1% and 10% numbers matched the saved run summaries exactly.
- **Threading check.** My first learner used all CPU cores. The AI built it again on one core. The model was byte-identical, so threading changed only the training time.
- **Test set.** The test set stayed locked during design. The AI read it only to score finished models (Nov 2 and 3, Nov 9) and to rebuild the split (Nov 23).

## 4. What I decided, and where the AI was wrong

- **I chose the direction at each step.** I set the main design values. The bar starts at 0.30 and stops at 0.49. Each round has a 40-second deadline. The coordinator picks the rule with the most progress per nanosecond. I chose the 8-image preview, the training-image copies and the three setups for the main run.
- **I set the rules for the AI.** Do not look at the test set. Do not start Claude runs without my OK. I ran the main run in Docker myself.
- **Commits and pushes.** The AI made some commits (Nov 1, Nov 14 and 15, Nov 24). It pushed two times, each time when I asked (Nov 1 and Nov 24). I made the other commits and pushes.
- **Wrong FP rates.** I asked the AI which FP rates to use. It recommended 0.1%, 1% and 10%, but the course asked for 1%, 5% and 10%. We scored the first design again at 1%, 5% and 10% on Nov 2. The new pipeline kept 0.1% until Nov 17.
- **My prompt blocked `try_rules`.** The AI wrote "You do not need `try_rules`" into my prompt. In the smoke test, no agent called `try_rules`. The AI changed the prompt on Nov 17.
- **A rule that hurt agents-only runs.** The AI told me to ban single Haar features at the sizes that the Haar search tries. In agents-only runs, no search runs. In the smoke test, this rule blocked the best round-2 feature.
- **A bug in the AI's code.** Two rules that used the same helper name broke the native detector. The AI found this in its review on Nov 24 and fixed it before the push.
- **Too much detail.** The AI's explanations were often long and used jargon. I asked for plain language and for ASD-STE100 style.

## 5. Prompts I used (from session logs)

The prompts for the agents themselves are in the repo: `agents/andrew/system_prompt.md` on branch `harness-validation` (first design) and `agents/prompts/andrew.md` (second design). Below are the prompts I gave Claude Code.

**Oct 10, learning the project**
- "Can you explain this repository to me? This is my DSC180A capstone."
- "Can you look at the first class deck PDF and explain the goal?"

**Oct 30 to Nov 1, data split and evaluator**
- "We want to take 15% of the train data from face and non-face and put it in a validate folder. Explain this back to me and I'll confirm before you do this."
- "Please use deep plan mode for this. Apply ML rigor to prevent data leakage. My agent should be trained on the train folder and validated on the validate folder, without cheating by learning from file names."
- "Any recommendations for which 3 specific false positive values?"
- "I'd like you to audit what I would be pushing, if there are any mistakes or logical design problems."

**Nov 1 to 3, first-design agent and results**
- "Wait, that's crazy, it got an AUC of 1. I think we want to force our agent to use a variant of Viola-Jones or Šochman and Matas's WaldBoost."
- "Compare my agent and its setup to Surya's. Tell me which is designed better in practice."
- "Our 3 FP detection rates need to be 1%, 5%, 10%. Whose agents are messed up?"
- "Are you sure there were no revisions after validation calls? How do you know?"
- "We're going to need to make revisions to my agent, so that it does post-validation revision. The test set is in the repo, but don't look at it."

**Nov 9 to 12, coordinator design**
- "Our setup has now changed. Get a read on the repo and the methodology used for this boosting task."
- "Sketch out a diagram that shows how a model is trained and tested, and where the LLM fits in the loop."
- "Can you run plus-01 through the test set? I'm OK with locking it."
- "I need you to explain the error bar steps."

**Nov 14 and 15, my branch**
- "Our next task is to implement what we've been talking about. For now, let's just plan."
- "Most progress per ns. Let's start the bar at 0.3 error. Cap at 0.49. Deadline per round, 40 seconds for now."
- "Can you do the implementation on a new branch? While implementing, watch for errors and design flaws."
- "I was thinking Docker would be easier for Mac/Windows differences."
- "The LLM shouldn't be able to see every training image. Give the agent a preview of 8 images, sampled from the AdaBoost weights."
- "Let me do the commit and push, so it doesn't show as authored by Claude."
- "Can you run 30 rounds of my agent and compare it to the brute-force Haar search?"

**Nov 16 and 17, team prompts and the main run**
- "I just pulled in my teammates' prompts. Any issues or assumptions in their prompts? Don't run it yet."
- "Can you create a diagram for this? Is the LLM choosing the region, or does the scan choose it?"
- "Should we ban Haar features?"
- "How do I start a run with the Docker setup? I don't want you to do it."
- "Look at the smoke test and analyze it. Change mine to force it to use try_rules."
- "We can have 1 pure brute force, 1 agents with brute-force fallback, and 1 agents-only."
- "Can you get started on a set of slides for tomorrow's presentation?"

**Nov 23, re-split**
- "Yoav wants us to blend the test and train sets. Does this make sense?"
- "Can you pull in the new branch? Make sure the changes get applied to that branch."
- "Review the earlier work. If it's solid, then we can push it all."

**Weekly reflections (Nov 1 and Nov 15)**
- "Give me a paragraph answer for 1) one thing I found interesting, 2) one thing I struggled with, 3) one choice I made."

**Dec 4, this file**
- "Copy the structure of Sohan's, but fill it in with mine. Apply ASD-STE."
