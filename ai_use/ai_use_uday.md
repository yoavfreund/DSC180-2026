# AI use statement: Uday Lingampalli, DSC180 capstone (LLM agents as weak-learner designers)

**Tool:** Claude (Anthropic), used through claude.ai with code execution, file tools and web search.
**Period:** November to early December 2026, one long conversation (it ran out of context once and was continued from a summary).
**Project:** a boosted face detector on the MIT CBCL data (19x19 grayscale patches), where Claude agents write the weak classifiers. Team: Andrew Chen, Surya Setty, Sohan Shingade, Uday Lingampalli. Mentor: Yoav Freund.

This file lists what the AI did, what I decided, and what I checked. Where the AI got something wrong it says so. The early part of the conversation (before the new agent architecture) is summarized from the AI's own context summary, so it is less detailed than the later parts.

## 1. What I asked the AI to do

1. **Earlier phase (original repo).** Help me build my part of the boosted detector: a coordinator in Python and weak learners in C, evaluation that keeps the test set out of every design decision, fixed-false-positive-rate scoring (faces are about 2% of the test set, so accuracy is the wrong metric), trained and post-hoc cascades, intensity normalization and data augmentation presets, and tests. I told the AI the test set must not influence design decisions, and I objected when the AI built things I had not asked for. After that it gave guidance when I asked "how do I" and wrote code only when I asked for a script.
2. **New architecture (repo `DSC180-2026`, Andrew's agent-learner branch).** Explain how the system works (the coordinator, the bar ladder, the `scan` / `try_rules` / `submit_rule` tools, the audit split) and help me write and improve my agent's system prompt, `agents/prompts/uday.md`. My stated goal was "to generate and finetune the markdown file".
3. **Running and debugging.** Get the pipeline running on my Mac (virtual environment, login and API key, test failures, a coordinator crash), and read the logs from my runs.
4. **Report.** Write the Results and Discussion sections of the report, with figures, from the team's final results (`results.zip`) and the up-to-date repo (`Archive.zip`). The Methods and Conclusion sections are being written by a teammate.

## 2. What the AI produced

- **Earlier phase:** scoring and cascade scripts, normalization and augmentation code, tests, and an LLM coordinator module for the original repo. These were for the older design and are not part of the final results.
- **`uday.md` (my agent prompt).** The AI read the other prompt (`andrew.md`) and the harness code, then drafted a prompt that steers the agent away from plain Haar features and toward four kinds of rule (two bands with a gap; a block against its surrounding ring; one region against the whole face; two Haar features added). The AI compiled each template against the repo's headers, scanned it on the training images, and checked that it uses only allowed calls. It also wrote a second variant, `uday_v2.md`, that differs by two lines, for an A/B test.
- **A/B run analysis.** The AI read my terminal logs, found that the first A/B run crashed on a latent bug in the shared coordinator (when two agents submit identical source, one agent's memory entry has no error value and a comparison fails), and proposed a one-line guard. It did not edit the shared code. After my 25-round A/B run it reported that v1 and v2 were a statistical tie (8 vs 7 rounds won, 2.106 vs 2.118 total vote weight), that most of their submissions were duplicates of each other, and recommended submitting v1.
- **Comparisons.** A written comparison of `uday.md` and `andrew.md`.
- **Results and Discussion (this deliverable).** The AI read `results.zip` and `Archive.zip` (including the test-set results in `FINAL_RESULTS.md` and `TEST_RESULTS.md`), recomputed rule-level statistics from each run's `manifest.jsonl` and the logs (rounds won, vote-weight shares, accepted rule kinds, the weighted error of every accepted rule, per-round audit AUC), made four figures, and wrote LaTeX for the two sections. It compiled the LaTeX and checked the main numbers against `RESULTS.md`, `main-report.md` and the run summaries.

## 3. What I decided and checked

- I chose the direction at each step (which prompt to submit, which run to do next, what to ask the AI for). I ran every command on my own machine and pasted the outputs back; the AI did not run the full pipeline for me.
- I ran the experiments. All numbers in the report come from the team's runs and test evaluation (`results.zip`, `FINAL_RESULTS.md`, `TEST_RESULTS.md`), not from the AI's own estimates.
- The AI's recommendation to submit v1 over v2 was based on a tie. I made the choice.
- I reviewed the results/discussion section of the paper produced, and made sure everything was factually correct, and double checked some parts with teammates for the same reason. I had titles and sentences altered to be more in place with a formal academic report.

## 4. Where the AI was wrong or overreached, and how it was fixed

- **Unrequested build.** In the earlier phase the AI wrote a C agent I had not asked for. I objected; from then on it gave guidance for "how do I" questions.
- **Wrong claim about a failing test.** The AI first said a failing timing test was probably noise. The same value (7.457) appeared on two runs, which showed a stable property of my Mac, and the AI corrected itself.
- **Contrast-normalization hypothesis.** The AI proposed that per-patch normalization would fix faces lost to a contrast shift. Its own simulations suggested little benefit, and my real test showed none, so it withdrew the claim.
- **Prompt variant v2.** The AI chose the two-line change as a testable guess, not from evidence in my transcripts, and it said so. The result was a tie, so it did not tell us anything about v2.
