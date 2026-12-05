# AI use statement: Surya Setty, DSC180 capstone (LLM agents as weak-learner designers)

**Tools:** Codex (OpenAI), used on my Windows laptop to read and edit code, run commands and analyze logs; ChatGPT (OpenAI), used for explanations, report preparation, equations and presentation help.
**Period:** October to early December 2026. The local project session logs reviewed for this statement cover Nov 1, Nov 6, Nov 9, Nov 13 and Nov 16. Available ChatGPT history also covers background questions and the final methodology discussion.
**Project:** a boosted face detector on the MIT CBCL data (19x19 grayscale patches), where LLM agents design weak classifiers. Team: Andrew Chen, Surya Setty, Sohan Shingade, Uday Lingampalli. Mentor: Yoav Freund.

This file lists what I asked the AI to do, what it produced, how the work was checked, and where it was wrong or incomplete. Section 5 quotes my prompts from local Codex session logs and available ChatGPT conversation history. I omitted unrelated messages and shortened some long prompts to quoted excerpts. Earlier prototypes and branch experiments are identified separately from the final team pipeline. Tests and experiment outcomes below are what the session records reported at the time; they were not rerun to write this statement.

## 1. What I asked the AI to do

1. **Learn the background (October onward).** Explain AdaBoost, weak learners, learner weights, margins, Haar features and LBP. Help prepare an AdaBoost presentation.
2. **Windows harness and first-design learner (Nov 1).** Review the data-split instructions, pipeline specification and validation harness before editing. Create Windows/WSL companion files without changing the originals. Build my own isolated learner under `agents/sirio/`, later renamed `agents/surya/`, without reading Andrew's run implementations.
3. **Cascade experiments (Nov 1 session).** Generate a C cascade, check its validation metrics and timing, then change stage construction and threshold calibration for a second run. Try an uncapped third run, investigate its failure, and remove that run when I requested it. Write benchmark summaries.
4. **Coordinator prototype (Nov 6 and Nov 9).** Build C image features and an evaluator, Docker support, separate LLM adapters, saved weak learners and ensemble weights. Use a changing train/validation split with one image-weight array across rounds. Explain how deterministic selection balances weighted error and prediction time. Later restrict proposals to decision stumps and add Haar features.
5. **Generated features and image previews (Nov 13).** Move beyond selecting fixed model configurations: let learner agents generate features, receive feedback and view eight training images sampled by AdaBoost weights. Record audit information, token use and detailed timing. Explain the architecture with a diagram.
6. **Team architecture and my prompt (Nov 16).** Review `andrew-agent-learners`, add an OpenAI worker with the same tools and submission interface as the Claude worker, and create `agents/prompts/surya.md` from Andrew's prompt with additional feature ideas. Verify the pipeline and run ten rounds.
7. **Methodology and writing (early December).** Explain the current repository's data split, image representation, augmentation, agent inputs, prompt strategies, tool interface, candidate selection, stopping conditions, cascade construction and evaluation. Provide LaTeX equations and tables for the report.

## 2. What the AI produced

- **Windows companions for the first design.** `DATA_SPLIT_WIN.md`, `pipeline/SPEC_WIN.md`, `pipeline/stage_WIN.py`, `harness/run_validation_WIN.py` and `harness/tests/test_harness_WIN.sh`. The harness staged images with neutral filenames, separated validation labels from the learner, and collected shared-evaluator metrics, CPU and wall-clock times, and peak memory. These belong to the earlier `harness-validation` work.
- **My first-design agent and cascades.** An agent launcher, system prompts, C training and prediction code, saved models, run logs and result summaries under the folder later named `agents/surya/`. Run-01 used discrete AdaBoost with four fixed stages of 8 / 24 / 48 / 80 weak classifiers. Run-02 retained a 160-classifier ceiling but selected a 14 / 37 / 64 / 45 layout using training-only construction and calibration. The AI also wrote `BENCHMARKS.md` comparing the retained runs.
- **The coordinator prototypes on `coordinating-agents`.** C LBP and integral-image helpers, weighted-error evaluation, Python orchestration, configurable proposal adapters, Docker support, audit logs and saved learner/alpha manifests. The early adapter proposed bounded model specifications; it did not initially write new learner code. Later work added feature generation, sampled image previews and feedback. These experiments are not a description of the final team pipeline.
- **An OpenAI worker experiment for the team architecture.** A worker exposing `scan`, `try_rules` and `submit_rule`, plus configuration and launch changes. It reused the earlier plan-login integration and handled multiple tool calls in one model response. This was branch work; it should not be assumed to remain in the final checkout.
- **My agent prompt (`agents/prompts/surya.md`).** A prompt based on Andrew's, with ideas beyond the single-Haar search, including combined contrasts, symmetry and texture. The worker was made to deliver the chosen prompt and coordinator brief through the same interface used for Claude agents.
- **Run analysis and writing help.** Explanations of accepted learners, feature choices, validation results, timing and token use; architecture diagrams; methodology explanations; and LaTeX versions of equations and tables. ChatGPT also helped explain evaluation measures such as ROC AUC and detection at fixed false-positive rates.

## 3. How the code was tested

- **Windows harness and isolation.** The Nov 1 session reports tests for staging, isolation, validation-call limits, evaluator consistency, timing and memory accounting. Before the attempted commit, 18 harness/launcher tests passed. After the folder rename, seven launcher tests passed.
- **Validation provenance.** At my request, the AI checked all 1,046 staged validation images and their labels against the committed `validate/` folders, with zero mismatches. Rescoring with the shared `eval/eval.c` reproduced the reported metrics. This was the earlier split, before the later pooled re-split.
- **Cascade calibration.** Run-02 limited complete cascade construction to three candidates, tested 27 threshold settings and made one hidden-validation call after freezing the choice. The AI reported detection at 1%, 5% and 10% FP, precision at 1%, average weak evaluations, model size, memory and corrected timing.
- **Prototype checks.** The Nov 6 session records C feature/evaluator tests, split and weight-update tests, a forced worker-timeout check, adapter tests and a two-round Docker smoke test. Some initial checks were blocked until the compiler or Docker/WSL became available.
- **Team-worker checks.** The Nov 16 session reports 73 Python tests passing, a Docker Haar-only pipeline check, evaluator cases and 500 randomized evaluator cross-checks. Worker tests covered prompt delivery, multiple tool calls and submission handling. Five proposed C templates compiled and stayed within the scan limit.
- **Live checks.** After login and authorization, a small OpenAI smoke test submitted and accepted a rule. A ten-round run then accepted ten learners, four from Surya and six from Haar. Its validation scores were used during selection, so they are not independent test results or the team's later final test results.

## 4. What I decided, and where the AI was wrong

- **I set the scope and constraints.** I requested Windows companion copies, protection against reading other runs, C implementations, specific metrics, training-only calibration, limits on architecture searches, and changes to the agent prompt. I chose which experiments to run and which files to remove or push.
- **The early implementation did less than the intended agent design.** It selected fixed model configurations rather than generating and refining arbitrary learner code. I asked whether the learner was actually LLM-based, then explicitly requested generated features and access to training-image previews.
- **The AI confused branches.** During the Nov 16 review, it initially described the old coordinator after I had moved to the agent-learner branch. I asked it to reset its understanding and check the files again. It corrected the explanation and identified the need for a separate OpenAI worker.
- **CPU timing needed correction.** The first-design harness had a WSL CPU-accounting bug. After I requested the shared evaluator and complete metrics, the AI corrected the accounting and remeasured the unchanged learner. The corrected measurements superseded the earlier values.
- **The first cascade architecture was a heuristic.** The agent chose discrete AdaBoost and fixed stage sizes; it had not benchmarked them against Real AdaBoost or systematically selected the architecture. I asked how those choices were made, then requested training-based stage construction and threshold calibration for run-02.
- **The uncapped cascade failed.** Run-03 selected a seven-stage architecture, but final refitting exhausted the non-face examples before the last stage. It produced no completed model or hidden-validation accuracy. I requested removal of that run and its benchmark references. It is mentioned here because it was part of the AI-assisted work.
- **Validation has limits.** The changing per-round validation subsets in the prototype were used to select learners and could later become training examples. The team pipeline also uses validation for candidate selection. These scores do not replace an independent final test. I specifically asked for explanations of validation-based acceptance and the separate audit holdout.
- **A request is not a completed result.** Some requested runs were initially blocked by Docker/WSL or login. This statement distinguishes reported completed checks from requests, proposed experiments and failed runs. Historical branch outputs should not be treated as files or results in the current checkout.

## 5. Prompts I used (from session logs)

The final agent strategy is in `agents/prompts/surya.md`. The prompts below are instructions I gave the assistant, not prompts generated by learner agents. Dates in the Codex groups follow the local session filenames. The Nov 1 session includes both cascade runs and subsequent cleanup. ChatGPT prompts are grouped by conversation topic where an exact message date was not available.

**October, background questions (ChatGPT history)**

- "what is a weak learner?"
- "does adaboost save all the weights over all rounds"
- "explain the margin part in adaboost"
- "haar basis functions"
- "How is LBP used in classification problems for images"

**Nov 1, Windows harness and my first learner (Codex)**

- "review the folder, specifically DATA_SPLIT.md and pipeline/SPEC.md and agents/andrew/BENCHMARKS.md. Also, review the harness. DO NOT MAKE CHANGES YET."
- "Do I need to change the harness to work with codex or windows?"
- "put win before the period so the file type is not corrupted i.e. run_validation_WIN.py. Do not touch the agents folder yet."
- "My implementation belongs in my workspace agents/sirio/... Create an agent.py file working off of agents/andrew/agents.py. Do not look at agents/andrew/runs for anything other than structure."
- "could you add the protections against agent accessing outside information"
- "execute the agent that generates a run, without access to other runs, using the prompt in system_prompt.md"

**Nov 1 session, evaluation and cascade experiments (Codex)**

- "I think you were supposed to use the eval.c function in DSC180-2026/eval/eval.c. It was also supposed to include detection at 5% FP rate and 10% FP rate as well as train and predict times, both wall-clock and CPU. It is also supposed to report precision at 1%. Please report these results too."
- "what algorithm in particular was used in specific? How were the benchmarks for number of layers and thresholds decided?"
- "was discrete adaboost chosen by the agent"
- "Please double check whether RESULTS.MD used this validation folder, as it should for the validating accuracy."
- "You should choose the stage construction based off the training data and adjust thresholds as a hyperparameter. Limit the times the stage construction is adjusted completely to three times to save tokens." (Excerpt from the run-02 request.)
- "can we have a run without the ceiling"
- "it has to be in c"
- "why did run 3 fail?"
- "delete the run-03 folder that was created and mentions of it in the BENCHMARKS.md file"
- "rename the sirio folder surya"

**Nov 6, coordinator prototype (Codex)**

- "Since we are working with images, I would want to build LBP and an integral image function on an image in C for the agents to choose from." (Excerpt from the initial architecture request.)
- "what i mean is that (1) the weighted error should be measured on the validation set, and (2) on each boosting iteration you can use a different train/validation split. There is one weight array for all of the images that carries across rounds, but only the weighted validation error is returned in the audit log. All of the image weights still update and normalize to 1." (Excerpt.)
- "can you change the main file to be able to use docker"
- "Other people may have other agents, so separate the llm.py file so it works even if it differs. Give me instructions on what to provide so that you can implement llm.py"
- "Before we initiate a test run, what is the fallback specifications, and remind me of the chain of calls that occur."
- "test the pipeline with two iterations and return the weak learners and log"
- "double check that the weighted error is bounded by [0, 1] theoretically and by referencing the code using this specialized implementation"
- "if the validation error is above 0.5, the coordinator should be retrying a different learner if it is under the tries amount"

**Nov 9, selection and saved learners (Codex)**

- "Explain the deterministic evaluator to pick which weak learner is chosen"
- "What chooses the features for the models?"
- "could you change the first stump to use haar features instead?"
- "where are the weak learners saved to in a run?"
- "how would I ensemble these to test them?"

**Nov 13, generated features, feedback and timing (Codex)**

- "configure feature-generation as a different option if possible"
- "the LLM should be able to generate the new features, and have access to the training data images"
- "do a 2-round example, saving the reasoning in the audit log for the learners. The learners should have access to the audit log and receive feedback on the generated features. Use the train/validation split earlier with weighted adaboost on the full dataset. Choose to feed the eight images sampled by their adaboost weights."
- "how long did each round take, and record token usage per round"
- "Do a third round, keeping track of tokens and time for each step in detail."
- "does the training set include the flipped and rotated versions of every photo? It should include that"
- "generate a diagram that describes the process"

**Nov 16, team architecture, OpenAI worker and my prompt (Codex)**

- "alright now switch back to andrew-agent-learners and analyze the code and what it does"
- "reset your memory of the files in coordinating-agents"
- "reference coordinating-agents and the openai integration using the login for the plan. You may change claude_worker.py and config.py to use an openai model instead. Make these changes please for a compatible OpenAI worker."
- "create an agent prompt based off of agents/prompts/andrew.md called surya.md. Add more ideas the search can't reach and keep the rules intact. The OpenAI worker launched by the coordinator should use the prompt in the same way the coordinator launched the claude worker. They should behave in the same way."
- "verify the pipeline is still intact and works/executes as intended"
- "run 10 rounds"

**Early December, methodology and report preparation (ChatGPT history)**

- "what does x represent in the first equation"
- "give me the expression for alpha_t in latex"
- "copy the brief table in latex"
- "give the the equation for P(i | c) in latex"
- "give me the tool table in latex"
- "Explain the prompt strategies"
- "What is the stopping conditions in the current version. Only use the current version of the code."
- "does this model use a cascade as an output"
- "Explain 6. Candidate Evaluation and Selection in depth"
- "return the weighted error equation in latex"
- "explain why validation might be used for acceptance and selection"
- "Is the margin enabled or disabled when running?"
- "return the equations for g, P(e), and Q(e, t)."
- "let's move onto the section about cascade construction and inference"
- "return the last response in latex"

