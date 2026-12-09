# Ray-tracing implementation prompts

Choose a stage and its prerequisites from the [stage index](README.md). Replace `STAGE_ID` with a stage such as `RT02`, `TASK_ID` with a task such as `RT02-A`, and `TEST_SETUPS` with the available GPU, driver, platform, game version, and replay configurations.

Use a normal message for one task or one review. Use `/goal` for a stage that needs repeated implementation, measurement, and repair. Submit each goal command as one message in the project chat. The command points to the procedure below so the full instructions stay available across turns. [OpenAI guide to Codex goals](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex)

## Implement one task

```text
Implement TASK_ID from docs/ray-tracing/README.md and its linked stage. Follow Preflight and Evidence in docs/ray-tracing/PROMPTS.md. Inspect the current code, tests, local changes, and prerequisite evidence. Run the task's focused checks and applicable contribution checks. If a check fails, reproduce the failure, repair the confirmed defect within this task, and rerun the affected checks. Report the observed result and any missing evidence. End after this task.
```

## Implement one stage in goal mode

```text
/goal Bring STAGE_ID to a reviewable ray-tracing candidate. Follow the Stage loop in docs/ray-tracing/PROMPTS.md. Complete the goal when the same candidate fingerprint has three consecutive clean independent reviews and passes final acceptance. Keep work within STAGE_ID.
```

## Verify and repair a stage in goal mode

```text
/goal Verify the existing STAGE_ID candidate on TEST_SETUPS. Follow the Stage loop and the Verification-only scope in docs/ray-tracing/PROMPTS.md. Complete the goal when the same candidate fingerprint has three consecutive clean independent reviews and passes final acceptance on the named setups. Limit changes to reproduced defects affecting STAGE_ID.
```

## Review one stage

```text
Review STAGE_ID read-only using its stage spec, current candidate diff, and evidence at build/ray-tracing/STAGE_ID.md. Follow Independent review in docs/ray-tracing/PROMPTS.md. Identify the candidate and the checks reviewed or rerun. Report confirmed defects with reproduction and code locations, along with any missing screening evidence. Identify which required checks are scheduled for final acceptance and which lack a plan.
```

## Resume interrupted work

For a paused goal, use `/goal resume` or the resume control in the existing chat. Use the message below to add context or to resume work in a new chat alongside the appropriate stage command. [Codex goal controls](https://learn.chatgpt.com/docs/long-running-work)

```text
Resume STAGE_ID at the first incomplete step of the Stage loop. Read its stage spec, build/ray-tracing/STAGE_ID.md, and the current diff. Verify the recorded fingerprint and reuse evidence that matches the candidate and test setup. If the candidate still has three clean reviews and final acceptance is pending, continue with the first outstanding acceptance check. Reset the review count if the candidate changed. Continue the same stage under the existing goal when it is active.
```

## Stage loop

1. **Preflight.** Read `AGENTS.md`, the stage and index, the named source and tests, [contribution checks](../../CONTRIBUTING.md#checks-by-what-you-changed), and the [game run guide](../agents/running.md). Inspect the current revision and local changes. Preserve unrelated work. Verify prerequisite evidence. Identify the expected outcomes, test setups, and budgets before modifying the frame path.
2. **Implement and check each task.** Pick the first eligible incomplete task in letter order. Make the smallest change that satisfies it. Build and run the task's focused checks. Use the smallest gameplay reproducer when a task or diagnosis needs live evidence. Compare failures against the baseline as appropriate, isolate the responsible input or code path, and repair confirmed in-scope defects. Rerun the reproducer and affected focused checks. Record the result before taking the next task.
3. **Screen and fingerprint the candidate.** For runtime work, run `--selftest`, the relevant runtime probes, and focused synthetic fixtures. For gameplay-dependent work, run one short matched scenario with evidence that the feature activates, its riskiest visual behavior works, and timing shows no gross slowdown. Keep the capture and rough timing for review. Before requesting reviews, record the full required acceptance matrix, test setups, expected outcomes, and budgets. Fingerprint the candidate inputs and identify the build and prepared shaders.
4. **Get three clean independent reviews.** Once screening passes, give three fresh [independent reviewers](#independent-review) the same fingerprint, diff, screening evidence, and acceptance plan. Run them in parallel when available. Count clean reviews only for that fingerprint. A confirmed finding resets the streak, including any other results in that batch. Reproduce it, repair in scope, rerun the affected screening checks, and start a fresh streak. Changes to implementation, fixtures, or acceptance criteria also reset the streak.
5. **Run final acceptance.** At 3/3, verify the fingerprint and run the full required stage checks on that candidate. Compare matched scenes and frames with Vulkan validation where applicable. Verify raster fallback with the feature disabled or unavailable. For frame-path work, run separate quiet benchmarks with prepared shaders under the [performance protocol](../../CONTRIBUTING.md#performance-measurements). Audit raw captures and timing receipts for scene and world-time match, effect and fallback coverage, hitches, VRAM, and the stage budgets. If a run is invalid, record why and retry that check on the same fingerprint. A valid acceptance failure, including a budget miss, resets the streak. Reproduce and repair the failure, then return to screening and review before running final acceptance on the repaired candidate.
6. **Continue or finish.** On resume, reconcile the checkpoint with the current diff and fingerprint. Reuse passing evidence that matches the fingerprint and test setup. Continue at the first incomplete step. At 3/3 with final acceptance pending, run the outstanding acceptance checks using the reviewed candidate. If a required check or reviewer is unavailable, finish other eligible work and record the attempts and the exact input needed to unblock the goal. Complete the goal only when the same fingerprint has three clean reviews and passing evidence for every required check. Hand off the results, review references, tested configurations, and remaining unsupported cases. Keep follow-on stages and publishing outside this goal.

### Evidence

Keep the checkpoint in ignored `build/ray-tracing/STAGE_ID.md`. Update it after each task, check, or review so another turn can continue from observed results.

- Record the stage, active task, base revision, and fingerprint of the candidate's scoped inputs, including new source and fixture files. Tie screening, reviews, and final acceptance to that fingerprint.
- Record elapsed time for implementation, screening, independent review, and final acceptance. Include the short gameplay probe in screening and count overlapping reviews once. Use these timings to measure the new order on the next scheduled stage.
- For each check, record the command, game build, GPU and driver, settings, expected and observed result, and local artifact path. For timing, include scene, world-time window, resolution, replay mode, and repeated-run results.
- Record required checks as passed, failed, or unverified. In the checkpoint, mark unrun final acceptance checks as pending. Record the blocker and next action for failed or unverified checks, with a reason for any invalid attempt. Keep captures, dumps, saves, and any game-derived artifacts in the ignored locations required by `AGENTS.md`.

### Independent review

Use a fresh read-only subagent for each review if available and permitted, or use a fresh reviewer supplied by the owner. Verify the candidate fingerprint before and after review. Inspect the stage spec, source, diff, tests, screening evidence, and acceptance plan. Check coverage of required scenarios, fallback behavior, Vulkan synchronization and lifetime, gameplay readback, and likely performance regressions. Rerun focused checks where practical. Report confirmed findings with reproduction and code locations, and flag gaps in the acceptance plan. Treat planned gameplay and benchmarking as pending evidence for final acceptance. Count only independent reviews tied to the current fingerprint.

### Verification-only scope

Screen the existing candidate and map the applicable acceptance checks to the named setups and scenes. Use the same save copy, inputs, game version, and settings for baseline and candidate except for the switch under test. Match scene and world time and confirm what ran, including pass or effect coverage. Use original synthetic fixtures for logic and supported hardware for hardware claims. Change code only after reproducing a defect within this stage. After a repair, rerun affected screening checks before restarting review. Run the full required scenarios during final acceptance after three fresh clean reviews of the repaired candidate.
