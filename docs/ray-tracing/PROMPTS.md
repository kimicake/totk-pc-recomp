# Ray-tracing implementation prompts

Choose a stage and its prerequisites from the [stage index](README.md). Replace `STAGE_ID` with a stage such as `RT02`, `TASK_ID` with a task such as `RT02-A`, and `TEST_SETUPS` with the available GPU, driver, platform, game version, and replay configurations.

Use a normal message for one task or one review. Use `/goal` for a stage that needs repeated implementation, measurement, and repair. Submit each goal command as one message in the project chat. The command points to the procedure below so the full instructions stay available across turns. [OpenAI guide to Codex goals](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex)

## Implement one task

```text
Implement TASK_ID from docs/ray-tracing/README.md and its linked stage. Follow Preflight and Evidence in docs/ray-tracing/PROMPTS.md. Inspect the current code, tests, local changes, and prerequisite evidence. Run the task's focused checks and applicable contribution checks. If a check fails, reproduce the failure, repair the confirmed defect within this task, and rerun the affected checks. Report the observed result and any missing evidence. End after this task.
```

## Implement one stage in goal mode

```text
/goal Bring STAGE_ID to a reviewable ray-tracing candidate. Follow the Stage loop in docs/ray-tracing/PROMPTS.md. Complete the goal when all required stage checks pass and three consecutive fresh independent reviews find no confirmed defect in the same candidate. Keep work within STAGE_ID.
```

## Verify and repair a stage in goal mode

```text
/goal Verify the existing STAGE_ID candidate on TEST_SETUPS. Follow the Stage loop and the Verification-only scope in docs/ray-tracing/PROMPTS.md. Complete the goal when required scenarios pass on the named setups and three consecutive fresh independent reviews find no confirmed defect in the same candidate. Limit changes to reproduced defects affecting STAGE_ID.
```

## Review one stage

```text
Review STAGE_ID read-only using its stage spec, current candidate diff, and evidence at build/ray-tracing/STAGE_ID.md. Follow Independent review in docs/ray-tracing/PROMPTS.md. Identify the candidate, checks reviewed or rerun, and confirmed defects with reproduction and code locations. List unverified claims separately. Return whether the candidate has a confirmed defect and which required checks lack evidence.
```

## Resume interrupted work

For a paused goal, use `/goal resume` or the resume control in the existing chat. Use the message below to add context or to resume work in a new chat alongside the appropriate stage command. [Codex goal controls](https://learn.chatgpt.com/docs/long-running-work)

```text
Resume STAGE_ID at the first incomplete task or failed check. Read its stage spec, build/ray-tracing/STAGE_ID.md, and the current diff. Reconcile changes with the recorded candidate and rerun the smallest checks needed to establish current state. Reuse evidence that still matches. Reset the review count if the candidate changed. Continue the same stage under the existing goal when it is active.
```

## Stage loop

1. **Preflight.** Read `AGENTS.md`, the stage and index, the named source and tests, [contribution checks](../../CONTRIBUTING.md#checks-by-what-you-changed), and the [game run guide](../agents/running.md). Inspect the current revision and local changes. Preserve unrelated work. Check the evidence for each prerequisite before relying on it. Identify the expected outcomes, test setups, and budgets before modifying the frame path.
2. **Implement and verify.** Pick the first eligible incomplete task in letter order. Make the smallest change that satisfies it. Build and run focused checks and the corresponding stage acceptance scenarios. For a failure, identify whether it reproduces on the baseline, which input or code path causes it, and what would distinguish the next hypothesis. Repair confirmed in-scope defects, then rerun the reproducer and affected checks. Continue to the next eligible task after recording the result.
3. **Run the stage checks.** Apply the whole stage's acceptance checks to the current candidate. For runtime work, run `--selftest`, the probes listed for the changed code, and the focused synthetic checks before game runs. Verify raster fallback with the feature disabled or unavailable. For rendering work, compare the matched scene and frame with Vulkan validation. For frame-path work, measure separate quiet runs with prepared shaders and the [performance protocol](../../CONTRIBUTING.md#performance-measurements). Record visual coverage and raster fallback alongside timing and VRAM.
4. **Review and repair.** When all required checks pass, run [independent review](#independent-review). Reproduce confirmed findings, repair in scope, rerun affected checks, and start a fresh review. Count three consecutive clean reviews of the same candidate. Reset the count after a confirmed defect or a change to the implementation, fixtures, or acceptance criteria.
5. **Continue or finish.** At each continuation, reopen the evidence and diff and take the next unfinished action. If a check is unavailable, finish other eligible work and record what would unblock it, such as a supported GPU, game build, or review. A missing check or reviewer leaves the completion gate open. When no actionable work remains, report the blocker with the attempts made and the exact input needed. Complete the goal only when all required checks and the review gate pass. Hand off the results, review references, tested configurations, and remaining unsupported cases. Keep follow-on stages and publishing outside this goal.

### Evidence

Keep the checkpoint in ignored `build/ray-tracing/STAGE_ID.md`. Update it after each task, check, or review so another turn can continue from observed results.

- Record the stage, active task, base revision, and a fingerprint of the candidate's scoped inputs, including new source and fixture files. Tie each review to that fingerprint.
- For each check, record the command, game build, GPU and driver, settings, expected and observed result, and local artifact path. For timing, include scene, world-time window, resolution, replay mode, and repeated-run results.
- Give each required check a result of passed, failed, or unverified. Store the blocker and next action for failed or unverified checks. Keep captures, dumps, saves, and any game-derived artifacts in the ignored locations required by `AGENTS.md`.

### Independent review

Use a fresh read-only subagent for each review if available and permitted, or use a fresh reviewer supplied by the owner. Give the reviewer the exact candidate, stage spec, and evidence. Have the reviewer inspect source, diff, and tests for missing acceptance coverage, fallback behavior, Vulkan synchronization and lifetime errors, gameplay readback changes, and applicable performance regressions. Have them rerun focused checks where practical and report confirmed findings with reproduction. Count only independent reviews tied to the current candidate. A self-check is useful evidence for the stage checks.

### Verification-only scope

Start with the existing candidate. Map the stage's applicable acceptance checks to the named setups and scenes. Run baseline and candidate with the same save copy, inputs, game version, and settings except for the switch under test. Match scene and world time before comparing results. Confirm what actually ran, including pass or effect coverage. Use original synthetic fixtures for logic and real supported hardware for hardware claims. Change code only after reproducing a defect within this stage. When code changes, rerun every scenario affected by that change before restarting review.
