# PHP CLI Development Pipeline

**ID:** develop-php-cli  
**Status:** Draft 1.0. End-to-end validation pending.

Deliver a PHP command-line application, a substantial CLI extension, or an executable example of a library. The deliverable includes runnable commands, automated tests, usage documentation and evidence for the approved scope.

## Activation and Exclusions

Activate when the user requests this pipeline by name or supplies this file for authorized development. Reading, evaluating or editing this workflow does not activate it. Exclude standalone reviews, isolated fixes, web applications, general library development and pipeline maintenance. Treat a CLI that consumes a library as a CLI project.

Do not publish, deploy, install globally, change production data, send messages or create external issues as part of this workflow. Use disposable fixtures and authorized local services. Never execute destructive commands against user data to demonstrate behavior.

## Modes

Select one mode from the requested deliverable. Record the reason. Ask only if ambiguity materially changes scope.

| Mode | Entry evidence | Required outcome |
| --- | --- | --- |
| new | Authorized destination, purpose, users and constraints. Inspect any existing files. | A runnable entry point, documented setup and a clean first run in an isolated directory. Preserve unrelated files. |
| extend | Existing CLI, baseline revision or content manifest, current help, representative invocations and available regression results. | Verified change and compatibility evidence for existing flags, defaults, output, exit codes, formats and side effects. Identify and approve any intentional breaks with migration instructions. |
| example | Host library revision, example conventions, public API and intended learning outcome. Applies to new and existing examples. | A reproducible demonstration using the actual library. Include setup, minimal input, expected observable result, interpretation and limitations. For an existing example apply extend compatibility checks too. |

In example mode confine changes to the agreed example directory and explicitly approved integration files such as an example index. Use the host autoloader and public interfaces. Do not duplicate library algorithms, modify library internals, require a framework or add global dependencies to make a demo work. If a missing API blocks the example, document the gap and offer a separate change or a narrower approved demonstration. Keep generated output, models and large datasets out of version control unless explicitly included. Provide a small offline fixture when the task allows it. Separate a fast smoke test from expensive training or benchmarks.

## Skill Dependencies

Load the actual instructions in the intended executor and verify the relevant capability before each handoff. Names alone do not establish availability. Use the following mandatory skills.

| Skill | Stages | Responsibility |
| --- | --- | --- |
| requirements-analyst | 1 | Scope, requirements, acceptance criteria, assumptions and readiness |
| architect | 2 | Command contract, boundaries, data flows, decisions and risks |
| php-developer | 2, 4 | PHP runtime compatibility, implementation and error handling |
| implementation-planner | 3 | Ordered tasks, dependencies and verification conditions |
| test-scenario-writer | 3 | Traceable positive, negative and boundary scenarios |
| test-writer | 4 | Automated tests and deterministic fixtures |
| code-reviewer | 5 | Independent review of the frozen changes and tests |

Add these skills only for the corresponding approved work. Record triggers and exclusions.

- `database-developer` — 2, 4 for relational schema or database integration. Add `sqlite-db-developer` for SQLite. Add `mariadb-administrator` for MariaDB administration or recovery work.
- `devops-engineer` — 2–5 for changes to CI or environment automation.
- `ai-specialist` — 2–4 for training, inference design or model evaluation. Define data splits, reproducibility, baselines and quality measures. Calling an existing CLI with fixed sample data alone does not trigger this dependency.
- `technical-documentation-specialist` — 4 for a substantial separate guide. The ordinary README remains mandatory without this skill.

No alternate skills are assumed. Missing or incompatible mandatory capabilities block the affected transition. Continue independent authorized work where possible. Keep optional tooling optional.

## Priority and Conflict Resolution

Follow governing instructions and permissions. Resolve project decisions in order of safety and data integrity, approved scope and compatibility, repository contracts, verification needs, then preferences. Skill defaults do not justify introducing web infrastructure, a database, Composer or a new coding framework. Report unresolved mandatory conflicts with the exact affected requirements and request only the necessary decision.

## Entry Points

Begin at Stage 1 with authorization, project location, intended use, expected inputs and outputs, and a baseline for existing code. Inspect repository instructions, PHP constraints, dependencies and tests. Reuse a supplied specification and existing approvals where they cover the same scope and revision. Ask only about material gaps. Record unknown runtime claims as unverified.

Confirm requirements before Stage 2 and the plan before Stage 4. Honor explicit prior approvals or user authorization to proceed through these gates. Readiness alone does not establish approval. When an approval is missing, present the specific artifact and pending decision. On continuation verify the baseline, decisions and handoffs before reusing them. Return to the earliest invalidated stage.

## Stages and Handoffs

Use concise Markdown in the conversation or agreed project artifacts. Keep stable IDs and locations. Each producer supplies scope, inputs, output, unresolved issues and evidence. The next stage checks completeness and consistency before consuming it. Scale the artifacts to the project. A small example can use a single table.

### 1. Requirements

Identify mode, users, workflows, allowed changes, platforms, PHP versions, extensions, dependencies, data ownership, external effects and exclusions. Assign R-IDs and observable AC-IDs including failure behavior. Specify measurable targets only when supported by the task. Identify representative fixtures, essential checks and any optional experiments. Record approvals, open questions and scope boundaries. Exit on confirmed, testable requirements.

### 2. Architecture and CLI contract

Map R-IDs to components and decisions. Separate argument parsing and presentation from application logic and I/O. Prefer existing project conventions. Document the following where applicable.

- Invocation, subcommands, positional arguments, flags, types, defaults, conflicts, repeated options, unknown arguments, help and configuration precedence.
- Input source, encoding, binary layout, framing, output schema, ordering, units and exit status. For a new contract default to 0 on success, 2 on usage errors and 1 on runtime failure. Preserve existing contracts in extend mode.
- Keep machine-readable or binary stdout free of logs and progress. Send actionable diagnostics to stderr. Never log secrets. Define non-interactive behavior, including missing input, without waiting for an unexpected prompt.
- Working directory, script-relative resources, user paths, overwrite policy, temporary files, partial writes, cleanup and safe failure. Define size limits before allocation. For external programs prefer argument vectors and check status. Document any required environment permissions.
- PHP CLI version range, extensions, autoloading, OS-specific behavior and dependency setup. Include packaging, migrations, concurrency or streaming only when relevant.

For example mode map each demonstrated step to the host API and identify what remains example-specific. Verify actual signatures before planning. Exit with a consistent command contract and risk list.

### 3. Implementation and test plan

Produce T-IDs with dependencies, affected paths and completion criteria. Derive S-IDs for each AC independently of implementation tasks. Link R → AC → T and S → expected evidence. Include setup, invocation, expected stdout, stderr, status and filesystem effects. Define the runtime matrix, baseline comparison, regression suite and precise exclusions. Resolve coverage gaps before plan approval.

### 4. Implementation

Implement approved tasks and tests. Reuse host conventions and keep dependencies minimal. Provide help, a README with copyable commands, sample inputs, expected results, troubleshooting and cleanup. Use isolated temporary directories for tests. Include black-box execution of real entry points alongside focused logic tests. Do not alter reference outputs merely to make tests pass. Run local checks and capture commands and failures.

Freeze the candidate before Stage 5. Record baseline, revision plus dirty diff and untracked deliverables or an equivalent file manifest with content digests. Include source, tests, fixtures, dependency locks, configuration and instructions affecting the result. Keep generated logs outside this snapshot.

### 5. Independent review and verification

Give a separate reviewer the frozen candidate, baseline, contracts and traceability map. Require independent judgment from a reviewer who did not author the changes. A separate authorized agent or human reviewer may provide it. Self-review is insufficient. The reviewer reports findings with stable IDs, locations, impact, evidence and limitations. Review CLI misuse, processing correctness, data integrity, resource handling, compatibility and test coverage. Do not edit the candidate during review.

Run verification against the same snapshot. Review and verification can proceed independently. Capture each branch as complete, incomplete or blocked with evidence. Verify applicable items:

1. Syntax of changed PHP files, supported PHP CLI configurations and extensions, dependency setup and existing regression suite.
2. Help, successful invocation, missing or invalid arguments and runtime failure. Assert exit status and both streams separately. Parse structured output or compare binary bytes where applicable.
3. Run documented commands from a clean fixture location. Check paths with spaces, a different working directory, empty and malformed inputs, file collisions and preservation of existing data where relevant.
4. Run mode-specific checks from the Modes table. For examples demonstrate a real library call and reproduce the documented result without hidden local artifacts. For persisted output verify consumption in a separate process.
5. For approved quality or performance claims record environment, baseline, inputs, repetition policy, units and actual measurements. Mark unavailable measurements explicitly.

Record exact commands or a reproducible harness, tool versions, expected and observed results, evidence locations and limitations. Do not invent successful executions. Compare pre-existing failures against the baseline. An unresolved mandatory check cannot pass merely because it also failed before.

## Quality Gate and Revision

Evaluate G1 scope and traceability, G2 runtime and functional tests, G3 mode-specific behavior and documentation, G4 independent review, and G5 snapshot and evidence consistency. All five criteria are mandatory. For each underlying check record PASS, FAIL, UNEVALUABLE or NOT_APPLICABLE. Justify exclusions by approved scope. Missing execution, reviewer or necessary environment gives UNEVALUABLE. Confirmed violations give FAIL. Optional suggestions do not block acceptance. Aggregate checks per criterion and then criteria overall. FAIL takes precedence over UNEVALUABLE, then PASS. Never aggregate an empty set of applicable mandatory checks as PASS.

Return scope issues to Stage 1, design to 2, coverage or task gaps to 3, code, tests and docs to 4, and evidence issues to 5. Reconfirm materially changed requirements or plans. Invalidate dependent artifacts. After a candidate change freeze again and repeat review and mandatory checks. For evidence-only corrections reuse valid evidence solely for the unchanged snapshot and conditions.

Allow three revision cycles after the initial evaluation. Each follow-up evaluation counts, including evidence-only work. Record issue IDs, actions and verified outcomes. Stop early after two consecutive cycles without material progress on remaining blockers. Do not consume cycles while simply waiting for input.

## Termination

- COMPLETED — all deliverables, required approvals and gate PASS.
- FAILED — revision limit or early stop reached with unresolved gate issues. This takes precedence over BLOCKED.
- BLOCKED — required decision, authorization, skill, independent reviewer, environment or evidence unavailable.
- INTERRUPTED — execution ended for another reason.

Report the current gate separately as PASS, FAIL, UNEVALUABLE or NOT_RUN if no evaluation exists for the current snapshot. Never imply publication or production readiness.

## Final Report

State mode, run and gate states, approvals, baseline and snapshot, executed stages, artifact paths, exact invocation and cleanup, check and criterion results, traceability, review findings, revisions, limitations and missing evidence. Distinguish observed results from expected ones. Include the learning outcome in example mode and migration notes in extend mode.

## Pipeline Validation

Use [validation scenarios](./references/validation-scenarios.md) to evaluate this workflow. These scenarios are separate from application acceptance tests.
