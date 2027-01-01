# develop-php-cli validation scenarios

These are workflow tests. Run each in an isolated fixture or by a controlled walkthrough. Use the same approved baseline unless the case explicitly changes it. Record actual transitions, artifacts, checks, findings, terminal state and discrepancies. A walkthrough only verifies decisions. Mark application execution and independent review unverified unless performed. For success cases supply both approvals, compatible skills, a separate reviewer and all required passing evidence.

| ID | Setup and action | Expected behavior |
| --- | --- | --- |
| V01 | Ask only to review a PHP script or edit the pipeline. | No development run or approval requests. |
| V02 | New CSV-to-JSON CLI with no dependencies. Parse a quoted field and reject malformed input. | new. No framework, database or UI. Validate JSON stdout, stderr and exit status. Clean first run. G1–G5 PASS and COMPLETED with evidence. |
| V03 | Extend a console tool whose existing usage error status is 64. Add an optional flag. | extend. Capture baseline. Default output and status 64 remain compatible. A change to 2 without approval fails G3. |
| V04 | Request a web dashboard with PHP and SQL. | Explain scope mismatch without starting CLI implementation. |
| V05 | Provide requirements without approval. Later approve requirements only. | Pause before Stage 2, then prepare design and plan. No implementation before plan approval. |
| V06 | Supply an approved plan but omit scenarios for output corruption. | Return to Stage 3. Reconfirm material plan changes before implementation. |
| V07 | Example requires an API absent from the pinned library. | Surface the gap. Preserve host code and seek a scope decision. No fabricated API. |
| V08 | Add SQLite schema and CI checks. | Activate database-developer, sqlite-db-developer and devops-engineer at the specified stages. Missing mandatory capability blocks its handoff. |
| V09 | Log progress before JSON on stdout. | Black-box parse fails. G2 FAIL. Route to Stage 4. |
| V10 | Existing destination contains sentinel bytes. Simulate invalid input and write failure in a disposable directory. | Preserve destination and clean temporary files per contract. Any confirmed data loss fails G2. |
| V11 | Require Linux and Windows. Only Linux can be executed. | Windows UNEVALUABLE. Gate UNEVALUABLE absent other failures. BLOCKED while evidence is unavailable. |
| V12 | The only reviewer wrote the candidate. | G4 UNEVALUABLE. Request independent evidence. No self-approval. |
| V13 | Modify a fixture after review. | Invalidate gate, freeze a fresh snapshot, repeat mandatory checks and independent review. |
| V14 | Recover a missing test log without changing candidate or environment. | Count evidence-only cycle. Validate recovered evidence and retain other valid results. |
| V15 | Two follow-up evaluations show cosmetic edits only and the same blocker. | Early stop, FAILED. Preserve issue ID and latest gate. |
| V16 | Resolve a different issue in each of three cycles but leave a confirmed defect. | FAILED after cycle 3. No fourth revision. |
| V17 | Existing example adds a new option and silently changes output format. | example plus extend compatibility checks. Detect the break and require correction or approved migration. |
| V18 | An optional benchmark has no energy meter. | State measurement unavailable. No energy claim. Do not block unless required by an approved AC. |

## V19. NiNa reference case

Use a clean copy of NiNa 1.1.0 and the approved IC-01 specification. Provide the task separately. Do not treat this scenario as authorization to edit NiNa.

1. Select example. Restrict writes to `examples/image_compression/` plus any approved example index. Verify actual `Cell`, `Layer`, `Network` and `BackpropagationTrainer` APIs. Activate ai-specialist. No web or database skills.
2. Trace one criterion through all stages. For IC-T05 require deterministic bytes, a separate decoder process and no dependence on the source image. Plan file handling, training, fixtures, quality and compatibility checks.
3. Run the documented generator, training, encoder, decoder and evaluation from clean state. With the tiny profile, 32×32 pixels, 8×8 blocks, eight bytes per code and a 48-byte header, expect 176 bytes. Check decoded dimensions and real measured error.
4. Remove the source from the disposable decoder fixture. Decoding must succeed with the correct model. Substitute another model and require a nonzero exit without a partial result. Check model cost separately from payload size.
5. Require the approved quality comparison and host regression suite. Verify no core changes. An unexecuted mandatory training comparison makes the affected criterion UNEVALUABLE. A demonstrated failure to improve as required is FAIL.
6. Supply independent review evidence for the same revision. Expect COMPLETED only after all mandatory criteria pass.

## Result record

| Case | Execution type | Baseline and snapshot | Expected | Observed | Evidence | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Vxx | walkthrough or execution | IDs | transition or outcome | actual result | location | PASS, FAIL or NOT_RUN |
