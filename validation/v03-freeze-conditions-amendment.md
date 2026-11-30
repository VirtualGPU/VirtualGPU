# v0.3 freeze conditions amendment

Status: proposed. No v0.3 holdout predictions have been generated, and
all four holdout cohorts remain sealed.

LukeGus and ZacharyZcR, both project owners, agreed to option B and its
two conditions. This changes the freeze requirements after the RTX 4070
non-MMA rejection and the GB10 non-MMA result of not decided, before
any holdout prediction. It explicitly supersedes the non-MMA pass and
consequent profile ineligibility in item 3, its non-MMA check row and
the related post-result prohibition in [the #66 freeze-use amendment](v03-rtx4070-freeze-use-amendment.md#candidate-and-mechanism-gates),
and the corresponding GB10 pass requirement in the [preregistration](v03-preregistration.md#profile-and-holdout-freeze-prerequisites).
All other conditions and the recorded outcomes retain their original
force. [LukeGus's freeze decision](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7252375945), [selection of option B](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7252384496), [ZacharyZcR's agreement to both conditions](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7265438823)

Passing the non-MMA check is no longer required to freeze either
device. The specified profiles are eligible with respect to this
requirement only. The change takes effect upon merge and preserves
all other gates. The single non-MMA rate remains the v0.3 model.
The [mix study](../docs/results/analysis/v0.3-mix-issue-rate-static-result.md)
stopped at static qualification and moves to 0.4.0.

The release must include this disclosure verbatim.

> A failed freeze requirement was relaxed before any holdout prediction.

## Prediction profiles and known limits

| Device | Prediction profile path at the tag | SHA-256 |
| --- | --- | --- |
| RTX 4070 | `validation/v03-prediction-profiles/rtx4070-carry-over.json` (to be added in the separate binding PR) | `507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021` |
| GB10 | [`profiles/gb10-0.23.0.json`](../profiles/gb10-0.23.0.json) | `f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006` |

Keep the exact release-bound bytes at [`profiles/gb10.json`](../profiles/gb10.json)
and [`profiles/rtx4070.json`](../profiles/rtx4070.json). Those paths bind
the capture policies, AOT audit and sealed receipts. Their SHA-256
digests are `10625fa4832c864fcba4d81c9b99480e58f69c81644a9950083b702488442471`
and `3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91`,
respectively. [Manifest release](v03-manifest-release.json)

### RTX 4070

The third campaign failed ordinary full-suite qualification. It had
one valid round for `launch` and zero for `spill-latency`. The
one-campaign exception admitted 24 modes, each with five valid rounds
and a passing rule 3 result. The audit validated the bound reduction,
assembly and independent device and dispatch evidence. All four
carried fields remain provisional. They came unchanged from
`profiles/rtx4070.json`, revision `0.21.0-posthoc`, with the
capture-policy digest above.

| Excluded mode | Carried field |
| --- | --- |
| `launch` | `measured.overhead.launch_overhead_us` |
| `launch` | `measured.overhead.host_launch_overhead_us` |
| `launch` | `measured.overhead.per_cta_launch_latency_ns` |
| `spill-latency` | `measured.memory.spill_reload_latency_by_count` |

The registered same-device check rejected the measured non-MMA
field. Reading B predicted the FFMA/LOP3 mix rate 11.700454% higher
than measured, beyond the two-sided 10% limit. The field stays
provisional. Keep the rejection and all four carry-overs in the
freeze record, formal evaluation report and device result. The new
permission covers only the v0.3 freeze forecasts and the #66
prediction-only sensitivity analysis. R1, barrier predictions,
parameter selection and tuning remain outside this permission.
[One-campaign carry-over](../docs/results/analysis/v0.3-rtx4070-carry-over-amendment.md),
[third campaign](../docs/results/analysis/v0.3-rtx4070-profile-capture-attempts.md#third-campaign),
[registered checks and profile receipt](../docs/results/analysis/v0.3-rtx4070-check-results.md)

### GB10

The profile used five valid rounds in all 26 modes. It takes 25
passing modes from the second campaign and carries the 180 values
of `measured.memory.spill_reload_latency_by_count` provisionally
from `0.22.0-posthoc` (the GB10 capture-policy digest above).
Only `spill-latency` failed rule 3, with four flags and three allowed.
Device query and CTA dispatch came from a separate locked session.
The existing GB10 exceptions retain their original scope.

| Exception | Treatment |
| --- | --- |
| L2 rescan bistability, 0.75 to 1.25 times physical L2 | Excluded from rule 3 only, recorded as `bistable_band`. |
| L2 capacity sweep, 0.75 to 2.0 times physical L2 | Excluded from rule 3 only, recorded separately as `l2_near_capacity_unstable`. |
| Low-in-flight cold DRAM | Contiguous reads up to 256 KiB, strided reads up to 384 KiB, and active-SM targets 1 and 2 are excluded from rules 1 and 3. Rule 2 covers every list. The uncertainty covers both observed clusters. |
| Serial 1 KiB spill boundary | The 8, 32, 68 and 128 reload points are excluded from rules 1 and 3. Rule 2 covers every list. This exception did not clear the separate spill rule 3 failures. |

The second campaign used the registered P3a MLP capture option.
Retain the registered per-point clock and per-cycle provenance
and the rule-exception ranges. [GB10 capture protocol](../docs/components/long-launch-capture.md),
[registered exceptions](v03-preregistration.md#profile-and-holdout-freeze-prerequisites),
[second campaign](../docs/results/analysis/v0.3-gb10-second-full-capture.md),
[spill allocation redo](../docs/results/analysis/v0.3-gb10-spill-allocation-redo-result.md)

GB10's formal Plan A check is **not decided**. The full suite fell
one accepted `l2` round short after the permitted supplements. It
never reached rule 3, profile construction or scoring. The field
remains 8.5734 from `8450ba9`, whose historical check also remains
not decided. The earlier **descriptive** Reading B miss of +8.96%
on the mix illustrates the single-rate limitation. It carries no
formal verdict. [Plan A result](../docs/results/analysis/v0.3-non-mma-same-device-check-gb10-plan-a-result.md),
[earlier descriptive check](../docs/results/analysis/v0.3-non-mma-same-device-check-gb10.md)

## Freeze requirements and status at the draft baseline

The status below is as of `467df65`. A completed diagnostic report
can document a failed check, a known limit or an unavailable row.
Such a report fulfills a reporting requirement without establishing
that its mechanism passed.

| Requirement or open item | Status and evidence |
| --- | --- |
| Released split, historical novelty audit, candidate space, review and AOT inventory | **Met.** Use the published manifests, released policy digests, eligibility and all configuration rows as registered. Capture history and prediction-fit training are separate inventories. [Release procedure](v03-holdout-release-draft.md#inventory-and-approved-candidate-design), [manifest release](v03-manifest-release.json) |
| Four sealed cohorts with immutable receipts, approved capture and retry chain | **Met for capture.** All four cohorts are sealed. Preserve the original approval chain, failures, retries and separately approved recovery. Opening checks still remain due. [Four-cohort status](v03-preregistration.md#profile-and-holdout-freeze-prerequisites), [RTX 4070 status](v03-rtx4070-holdout-status.md) |
| GB10 profile capture, independent inputs and registered single-mode exception | **Met under the existing exception.** The full-suite record, query and dispatch, counts and provisional spill carry-over remain required. [GB10 profile](../profiles/gb10-0.23.0.json), [campaign](../docs/results/analysis/v0.3-gb10-second-full-capture.md) |
| RTX 4070 independently qualified full-suite profile | **Ordinary requirement unmet.** The existing #66 one-campaign exception already replaces it for this limited use. The other candidate requirements, including the 24 rule 3 passes, independent inputs, bound reduction, assembly, validation and provenance checks, **are met**. The old block from non-MMA is removed by this proposed change only. [Candidate rules](v03-rtx4070-freeze-use-amendment.md#candidate-and-mechanism-gates), [capture and checks](../docs/results/analysis/v0.3-rtx4070-check-results.md#capture-qualification-and-carry-over) |
| Non-MMA pass on both devices and resulting profile eligibility | **Unmet and explicitly relaxed by this proposal.** The RTX 4070 rejection and GB10 not-decided results stand. No scorer, threshold, new rate, replacement dataset or fresh run is authorized. [RTX 4070](../docs/results/analysis/v0.3-rtx4070-check-results.md#same-device-non-mma-check), [GB10](../docs/results/analysis/v0.3-non-mma-same-device-check-gb10-plan-a-result.md) |
| Mechanism rechecks | **Reporting met.** Both profile reports are available. Retain every unavailable row, the RTX 4070 independence or cancellation and stability checks, and the spill boundary as carried over and not rechecked on both devices. #66 specifies no separate mechanism pass. [GB10 recheck](../docs/results/analysis/v0.3-mechanism-recheck-gb10-0.23.0.md), [RTX 4070 recheck](../docs/results/analysis/v0.3-rtx4070-check-results.md#descriptive-mechanism-recheck), [baseline](../docs/results/analysis/v0.3-mechanism-recheck-baseline.md) |
| Port-floor decision and RTX 4070 F3 report | **Reporting met.** GB10 chose F3 by the registered comparison. The RTX 4070 F0/F3 recheck failed and is a known limit. #66 already requires publication rather than a pass and keeps the chosen core form. [F3 registration and GB10 result](../docs/results/analysis/v0.3-port-floor-merge-registration.md#result-f3-is-chosen), [RTX 4070 result](../docs/results/analysis/v0.3-rtx4070-check-results.md#f3-port-floor-recheck) |
| F-dep and the `ldmatrix` correction | **Cross-device gate unmet.** The preregistration excludes F-dep without a qualifying RTX 4070 win against F-max. The F-dep registration also pairs entry of F-dep and the `ldmatrix` correction, which is already on main. The separate `ldmatrix` registration calls for correcting the byte count and reporting the registered holdout comparison. Final scope needs an explicit owner disposition of the pairing before freeze. [F-dep](../docs/results/analysis/h7-fdep-registration.md), [`ldmatrix`](../docs/results/analysis/h7-ldmatrix-registration.md), [preregistration scope](v03-preregistration.md#mechanism-scope-draft) |
| Form c and near-L2 case reporting | **Independent cross-device qualification unmet.** A form-c pass was never a prerequisite for prediction freeze. The sealed test determines the standing of the existing change, with the registered six geometry flags reported descriptively and the near-capacity uncertainty kept open regardless of the verdict. [Preregistration](v03-preregistration.md#prediction-path-inventory), [near-L2 amendment](v03-holdout-near-l2-amendment.md) |
| Spill decision, boundary and executed counts | **Decision reporting met.** The scorer was not run for either GPU and the decision is not decided. Long-launch boundary validation and RTX 4070 executed counters are **unmet**. #66 does not require a spill verdict, new spill table or counter pass for prediction freeze. The roadmap still lists RTX 4070 counter capture and the dynamic count check as open v0.3 milestone work. Their treatment for milestone completion remains for the owners. The v0.3 core uses the static count. [Spill decision](../docs/results/analysis/v0.3-spill-decision-registration.md), [roadmap](../ROADMAP.md#030-close-the-known-model-gaps) |
| Launch and launch-cost work | **Ordinary RTX 4070 launch qualification unmet.** #66 already registers the carry-over and its required disclosure and sensitivity. Fresh WSL diagnosis or replacement measurements are outside the prediction freeze prerequisites and need their own registration. GB10's accepted launch mode uses the ordinary campaign rules. [Freeze-use amendment](v03-rtx4070-freeze-use-amendment.md#effect-of-the-carried-values-on-predictions), [roadmap](../ROADMAP.md#040-data-center-nvidia-ampere-and-hopper) |
| Other mechanism choices | **No additional measurement gate.** R1 stays off and its speed and cross-device gates belong to later work. Keep the stage sync convention with no adopted per-barrier field. Preserve the preregistered exclusions for H5, H1 and the H3/H4 proposals. The measured local-bandwidth results do not authorize replacing estimated fields for this freeze. Record the exact implementation scope in the final freeze. [Roadmap](../ROADMAP.md#030-close-the-known-model-gaps), [registered work outside the core](v03-preregistration.md#registered-work-outside-the-core) |
| Historical baseline fitting and exact implementation freeze | **Pending.** Freeze one learned fit per family, the same coefficients on both GPUs, and the eligible historical training inputs, their digests, feature builders and profile features. Preserve source, device and split, deduplicate the registered repeated sources, and exclude all v0.3 labels. Freeze the final scope, core, frontend, toolchain, source inputs and formal build ID. Existing v0.2 fit artifacts do not establish a v0.3 freeze. [Hardware and baselines](v03-preregistration.md#hardware-and-baselines), [freeze and release](v03-preregistration.md#freeze-and-release) |
| Reviewed prediction-path and score-code binding | **Pending and required before any prediction.** Merge the separate binding PR below. The original capture source and policy binding remains effective. [#66 binding](v03-rtx4070-freeze-use-amendment.md#prediction-profile-and-score-code-binding) |
| Clean tag, official forecasts and #66 sensitivity archive | **Pending.** Create the authorized clean `v0.3-final` tag after the registered prerequisites and binding PR. Generate the three methods for all four cohorts and both regimes, including unsupported and failed rows. Publish `v03-freeze-amendment.json` with UTC and digest bindings for the release, fits, profiles, seals, score code, formal forecasts and sensitivity archive. [Preregistration freeze order](v03-preregistration.md#freeze-and-release), [#66 freeze order](v03-rtx4070-freeze-use-amendment.md#prediction-profile-and-score-code-binding) |
| Opening, scoring and formal release | **Pending, after prediction freeze.** LukeGus must publicly approve opening on issue #27 after publication and identify the exact freeze. The subsequent `validation/v03-label-release.json` on origin/main must bind the same freeze. Verify all frozen inputs and sealed digests on the clean tagged checkout before parsing any label. Score once. The formal release requires separate project-owner approval. [Opening and tag authority](v03-rtx4070-freeze-use-amendment.md#authority-for-opening-and-tagging), [release procedure](v03-holdout-release-draft.md#freeze-scoring-and-opening) |

## Separate binding PR

Before generating any holdout prediction, independently review and
merge the PR required by #66. Add the exact RTX 4070 prediction
artifact at the path above without editing its bytes. Verify each
prediction profile's path and digest from the tagged tree and bind
them to the formal archive. Bind the reviewed score snapshot as
`score_code_commit` and verify it against the clean tagged checkout.
Today [`verified_freeze`](v03_score.py) hardcodes
`profiles/{device}.json` and uses the earlier manifest release's
`code_commit` for its scoring-code comparison. Change the scoring
binding while retaining the released capture chain and its
capture-policy checks. Keep the formal and sensitivity archives
separately digest-bound and feed only the formal archive to scoring.

Cover the binding with CPU fixtures for changed profile bytes, path
substitution, policy/prediction swaps, missing or mismatched score
commits, an unclean or different tag, and swapped or mismatched archive
digests. Retain the existing tests for the capture approval chain
and opening order. These are future implementation steps. This
amendment adds no code, profile artifact, tag or prediction.

## Sensitivity and decisions

Keep all twelve #66 launch sensitivity scenarios on RTX 4070 GEMM
and attention, warm and clean-cold. Scale each of the three carried
launch values separately by 0, 0.25 and 4, then scale all three
together by those same factors. Hold all other fields, uncertainty,
model, IRs, cases, draws and historical fit coefficients fixed.
Freeze the sensitivity archive with the official predictions before
opening. Report latency, ranks, shortlists and pair prediction
changes without labels. Keep the spill table fixed, disclose the
absence of a reliable perturbation range and identify forecasts
that use spill. Sensitivity has no effect on the official forecast,
case inclusion, model choice or verdict. [#66 sensitivity rules](v03-rtx4070-freeze-use-amendment.md#descriptive-sensitivity-and-freeze-order)

The four cohorts, manifest eligibility, hardware-eligible oracle,
warm and clean-cold regimes and scoring remain as registered. Both
families and both cache regimes must pass on a device. Keep the
median Kendall tau-b margin of at least 0.05 over each baseline,
mean top-five regret at most 1% and at most 0.5 percentage points
above either baseline, and the missing-core-shortlist rule. Pair
judgments use the existing 5% resolution band. Publish the registered
per-case and aggregate metrics and status counts.
[Registered decisions](v03-preregistration.md#decisions)
