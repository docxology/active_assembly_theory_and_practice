# Numerical and reader interfaces

The distribution is `active_assembly_theory_and_practice`. Its
[packaging configuration](../../pyproject.toml) installs the `src` package and
requires Python 3.11 or later. Selected convenience names resolve lazily via
[the package initializer](../../src/__init__.py). The interfaces below cover
categorical calculations on supplied observation IDs and readers for local
publication artifacts.

## Categorical temporal inference

The [temporal model](../../src/temporal_model.py) specifies `A` as observation
by state, `B` as next state by current state, and `D` as the initial state
prior. Label counts determine the dimensions. The validator requires finite,
strictly positive values, normalized columns for `A` and `B`, and a
normalized `D`. The inference functions validate and admit the parameters
before processing nonempty, in-range integer observation IDs.

| Interface | Result |
| --- | --- |
| `forward_filter(observation_ids, model)` | `FilterResult` includes per-step predicted priors and filtered posteriors, final posterior and label, and cumulative marginal log evidence. |
| `forward_backward(observation_ids, model)` | `SmoothingResult` includes the per-step smoothed posteriors and their most probable state labels. |
| `viterbi_decode(observation_ids, model)` | The most probable joint state path as a tuple of labels and its joint log probability with the observations. |

The filter and smoother results provide `to_dict()` projections. The Viterbi
score describes one path. Filtering reports the log marginal likelihood.
Use the [statistics guide](../statistics.md) for interpretation of reported
metrics and uncertainty.

## Publication artifact readers

The [DOCX validation module](../../src/docx_validation.py) exposes
`docx_render_payload(project_root)` for inspecting the generated Office
artifact and its source bindings. `validate_docx_render_payload(payload)`
returns validation messages. `validate_docx_render_receipt(project_root)`
returns freshness errors for its associated receipt. The
[generated edition map](../document_rendering.md#generated-edition-and-receipt-map)
names the current artifact and receipt paths.

Use the [pinned Template reader](../document_rendering.md#pinned-template-verification)
to replay the released manuscript from retained inputs. The
[release guide](../release.md) explains the published bundle and the
[verification guide](../verification.md) identifies separate gates.
