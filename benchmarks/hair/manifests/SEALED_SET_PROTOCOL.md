# Sealed final test set — protocol

The sealed set belongs to the independent Phase B agent (`plan.md` /goal 18). Phase A never creates, reads
or evaluates it. This file fixes how it is made and used so that a result on it means something.

## Who may see what

| Data | Phase A (goals 00–12) | Phase B (goals 13–19) |
|---|---|---|
| `fit` views of development cases | fit and evaluate | fit and evaluate |
| `dev_validation` views of development cases | evaluate only; never an input to a fit, a loss, a threshold choice made per view, or a candidate selection | same |
| Sealed set | no access | create once, evaluate once per certification attempt |

The rear three-quarter views of Vela and Rex were visible while the legacy scripts were iterated and are
shown in earlier proof sheets. They are `dev_validation`, not sealed, and are never described as an
untouched test.

## Making the sealed set (Phase B)

1. Choose identities, grooms and views that appear in no development case, no commit of this repository
   and no earlier proof sheet: at least 12 identities across the supported styles, at least 4 of them
   unseen synthetic grooms with exact ground truth. If fewer independent examples exist, the release is
   labelled *limited*.
2. Store the files **outside every agent's checkout** (not under `moppet/`, `claude-moppet/` or any
   other worktree) and write case manifests in the format of `benchmarks/hair/manifests/cases/*.json`,
   with every view's split set to `sealed`.
3. Freeze before any tuning of the candidate: record, for the manifest file and for every file it names,
   the sha256 (the `hairbench freeze` / `hairbench verify` machinery does this) and commit **only the
   hashes** (`benchmarks/hair/manifests/sealed_<date>.sha256`), with the commit hash of the frozen
   candidate, the metric specification version and the thresholds.
4. Run the sealed evaluation once with `hairbench` at that commit. Publish every per-view number,
   including failures.
5. If the candidate fails, the exposed set is retired to development data and a fresh sealed set is
   selected for the next attempt. No tuning against a sealed set, ever.

## Guards in the code

* `hairbench.cases.load_case` is the only way the `hairbench` commands and `runs.py` read a case manifest.
  It runs `validate_case` and refuses the case if any view is in a split other than `fit` and
  `dev_validation`, or if a file is missing. (Until 2026-12-11 only `case-from-step0` validated; the other
  commands read the JSON directly.)
* `hairbench.runs.evaluate_strands` refuses to score a view in any other split, and refuses a fit view the
  case does not list as `fit`. A fit view that a run was not given is scored in its own group
  (`fit_left_out`), never with the `dev_validation` views.
* `moppet.hair.pipeline_v3.load_fit_inputs` refuses to load a view whose split is not `fit`.
* `hairbench.evaluate.summarize_views` refuses a view listed in two groups and never pools across groups.

What the code does not guard: these checks read the manifest. Nothing stops a person or an agent from
writing a sealed view into a manifest as `dev_validation`, or from reading a sealed image from disk. The
sealed set therefore has to be kept where the Phase A agent cannot read it (steps 1–2 above).
`evaluate-strands` on a strand file takes the fit views from the command line and records them as
"declared by the caller, not verified".
