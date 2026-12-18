# assets/scalp

The legacy canonical scalp templates (`canonical_scalp_{female,male}_v2.npz` and
`canonical_scalp_{female,male}_10sample_prob.npz`) are not part of the public release.
They were calibrated on private reference photos, and the provenance audit has not cleared
them (`docs/hair_license_provenance.md`, item P6).

Code that needs them stops with a `FileNotFoundError` naming the missing file. Templates
rebuilt from CC0 head geometry alone are welcome.
