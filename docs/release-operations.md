# Release operations — owner-approved v0.1.0

The owner approved the license, version, integration, model distribution and
publication. Original research and RC1 results are historical evidence.
Use a merge commit to preserve history. Main push, PR and manual CI triggers
run locked profiles; full browser checks run for trusted pushes/manual runs,
while dependency scanning also runs on PRs. Dependencies with findings or
skips fail closed. Action references remain full commit SHA pins.

The initial release job is a one-time transition from original main
81476b587b4d410fdca8cdb28c6dce271e4b0d9d, only on main push, after
the six profile jobs, real-model browser and dependency audit succeed.
It publishes v0.1.0 at that tested commit, via a draft then publication,
using contents:write only in the isolated release job. No automatic future
version publication or package-index upload. Release models are separate
from the wheel; subsequent CI retrieves the release binaries rather than
depending on expiring training artifacts. Each binary remains hash-pinned.
The workflow refuses to overwrite an existing release; recovery of a failed
draft requires owner review. No force pushes or deletion of phase branches.

Main branch protection is recommended: require PRs and stable CI checks,
block force pushes/deletion, and restrict write tokens. Repository admin
settings are separate from workflow source and may require manual action.
