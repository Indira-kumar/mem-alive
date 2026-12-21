# Publishing `mem-alive`

The [release workflow](../.github/workflows/release.yml) builds the `main` commit selected at dispatch time. A manual run builds and verifies both distributions by default. PyPI publication requires explicitly enabling the `publish` input. The required `version` input sets the version in both distributions for that run.

## One-time setup

1. In GitHub **Settings → Environments**, confirm the existing `pypi` environment is restricted to the `main` branch. The environment also supports required maintainer approval.
2. In the existing [PyPI `mem-alive` project](https://pypi.org/project/mem-alive/), verify or add the [Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) under **Manage → Publishing** with owner `Indira-kumar`, repository `mem-alive`, workflow filename `release.yml`, and environment `pypi`. Authentication uses GitHub OIDC.

The environment name and trusted publisher fields must match the workflow exactly. These settings require access to the GitHub repository and PyPI project.

## Release

1. Merge the intended code into `main`.
2. Open **Actions → Publish to PyPI → Run workflow**. Select `main` and enter an unused [PEP 440](https://packaging.python.org/en/latest/specifications/version-specifiers/) version, for example `0.2.0`. Leave **Upload the verified distributions to PyPI** unchecked for a rehearsal. The run's **Artifacts** section contains the wheel and source distribution.
3. When ready to release, dispatch the workflow with the upload option checked. The build job runs the test, lint, type, and eval gates, then builds both distributions and tests the installed wheel in isolation. The separate publish job uploads the artifacts from that same run through the `pypi` environment.
4. Confirm the version on [PyPI](https://pypi.org/project/mem-alive/) and install it with `python -m pip install mem-alive==0.2.0`, substituting the version you published.

For a local rehearsal, run `python evals/release_workflow.py`. The eval builds both distributions in a temporary checkout and runs the portable eval and both README quickstarts against the installed wheel. The checkout uses a development version so local builds can be distinguished from published releases. When publishing, update the repository README to identify which features are available on PyPI.

## Package boundary

The publish workflow builds only `mem-alive`. The coding product is installed
from the checkout and tested separately with its own dependencies. Build it
locally with `uv build --package mem-alive-coding --no-sources --out-dir dist/coding`.
Keep its archives out of the core release upload. Both projects use the
workspace version of the core during development.
