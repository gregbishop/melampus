# melampus, project brief

Species identification and photo-quality triage for Lightroom Classic. For a
selected batch of photos it identifies the organism with ranked candidates and
calibrated confidence, scores technical quality (sharpness measured **on the
subject, not the frame**), re-ranks candidates against real occurrence data
using capture location and date, and writes the result into native LrC
ratings, flags, colour labels and keywords.

Named for the Greek seer who could understand the speech of animals — birds
especially. *meh-LAM-pus*.

Local first, or a cloud API, or a subscription CLI: the engines are picked in
the plugin's Settings dialog. Their names, and what each bills, are
`readme.md`'s table, which a test holds to `providers.py`. On a
local engine no image leaves the machine — so long as `[model] ollama_url`
is not pointed at another host and `[model] ollama_model` does not name a
cloud model, which its server runs elsewhere; either sends every frame off
the machine. macOS and Windows. The plugin is a folder with the one-file
executable inside it; a user installs no Python.

The original 368-line build spec now lives in `docs/build-spec.md`. It is
still the reference for architecture and phasing; it is not a page to reload
every session.

## stack contract

- stack: python
- build: `.venv/bin/python tools/build_binary.py` — from the repo root; writes
  `dist/melampus`, the one-file executable, with MLX on Apple Silicon and
  without it elsewhere (`dist/melampus.exe` on Windows, every engine but `mlx`:
  Ollama the local option, the cloud engines and the subscription CLIs the
  others; needs the `build` extra, see readme.md § Building the executable)
- test: `.venv/bin/python -m pytest` — from the repo root, locally; add
  `--build-binary` to build the executable first and smoke-test it
- Full macOS test from `service/` with the executable and both SDKs
  `uv sync --locked --extra dev --extra build --extra cloud --extra openai && uv run pytest -q --build-binary`
- Windows build verification from `service/` with Lua 5.1 installed
  `uv sync --locked --extra dev --extra build --extra cloud --extra openai && uv run pytest -v -rs tests/test_binary.py tests/test_lua_plugin.py tests/test_package_plugin.py --build-binary`
- Package the plug-in locally with `uv run python ../tools/package_plugin.py`
  from `service/` after building. Publish packages separately.
- lint: none adopted
- run: the service half, per `docs/architecture.md`

Two things here differ from every other python repo, both deliberately:

- **The lockfile is `service/uv.lock`, not at the repo root.** A tool that
  looks only at the root concludes there's no lockfile.
- **There are two test commands for macOS.** The root command uses the existing
  virtual environment. The full command in `service/` installs dependencies
  from `service/uv.lock` and rebuilds the executable. Without `--build-binary`,
  the smoke tests use an existing build and skip when there is no build.
  Both commands collect the same service tests. The results differ only in skips
  caused by a missing build, optional tools or fixtures.

## the split, and why

Two processes with a thin boundary: a **Lua plugin** inside Lightroom Classic
(menu items, config dialog, reads GPS and capture date, exports JPEG
previews, writes catalog metadata) running the one-file **python executable**
that ships inside its own folder (inference through the picked engine,
sharpness/quality CV, range and season re-ranking, occurrence API clients,
the result cache) and reading the JSON its `--plugin-out` writes. There is no
HTTP service.

The point of the split is that the python side is independently testable
without launching Lightroom. Test it there first; the Lua side is thin glue.

## hard rules

- **Never destroy existing user metadata.** Ever. This is greg's photo
  catalogue, and the plugin writes into it. Additive changes only, and a way
  back for anything it does write.
- **No model downloads.** Weights arrive through a pinned fetch script for
  greg to run, never fetched by an agent.
- Tests never need the network or model weights.

## Local verification

GitHub Actions is disabled. The retired workflow in
`service/tests/fixtures/retired-ci/ci.yml` is test input for the packaging and
dependency checks. It cannot start a build. Use an Apple Silicon Mac for MLX
and a Windows machine to test the Windows executable and command quoting.

## conventions

- Docs are lowercase: `readme.md`, `docs/config.md`.
- `_old/` is archived. Don't collect it, don't import from it, don't tidy it.
- Fixtures (`fixtures/`, `fixtures_full/`) are test data — large and
  intentional.
