# Melampus

Melampus helps you sort wildlife photos in Lightroom Classic on macOS and Windows.
It suggests species and checks how sharp the subject is. Start with a few photos
and preview the changes before writing anything to your catalog.

**Want to keep photos on your computer?** Choose MLX on an Apple Silicon Mac,
or run Ollama with a local model on your Mac or Windows PC. Remote engines
send photo previews to the provider and may cost money.

<details>
<summary>Compare engines, privacy and costs</summary>

| Engine | Where it runs | What you pay |
| --- | --- | --- |
| `mlx` | Apple Silicon Mac | nothing per photo |
| `ollama` | Your Ollama server | nothing locally. A cloud `ollama_model` uses your Ollama account. |
| `openai` | OpenAI's API | Usage billed to your API key |
| `claude` | Anthropic's API | Usage billed to your API key |
| `claude-code` | Anthropic's servers | Uses a Claude subscription |
| `codex` | OpenAI's servers | Uses the ChatGPT plan you signed in with |

Ollama sends previews off your computer if `ollama_url` points to another host
or `ollama_model` selects a cloud model. For the build specification, see
[`AGENTS.md`](AGENTS.md) and [`docs/brief.md`](docs/brief.md).

</details>

## Reviewing in Lightroom

There’s no packaged release yet. If you already have `Melampus-macOS.zip` or
`Melampus-Windows.zip`, unzip it and keep the **Melampus.lrplugin** folder
somewhere permanent. Otherwise, build the plug-in first.

<details>
<summary>Build the plug-in on macOS or Windows</summary>

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
Download and unpack [the source](https://github.com/gregbishop/melampus/archive/refs/heads/main.zip),
then open a terminal in the folder containing `service` and `plugin`.
Run the commands for your platform.

**Apple Silicon Mac**

```sh
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv sync --project service --locked --extra dev --extra build --extra cloud --extra openai --active
.venv/bin/python tools/build_binary.py
cp dist/melampus plugin/Melampus.lrplugin/
```

**Windows PowerShell**

```powershell
uv venv --python 3.12 .venv
$env:VIRTUAL_ENV = ".venv"
uv sync --project service --locked --extra dev --extra build --extra cloud --extra openai --active
.venv\Scripts\python.exe tools\build_binary.py
Copy-Item dist\melampus.exe plugin\Melampus.lrplugin\
```

Your plug-in is now in `plugin/Melampus.lrplugin`. The executable is unsigned.

</details>

1. In Lightroom Classic, choose **File → Plug-in Manager → Add**. Select
   **Melampus.lrplugin** and check for **Installed and running**.
2. Open **Library → Plug-in Extras → Melampus: Settings**. Choose where to
   run identification, select **Wildlife** and leave **Preview only** checked.
   For a local model, use **Download** if prompted.
3. Select a few photos. Under **Library → Plug-in Extras**, choose
   **Melampus: Identify Selected Photos**. Read the preview.
4. If you like the results, turn off **Preview only** and run the same command
   again. Choose **Melampus: Set Up Review Collections** and open **Needs Review**
   to check individual identifications.

[Choose an engine](docs/plugin.md#the-engine) · [Settings](docs/config.md) · [Troubleshooting](docs/troubleshooting.md) · [MIT license](LICENSE)

<details>
<summary>Model requirements and command-line tools</summary>

If you’re following an older guide, its screenshot `docs/settings-dialog.png` predates
the `claude-code` and `codex` options.

## Requirements

- `mlx` needs Apple Silicon and enough free memory for the model. The default model is 18.3 GB.
- `ollama` needs a running Ollama server and about 6 GB of disk for its default model.
- `openai` and `claude` use the provider’s API key.
- `claude-code` and `codex` need the corresponding CLI installed and signed in.

## Windows

Start Ollama, select it in Settings and use **Download** to pull its model.

## Install

To install the command-line tool alone, run these commands from the source folder on macOS.

```sh
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv sync --project service --locked --extra dev --active
.venv/bin/melampus-id --detect-engines
```

Use `--detect-engines` to check your setup and `--download-model` to fetch a local model.

The plug-in can pass `--default-cloud` if no local engine can run and you saved
an API key in Settings. For subscription tools, use `--backend claude-code` or
`--backend codex`. The command runs once per completion for routing and
identification. On macOS it refuses to run if the launcher ignores SIGCHLD.
If a Claude Code key in the `env` block of a settings file would override
your subscription, the error tells you what to remove.

## Building the executable

To rebuild and test on macOS, run the following from the source folder.

```sh
VIRTUAL_ENV=.venv uv sync --project service --locked --extra dev --extra build --extra cloud --extra openai --active
.venv/bin/python -m pytest -q --build-binary
```

If PyInstaller reports a corrupt cache, delete `build/pyinstaller-config`
and retry. Use `PYINSTALLER_CONFIG_DIR` to change the cache location.

</details>
