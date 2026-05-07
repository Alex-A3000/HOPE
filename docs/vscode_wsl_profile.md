# VS Code WSL Profile

This repo includes a WSL-oriented VS Code workspace profile:

- `HOPE-WSL.code-workspace`
- `.vscode/settings.json`
- `.vscode/extensions.json`
- `.vscode/tasks.json`
- `.vscode/launch.json`

## Open From Windows PowerShell

```powershell
code --remote wsl+Ubuntu /home/alex114514/project/python/HOPE/HOPE-WSL.code-workspace --profile "HOPE WSL"
```

## Open From WSL

```bash
cd /home/alex114514/project/python/HOPE
code --profile "HOPE WSL" HOPE-WSL.code-workspace
```

If the profile does not exist yet, VS Code creates it when opening with `--profile`.

## First-Time Python Setup

```bash
cd /home/alex114514/project/python/HOPE
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The workspace sets:

- `PYTHONPATH=${workspaceFolder}/src`
- `MPLCONFIGDIR=/tmp/matplotlib-cache`
- Python interpreter: `${workspaceFolder}/.venv/bin/python`
- Jupyter notebook root: `${workspaceFolder}`
- search/watch exclusions for large local ensemble/result directories

