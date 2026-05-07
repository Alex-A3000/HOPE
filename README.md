# HOPE Kaon LCDA Analysis

這是從原始工作資料夾整理出的 HOPE / kaon LCDA lattice analysis 程式碼版。原資料夾沒有被修改；這裡是準備之後架 git 的整理版。

## 這份 code 在做什麼

主線是用 lattice correlator 資料做 kaon LCDA moment 分析：

1. 讀取與平均 2pt/3pt correlator。
2. 對 2pt 做 GEVP、bootstrap 與能量/overlap fitting。
3. 由 3pt correlator 建立 hadronic tensor 與 \(R_{uv}(\tau)\)。
4. 對 even/odd、real/imag 四個 channel 做 tree-level、one-loop、running-\(\mu\) model fitting。
5. 掃描 fit range/subset，計算 AIC 權重並做 AIC reweight。
6. 彙整 first/second/third Mellin moments，產生 CSV 與 LCDA 圖。

## 專案結構

```text
HOPE/
  src/hope/              # 核心函式庫：fit、bootstrap、GEVP、diffR model helpers
  src/*.py               # 舊腳本 import 相容 wrapper
  scripts/aic/           # AIC scan、AIC reweight、moment summary、global diffR fit
  scripts/fitting/       # 2pt/3pt、Ruv、tree/one-loop fitting 與舊主線分析腳本
  scripts/preprocessing/ # correlator 平均、bias correction、data check、momentum smear
  scripts/physics/       # running alpha_s、running mu、matching kernel 探索
  scripts/plots/         # LCDA 與簡報用圖
  scripts/legacy/        # 暫名、demo、舊實驗腳本
  notebooks/             # 原 notebook，保留探索脈絡
  docs/                  # 流程與檔案整理說明
  data/                  # 小型 input/README；大型資料請用 symlink
  results/               # 本機產出位置，預設不進 git
```

## 安裝

```bash
cd /home/alex114514/project/python/HOPE
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

安裝後，舊腳本中的 `import function_kaon as tb`、`from diffR_functions import ...` 仍可用；新程式建議改用 `from hope import function_kaon` 或 `from hope.diffR_functions import ...`。

## VS Code / WSL

WSL 用的 VS Code workspace/profile 設定已放在 `HOPE-WSL.code-workspace`，細節見 `docs/vscode_wsl_profile.md`。

```bash
cd /home/alex114514/project/python/HOPE
code --profile "HOPE WSL" HOPE-WSL.code-workspace
```

如果 Matplotlib 顯示 cache 目錄不可寫，可以先設定：

```bash
export MPLCONFIGDIR=/tmp/matplotlib-cache
```

## 資料與結果

這次整理的是 code，不把 1GB+ 的原始 ensemble/data/result 目錄複製進 repo。要重跑分析時，請在 repo root 放入或 symlink 這些資料夾：

```text
B451/ B452/ N304/ N305/ N450/
kaon_result/
reweightingfactors/
Vuv_fittingresults/
Vuv_fittingresults_12/
Vuv_fittingresults_14/
Vuv_fittingresults_16/
OneLoopfitting2/
```

例如：

```bash
ln -s /mnt/c/Users/s9503/Work/doc/Python/Vuv_fittingresults Vuv_fittingresults
ln -s /mnt/c/Users/s9503/Work/doc/Python/kaon_result kaon_result
```

## 常用入口

```bash
python scripts/aic/AIC_plot.py
python scripts/aic/AIC_reweight_plot.py
python scripts/aic/plot_aic_moment_summary.py
python scripts/aic/run_diffR_global_fit.py
python scripts/plots/kaon_lcda_lattice_plot.py
```

多數分析腳本仍保留原本的頂層 `config`，重跑前先檢查 ensemble、kappa、fit range、`data_dir` 與 `output_dir`。

## 之後架 git

建議確認資料 symlink 和 `.gitignore` 後再初始化：

```bash
git init
git add README.md pyproject.toml .gitignore src scripts notebooks docs assets data
git commit -m "Organize HOPE analysis code"
```
