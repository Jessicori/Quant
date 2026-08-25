# Git 使用说明

> 用途：本仓库用 git **只管理代码与配置**，方便改坏后回退。  
> 仓库位置：`/home/wzw/Quant`。当前是**本地仓库**，没有远程。  
> 基线提交：`07c86ac`（2026-08-25，代码快照）。

日常命令都在项目根目录执行：

```bash
cd /home/wzw/Quant
```

---

## 1. 本仓库管什么、不管什么

Git **不能**回退 400GB 行情和因子值。坏了的数据只能重算或从备份恢复。

| 会跟踪（可回退） | 不跟踪（gitignore） |
| --- | --- |
| `scripts/`、`tests/`、`docs/` | `data/raw_data/`、`*.fea`、`*.parquet`、`*.pkl` |
| `factor_library/*.py`、`factors/*.py` | `factor_library/factorZoo/values/`、`updates/` |
| `label/*.py`、`label/meta/` | `mresearch/model/`、`cache/`、`logs/` |
| `mresearch/*.py`、`mresearch/scripts/` | `factors/features/`、`fresearch/alphagen/.venv/` |
| `data/fields/*/scripts/`、字段 README / catalog | `data/gm_token.txt` |
| `factor_library/factorZoo/factors.json`、`schema.sql` | 见下方「含凭证、暂不入库」 |
| `fresearch/` 源码（含 AlphaGen 适配） | `fresearch/alphagen/.git.upstream-clone/` |

含凭证、**暂不入库**（文件仍在磁盘，只是 git 看不见）：

- `data/gm_token.txt`
- `scripts/build_sz_netdisk_fea.py`
- `docs/tunnel.md`

这三份改坏了 **git 救不了**。凭证从文件里挪走之后，才能把脚本/文档加进仓库。

---

## 2. 首次使用：补上作者信息

本机还没有全局 `user.name` / `user.email`。不设的话，以后 `git commit` 可能失败。只设一次：

```bash
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"
```

不要把邮箱写进业务代码；这只是每条提交的作者标记。

检查当前仓库状态：

```bash
git status
git log --oneline -10
```

干净时应看到 `On branch main`，`nothing to commit, working tree clean`。

---

## 3. 日常：改代码 → 提交（更新仓库）

**改核心脚本前先提交一次**，这样回退才有落点。

### 3.1 看改了什么

```bash
git status                 # 哪些文件变了
git diff                   # 未暂存的具体改动
git diff --staged          # 已 git add、即将提交的改动
```

### 3.2 提交

```bash
# 只加确定要保存的文件（推荐）
git add mresearch/backtest.py tests/test_limit_up.py
git commit -m "说明为什么改，而不是改了哪一行"

# 或按路径批量加（仍受 .gitignore 保护，不会把 fea/pkl 加进去）
git add mresearch/ tests/
git commit -m "回测涨停规则改为价格涨停或早盘空卖盘"
```

提交信息写**原因**，例如「修复 label_1 日期对齐」而不是「改了几个文件」。

确认：

```bash
git status
git log -1
```

`git add .` 可以用，但提交前必须再看一眼 `git status`，避免把临时文件加进去。

### 3.3 建议节奏

| 时机 | 做什么 |
| --- | --- |
| 开始改 `backtest.py` / 字段脚本 / 因子库之前 | 先 `git status`，有未提交改动就先 commit 或先开分支 |
| 一小步能跑通、或文档写完 | 立刻 commit |
| 实验性乱改 | 先 `git switch -c` 开分支，不要直接在 `main` 上试 |

---

## 4. 分支（实验与主线分开）

`main` 保持「当前认为可用的代码」。试验放到分支：

```bash
git switch -c try-new-mask    # 从当前提交开新分支
# ... 改代码、commit ...
git switch main               # 回到主线（工作区变成 main 的内容）
git branch -d try-new-mask    # 实验不要了，删分支（需已切回 main）
```

分支合回主线（本地）：

```bash
git switch main
git merge try-new-mask
```

有冲突时 git 会标出文件，改完后：

```bash
git add 冲突文件
git commit
```

---

## 5. 回退

先分清三件事：

| 名称 | 在哪 | git 能不能丢 |
| --- | --- | --- |
| 工作区 | 磁盘上你正在看的文件 | 未提交的改动，`checkout`/`restore`/`reset --hard` 会丢掉 |
| 暂存区 | `git add` 之后、`commit` 之前 | `restore --staged` 只取消暂存，文件内容还在 |
| 提交历史 | `git log` 里的快照 | `revert` 最安全；`reset --hard` 会改历史 |

**已提交的内容可以回。未提交的内容，回退命令可能直接删掉，没有确认框。**

### 5.1 只还原某一个文件（最常用）

改坏了 `mresearch/backtest.py`，还没 commit，回到**当前分支最后一次提交**：

```bash
git restore mresearch/backtest.py
# 旧写法，效果相同：
git checkout -- mresearch/backtest.py
```

回到**某一个历史提交**里的版本（文件会变成那一版，但还没形成新提交）：

```bash
git log --oneline -- mresearch/backtest.py
git restore --source=07c86ac -- mresearch/backtest.py
git add mresearch/backtest.py
git commit -m "将 backtest.py 恢复为基线版本"
```

### 5.2 丢掉所有未提交改动（危险）

工作区 + 暂存区全部回到当前提交。未 commit 的修改会消失：

```bash
git status          # 先看清楚
git restore .
git restore --staged .
```

或一步到位（更危险）：

```bash
git reset --hard HEAD
```

### 5.3 撤销某一次已经提交的改动（推荐）

不改写历史，而是**新增一次提交**把那次改动反转回来。适合 `main`：

```bash
git log --oneline
git revert <commit的hash>
```

例如 `git revert abc1234`。Git 会打开提交说明，保存即可。

### 5.4 整仓回到过去某次提交

只在本地、而且确定后面的提交都不要时才用。

先看历史：

```bash
git log --oneline
```

- **还想留着后面的提交当备份**（可再跳回来）：

```bash
git switch -c backup-before-rollback
git switch main
git reset --hard 07c86ac
```

`07c86ac` 换成你要回到的 hash。`main` 指针会移动；被甩在后面的提交暂时还能用 hash 找到，但不要依赖太久。

- **只看看旧代码、不改 main**：

```bash
git switch --detach 07c86ac    # 只读地停在该提交
git switch main                # 回来
```

`reset --hard` 之后，未提交改动和被移走的提交都可能找不回来。不要对已经推到远程的 `main` 使用（当前没有远程，但仍应少用）。

### 5.5 常用对照

| 场景 | 命令 |
| --- | --- |
| 这个文件刚改坏，还没 add/commit | `git restore 文件` |
| 已经 add，还不想提交这些改动 | `git restore --staged 文件` |
| 某次 commit 是错的，但后面还有对的 commit | `git revert <hash>` |
| 整段实验都不要了，回到基线 | `git reset --hard 07c86ac`（先确认无未提交工作） |
| 只想对比和现在差在哪 | `git diff 07c86ac -- 文件` |

---

## 6. 查看历史

```bash
git log --oneline                 # 简明列表
git log --oneline -- graph        # 分支关系
git log -p -1                     # 最近一次提交的完整 diff
git show 07c86ac                  # 看某次提交改了什么
git blame mresearch/backtest.py   # 每一行最后是哪次提交改的
```

某个文件的历史：

```bash
git log --oneline -- mresearch/backtest.py
```

---

## 7. 「更新」在本仓库里指什么

当前没有 GitHub / 远程，所以：

| 你想做的事 | 做法 |
| --- | --- |
| 把**仓库记录**更新成最新代码 | `git add` + `git commit`（第 3 节） |
| 把**工作区文件**更新成某次提交 | `git restore` / `git switch` / `git reset`（第 5 节） |
| 以后若增加远程，拉别人的更新 | `git pull` |
| 以后若增加远程，把本地提交推上去 | `git push` |

接远程之前：仓库必须是 **private**；接之前先把凭证移出将要跟踪的文件。没有你的明确要求，不要 `git push`。

---

## 8. 注意

1. **数据不进 git。** `.fea` / parquet / 模型 pkl / 因子值表回退不了。
2. **不要 `--force` 推送 `main`。** 现在没有远程；以后也不要用 `push --force` 覆盖主线。
3. **不要 `git commit --amend` 改已经认为「已完成」的提交**，除非你很清楚那次提交还没被别人用过。
4. AlphaGen 原先自带的 `.git` 已挪到 `fresearch/alphagen/.git.upstream-clone/`，父仓库直接跟踪源码。不要在 `fresearch/alphagen` 里再 `git init`。
5. AI 改代码前仍须按 `协作规范.md` 获得允许；允许之后，改完应 commit，否则回退没有新锚点。

---

## 9. 最小速查

```bash
cd /home/wzw/Quant

git status
git diff
git add 文件
git commit -m "原因"

git restore 文件                         # 撤销该文件未提交改动
git revert <hash>                        # 用新提交撤销某次旧提交
git log --oneline
git reset --hard 07c86ac                 # 整仓回到基线（危险，先看 status）
```
