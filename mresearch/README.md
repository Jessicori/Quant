# mresearch

模型相关指令。训练、回测、融合摘自 `docs/文件说明.md`。

```bash
# 模型训练（默认 MLP；双卡 fold0-1→cuda:0，fold2-3→cuda:1；支持断点续训）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/run.py \
  --arch resnet \
  --devices cuda:0,cuda:1 \
  --features sz_240_20220101_20251231 \
  --model-name ResNet_240

mkdir -p /home/wzw/Quant/mresearch/model/MLP_M22
nohup /home/wzw/Quant/fresearch/alphagen/.venv/bin/python -u \
  /home/wzw/Quant/mresearch/run.py \
  --arch mlp \
  --devices cuda:0,cuda:1 \
  --features sz_M22_20220101_20251231 \
  --label label_3 \
  --model-name MLP_M22 \
  > /home/wzw/Quant/mresearch/model/MLP_M22/nohup.log 2>&1 &

tail -f /home/wzw/Quant/mresearch/model/MLP_M22/nohup.log

# 回测（读 model/{name}/{name}.pkl；结果 → results/{name}/）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/backtest.py \
  --model ResNet_314

# 融合
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/fuse.py \
  --models ResNet_314 XGB_314 --name ResXGB_314

# 中性化（行业 + 市值 + beta；写出 model/{model}_neu/{model}_neu.pkl）
# 依赖 mresearch/cache/style/ 暴露缓存（先跑 attribution/styles.py）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/neutralize.py \
  --model ResXGB_328_22

# 指定输出名，或覆盖已有结果
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/neutralize.py \
  --model ResXGB_328_22 --name ResXGB_328_22_neu --force
```
