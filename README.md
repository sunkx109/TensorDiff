# tensordiff

逐层精度对比工具：在模型代码里埋 dump 钩子，把中间张量落盘，再把两个后端
（如 N 卡 vs 自研芯片）的 dump 加载出来对比，允许配置误差阈值。

## 安装

```bash
uv build                      # 产出 dist/tensordiff-*.whl
uv pip install dist/tensordiff-*.whl
```

需要在**两个后端的环境里都安装**（钩子代码两边必须一致，dump 格式才可比）。
无网络环境可用 `python -m build --no-isolation`（依赖 setuptools）。

## 1. 埋点（两边模型代码相同）

```python
from tensordiff import dump_tensor, flush_dump

class DFlashQwen3DecoderLayer(nn.Module):
    def forward(self, positions, hidden_states, ...):
        hidden_states = self.attn(...)
        dump_tensor(f"layer.{self.layer_idx}.attn_out", hidden_states,
                    step=forward_step)
        hidden_states = self.mlp(...)
        dump_tensor(f"layer.{self.layer_idx}.mlp_out", hidden_states,
                    step=forward_step)
        return hidden_states
```

不设置环境变量时钩子是 no-op，开销接近零，可以常驻代码。

启动推理时指定输出目录（每个 forward step 一个文件 `step{N:04d}.pt`）：

```bash
TENSORDIFF_DUMP_DIR=/data/dumps_gpu python run.py     # N 卡
TENSORDIFF_DUMP_DIR=/data/dumps_chip python run.py    # 自研芯片
```

环境变量：

| 变量 | 说明 |
|---|---|
| `TENSORDIFF_DUMP_DIR` | 输出目录；不设即关闭 dump |
| `TENSORDIFF_DUMP_FORMAT` | `pt`（默认）/ `npz`（仅 numpy 的运行时用） |
| `TENSORDIFF_DUMP_DTYPE` | 落盘前可选转 dtype，如 `float32`（npz 不支持 bfloat16，会自动转） |

`flush_dump()` 显式写盘；step 号变化时上一个 step 会自动落盘。

## 2. 对比

```bash
# 整目录对比（目录内多 step 文件会以 "step0000/<name>" 作为 key）
tensordiff /data/dumps_gpu /data/dumps_chip

# 只比某一步、只看最差的 10 个
tensordiff gpu/ chip/ --pattern "step0000/*" --top 10 --verbose

# 放宽/收紧阈值（bf16 常用 1e-2；逐层排查时可收紧到 1e-3）
tensordiff gpu/ chip/ --cos-min 0.999 --rel-max 1e-2 --atol 1e-2 --rtol 1e-2

# 两边命名不一致时做 key 归一化（可重复）
tensordiff gpu/ chip/ --key-sub 'decoder\.layers\.' 'model.layers.'

# 生成 markdown 报告；--list-only 查看 dump 内容
tensordiff gpu/ chip/ --report report.md
tensordiff --list-only /data/dumps_chip
```

判定标准（全部满足才 PASS，NaN/Inf 直接 FAIL）：

- 余弦相似度 >= `--cos-min`（默认 0.999）
- 相对 L2 误差 <= `--rel-max`（默认 1e-2）
- 满足 `|a-b| <= atol + rtol*|b|` 的元素占比 >= `--pass-ratio`（默认 0.99）

指标都在 float64 下计算。有任何 FAIL 时退出码为 1，方便接脚本；
`--strict` 时单侧缺失 key 也算失败。表格默认按最差排前，定位第一个发散
的层直接看最上面几行。

## 3. Python API

```python
from tensordiff import Tolerance, compare_tensor, load_dump

a = load_dump("/data/dumps_gpu")["step0000/layer.3.mlp_out"]
b = load_dump("/data/dumps_chip")["step0000/layer.3.mlp_out"]
row = compare_tensor("layer.3.mlp_out", a, b, Tolerance(rel_max=1e-3))
print(row.status, row.cos, row.rel_l2, row.note)
```
