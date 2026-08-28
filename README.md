# tensordiff

跨后端精度对比工具：N 卡上把某个 op 的入参/出参 dump 下来，自研芯片上把
同样的值 dump 下来，一条命令对比误差。结果**最差排前**，直接看最上面几行
就能定位第一个发散的层。

依赖只有一个 **PyTorch**。dump 时张量会先 **detach 并同步拷回 CPU** 再落盘，
所以源张量在 GPU / 自定义加速器等任意 device 上都安全，dump 完可以立刻复用
或释放。

## 安装

要求 Python ≥ 3.10、PyTorch ≥ 2.0。

```bash
pip install dist/tensordiff-*.whl   # 或从源码: pip install .
```

> **两个后端的环境里都要装**（两边 API 一致，dump 格式才可比）。

## Quick Start

三步：**埋点 → 各自跑推理 → 一条命令对比**。

### 第 1 步：两边埋同样的点

```python
from tensordiff import dump

def forward(self, q, k, v, scale):
    out = self.attn(q, k, v, scale)
    # N 卡上:
    dump({"q": q, "k": k, "v": v, "scale": scale},
         f"/data/dumps_gpu/layer{self.layer_idx}.pt")
    # 芯片上跑同样的模型、同样的输入，dump 到对应路径:
    # dump({...}, f"/data/dumps_chip/layer{self.layer_idx}.pt")
    return out
```

路径随便你命名（按 op、按 layer、按 step 都行）；目录不存在会自动创建。

### 第 2 步：对比

```bash
# 单文件对比
tensordiff /data/dumps_gpu/layer3.pt /data/dumps_chip/layer3.pt

# 整目录对比（目录内文件以 "文件名/键名" 作为 key，如 layer3/q）
tensordiff /data/dumps_gpu /data/dumps_chip
```

### 效果示意

`tensordiff gpu/ chip/ --top 2 --verbose` 的真实输出：

```text
tensor       shape                  cos     rel_l2    max_abs    max_rel    pass%   snr_dB  status
--------------------------------------------------------------------------------------------------
layer11/ffn  [2, 8]            -0.17114  1.260e+00  3.805e+00  2.067e+01    0.000     -2.0  FAIL
             -> cos -0.17114 < 0.999; rel_l2 1.260e+00 > 1.000e-02; pass_ratio 0.000000 < 0.99
                @(0, 7): a=1.68062 b=-2.1248
                @(1, 3): a=1.33474 b=-1.85475
                @(0, 3): a=0.439589 b=-2.65131
                @(0, 5): a=1.07832 b=-1.62613
                @(1, 0): a=1.27912 b=-1.05565
layer0/o     [2, 8]             1.00000  0.000e+00  0.000e+00  0.000e+00  100.000      inf  PASS

== compared 3, pass 2, fail 1; only-A 0, only-B 0
OVERALL: FAIL
```

`--elements 4` 会在每个 FAIL 张量下面给出逐元素对照表，两侧取值直接对上，
超容差的行打 `<<<`（真终端下红色高亮）：

```text
layer11/ffn  [2, 8]            -0.17114  1.260e+00  3.805e+00  2.067e+01    0.000     -2.0  FAIL
             -> cos -0.17114 < 0.999; rel_l2 1.260e+00 > 1.000e-02; pass_ratio 0.000000 < 0.99
               index                          a             b         |a-b|     rel_err
               (0, 7)                   1.68062       -2.1248       3.80542        1.79  <<< out of tol
               (1, 3)                   1.33474      -1.85475       3.18948        1.72  <<< out of tol
               (0, 3)                  0.439589      -2.65131        3.0909        1.17  <<< out of tol
               (0, 5)                   1.07832      -1.62613       2.70445        1.66  <<< out of tol
```

怎么读：

- 行序**最差排前**，第一个发散的层就在最上面；`status` 列给 PASS/FAIL。
- `->` 行说明 FAIL 的具体原因（哪个指标越线）。
- `--verbose` 时再给最差元素坐标：`@(0, 7): a=... b=...`，a 是 A 侧（参考）、
  b 是 B 侧（被测）取值。
- 结尾汇总 compared / pass / fail 和两边单侧独有的 key 数；`OVERALL` 行给
  总判定，**有 FAIL 时进程退出码为 1**，可直接接 CI 脚本。



### 典型排查流程

1. 两边埋同样的点，跑同一条输入，dump 到两个目录；
2. `tensordiff gpu/ chip/ --top 20` —— 看最上面几行是哪一层的哪个算子发散；
3. `--verbose` 看最差元素坐标和取值，或把阈值收紧到 `1e-3` 看是不是精度
   余量刚好踩线；
4. 用 `--pattern` 固定在某层、`--key-sub` 对齐命名，逐步缩小到具体算子。

## CLI 参数

```
tensordiff <dump_a> <dump_b> [选项]        # dump_a=参考侧(N卡), dump_b=被测侧
tensordiff --list-only <dump>              # 只打印一个 dump 的内容
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--cos-min` | `0.999` | 余弦相似度下限 |
| `--rel-max` | `1e-2` | 相对 L2 误差上限 |
| `--atol` / `--rtol` | `1e-2` / `1e-2` | 逐元素容差 `\|a-b\| <= atol + rtol*\|b\|` |
| `--pass-ratio` | `0.99` | 满足逐元素容差的占比下限 |
| `--rel-eps` | `1e-6` | max_rel 分母下限，防除零 |
| `--pattern` | 无 | fnmatch 过滤，作用于两边 key，如 `"layer3/*"` |
| `--key-sub REGEX REPL` | 无 | key 归一化（两边同时做），可重复、按顺序应用 |
| `--top N` | `30` | 终端只显示最差 N 行，`0` = 全部 |
| `--sort metric\|name` | `metric` | 行序：最差排前 / 按 key 名 |
| `--report PATH` | 无 | 额外写一份 markdown 报告 |
| `--strict` | 关 | 单侧独有的 key 也算失败 |
| `--verbose` | 关 | 显示每个张量最差发散元素的坐标和取值 |
| `--elements N` | `0` | 每个 FAIL 张量下打印**逐元素对照表**（a / b / \|a-b\| / rel_err，最差 N 个），超出逐元素容差的行标 `<<<`（终端下红色高亮） |
| `--list-only` | 关 | 只打印 dump 内容（键、shape、dtype）后退出 |

## Python API

全部从顶层导入：`from tensordiff import ...`。

### 埋点

#### `dump(data, path, *, tag=None) -> Path`

把一个张量或 `{名字: 张量}` 字典存成 `.pt` 文件，返回实际写入路径。

- `data`：`torch.Tensor` 或字典。裸张量存成 `{"tensor": t}`；
  int/float/bool 标量（op 入参常见）存成 0-d 张量；其他类型抛 `TypeError`。
- 张量先 `detach().to("cpu", copy=True)` 再存——同步拷贝，源张量可立即复用；
  异步流水线下拿到的是**调用那一刻** device 上已算出的值。
- **统一编号防覆盖**：第 `i` 次对同一路径的调用固定写 `layer3.0000.pt`、
  `layer3.0001.pt`、…（编号 = 调用序号，没有裸文件名特例）。计数按路径独立、
  线程安全；磁盘上已被占用的编号（含之前进程写的）自动顺延跳过。两边调用
  序号一致，`.0001` 天然配对 `.0001`。
- `tag`：可选区分名，插在扩展名之前：`dump(t, ".../layer3.pt", tag="req17")`
  → `layer3.req17.0000.pt`、`layer3.req17.0001.pt`、…（tag 自成一套计数）。

#### `load_dump(path) -> dict[str, torch.Tensor]`

加载一个 `.pt` 文件或**整个目录树**。

- 目录内每个文件的 key 前缀是其相对路径（去扩展名）：
  `dumps/layer3.pt` 里的 `"q"` 加载为 `"layer3/q"`。
- bf16 加载时自动无损扩成 fp32，因此 bf16 dump 和 fp32 dump 可直接互比。
- 只认 `.pt`/`.pth`；文件不存在抛 `FileNotFoundError`。

### 对比

#### `compare(a, b, tol=None, *, pattern=None, show_worst=False) -> dict[str, Row]`

对比两个 dump，返回 `{key: Row}`（只含两边都有的 key）。

- `a`、`b`：dump 路径（`str`/`Path`，文件或目录）或 `{名字: 张量}` 字典，随意混搭。
- `tol`：`Tolerance` 阈值，缺省用默认阈值。
- `pattern`：fnmatch 过滤，如 `pattern="layer3/*"` 只比这一层。
- `show_worst=True`：每行附带最差发散元素（见 `Row.worst`）。

```python
rows = compare("/data/dumps_gpu", "/data/dumps_chip", Tolerance(rel_max=1e-3))
for name, row in rows.items():
    if row.status != "PASS":
        print(name, row.cos, row.rel_l2, row.note)
```

#### `compare_tensor(name, a, b, tol=None, show_worst=False) -> Row`

对比单个张量对（都在 CPU 上，float64 精度计算）。shape 不一致 → `SHAPE`
状态；出现 NaN/Inf → `NAN` 状态，均直接判失败并带说明。

#### `element_diffs(a, b, tol=None, n=10) -> list[ElemDiff]`

逐元素对比两个**同 shape** 张量，按 `|a-b|` 从大到小返回最多 `n` 条，
即 `--elements` 的等价物。shape 不一致抛 `ValueError`。

每个 `ElemDiff` 包含：`pos`（元素坐标）、`a` / `b`（两侧取值）、`abs_diff`、
`rel_diff`（`= |a-b| / max(|b|, rel_eps)`）、`out_of_tol`（是否超出
`atol + rtol*|b|` 容差，或含 NaN/Inf）。

```python
for e in element_diffs(a["layer3/q"], b["layer3/q"], n=20):
    if e.out_of_tol:
        print(e.pos, e.a, e.b, e.abs_diff)
```

#### `align_dumps(a, b, pattern=None) -> (common, only_a, only_b)`

两边 key 对不上时用它：返回共同 key、仅 A 有、仅 B 有三个列表（按
natural_key 排序）。常配合 `--strict` 排查"某侧少 dump 了一个点"。

#### `normalize_key(key, subs) -> str` / `natural_key(name) -> list`

- `normalize_key`：对 key 依次应用 `[regex, replacement]` 对，即 `--key-sub`
  的等价物，用于两边命名不一致时归一（如 `decoder\.layers\.` → `model.layers.`）。
- `natural_key`：`layer2` 排在 `layer10` 前面的自然排序 key。

### 配置与结果对象

#### `Tolerance(cos_min=0.999, rel_max=1e-2, atol=1e-2, rtol=1e-2, pass_ratio=0.99, rel_eps=1e-6)`

| 字段 | 默认 | 含义 |
|---|---|---|
| `cos_min` | `0.999` | 余弦相似度下限 |
| `rel_max` | `1e-2` | 相对 L2 误差上限 |
| `atol` / `rtol` | `1e-2` | 逐元素容差 `\|a-b\| <= atol + rtol*\|b\|` |
| `pass_ratio` | `0.99` | 满足逐元素容差的元素占比下限 |
| `rel_eps` | `1e-6` | max_rel 的分母下限 |

#### `Row` —— 一个张量对的对比结果

| 字段 | 含义 |
|---|---|
| `name` | key 名 |
| `status` | `PASS` / `FAIL` / `SHAPE`（shape 不一致）/ `NAN`（有 NaN/Inf） |
| `note` | FAIL 原因（哪些指标越线）；PASS 时为空 |
| `shape` / `dtype` | A 侧的 shape 与两侧 dtype（`torch.float32\|torch.bfloat16` 形式） |
| `cos` | 余弦相似度 |
| `rel_l2` | 相对 L2 误差 `‖a-b‖ / ‖b‖` |
| `max_abs` / `max_rel` | 最大绝对误差 / 最大相对误差 |
| `pass_ratio` | 满足逐元素容差的占比 |
| `snr_dB` | 信噪比 `20·log10(‖b‖/‖a-b‖)`，完全一致时为 `inf` |
| `bitexact` | 是否逐位一致（`torch.equal`） |
| `worst` | `show_worst=True` 时的最差元素列表（`ElemDiff`，见 `element_diffs`） |

### 判定规则

一个张量 PASS 当且仅当：

1. 两侧都无 NaN/Inf；
2. `cos >= cos_min`；
3. `rel_l2 <= rel_max`；
4. 满足 `|a-b| <= atol + rtol*|b|` 的元素占比 `>= pass_ratio`。

所有指标在 **float64** 下计算。CLI 的退出码：有 FAIL（或 `--strict` 下有单侧
独有 key）→ `1`，否则 `0`。
