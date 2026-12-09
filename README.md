# interf-extract-md —— 从 LAMMPS 轨迹提取液膜界面并计算高度涨落谱

从正交三向周期盒的 LAMMPS `dump custom` 轨迹（含 `.gz`）重建液膜自由表面的高度场 `h(x,y)`，
再对高度场做二维 FFT，得到**界面高度涨落的每模功率谱** `P(q)`。

> **本仓库只输出实测谱，不含理论谱实现。** 与毛细波理论（CWT）平衡参照
> `P(q) = k_B T / (γ L_x L_y q²)` 的对比曲线需自行提供；仓库内没有 CWT 或 OU–SE 理论谱的代码。

## 物理问题

- 从 MD 轨迹得到液膜自由面的高度场。
- 计算高度涨落的功率谱，用于与毛细波理论（CWT）平衡谱对照。
- 提供三种界面定义，便于评估定义本身对谱的影响。

## 三种界面定义

| 方法 | 函数 | 做法 |
|---|---|---|
| 硬分箱 | `hard_bin_density` | `floor(p/L·shape)` 逐粒子计入唯一 bin，`np.bincount` 后除以 `prod(L/shape)`。粒子先 `(p − box[:,0]) % lengths` 折回周期盒 |
| 高斯密度 | `gaussian_density` | **直接 particle-to-grid**：在 bin 中心评估 `exp(−d²/2ξ²)`，截断 `truncate = 4ξ`，每维权重单独归一化 `w/w.sum()`（保证每个截断核总质量 = 1 个粒子），三向张量积后 `np.add.at` 累加，再除以网格体积 |
| 邻居密度 | `neighbour_density` | `cKDTree(p, boxsize=lengths).query_ball_point(..., return_length=True) − 1`（排除自身、含键伙伴、周期最小镜像），`ρ_i = count / (4πr³/3)` |

默认参数：高斯 `width = 1/√20 ≈ 0.2236σ`，邻居 `r = 3.5σ`，液体判据 `ρ_i > 0.415`。

### 两种高斯模式容易混淆

- `gaussian_density()` —— 上表的**直接赋值**版本，逐粒子 Python 循环，是参考实现而非高效实现。
- `gaussian_filter_density()` —— 对已有数密度网格做 `scipy.ndimage.gaussian_filter(mode="wrap", truncate=4)`，σ 以格点计 `width/(L/shape)`。

**CLI 默认用后者**（`--gaussian-mode binned`）。

### 邻居法的取面

`neighbour_surface` 取 `ρ_i > 0.415` 为液体，每个横向 bin 取**最高液体粒子的实际 z**；
无液体的 bin 记 `NaN`。

## 从高度场到涨落谱

### 功率谱

`power_spectrum()`：减均值 → `abs(fft2(h − ⟨h⟩) / h.size)**2`，波数 `2π · fftfreq`。

强制两项检查：

- Parseval 恒等式 `power.sum() == h.var()`
- 出现任何 `NaN` 直接报错

### 环平均谱

`radial_spectrum()` 按半开环带 `searchsorted` 分箱，对实际二维模态功率做**算术平均**
（per-mode mean，不是壳积分），输出 `mode_count`，跳过零模与空环带。

横坐标用 `q_effective = ⟨q⁻²⟩^(−1/2)`，使 `C/q²` 形式的环均严格落在 `C/q_eff²`。

CLI 自动取：

- `qmin` = 最小非零 `|qx|, |qy|`
- `qmax` = `min(π Nx/Lx, π Ny/Ly)`（较小轴的 Nyquist）
- 分箱 `geomspace(qmin, qmax, --bins)`，默认 40 带

> 共轭模态计入 `mode_count`，但**不是独立样本数**。面积补偿与 `q²` 补偿需自行相乘。

## 关键假设与失效边界

### 取面

- 界面 = 密度场沿 z 的**实际线性阈值交点**。`density_roots` 只找 `a ≥ level` 且 `b < level` 的**向下**交点，**绝不插值缺列**；`root_residual > 1e-10·level` 即抛错。
- `branch = "continuous"`（默认）：`skimage.measure.marching_cubes`（Lewiner，float32 扩展数组 + 周期边界缝合）建等值面三角网格 → `connected_components` → 按「最近参考高度交点投票」取最大分量为主液膜，丢弃其余分量。`main_periodic_gate` 要求主分量不含未匹配的边界顶点，否则 `valid = False`。
- `branch = "nearest"`：每列独立取最接近 `--reference-height` 的向下交点。`choose()` 内部是 λ = 0/1 的**棋盘色交替坐标下降**能量最小化，只有达到 `stationary` 才算 `finite_FFT`。

### 时间平均

- CLI 用 `--weights trapezoid` 按**实际步号间隔**做梯形积分（`weight = step − last_step`，首帧贡献记 0 权重但保留）。
- 高斯 / 硬分箱：**先平均密度再取面**。邻居法：**先逐帧取高度再平均**。
- API `average_density` 需显式给 `[0.5] + [1.0]*199 + [0.5]` 表示 201 帧闭合 1τ 窗口。

### 有限尺寸与补列

- 窄长盒在低 `q` 可能只有单一方向的模态。
- `mode_count` 不等于独立采样数。
- `harmonic_fill` 求解周期离散 Laplace 方程补列，**会压低短波功率**，仅在 `--fill harmonic` 显式请求时启用。

## 程序清单

| 文件 | 作用 |
|---|---|
| `interfextract/__init__.py` | 三种密度、时均、取面、邻居面、二维功率 |
| `interfextract/_branch.py` | `density_roots` 交点、`choose` 分支优化与统计 |
| `interfextract/_mesh.py` | marching cubes 周期主液膜分量 |
| `interfextract/_packed.py` | 超过 32 个交点时的无损压缩存储 |
| `interfextract/spectrum.py` | 环均谱 + 调和补列 |
| `interfextract/io.py` | 流式 LAMMPS 读取（支持 `x/xu/xs`，仅 `pp pp pp`，可按 type 过滤，粒子顺序可乱） |
| `interfextract/__main__.py` | CLI 入口 |
| `examples/synthetic_demo.py` | 合成波形液膜跑三种方法 |
| `examples/make_demo_dump.py` | 生成三帧 gz 轨迹 |
| `examples/make_schematic.py` | 画 `docs/assets/methods.png`（Pillow + 中文字体） |
| `tests/test_interfextract.py` | 质量守恒、周期平移不变、高斯 oracle、时均权重、线性交点、缺列保留、邻居最小镜像 oracle、FFT 归一化、内存上限 |
| `tests/test_pipeline.py` | 环均保 `q⁻²`、调和补列残差、binned 高斯离散模态响应、dump 解析与拒收、CLI 掩码与显式补列 |

## 运行

### 依赖

`numpy>=1.24`、`scipy>=1.10`、`scikit-image>=0.20`（marching cubes 必需）。
`make_schematic.py` 额外需 Pillow 与中文字体。Python ≥ 3.10。

无 `pyproject.toml` / `setup.py`，需在仓库根目录直接运行（examples 自行 `sys.path.insert`）。

```sh
python -m pip install -r requirements.txt

# 生成演示轨迹
python examples/make_demo_dump.py output/demo.dump.gz

# 三种方法一起跑
python -m interfextract output/demo.dump.gz --types 1 \
  --methods hard gaussian neighbor \
  --shape 24 24 40 --level 0.4 --reference-height 9 \
  --output output/demo_analysis

# 测试
python -m unittest discover -s tests -v
```

### 输出

`--output` 指定的目录**必须不存在**（已存在即报错）。产物：

- `<method>.npz` —— `height_observed` / `missing_mask` / `box`，成功时含 `height_fft` / `power` / `qx` / `qy`
- `<method>_radial.csv` —— 环均谱
- `summary.json` —— 参数、帧数、步号区间、`weight_sum`、各方法检查、`fft_written`、NPZ 的 SHA256

### 内存

`max_cells` 默认 `2×10⁷`；双精度下至少需要 `8 · Nx · Ny · Nz` 字节。

## 结果图

![三种界面提取方法示意](docs/assets/methods.png)

![三种方法的同一截面对比](docs/assets/interface_comparison.png)

## 相关仓库

| 仓库 | 关系 |
|---|---|
| [sle-tcw](https://github.com/alpha1958627/sle-tcw) | 连续介质 SLE 求解，谱可与本仓库的 MD 实测谱对照 |
| [ouse-sle](https://github.com/alpha1958627/ouse-sle) | OU–SE 关联噪声生成，提供理论侧的噪声模型 |
| [supported-film-rupture](https://github.com/alpha1958627/supported-film-rupture) | 附壁膜 SLE 求解与 TCW 谱 |
