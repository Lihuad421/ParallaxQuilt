# ParallaxQuilt

**双目图像只在一侧看得到的地方，该借用哪个邻居的视差？**

Streaming stereo matching with a 352-parameter repair network. Each rejected pixel can keep its own estimate or copy one of four original anchors. Every decision leaves a source index. CPU inference needs no PyTorch installation.

![Synthetic demo showing estimated disparity and which pixels use a neighboring match](rays.svg)

## 从一对合成图开始

```bash
git clone https://github.com/Lihuad421/ParallaxQuilt.git
cd ParallaxQuilt
python -m pip install .
python -m parallaxquilt --out run
python -m unittest -v
```

Python 3.11+。默认示例用三个有纹理的平面分别渲染左右图，并改变右侧亮度。随机种子固定为 19，视差为 5、14、25 像素。使用自己的相机时，请先进行双目标定与极线校正，保证对应点沿水平方向移动。

```bash
python -m parallaxquilt --left left.png --right right.png --max-disp 80 --out run
```

| 文件 | 含义 |
| --- | --- |
| `disparity.npy` | 左视图坐标系下的 float32 视差，单位为像素 |
| `source.npy` | −1 为保留锚点，0 为保留未通过筛选的原值，1 / 2 / 3 / 4 依次来自左、右、上、下 |
| `provenance.png` | 蓝色为锚点，橙色为补全，黑色为未替换的原值 |
| `sad.png`、`raw.png`、`disparity.png` | 分别查看颜色块匹配、初始视差和最终视差，灰度按最大候选视差缩放 |

```python
from parallaxquilt import match, scene

left, right, truth = scene()
out = match(left, right, max_disp=32)
print(out.disparity.shape, out.source.dtype)
assert (out.disparity[out.anchors] == out.raw[out.anchors]).all()
```

## 处理流程

**1 · 扫描视差。** 对每个整数位移，只计算实际重叠的图像切片。用 5×5 Census 的 24 位比较结果和截断颜色差构成代价，经过 9×9 窗口聚合。一次扫描同时更新左右两侧的极小值，记录次小值和最佳点两侧的代价，以便抛物线亚像素拟合。搜索时间为 O(HWD)，常驻数组规模为 O(HW)，无需存放完整三维代价体。

**2 · 冻结锚点。** 左右回投差不超过 1 像素、局部中值一致、代价和次优间隔合格的像素才可向外传播。其余位置沿四条射线找到最近的原始锚点。新补出的值不再成为其他像素的来源。

**3 · 判断遮挡。** 当前候选视差为 d，右侧距离 s 的锚点视差为 f。若 `f − s − d ≥ 0`，这个锚点投到另一幅图上会越过当前候选。网络同时参考这个有符号的间隔、路径上的颜色突变、回投差、候选间共识等 20 个特征。

**4 · 给五个来源打分。** 共享的 `20 → 16 → 1` 网络使用 tanh，末层没有偏置，共 352 个参数。不可用方向被屏蔽。训练时求所有误差 ≤ 1 像素的候选的概率之和，再最小化其负对数。若多个方向提供相同的正确视差，任一选择都应获益。

[推理与特征](parallaxquilt/__init__.py) · [训练](train.py) · [权重](parallaxquilt/rays.json) · [离线测试](test_quilt.py)

## 在新场景上验证

开发与训练使用 Middlebury 2003 的 2 个场景和 2005 的 6 个有标注场景。2006 年的 **21 个场景** 单独评测，共 3,251,007 个有效左图像素。每个场景先独立统计，再按场景等权平均。Bad-1 为绝对误差大于 1 像素的比例，越低越好。

| 方法 | 全部 Bad-1 | 未通过筛选的像素 | 左右真值不一致区域 | 平均绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| 9×9 SAD | 38.42% | 83.06% | 91.32% | 7.11 px |
| AD-Census 原始值 | 22.78% | 73.49% | 89.40% | 4.59 px |
| 横向取较小视差 | 16.27% | 42.87% | 48.80% | 1.94 px |
| 手工四向投票 | 16.62% | 44.89% | 63.77% | 2.16 px |
| **ParallaxQuilt** | **15.87%** | **41.61%** | **46.49%** | **1.92 px** |

相对横向补全，学习版在 14 个场景更好，7 个场景更差。Plastic 的 Bad-1 从 47.54% 降到 44.03%，仍有大量错误。Monopoly 则从 27.02% 升到 28.15%。投影落在右图范围外的区域也略差（49.85% 对 49.35%）。候选集中如果没有接近真值的视差，选择器无法凭空生成一个。

```bash
python evaluate.py --output rerun.json
python -m pip install ".[train]"
python train.py --output refit.json
python evaluate.py --model refit.json --output refit-results.json
```

评测使用三分之一尺寸的 2006 图像，视差上限 80。训练时 2003 数据上限 64，2005 上限 80。先按提供方的编码分别除以 4、3、3，掩去零值。左右真值不一致区按左图真值投影、取整后比较两侧已知视差，差值大于 1 才计入，作为遮挡的近似分区。图外像素单列，所有方法均评测完整有效区域。

训练包含 173,892 个至少有一个正确候选、也有一个错误候选的像素。评测保留所有困难像素。[汇总与逐场景记录](results.json) 和 [数据校验脚本](evaluate.py) 可直接审阅。首次运行自动下载校验过的图像压缩包，`--cache PATH` 可指定缓存。`--development` 用于评测训练场景。

参考运行使用 Python 3.12、NumPy 2.5.5、SciPy 1.18.1、Pillow 13.0.0、PyTorch 2.16.0 CPU 和固定随机种子。平台和浮点运算顺序可能带来微小差异。

## 数据与使用范围

- 本项目将流式代价更新、锚点交叉投影、允许多个正确答案的射线选择训练和逐像素来源追踪组合在一起。Census、左右一致性和遮挡补全均有既有研究，可参考 [Zbontar 与 LeCun，CVPR 2015](https://openaccess.thecvf.com/content_cvpr_2015/html/Zbontar_Computing_the_Stereo_2015_CVPR_paper.html)。
- 图像和真值来自 Middlebury [2003](https://vision.middlebury.edu/stereo/data/scenes2003/)、[2005](https://vision.middlebury.edu/stereo/data/scenes2005/) 和 [2006](https://vision.middlebury.edu/stereo/data/scenes2006/)。感谢 Scharstein、Szeliski 及数据集团队。仓库未打包原始场景。
- 主要实验覆盖小尺寸室内静态场景。视差本身无法直接给出米制深度。不同相机、动态场景和更高分辨率都需要额外验证。
- 代码按 [MIT](LICENSE) 许可发布，开发过程中使用了 AI 辅助编程。
