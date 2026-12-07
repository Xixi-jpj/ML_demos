# ML Demos

这是一个从较底层实现机器学习模型的代码演示仓库，灵感和部分代码来自李沐《动手学深度学习》。目前以唐代七言绝句生成为例，使用 PyTorch 的张量运算手动搭建 RNN 和 GRU，帮助理解循环神经网络的数据处理、模型搭建、训练与文本生成过程。

## 项目内容

| 文件 | 说明 |
| --- | --- |
| [scripts/RNN.ipynb](scripts/RNN.ipynb) | 从基础 RNN 入手，手动实现隐藏状态更新和前向传播，训练一个生成七言绝句的模型。 |
| [scripts/GRU.ipynb](scripts/GRU.ipynb) | 在 RNN 的基础上引入重置门和更新门，使用 GRU 改进模型结构，探索门控机制对诗歌生成的影响。 |
| [data/tangshi.txt](data/tangshi.txt) | 训练使用的唐诗文本，每首诗按行排列，诗与诗之间以空行分隔。 |

建议先阅读 `RNN.ipynb`，再阅读 `GRU.ipynb`。两个 Notebook 都可以独立运行，无需先训练 RNN 才能运行 GRU。

## 运行方式

需要 Python 3、PyTorch、pandas，以及用于运行 Notebook 的 JupyterLab。建议在独立的 Python 虚拟环境中安装依赖。

在项目根目录执行：

```bash
python -m pip install torch pandas jupyterlab
python -c "from pathlib import Path; Path('data/model_params').mkdir(parents=True, exist_ok=True)"
cd scripts
python -m jupyterlab
```

打开对应的 `.ipynb` 文件，选择安装了上述依赖的 Python 内核，然后按顺序运行单元格。

- Notebook 使用 `../data/tangshi.txt` 等相对路径，运行时的工作目录应为 `scripts/`。
- 正式训练部分默认使用 `torch.device("cuda")`，需要可用的 NVIDIA GPU 和支持 CUDA 的 PyTorch。没有可用 GPU 时，将模型初始化和训练调用中的 `torch.device("cuda")` 都改为 `torch.device("cpu")`。
- 默认训练耗时较长。初次体验可以调小隐藏单元数和 `epochs`，先观察完整流程。RNN 中两次训练调用分别运行 150 和 100 轮，第二次会基于前一次的模型参数继续训练；GRU 默认训练 50 轮。

## 实现流程

1. **处理文本**：读取诗歌，按字符切分，并在每首诗前后加入开始标记 `b` 和结束标记 `e`。
2. **构建输入**：建立字符词表，将字符转为索引和 One-hot 编码，用当前字符预测下一个字符。
3. **搭建模型**：手动初始化权重、更新隐藏状态，并实现基础 RNN 或 GRU 的前向传播。
4. **训练模型**：使用交叉熵损失、AdamW 优化器和梯度裁剪，每轮输出困惑度、训练耗时和生成示例。
5. **生成与保存**：给定开头逐字生成文本，并保存模型参数及词表。

训练完成后，可以在 Notebook 中尝试：

```python
# 从开始标记生成文本
print(net.predict("b", 32))

# 指定首字，继续生成
print(net.predict("b花", 31))
```

`num_preds` 表示继续预测的字符数，返回结果包含输入的前缀。输出可能包含 `b`、`e` 标记；当前生成方式为每步选择得分最高的字符，不会在遇到 `e` 时自动停止。

运行最后的保存单元格后，模型文件会写入：

```text
data/model_params/
├── rnn_model.pt
└── gru_model.pt
```

该目录已被 `.gitignore` 忽略，需要自行训练生成模型文件。保存内容包括模型参数、隐藏单元数和字符词表。

## 说明

本项目主要用于学习和实验，便于观察 RNN 与 GRU 的实现差异。生成文本的质量取决于训练情况，模型没有显式加入平仄、押韵等规则约束。

如需替换训练数据，请保持每首诗长度一致，并沿用空行分隔格式；当前批处理实现没有对变长诗歌进行填充。

## 参考

- 李沐等：[《动手学深度学习》](https://zh-v2.d2l.ai/index.html)
