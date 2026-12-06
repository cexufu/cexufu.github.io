---
layout: post
title: 手算 Transformer：从 token 到 logit，再反向做溯源
date: 2026-12-06 09:00:00+0000
description: 用纸笔走完 decoder-only Transformer 的前向，再在同一条链上做冻结归因，看清它为什么精确可加。
tags: interpretability attribution transformer foundations
lang: zh-CN
math: true
---

> 一次纯符号推导。目标是用手写公式走完一个 Qwen/Llama 风格的 decoder-only Transformer 的全链路，
> 然后在同一条链上做反向归因，看清"冻结非线性"为什么能让归因精确可加，以及不冻结时多出来的是什么。
> 不需要任何代码或数值，只用到：和的导数逐项求、常数导数为 0、$$(e^s)'=e^s$$、商法则、链式法则。

<!-- 笔记：这里写你为什么想做这件事 -->

---

## 0. 记号

| 符号 | 含义 |
|---|---|
| $$n$$ | 序列长度（token 数），下标 $$i,j=1,\dots,n$$ |
| $$d$$ | 隐向量维度；$$d_h$$ 头维度；$$d_{ff}$$ MLP 中间维 |
| $$V$$，$$\lvert V\rvert$$ | 词表（集合）及其大小。注意与小写 $$v_j$$（注意力 value 向量）无关 |
| $$x_i^{(l)}$$ | 位置 $$i$$ 在第 $$l$$ 步的残差流向量（$$d$$ 维列向量） |
| $$\odot$$ | 逐元素乘；$$\langle a,b\rangle=a^\top b$$ |
| $$\mathrm{diag}(\gamma)$$ | 以向量 $$\gamma$$ 为对角线的对角矩阵；$$\gamma\odot x=\mathrm{diag}(\gamma)\,x$$ |

一个贯穿全文的习惯：**求偏导时，把不关心的变量全部打包成常数**。这是偏导数的定义本身，也是避免符号错乱最可靠的办法。

---

## 1. 前向：token → logit

### 式 0 · 分词

$$\text{text}\ \xrightarrow{\ \text{tokenizer}\ }\ (t_1,\dots,t_n),\qquad t_i\in\{1,\dots,|V|\}$$

字符串匹配（BPE），没有数学，不可导。溯源的最小单位因此是 token。

### 式 1 · 嵌入（查表）

$$x_i^{(0)}=E_{t_i,:}\qquad E\in\mathbb R^{|V|\times d}$$

取嵌入表的第 $$t_i$$ 行。这是整条可微链的**起点**：反向传播到此为止，不会再往整数 $$t_i$$ 传。
"token $$i$$ 的贡献"在数学上就定义在这个向量上。

此时 $$n$$ 个向量排成 $$X^{(0)}\in\mathbb R^{n\times d}$$。注意：这类模型的嵌入里**没有位置信息**，位置在后面由 RoPE 加到 $$q,k$$ 上。

<!-- 笔记 -->

### 式 2 · RMSNorm

**目标**：把每个 token 的向量归一到固定尺度再送进子层。残差流是一层层加出来的，不控制的话长度会越来越大；
RMSNorm 让每层收到的输入永远在同一量级，权重只需对这一个量级工作。

$$\hat x_i=\frac{x_i}{\text{RMS}(x_i)}\odot\gamma,\qquad \text{RMS}(x_i)=\sqrt{\tfrac1d\sum_{m=1}^{d}x_{i,m}^2+\epsilon}$$

三步：平方 → 沿 $$d$$ 维取均值 → 开方，得"均方根"（名字倒着念）。除以 $$d$$ 是为了让尺度与模型宽度无关；
用平方而不用绝对值是因为可导且与欧氏范数挂钩。$$\gamma\in\mathbb R^d$$ 是可学习的逐维缩放。不减均值（与 LayerNorm 的区别）。

把分母的倒数记作标量 $$s_i$$：

$$s_i=\Big(\tfrac1d\|x_i\|^2+\epsilon\Big)^{-1/2},\qquad \hat x_i=s_i\,(\gamma\odot x_i)=D_i\,x_i,\quad D_i:=s_i\,\mathrm{diag}(\gamma)$$

**关键观察**：$$\hat x_{i,m}=s_i\gamma_m x_{i,m}$$ 看起来逐维独立，但 $$s_i$$ 含全部分量。
不冻结时，改任一分量 $$x_{i,m'}$$ 都会经 $$s_i$$ 影响所有 $$\hat x_{i,m}$$；
**把 $$s_i$$ 当常数**后，$$\hat x_i=D_ix_i$$ 是线性的。

归一化后的副本 $$\hat x_i$$ **只送进子层，不加回残差流**。残差流 $$x_i$$ 本身从未被归一化。

<!-- 笔记 -->

### 式 3 · Q / K / V 投影

$$q_i=W_q\hat x_i+b_q,\qquad k_i=W_k\hat x_i+b_k,\qquad v_i=W_v\hat x_i+b_v$$

三个权重矩阵是训练完固定的，**同一层对所有位置、所有 token 共用**；语义在 $$\hat x_i$$ 里，位置稍后由 RoPE 加到 $$q,k$$ 上。
$$v_i$$ 完全不含位置信息。

角色：$$q$$ = 我在找什么，$$k$$ = 我有什么可被找，$$v$$ = 找到我时拿走什么内容。
$$q,k$$ 只用来决定"看谁"；$$v$$ 是内容通道。$$b_v$$ 是与任何 token 无关的常数向量。

这一步纯线性。合并式 2：$$v_j=W_vD_jx_j+b_v$$。

<!-- 笔记 -->

### 式 4 · 打分 + 因果 softmax（头内部）

$$e_{ij}=\frac{q_i^\top k_j}{\sqrt{d_h}},\qquad
p_{ij}=\frac{\exp(e_{ij})}{\sum_{j'=1}^{i}\exp(e_{ij'})}\ (j\le i),\qquad p_{ij}=0\ (j>i)$$

- 除以 $$\sqrt{d_h}$$：防止维度大时点积过大、softmax 饱和。
- 分母只对 $$j'\le i$$ 求和：这就是**因果掩码**——位置 $$i$$ 只能看自己和之前的 token。代码里等价地给未来位置加一个极大负数（`finfo.min`）再 softmax，$$\exp$$ 后恰为 0。
- 每行 $$\sum_{j\le i}p_{ij}=1$$：注意力是在"分蛋糕"，总量固定。

$$p_{ij}$$ 是前向里**第一个跨 token 的非线性量**：同时依赖 $$x_i$$（经 $$q_i$$）和所有 $$x_{j'}$$，$$j'\le i$$（经 $$k_{j'}$$ 和分母）。

#### softmax 的反向（推导）

一行 $$n$$ 个分数 $$s_1,\dots,s_n$$，$$p_j=e^{s_j}/Z$$，$$Z=\sum_k e^{s_k}$$，$$\partial Z/\partial s_i=e^{s_i}$$（和的导数逐项求，只有 $$e^{s_i}$$ 那项活着）。

用"其余看常数"的办法，令 $$x=e^{s_i}$$：

- $$i\neq j$$：$$p_j=\dfrac{m}{k+x}$$，$$\dfrac{dp_j}{dx}=-\dfrac{m}{(k+x)^2}$$，再乘 $$\dfrac{dx}{ds_i}=x$$：

  $$\frac{\partial p_j}{\partial s_i}=-\frac{m}{k+x}\cdot\frac{x}{k+x}=-p_jp_i$$

- $$i=j$$：$$p_i=\dfrac{x}{k+x}$$，商法则 $$\dfrac{dp_i}{dx}=\dfrac{k}{(k+x)^2}$$，乘 $$x$$：

  $$\frac{\partial p_i}{\partial s_i}=\frac{x}{k+x}\cdot\frac{k}{k+x}=p_i(1-p_i)$$

合写：$$\dfrac{\partial p_j}{\partial s_i}=p_j(\delta_{ij}-p_i)$$。

为什么存在 $$i\neq j$$ 的项：softmax 的每个输出都含全部输入（分母），调高 $$s_i$$ 必然压低其他 $$p_j$$。
逐元素函数（如 sigmoid）就没有这一项。

链式法则，已知 $$\mathrm{dp}_j=\partial L/\partial p_j$$：

$$\mathrm{ds}_i=\sum_j\mathrm{dp}_j\,p_j(\delta_{ij}-p_i)=p_i\Big(\mathrm{dp}_i-\sum_j\mathrm{dp}_jp_j\Big)$$

直觉：$$\sum_j\mathrm{dp}_jp_j$$ 是本行梯度的概率加权平均；调高一个分数只有当它"高于平均"才有正收益。
这一行就是 softmax 非线性的全部来源。

<!-- 笔记 -->

### 式 5 · 加权求和 + 输出投影 + 残差

$$z_i=\sum_{j\le i}p_{ij}\,v_j,\qquad a_i=W_oz_i,\qquad x_i^{(1)}=x_i^{(0)}+a_i$$

- $$z_i$$：头的输出，$$v$$ 的凸组合，还在"头的坐标系"里。
- $$W_o$$：把头空间换回残差流空间。多头时 $$a_i=W_o[z_i^1;\dots;z_i^H]=\sum_hW_o^hz_i^h$$，各头输出拼接后混合。
  $$W_oW_v$$ 合起来就是可解释性文献里的 OV 电路："从 $$x_j$$ 读什么、往 $$x_i$$ 写什么"。
- 残差：子层输出**加到**残差流上，不替换。每个 token 各加各的，$$n$$ 条流并行；
  token 之间唯一的交流就是 $$z_i=\sum_jp_{ij}v_j$$ 这一步。

#### 一层注意力在冻结下是仿射的

把 $$v_j=W_vD_jx_j^{(0)}+b_v$$ 代入：

$$a_i=W_o\sum_{j\le i}p_{ij}\big(W_vD_jx_j^{(0)}+b_v\big)
=\sum_{j\le i}\underbrace{p_{ij}W_oW_vD_j}_{A_{ij}}x_j^{(0)}+W_ob_v$$

最后一项用了 $$\sum_jp_{ij}=1$$。**把 $$s_j$$（在 $$D_j$$ 里）和 $$p_{ij}$$ 都当常数**后：

$$\boxed{x_i^{(1)}=x_i^{(0)}+\sum_{j\le i}A_{ij}\,x_j^{(0)}+W_ob_v}$$

每个前文 token 的向量各乘一个固定矩阵，相加，再加一个与任何 token 无关的常数——各 token 的项**互不相乘**。
这就是"仿射"，也是精确分解的根源。只冻 $$p_{ij}$$ 不冻 $$s_j$$ 的话，$$D_j$$ 仍随 $$x_j$$ 变，仿射性不成立；两者缺一不可。

<!-- 笔记 -->

### 式 6 · MLP（SwiGLU）

**目标**：注意力负责跨 token 搬信息，MLP 对每个 token 自己的向量做非线性加工（可理解为查询存在权重里的知识）。逐 token 独立。

第二次 RMSNorm（另一组 $$\gamma'$$，缩放 $$s_i'$$）：$$\hat x_i'=D_i'x_i^{(1)}$$。然后

$$g_i=\sigma(W_g\hat x_i')\ (\text{门}),\qquad u_i=W_u\hat x_i'\ (\text{内容}),\qquad m_i=W_d(g_i\odot u_i),\qquad x_i^{(2)}=x_i^{(1)}+m_i$$

$$\sigma$$ 是 SiLU：$$\sigma(t)=t/(1+e^{-t})$$，逐元素。两条支路从同一输入出发，门逐元素乘到内容上决定每个中间维放行多少，再压回 $$d$$ 维加到残差流。MLP 无 bias。

**冻结 $$g_i$$**：$$g_i\odot u_i=\mathrm{diag}(g_i)W_u\hat x_i'$$，于是

$$m_i=\underbrace{W_d\,\mathrm{diag}(g_i)\,W_uD_i'}_{M_i}\,x_i^{(1)},\qquad x_i^{(2)}=(I+M_i)\,x_i^{(1)}$$

线性，无常数项。整层：

$$x_i^{(2)}=(I+M_i)\Big(x_i^{(0)}+\sum_{j\le i}A_{ij}x_j^{(0)}+W_ob_v\Big)$$

仍是各 $$x_j^{(0)}$$ 的线性组合加常数。**一整层在冻结下是仿射的。**

一层共四个冻结点：两次 RMSNorm 的 $$s$$、注意力的 $$p$$、MLP 的 $$g$$。

**一个容易漏的事实**：$$g_i$$ 和 $$s_i'$$ 虽然形式上只看位置 $$i$$，但它们的输入 $$x_i^{(1)}$$ 已含全部前文 token，
所以从第二个子层起，它们也是跨 token 的非线性。只有第一层的第一次 RMSNorm 是真正"单 token"的。

<!-- 笔记 -->

### 式 7 · 读出

$$L$$ 层后得到 $$x_i^{\text{fin}}$$。最终 RMSNorm（第三组 $$\gamma^{\text f}$$）：

$$h_i=s_i^{\text f}(\gamma^{\text f}\odot x_i^{\text{fin}})=D_i^{\text f}x_i^{\text{fin}}$$

lm_head 用 $$h_i$$ 给词表打分：$$W_{\text{lm}}\in\mathbb R^{\lvert V\rvert\times d}$$，每个 token 一行，

$$\ell_i=W_{\text{lm}}h_i,\qquad \ell_i[t]=\langle W_{\text{lm}}[t,:],\,h_i\rangle$$

这不是查表（查表是给 id 取一行；这里是拿向量和**每一行**做内积，得 $$\lvert V\rvert$$ 个分数）。
分数 = 隐状态与该 token 输出向量的方向相似度。softmax 后即下一个 token 的概率分布。
$$W_{\text{lm}}$$ 与全部参数在同一次预训练中由"预测下一个 token"的损失一起学出，和前面的层互相适配。
入口表 $$E$$ 与出口表 $$W_{\text{lm}}$$ 行数相同，有的模型绑成同一矩阵（tied），有的不绑。

**目标函数**：摘要（或任何输出）中的某个 token $$t^*$$，位于序列位置 $$i^*+1$$，由位置 $$i^*$$ 预测：

$$f=\ell_{i^*}[t^*]=\big\langle W_{\text{lm}}[t^*,:],\ D_{i^*}^{\text f}x_{i^*}^{\text{fin}}\big\rangle$$

一个标量——溯源必须对标量求梯度。一句话的目标是各 token 的 $$f$$ 之和；由于线性，逐 token 溯源再加和与对总和做一次反向等价。
用 logit 当目标是合理的，因为它就是模型训练时优化的量。

冻结 $$s^{\text f}$$ 后这一步全线性。**链条闭合**：$$f$$ 对 $$x^{(0)}$$ 仿射。

<!-- 笔记 -->

---

## 2. 反向：冻结归因

### 2.1 恒等式

冻结三类量（每层两个 $$s$$、$$p$$、$$g$$，外加最终 $$s^{\text f}$$）后，剩下全是矩阵乘与加法：

$$\boxed{f=\sum_{j=1}^{n}\langle G_j,\,x_j^{(0)}\rangle+C}$$

$$G_j=\partial f/\partial x_j^{(0)}$$ 是**常数**（仿射函数的梯度不随输入变）；$$C$$ 由各层的 bias 项（如 $$W_ob_v$$）汇集而成，不归任何 token。
定义贡献 $$c_j=\langle G_j,x_j^{(0)}\rangle$$，则 $$f=\sum_jc_j+C$$ **精确成立**。

推论：句子贡献 $$=\sum_{j\in\text{句}}c_j$$，段落贡献 $$=\sum_{\text{句}\in\text{段}}$$。层级之间的一致性不需要额外假设，是恒等式的直接推论。

### 2.2 $$G_j$$ 的显式形式

单层（$$w^*=W_{\text{lm}}[t^*,:]$$）：

$$G_j=\Big[(I+M_{i^*})\big(\delta_{ij}I+A_{i^*j}\big)\Big]^{\top}D^{\text f}w^*,\qquad A_{i^*j}=p_{i^*j}W_oW_vD_j$$

读法：从读出向量 $$w^*$$ 出发倒着乘回去——最终 norm → MLP 的 $$(I+M)^\top$$ → 注意力的 $$A^\top$$ → token $$j$$。
出现的矩阵只有 $$W_o,W_v,W_u,W_d$$ 和冻结的对角阵、标量 $$p$$；**$$W_q,W_k,W_g$$ 不出现**——它们的作用被吸收进常数 $$p,g$$ 里。

多层：第 $$l$$ 层的仿射映射 $$X^{(l+1)}=T_lX^{(l)}+b_l$$，$$T_l$$ 是 $$nd\times nd$$ 的块下三角矩阵，$$(i,j)$$ 块为 $$(I+M_i^{(l)})(\delta_{ij}I+A_{ij}^{(l)})$$。则

$$G_j=\big[T_L\cdots T_2T_1\big]_{(i^*,j)}^{\top}D^{\text f}w^*$$

实现上不显式构造 $$T$$，而是对 $$f$$ 做一次反向传播，自动求导完成这个连乘。

### 2.3 自定义反向里发生了什么

冻结注意力的反向只需计算 $$\partial f/\partial v$$：前向 $$\text{out}=P\,V$$，故 $$\mathrm{d}V=P^\top\,\mathrm{d}\text{out}$$。
对 $$q,k$$ 返回"无梯度"——在自动求导框架里这等于梯度为零，静默接受，不会去追溯。
按 query 行分块计算时，每块只贡献 $$\mathrm{d}V$$ 的一部分，要**累加**：$$v_j$$ 被所有 query 读取，它对各输出的影响之和才是它的总敏感度。
这是梯度的叠加，不是 $$v$$ 的叠加——$$v$$ 是共享只读的内容，不会被"用掉"。

<!-- 笔记 -->

---

## 3. 不冻结：多出来的是什么

### 3.1 全导数

把三类冻结量看回 $$x$$ 的函数：

$$\nabla_{x_j}f=\underbrace{G_j}_{\text{冻结路径}}
+\underbrace{\sum_{l,i}\frac{\partial f}{\partial p_{i\cdot}^{(l)}}\frac{\partial p_{i\cdot}^{(l)}}{\partial x_j}}_{\text{经注意力概率（QK）}}
+\underbrace{\sum_{l,i}\frac{\partial f}{\partial s_i^{(l)}}\frac{\partial s_i^{(l)}}{\partial x_j}}_{\text{经归一化缩放}}
+\underbrace{\sum_{l,i}\frac{\partial f}{\partial g_i^{(l)}}\frac{\partial g_i^{(l)}}{\partial x_j}}_{\text{经 SiLU 门}}$$

第二项展开即 §1 式 4 的 softmax 反向：$$\partial f/\partial p_{ij}=\langle\partial f/\partial z_i,\,v_j\rangle$$，
再 $$\mathrm{ds}=p\odot(\mathrm{dp}-\langle\mathrm{dp},p\rangle)$$，再 $$\mathrm{d}q=\mathrm{ds}\,K$$、$$\mathrm{d}K=\mathrm{ds}^\top Q$$，最后经 $$W_q,W_k$$ 回到 $$\hat x$$。
第三、四项是标量链式：$$\partial s/\partial x=-s^3x/d$$，$$\sigma'(t)$$。

**关键区别**：第一项是常数；后三项依赖当前的 $$x$$。所以不冻结时 $$\sum_j\langle\nabla_{x_j}f,x_j\rangle\neq f$$，
它只是 $$f$$ 在当前点的一阶泰勒系数，余项无法归到任何单个 token。这是 gradient×input 类方法与冻结方法的分界。

### 3.2 差值的定义：用干预而不是梯度

梯度是局部斜率，没有尺度，不能直接当"丢了多少"。用干预定义：把 token（或一段）$$j$$ 换成 $$x_j'$$（删除即 $$x_j'=0$$），真实变化

$$\text{TE}_j=f(x)-f(x_{-j})$$

冻结线性预测的变化是 $$c_j-\langle G_j,x_j'\rangle$$。差额

$$R_j=\text{TE}_j-\big(c_j-\langle G_j,x_j'\rangle\big)$$

是被冻结的三条路径在这次干预下的**真实总效应**（含所有高阶项）。占比

$$\rho_j=\frac{R_j}{\text{TE}_j}$$

实验上可以分别只"放开"QK、归一化、门三类中的一类，把 $$R_j$$ 拆成三份，各自占比。

### 3.3 推导能给的结构性结论

三类被冻量里，只有 $$p$$（QK）在**第一层**就是跨 token 的；$$s$$ 和 $$g$$ 从第二个子层起才跨 token。
所以若实验发现 QK 份额最大，与结构相容；若发现归一化/门的份额不小，说明深层的间接传递不可忽略。
哪种成立是实验问题，推导只划定可能性。

<!-- 笔记 -->

---

## 4. 一页总结

| 步骤 | 公式 | 非线性？ | 跨 token？ | 冻结后 |
|---|---|---|---|---|
| 嵌入 | $$x_i^{(0)}=E_{t_i,:}$$ | 查表 | 否 | 起点 |
| RMSNorm | $$\hat x_i=s_i(\gamma\odot x_i)$$ | 是（$$s_i$$） | 第一层否，之后是 | 线性 |
| Q/K/V | $$W\hat x+b$$ | 否 | 否 | 线性 |
| softmax | $$p_{ij}$$ | 是 | **是** | 常数 |
| 加权+投影+残差 | $$x+W_o\sum p_{ij}v_j$$ | 否（给定 $$p$$） | 是（唯一的交流点） | 仿射 |
| MLP | $$W_d(\sigma(W_g\hat x')\odot W_u\hat x')$$ | 是（门） | 间接是 | 线性 |
| 读出 | $$\langle w^*,D^{\text f}x^{\text{fin}}\rangle$$ | 是（$$s^{\text f}$$） | — | 线性 |

冻结 = 前向用真实值算出 $$s,p,g$$，反向时当常数。代价：放弃"token 影响了注意力模式/尺度/门控"这三条路径；
收益：$$f=\sum_jc_j+C$$ 精确成立，贡献可以逐 token、逐句、逐段无损相加。被放弃的部分用干预差值 $$R_j$$ 度量。

<!-- 笔记：你的结论 -->
