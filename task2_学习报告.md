# 周学习报告

**报告人：** 简相彪  
**日期：** 2026 年 7 月 21 日 — 7 月 27 日  
**课程：** Class 3 — 科研导论与文献

---

## 一、上周课程内容总结

### 1.1 Git 与 GitHub

本周首先系统学习了 Git 版本控制工具的基本使用。Git 是现代科研协作中不可或缺的工具，它帮助我们追踪代码的每一次变更、管理不同版本的实验代码，并与团队成员进行高效协作。课程涵盖了仓库初始化（`git init`）、文件暂存（`git add`）、提交（`git commit`）、分支管理（`git branch`/`git checkout`）以及远程仓库的关联与推送（`git remote add`/`git push`）等核心操作。

结合课程实践，我也在自己的项目文件夹中完成了 Git 仓库的初始化，并学会了通过 `.gitignore` 文件排除 LaTeX 编译中间文件（如 `.aux`、`.log`、`.toc` 等），保持仓库的整洁。GitHub 作为代码托管平台，提供了 Issue 跟踪、Pull Request 协作、Actions 自动化等功能，为科研项目的开放与复现提供了基础设施。

### 1.2 虚拟环境

Python 虚拟环境是科研实验可复现性的关键保障。不同项目可能依赖不同版本的库（如 PyTorch 2.x 与 1.x 的 API 差异），虚拟环境通过隔离依赖来避免版本冲突。课程介绍了 `conda` 和 `venv` 两种主流方案：`conda` 支持跨语言的包管理和环境管理，尤其适合需要 CUDA 等系统级依赖的深度学习场景；`venv` 则是 Python 内置的轻量方案，适合纯 Python 项目。

实际操作中，一个良好的实践是为每个实验项目创建独立的环境，并通过 `requirements.txt` 或 `environment.yml` 文件锁定依赖版本，使他人能够精确复现你的实验环境。

### 1.3 实验与论文产出的完整过程

这部分是本周课程的核心，学长曹传保做了题为"专业科研核心能力——从问题到证据，从证据到论文"的专题讲座，系统阐述了**科研闭环**的概念。

**科研闭环**是指从"问题"出发，经过"假设""证据"，最终到达"结论"，且结论会反馈回问题的定义，形成迭代循环。学长强调：结果不支持假设时，不是闭环失败，而是获得了下一轮研究的方向。

讲座围绕以下几个核心框架展开：

**（1）八项科研核心能力**

一次完整、可信、可交流的科研实践需要八项能力的协同：编程能力、实验复现能力、数据处理能力、工具使用能力、结果分析能力、文献阅读能力、写作表达能力，以及贯穿始终的批判性思维。学长指出，"科研能力不是八份技能清单，而是一条不断接受检验的证据链。"

**（2）四道关口**

研究能走多远，取决于四道关口的通过情况：执行（把问题变成代码）、复现（把过程变成记录）、解释（把结果变成证据）、论证（把证据变成结论）。每一道关口，都可能让"看似有效"的结果失去可信度。

**（3）三个能力层次**

八项能力实际上服务于三个层次：基础层（编程 + 工具）让实验正确运行、能够追踪；实验层（数据 + 复现 + 算法）让流程可信、机制可解释；论证层（分析 + 阅读 + 写作）让结论经得起比较与交流。

**（4）科研代码的完整性**

学长特别强调，科研代码不应只实现模型，而要覆盖完整实验链路：数据与划分 → 模型与损失 → 训练与验证 → 指标与日志 → Checkpoint 与可视化。缺一环，实验就难以解释。

**（5）数据处理与结果报告规范**

数据处理要遵循"先隔离，再学习"的原则，防止数据泄漏。一个实验结果至少要回答三个问题：比谁更好（选择合理 Baseline）、为什么更好（消融与错误分析）、是否可靠（多种子报告 mean ± std）。

### 1.4 文献分类与查阅

课程还介绍了学术文献的分类体系和查阅方法。学术文献大致可分为：综述论文（Survey/Review）、研究论文（Research Paper）、会议论文（Conference Paper）和技术报告（Technical Report）等。查阅文献的主要渠道包括 Google Scholar、Semantic Scholar、arXiv、DBLP 以及各出版商平台（如 ACM DL、IEEE Xplore、Springer）。

有效的文献阅读策略是：先读标题和摘要判断相关性，再看引言和结论把握贡献，最后深入方法和实验理解细节。对于研究生入门，建议从领域内的权威综述入手，建立知识框架，再沿着引用关系追踪关键论文。

---

## 二、个人反思与收获

### 2.1 从"写代码"到"做科研"的思维转变

本周最大的收获是认识到"写代码"和"做科研"之间的本质区别。以前我认为科研就是把模型写好、跑出高分，但学长提出的"四道关口"框架让我意识到，一个可信的研究成果需要经历从执行到复现、从解释到论证的完整链路。仅仅在测试集上取得好指标远远不够——还需要确保实验可追踪、结果可解释、结论经得起推敲。

### 2.2 对数据泄漏问题的深刻认识

课程中关于数据泄漏的讲解让我印象深刻。此前我在做实验时，经常在全量数据上先做预处理和标准化，然后再划分训练/测试集，这其实是一种典型的泄漏做法——测试集的信息通过全局统计量"渗透"到了训练过程中。正确的做法应该是先划分数据集，所有的统计量（均值、方差等）只在训练集上计算，再应用到验证集和测试集。这个看似简单的细节，却直接关系到实验结果的可信度。

### 2.3 工具链与工程化意识

Git + 虚拟环境 + 完整实验代码的组合，本质上是在建立一种科研的工程化意识。好的研究不仅需要创新的 idea，还需要严谨的工程实践来保证结果的可复现性。学长提到的"Checkpoint 与可视化"让我认识到，实验过程中的中间状态记录和结果可视化同样是科研代码的重要组成部分，而非可选项。

### 2.4 AI 工具辅助科研的思考

学长在课程中演示了 AI 工具（如 QoderWork）辅助科研文档写作的场景。这引发了我的思考：在当前的技术条件下，AI 可以在文献检索、代码生成、文档撰写等环节提供显著帮助，但科研中最核心的部分——问题定义、假设提出、结果解读——仍然需要研究者的独立判断。如何合理利用 AI 工具提升效率，同时保持自己的独立思考能力，是我在后续学习中需要持续探索的课题。

---

## 三、文献查阅方法指南

在开始阅读课题组相关领域综述之前，我梳理了一套系统的文献查阅与阅读方法：

**查阅渠道与工具：** 主要的论文检索工具包括 Google Scholar（覆盖最广）、Semantic Scholar（AI 辅助推荐）、arXiv（获取最新预印本）和 DBLP（计算机科学文献数据库）。对于中文文献，可以使用中国知网（CNKI）和万方数据库。建议使用 Zotero 或 Paperpile 等文献管理工具来组织和标注文献。

**检索策略：** 首先确定关键词组合（如 "large language model" AND "survey"），利用布尔运算符缩小范围；其次关注顶级会议和期刊（ACL、EMNLP、NAACL、NeurIPS、ICML、AAAI 等）的近三年论文；最后通过高引论文的参考文献列表进行"滚雪球"式追踪。

**阅读方法：** 采用"三遍阅读法"。第一遍读标题、摘要和结论，判断是否值得深入；第二遍通读全文，理解核心思路和方法框架，做结构化笔记；第三遍精读关键公式和实验设计，尝试复现或推导。对于综述类论文，重点关注其分类体系（Taxonomy）和对未来方向的讨论。

**笔记整理：** 每篇论文记录以下要素：论文标题与作者、解决的核心问题、提出的方法、关键实验结论、与相关工作的比较、以及自己的思考和可能的改进方向。

---

## 四、研究现状了解

> **[待编辑]** 本部分将在阅读课题组相关领域综述后补充，计划涵盖以下内容：
>
> - 领域发展脉络与关键里程碑
> - 当前主流方法与代表性工作
> - 存在的主要挑战与开放问题

<!-- TODO: 阅读 3-5 篇领域综述后，在此处撰写研究现状分析 -->

---

## 五、初步研究方向探索

> **[待编辑]** 本部分将在文献阅读基础上补充，初步感兴趣的探索方向包括（待确认后调整）：
>
> - **方向一：** [待定 — 待阅读相关综述后明确]
> - **方向二：** [待定 — 待阅读相关综述后明确]

<!-- TODO: 结合课题组方向和个人兴趣，在此处撰写研究方向分析 -->

---

## 参考文献

[1] VASWANI A, SHAZEER N, PARMAR N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017: 5998-6008.

[2] DEVLIN J, CHANG M W, LEE K, et al. BERT: Pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of NAACL-HLT 2019. Minneapolis: ACL, 2019: 4171-4186.

[3] BROWN T B, MANN B, RYDER N, et al. Language models are few-shot learners[C]//Advances in Neural Information Processing Systems 33. Vancouver: Curran Associates, 2020: 1877-1901.

[4] ZHAO W X, ZHOU K, LI J, et al. A survey of large language models[J]. arXiv preprint arXiv:2303.18223, 2023.

[5] MINAEE S, MIKOLOV T, YAZDANI N, et al. Large language models: A survey[J]. arXiv preprint arXiv:2402.06196, 2024.

[6] GAO Y, XIONG Y, GAO X, et al. Retrieval-augmented generation for large language models: A survey[J]. arXiv preprint arXiv:2312.10997, 2024.

[7] JI Z, LEE N, FRIESKE R, et al. Survey of hallucination in natural language generation[J]. ACM Computing Surveys, 2023, 55(12): 1-38.

[8] WEI J, WANG X, SCHUURMANS D, et al. Chain-of-thought prompting elicits reasoning in large language models[C]//Advances in Neural Information Processing Systems 35. New Orleans: Curran Associates, 2022: 24824-24837.

[9] CHANG Y, WANG X, WANG J, et al. A survey on evaluation of large language models[J]. ACM Transactions on Intelligent Systems and Technology, 2024, 15(3): 1-45.

[10] OPENAI. GPT-4 technical report[J]. arXiv preprint arXiv:2303.08774, 2023.

[11] 赵鑫, 唐杰. 大语言模型[M]. 北京: 电子工业出版社, 2024.

[12] 张宁豫, 谢辛, 陈华钧. 大语言模型研究综述[J]. 计算机科学, 2024, 51(1): 1-14.

[13] 李涓子, 侯磊, 唐杰. 大模型的能力边界与未来方向[J]. 中国科学: 信息科学, 2024, 54(6): 1201-1228.
