# FreeCP — 来源与导入状态

**当前状态：已导入实际源码快照。**

- 原仓库：https://github.com/chenqi1126/FreeCP
- 核查日期：2026-12-03
- 论文编号：I25-2420
- 研究方向：叶面斑块
- 许可：MIT

## 许可说明

Retain original copyright and permission notice. This is a noncommercial research reference archive; all upstream licenses and third-party notices remain applicable.

核查依据：

- https://github.com/chenqi1126/FreeCP/tree/6946aa7999ec5d57d1fe91968ba1ae35a1e53295
- https://github.com/chenqi1126/FreeCP/blob/6946aa7999ec5d57d1fe91968ba1ae35a1e53295/LICENSE

## 实际快照

- 上游分支：`main`
- 固定提交：`6946aa7999ec5d57d1fe91968ba1ae35a1e53295`
- 导入范围：整个仓库的已跟踪文件。指定子目录时，同时保留根目录文件。
- 已复制上游文件：78；其中代码文件：48。
- 上游源码按字节保留；未运行其安装、训练或其他程序。
- 超过 20 MiB 的文件、Git LFS 指针及对象、子模块和指向项目外部的软链接不在本快照内。
- 逐文件 SHA、实际省略项及统计：[`导入记录`](../import-reports/iccv2025-results/FreeCP.json)。

## 原始输入清单（存档）

以下文字保留上传清单的原貌，其中“待下载”等历史描述不代表当前状态；以本页顶部及导入记录为准。

### 叶面斑块

I25-2420

Training-Free Class Purification for Open-Vocabulary Semantic Segmentation

- 作者实现。去掉开放词表里的冗余类别以减少软掩膜混淆。 [作者仓库](https://github.com/chenqi1126/FreeCP)
- 查看 [README](https://github.com/chenqi1126/FreeCP/blob/main/README.md)、[eval.py](https://github.com/chenqi1126/FreeCP/blob/main/eval.py)、[dist_test.sh](https://github.com/chenqi1126/FreeCP/blob/main/dist_test.sh)、[configs](https://github.com/chenqi1126/FreeCP/tree/main/configs)。[MIT](https://github.com/chenqi1126/FreeCP/blob/main/LICENSE)。
