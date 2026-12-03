# AHCPTQ — 来源与导入状态

**当前状态：已导入实际源码快照。**

- 原仓库：https://github.com/Keio-CSG/AHCPTQ
- 核查日期：2026-12-03
- 论文编号：I25-0101
- 研究方向：叶面斑块
- 许可：Apache-2.0

## 许可说明

Retain the original license, copyright and NOTICE files; preserve third-party license exceptions. This is a noncommercial research reference archive; all upstream licenses and third-party notices remain applicable.

核查依据：

- https://github.com/Keio-CSG/AHCPTQ/tree/70cc9971767105486ea22d1c8db8e65853f50f08
- https://github.com/Keio-CSG/AHCPTQ/blob/70cc9971767105486ea22d1c8db8e65853f50f08/LICENSE

## 实际快照

- 上游分支：`main`
- 固定提交：`70cc9971767105486ea22d1c8db8e65853f50f08`
- 导入范围：整个仓库的已跟踪文件。指定子目录时，同时保留根目录文件。
- 已复制上游文件：1590；其中代码文件：1293。
- 上游源码按字节保留；未运行其安装、训练或其他程序。
- 超过 20 MiB 的文件、Git LFS 指针及对象、子模块和指向项目外部的软链接不在本快照内。
- 逐文件 SHA、实际省略项及统计：[`导入记录`](../import-reports/iccv2025-results/AHCPTQ.json)。

## 原始输入清单（存档）

以下文字保留上传清单的原貌，其中“待下载”等历史描述不代表当前状态；以本页顶部及导入记录为准。

### 叶面斑块

I25-0101

AHCPTQ: Accurate and Hardware-Compatible Post-Training Quantization for Segment Anything Model

- 作者实现。查看 SAM 量化操作及 COCO 验证入口，重点核对 HLUQ 和算子实现。 [作者仓库](https://github.com/Keio-CSG/AHCPTQ)
- 查看 [ahcptq](https://github.com/Keio-CSG/AHCPTQ/tree/main/ahcptq)、[README](https://github.com/Keio-CSG/AHCPTQ/blob/main/README.md)、[environment.sh](https://github.com/Keio-CSG/AHCPTQ/blob/main/environment.sh)、[mmdetection](https://github.com/Keio-CSG/AHCPTQ/tree/main/mmdetection)。[Apache-2.0](https://github.com/Keio-CSG/AHCPTQ/blob/main/LICENSE)。
