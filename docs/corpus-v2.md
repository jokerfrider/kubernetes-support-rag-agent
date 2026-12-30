# Kubernetes 客服语料 v2

v2 是一个独立的冻结语料快照，不覆盖 v1 的 10 篇文档、376 个块和原有报告。

## 范围

- 40 篇 Kubernetes 官方中文文档；
- 2 份原创合成 SOP；
- 固定 Kubernetes 仓库提交和 Git tree SHA；
- 所有官方文档使用 CC BY 4.0；
- 原始文件、许可证和 SHA-256 均保存在 `data/raw/kubernetes-v2/` 与 metadata 中。

新增文档覆盖：

- Deployment、StatefulSet、DaemonSet、Job、CronJob；
- Pod 生命周期、探针、Init 容器、QoS 和终止；
- Ingress、EndpointSlice、DNS 与网络策略排障；
- StorageClass、动态制备、卷快照和 PV 配置；
- ConfigMap、Secret 与容器资源；
- ServiceAccount、RBAC 和 API 访问控制；
- Pod、Service 和运行中容器的调试；
- 节点亲和性与水平自动扩缩容。

## 冻结规则

在独立问题和块级证据全部完成前：

- 不新增或删除 v2 文档；
- 不修改分块参数；
- 不运行基于未来题目的模型或参数选择；
- 不覆盖 v1 的冻结评测和报告。

## 当前进度

已在未查看任何 v2 检索结果的情况下完成：

- 48 道候选题；
- 32 道开发集；
- 16 道锁定测试集；
- 39 道带块级证据的题；
- 12 道独立人工复核样本。

候选题状态是 `ai-drafted-pending-independent-review`。在独立复核完成前，不把候选题当作正式验收集，也不在锁定测试集上选择模型或参数。
