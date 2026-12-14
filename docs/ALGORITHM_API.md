# 算法接口

评价口径确认后，团队可以为任意选定算法实现回调。src/roadopt/algorithms 下的现有模板是接口示例。启用其中的实现时，移除该文件的 TEMPLATE 标记。

每个模块提供 run_search(evaluate_fn, search_config, seed)。runner 调用该函数并负责汇总 SearchResult，算法模块不需要返回结果。每次调用 evaluate_fn(c, t) 获得一个不可变 Evaluation，字段包括 TP、FP、FN、Precision、Recall、F1、FP/image、约束违反量、feasible 和 score。可以用 roadopt.objective.rank_key 比较两个 Evaluation。

排序规则如下。

1. 可行解优先。
2. 可行解按 FP/image 升序、Recall 降序、参数字典序。
3. 不可行解按违反量升序、FP/image 升序、Recall 降序、参数字典序。

SA 的数值能量可以使用 Evaluation.score。可行解用 FP/(FP+图数)，不可行解用 1+违反量。两者区间分离，保证可行解优先。同一能量下的精细排序用 rank_key，包括 Recall 和确定性参数平局规则。确认接受策略和最优保留各自使用的比较方式。

算法负责在边界内生成候选。重复参数仍占一次预算；runner 记录缓存命中。没有可行解时，最佳参数文件返回空值。算法出现异常、越界或预算未完成时，日志保留已调用项，运行状态标为 error。
