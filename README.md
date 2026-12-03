# 集团关账 · 多币种余额人民币净额区间试算

FastAPI + SQLite 服务：按月份、单号保存每个单位原币可兑目标币的**正数闭区间**报价；
提交某月一组正负余额后，用**全精度有理数单纯形（exact rational simplex）** 求出折算后
人民币净额可达到的**最小值 / 最大值**，并在两端各附一套可复算的汇率。全程不使用
二进制浮点，因此大额分录相抵后的任意零头都不会被舍入吞掉。

## 目录

```
app/
  main.py        FastAPI 路由、错误映射
  schemas.py     Pydantic 请求校验
  models.py      领域类型与格式校验
  db.py          SQLite（WAL、写事务串行化、历史表）
  repository.py  报价读写、更正、退回、历史
  exact_lp.py    两阶段有理数单纯形（Fraction，零浮点）
  solver.py      分组、可行性判定、精确 LP、角点汇率精确重建
tests/           50 个 pytest（接口 / 求解器 / 精确 LP / 回归 / 并发）
demo/            演示脚本与 curl 请求
Dockerfile / docker-compose.yml
```

## 启动

```bash
docker compose up --build -d
curl -s http://127.0.0.1:8000/health          # {"status":"ok"}
```

SQLite 文件在 compose 卷 `fx-data` 的 `/data/fx.db`，可用环境变量 `FX_DB_PATH` 覆盖。
本地不带 Docker 运行时：

```bash
python -m pip install -r requirements-dev.txt
FX_DB_PATH=/tmp/fx.db uvicorn app.main:app --port 8000
```

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/quotes` | 新建报价；同月同单号已存在 → 409 `ticket_exists` |
| PUT | `/quotes/{month}/{ticket_no}` | 按月份+单号更正（全量替换该单的币种与区间）；不存在则创建；可带 `expected` 做乐观并发校验 |
| GET | `/quotes` | `?month=YYYY-MM` 列出该月报价 |
| GET | `/quotes/{month}/{ticket_no}` | 单张报价 |
| POST | `/quotes/{month}/{ticket_no}/revert` | 退回：撤销最近一次更正，恢复上一版 |
| GET | `/quotes/{month}/{ticket_no}/history` | 更正历史（只增不改审计轨迹） |
| POST | `/trials` | 试算某月一组余额，返回 min/max 与两端汇率 |
| GET | `/health` | 健康检查 |

报价字段：`month`(YYYY-MM)、`ticket_no`、`base_ccy`、`quote_ccy`、`rate_min`、`rate_max`
（`1 base_ccy` 可兑 `[rate_min, rate_max]` 个 `quote_ccy`，端点均为正、包含端点）。

试算请求：

```json
{
  "month": "2026-06",
  "balances": [
    {"currency": "USD", "amount": "1000000"},
    {"currency": "EUR", "amount": "-400000"},
    {"currency": "CNY", "amount": "-1200000"}
  ]
}
```

成功响应（每个角点都带 `rates`、逐币 `contributions`、逐单 `quote_checks`，
另附精确分数 `exact` / `cny_net_exact`）：

```json
{
  "month": "2026-06",
  "groups": [{"id": "GBP+USD", "currencies": ["GBP", "USD"],
              "tickets": ["Q-GBP-001", "Q-USD-001"], "anchored_to_cny": true}],
  "minimum": {
    "cny_net": "4696250", "cny_net_exact": "4696250/1", "exact": true,
    "rates": [{"currency": "CNY", "cny_per_unit": "1", "exact": "1/1", "basis": {...}},
              {"currency": "GBP", "cny_per_unit": "8.625", "exact": "69/8", "basis": {...}}],
    "contributions": [...],
    "quote_checks": [{"ticket_no": "Q-GBP-001", "implied_rate": "0.8",
                      "rate_min": "0.75", "rate_max": "0.8", "satisfied": true}]
  },
  "maximum": {...},
  "quotes_read": 4
}
```

无锚定的固定比价零净额组同样出现在 `groups` 中，`anchored_to_cny` 为 `false`；其各币种
`cny_per_unit` 为 `0`（人民币敞口恒为零），`basis` 内的 `relative_value` 给出外币间精确
相对价值，`quote_checks` 以 `basis: "relative"` 用相对价值复算报价。

暂停试算（HTTP 409，`error.code = trial_blocked`），两类原因用不同 code 区分：

```json
{"error": {"code": "trial_blocked",
  "reasons": [
    {"code": "missing_conversion_chain", "group": "CHF+JPY",
     "currencies": ["CHF"], "tickets": ["Q-CHF-001"]},
    {"code": "contradictory_quotes", "group": "EUR",
     "currencies": ["EUR"], "tickets": ["Q-EUR-001", "Q-EUR-002"]}
  ],
  "solved_groups": [{"id": "USD", "currencies": ["USD"]}],
  "quotes_read": 5}}
```

只有**余额所涉**的组参与判定：未被余额触及的组即便报价自相矛盾也不影响出数
（`solved_groups` 仅作诊断，暂停时整体不返回净额）。

## 模型与算法

* 记 `v[c]` 为 1 单位 `c` 的人民币价值，`v[CNY]=1`。报价 `b→q` 即
  `v[b]/v[q] ∈ [min, max]`，展开为两条 **线性** 不等式；目标 `Σ amount[c]·v[c]`
  也是线性的，所以 min/max 是线性规划。
* **全精度有理数求解**：所有金额、汇率都是有限十进制，可无损转成 `Fraction`。
  LP 由 `app/exact_lp.py` 的两阶段单纯形（Bland 反循环规则）在有理数上求解，
  全程没有二进制浮点。这一点至关重要：当一组正负分录在 1e30 量级相抵、只剩
  1 个单位（甚至 1e-10）的零头时，浮点 LP 会把零头舍入成 0，或在系数超出其
  容差时直接拒解；精确求解保证零头原样保留，且 min/max 选到的是真正的最优端点，
  不再依赖任何“相对误差 1e-7”的容差认证。
* **金额按十进制原值汇总**：同币种多条分录直接以 `Fraction(Decimal)` 相加，
  不经过 float、也不触发 Decimal 的 28 位运算舍入；只有最终渲染成字符串时才做除法。
* **分组**：删除人民币节点后取报价图的连通分量；含人民币报价的分量才被“锚定”。
  USD–CNY 与 EUR–CNY 只通过人民币相连，分属两组、各自独立求解、互不牵连。
* **无锚定的固定比价组**：一个没有任何通往人民币报价的分量通常无法定价
  （`missing_conversion_chain`）。唯一例外：当该分量的币种仅靠**上下限相同的
  外币间固定报价**彼此连通，且余额在这些固定比价下**净额恰为零**时，它没有人民币
  敞口，对总净额贡献恒为 0，于是放行（响应里该组 `anchored_to_cny=false`，
  各币种 `cny_per_unit=0`，`basis` 给出相对价值）。只要净额不能被证明为零，仍按
  缺链暂停。
* **矛盾检查不被零净额跳过**：即使固定比价相抵后净额为零，只要组内**任一**币种
  汇总非零，仍要用组内全部报价（含区间报价）判定是否存在公共可行汇率集；无解即
  `contradictory_quotes`。实现上把组内某币固定为 1、对其余币跑一次精确可行性 LP。
* **可行性 / 缺链优先级**：先判断是否有通往人民币的链（或符合上面的零净额例外），
  没有 → `missing_conversion_chain`；可定价才求 min/max，精确 LP 报不可行
  → `contradictory_quotes`。两者 code、`group`、`tickets` 均不同，可区分原因。
* **两端汇率可复算**：从精确 LP 顶点读取**真正取等**的紧约束端点（无容差），用
  `Fraction` 精确传播；目标未触及的零余额币种用相邻报价端点补齐并逐单校验。最终
  汇率集必须**严格**通过该组每条报价的区间校验，且与最优净额**逐位相等**。
  响应中的 `basis` 说明每个汇率来自哪张单、哪个端点、由谁推导，用原分录即可手算复核；
  `quote_checks` 对无锚定组改用相对价值复算（行内 `basis` 标明 `cny` / `relative`）。

## 更正语义

* 每次试算对该月报价**只做一次 SELECT**，因此同一次试算内所有组共用一套已入库快照；
  更正提交后才对下一次试算可见（WAL 下读事务不会被半写状态打断）。
* 更正是单行 `BEGIN IMMEDIATE` 事务，行级 `revision` 条件更新，全部成功或全部回滚。
* 带 `expected` 的更正若已被他人先改 → 409 `concurrent_correction`，不落库，旧值继续生效。
* `revert` 撤销最近一次更正并恢复上一版；再次 revert 继续向前回溯（不会来回跳），
  历史只增不改，可审计。
* 格式合规但业务上矛盾的报价照常收录（只在涉及余额的试算中判定矛盾）。

## 自测

```bash
python -m pytest tests -q          # 50 passed
python -m pytest tests -q -p no:cacheprovider
```

覆盖：单报价端点、反向报价（CNY→外币）、多跳链、仅经人民币相连的分组隔离、
缺链 vs 矛盾分类、无关组矛盾不阻断、闭区间端点、相关汇率联合取值、精确分数复算、
零余额免链、更正生效/乐观并发/退回回溯/快照一致性、并发试算与并发更正；
`test_exact_lp.py` 单测精确单纯形并与 SciPy HiGHS 在数百个随机实例上交叉核对零偏差；
`test_trial_regressions.py` / `test_trial_http.py` 固化本次两类缺陷的回归场景
（大额相抵零头、1e30 量级单位/亚纳秒零头、端点不被容差误认、顺序无关、
无锚定固定比价组放行及其矛盾检查）。
`tests/test_concurrency.py` 起多线程反复试算同时更正，断言每次净额 min≤max、
`quotes_read` 稳定、无 5xx。

## 已知限制 / 未完成

* 未内置鉴权、限流、审计导出与 OpenAPI 之外的前端；按题目范围只做接口。
* 报价默认“每单一条区间”，同一币种对允许存在多张不同单号（这正是矛盾判定所需）；
  未做单号自动生成或软删除。
* 精确单纯形是纯 Python 的 `Fraction` 实现，币种很多、约束很密的大组会比浮点 LP 慢
  （实测 10 币种约 33ms、20 币种约 137ms、40 币种约 0.65s）；关账批处理常见规模足够，
  若未来单组动辄上百币种，可换稀疏矩阵 / 原生有理数求解器。重复小数（非终止有理数）
  在渲染层按 40 位有效数字截断，但响应同时给出 `numerator/denominator` 精确分数，不丢真值。
* 本环境没有 Docker 可执行文件，`docker compose up --build` **未**在此沙箱实际构建；
  已以干净虚拟环境按 `requirements*.txt`（pinned）装包、成功导入应用并跑完整测试，
  Dockerfile 使用官方 `python:3.11-slim` 并带 healthcheck，compose 配置未改。
* `tests/test_concurrency.py` 用的是进程内线程 + 单进程 SQLite 的并发；多进程/多副本
  部署时需改外部数据库（SQLite 单文件不适合横向扩展）。
