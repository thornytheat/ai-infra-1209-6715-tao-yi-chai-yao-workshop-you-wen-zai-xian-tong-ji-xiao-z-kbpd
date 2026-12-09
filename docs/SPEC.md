# ceramic_studio_rank 技术契约与算法规格

## 1. 数据结构与单位契约

| 字段 | 类型与精度 | 时区 / 范围约束 | 说明 |
|---|---|---|---|
| `session_start_utc` / `session_end_utc` | ISO-8601 UTC `datetime` | 必须显式带时区偏移，`start < end` | 访客体验半开时间窗 `[start, end)` |
| `unseal_start_utc` / `unseal_end_utc` | ISO-8601 UTC `datetime` | 必须显式带时区偏移，`start < end` | 柴窑开窑冷却半开窗 `[unseal_start, unseal_end)` |
| `bench_fee_cny` / `max_bench_fee_cny` | `Decimal("0.01")` | `>= 0.00` | 拉坯机/窑位体验费（人民币元） |
| `firing_yield_rate` | `float` | `[0.0, 1.0]` | 历史出窑完整成品率 |
| `kiln_temp_stability` | `float` | `[0.0, 1.0]` | 烧成升温曲线温控稳定度 |
| `studio_rating` | `float` | `[0.0, 5.0]` | 体验客复购与导师指导评分 |
| `batch_softmax_prob` | `Decimal("0.000001")` | `[0, 1]`，批内总和 `== 1.000000` | 最大余额法量化后的批内归一化概率 |

## 2. 核心数学公式与数值容限

1. **单趟 Welford 方差归约**：
   - 增量更新：$\delta = x_n - \mu_{n-1}$，$\mu_n = \mu_{n-1} + \delta / n$，$M_{2,n} = M_{2,n-1} + \delta (x_n - \mu_n)$。
   - 安全标准差：$\sigma_{\text{safe}} = \sqrt{\max(0, M_{2,n} / n) + \varepsilon}$，其中 $\varepsilon > 0$（默认 $10^{-6}$），确保常数值特征与大偏移特征均无除零或开方负值。
2. **平移 LogSumExp 与温度校准**：
   - $\text{LogSumExp}(z) = m + \ln \sum_i \exp(z_i - m)$，其中 $m = \max_i z_i$。
   - 温度校准分：$s_i = \sigma(z_i / T)$，校准温度 $T > 0$。
   - Helmholtz 自由能：$F(x) = -T \cdot \text{LogSumExp}(z / T)$；当 $F(x) > \tau_{\text{OOD}}$ 或 $\max |z_{\text{norm}}| > z_{\max}$ 时触发 `OOD_ENERGY_REJECTED`。
3. **批不变性误差容限**：
   - 对于给定基线及有效掩码 `valid_mask`，单条推理与任意填充批次对应有效槽位的 `calibrated_score` 与 `helmholtz_free_energy` 绝对误差 `< 1e-9`。
   - 分批（`score_in_chunks`）、候选乱序与补空位（无效掩码槽）场景下，先在全队列上冻结唯一 Welford 基线，再对全部入选候选执行一次全局 softmax，因此任意分块边界下每个候选的 `calibrated_score`、`batch_softmax_prob` 与最终顺位与整批一次推理逐位一致。
4. **Hamilton 最大余额配额**：
   - 精确配额 $q_c = \frac{w_c}{\sum_k w_k} \cdot S$，取整 $f_c = \lfloor q_c \rfloor$ 后按小数余项 $q_c - f_c$ 降序分配剩余槽位，满足 $\sum_c a_c = S$。
5. **开窑倒计时指数衰减加权**：
   - 临期增益 $\Delta_{\text{win}} = w_{\text{boost}} \cdot \exp\left(-\frac{\ln 2 \cdot \max(0, t_{\text{rem}})}{t_{1/2}}\right)$，其中 $t_{1/2} > 0$ 为半衰期（小时）。

## 3. 错误码规范

| 错误码 | 触发场景 | 处理策略 |
|---|---|---|
| `MISSING_TIMEZONE` | 时间戳未携带 `Z` 或偏移量 | 拒绝请求并返回 HTTP 400 |
| `OVER_BUDGET` / `NO_AVAILABLE_BENCH` | 工坊费用超预算或空位不足 | 隔离至 `rejected` 清单并继续处理其余候选 |
| `OOD_ENERGY_REJECTED` | Helmholtz 自由能超过阈值或特征严重偏离 | 从精排池剔除并记入 `ood_rejected` |
| `EMPTY_CANDIDATE_POOL` / `ALL_WINDOWS_CLOSED` | 候选池为空或全部开窑窗已关闭/不重叠 | 安全返回空终排单与状态码，无除零异常 |
| `STALE_POLICY_VERSION` | 策略发布/回滚携带过期版本号 | 事务回滚并返回 HTTP 409 |
| `WITHHOLD_STALE_POLICY` | 排单计算期间生效策略被切换/回滚，提交前围栏校验发现配置哈希已变且无临期窗口 | 两阶段台账扣留该待入账结果，不生成终排单；同一幂等键重试保持扣留 |
| `IDEMPOTENCY_KEY_CONFLICT` | 同一幂等键被用于不同的请求载荷（请求指纹不一致） | 拒绝请求并返回 HTTP 409，不产生排单 |
| `INVALID_CHUNK_SIZE` | 分批大小不是正整数 | 拒绝请求并返回 HTTP 400 |
| `STAGE_GRAPH_CYCLE` | 策略阶段依赖存在有向环 | 拒绝发布并返回环节点集合 |
| `DB_PATH_NOT_WRITABLE` / `EXPORT_WRITE_FAILED` | 持久化路径不可写或父路径为普通文件 | 清理临时文件并抛结构化持久化异常 |

## 4. 两阶段幂等排单台账

| 状态 | 含义 | 终排单 |
|---|---|---|
| `PENDING` | 已登记尝试，管线计算中（含回执丢失后的在途态） | 无 |
| `POSTED` | 围栏通过并完成入账，结果可重放 | 恰好一条 |
| `WITHHOLD_STALE_POLICY` | 策略已撤且无临期窗口，待入账结果被扣留 | 无 |
| `REJECTED` | 空候选池或全部开窑窗关闭的合法非出单结果 | 无 |

- 排单请求先以 `idempotency_key` 登记 `PENDING`，再在锁定的策略快照下计算；提交前比对当前生效 `config_hash`，撤下规则算出的结果在非临期时一律扣留，不入账、不出单。
- 临期开窑（`IMMINENT_UNSEAL`）窗口豁免策略围栏：即使策略已切换，仍在窗口关闭前完成出单，并在归档元数据中记录 `fence_overridden_imminent`。
- 回执丢失后携带同一幂等键重试：`POSTED` 直接重放已存终排单，不重复排单；键对应不同请求指纹时返回 `IDEMPOTENCY_KEY_CONFLICT`。
- 终排单表对 `idempotency_key` 建唯一索引，归档采用确定性 slate id，并发重试依赖索引冲突收敛为同一条记录。
