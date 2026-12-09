# 陶艺柴窑工坊精排与釉色打散开窑时效重排 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：纯 Python 3.11 标准库实现的陶艺工坊多阶段精排、流派打散与开窑倒计时重排后端引擎，结合 SQLite WAL 乐观锁版本台账与配置哈希缓存失效总线。
- 目标场景：陶艺体验预约平台检索服务将候选窑口场次经过特征归约、温度校准打分、分布外拒识、技法滑动打散配额分配与开窑临期重排，输出技法不连屏且可溯源的终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `potter_ctx_in` | 访客技法偏好、UTC 半开时段、预算与候选工坊解析隔离 | `PotterContextService.ingest` | `src/ceramic_studio_rank/potter_ctx_in/session_parser.py` | `tests/test_potter_ctx_in.py` |
| `glaze_welford` | 烧成成品率、窑温稳定性与评分的单趟 Welford 归约 | `GlazeWelfordService.normalize_batch` | `src/ceramic_studio_rank/glaze_welford/welford_scaler.py` | `tests/test_glaze_welford.py` |
| `studio_fine_score` | 平移 LogSumExp/Softmax 校准打分、自由能拒识与批不变性 | `StudioFineScoreService.score_batch` | `src/ceramic_studio_rank/studio_fine_score/calibrated_scorer.py` | `tests/test_studio_fine_score.py` |
| `craft_div_mixer` | 滑动窗口技法/釉色防连屏打散与 Hamilton 最大余额配额分配 | `CraftDivMixerService.mix_slate` | `src/ceramic_studio_rank/craft_div_mixer/slate_mixer.py` | `tests/test_craft_div_mixer.py` |
| `firing_win_rerank` | 开窑半开时段校验、指数半衰期临期加权与空池守卫 | `FiringWinRerankService.rerank` | `src/ceramic_studio_rank/firing_win_rerank/kiln_countdown.py` | `tests/test_firing_win_rerank.py` |
| `studio_pol_vault` | SQLite WAL 乐观锁策略发布/回滚与配置哈希广播失效 | `CLI publish/rollback` / `POST /api/pottery/policy/*` | `src/ceramic_studio_rank/studio_pol_vault/policy_registry.py` | `tests/test_studio_pol_vault.py` |
| `pottery_rank_log` | 绑定策略哈希的终排单归档查询、原子 JSON 导出与两阶段幂等排单台账 | `CLI logs` / `GET /api/pottery/logs` / `POST /api/pottery/rank`（`idempotency_key`） | `src/ceramic_studio_rank/pottery_rank_log/slate_archiver.py`、`ranking_ledger.py` | `tests/test_pottery_rank_log.py`、`tests/test_ranking_ledger.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 策略并发发布与回滚 | 陈旧版本覆盖新近生效权重与窑期配置 | 在 SQLite `BEGIN IMMEDIATE` 事务内校验 `expected_version`，冲突抛 `StaleVersionError` | `src/ceramic_studio_rank/studio_pol_vault/policy_registry.py` | `tests/test_studio_pol_vault.py::TestStudioPolVault::test_stale_version_publish_rejected_optimistic_lock` |
| 极端对数几率与高偏移特征 | `exp()` 上溢 `NaN/Inf` 或大均值方舟方差相消 | 采用减最大值的平移 LogSumExp 与单趟 Welford 算法，方差根号内加 `eps` | `src/ceramic_studio_rank/studio_fine_score/calibrated_scorer.py` | `tests/test_studio_fine_score.py::TestStudioFineScore::test_extreme_logits_shifted_logsumexp_no_overflow` |
| 分布外商业摊点与高置信误判 | 未校准打分对异常摊点给出虚高概率 | 使用温度缩放降低 ECE，并计算 Helmholtz 自由能与最大 Z 分数拦截异常场次 | `src/ceramic_studio_rank/studio_fine_score/calibrated_scorer.py` | `tests/test_studio_fine_score.py::TestStudioFineScore::test_temperature_calibration_ece_and_ood_rejection` |
| 混合填充分批推理漂移 | 填充槽位或样本数变化影响有效工坊分数 | 推理期锁定基线统计并传递 `valid_mask`，有效位置得分与单条推理误差 `< 1e-9` | `src/ceramic_studio_rank/studio_fine_score/service.py` | `tests/test_studio_fine_score.py::TestStudioFineScore::test_batch_invariance_single_vs_padded_batch` |
| 拆批/乱序/补空位导致顺位与得分漂移 | 各子批独立拟合基线并各自 softmax，候选切分改变归一化结果 | `score_in_chunks` 先在全队列冻结唯一 Welford 基线，分块仅做 O(chunk) 归一化，最后对全部入选候选执行一次全局 softmax，输出与整批逐位一致 | `src/ceramic_studio_rank/studio_fine_score/service.py` | `tests/test_studio_fine_score.py::TestStudioFineScore::test_chunked_scoring_matches_whole_batch_across_order_and_masks` |
| 策略切换/回滚后旧规则仍出单 | 在途排单按已撤策略算出结果却照常入账 | 两阶段台账先登记 `PENDING`，在锁定策略快照下计算，提交前用生效 `config_hash` 做围栏；非临期不一致即扣留为 `WITHHOLD_STALE_POLICY`，临期窗口豁免出单 | `src/ceramic_studio_rank/pottery_rank_log/ranking_ledger.py`、`src/ceramic_studio_rank/cli.py` | `tests/test_ranking_ledger.py::TestRankingLedger::test_withdrawn_policy_result_withheld_and_no_slate` |
| 回执丢失重试产生重复排单 | 同一请求被重复执行并重复归档 | 以 `idempotency_key` 登记台账，终排单表对幂等键建唯一索引并采用确定性 slate id；`POSTED` 尝试重放已存结果，键指纹冲突返回 409 | `src/ceramic_studio_rank/pottery_rank_log/slate_archiver.py` | `tests/test_ranking_ledger.py::TestRankingLedger::test_retry_replays_posted_slate_without_duplicate` |
| 整数配额舍入尾差 | 各流派独立取整后总槽位少于或多于目标数 | 采用 `Decimal` 精确比例加最大余额（Hamilton）法分配并校验总和守恒 | `src/ceramic_studio_rank/craft_div_mixer/slate_mixer.py` | `tests/test_craft_div_mixer.py::TestCraftDivMixer::test_largest_remainder_quota_conservation` |
| 跨时区开窑临界端点重合 | 相邻开窑窗口端点 `12:00Z` 被重复计入或遗漏 | 所有时段统一归约到 UTC 并采用左闭右开 `[start, end)` 重叠与包含判定 | `src/ceramic_studio_rank/firing_win_rerank/kiln_countdown.py` | `tests/test_firing_win_rerank.py::TestFiringWinRerank::test_half_open_utc_window_boundary_no_double_count` |
| 策略变更后下游陈旧缓存 | 权重或半衰期改版后仍命中旧缓存结果 | `studio_pol_vault` 切换 `config_hash` 后通过 `PolicyEpochBus` 同步清空精排、重排与日志缓存 | `src/ceramic_studio_rank/core/pottery_wal_store.py` | `tests/test_end_to_end.py::TestEndToEnd::test_policy_publish_rollback_invalidates_three_modules` |

## 4. 核心一致性与工程不变式
- **版本单调与配置哈希一致**：`studio_pol_vault` 每次发布产生严格递增的整数版本号，并基于规范化 JSON 计算 SHA-256 `config_hash`；每次精排结果与审计日志均携带同一 `config_hash`。
- **概率与配额数值守恒**：批内候选概率经过 6 位 `Decimal` 量化后总和严格等于 `1.000000`；理论配额之和严格等于 `target_slots`。
- **批不变性与只读兜底**：相同有效样本集合在单条、填充批次、任意分块、乱序与补空位下输出一致（分块冻结全队列基线并使用全局 softmax）；数据库不可写或导出目录为普通文件时返回结构化 `StoragePersistenceError` 而不损坏既有文件。
- **两阶段入账与幂等守恒**：每个 `idempotency_key` 在台账中至多一条尝试记录、在终排单表中至多一条排单；撤下策略的非临期结果绝不入账，临期窗口可豁免围栏出单，回执丢失重试只重放不重复排单。
- **万单回放资源边界**：流式分块将单候选诊断 Decimal 物化推迟到终排单入选者，10000 候选下打分耗时较整批下降约 40%、峰值内存低于整批（基准见 `scripts/bench_replay.py`，约束为耗时降幅 ≥30%、峰值内存 ≤2 倍）。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，无第三方依赖与外网请求。
- 当前覆盖陶艺体验工坊静态及准实时场次重排，不包含在线支付下单与物理窑炉传感器硬件驱动。
