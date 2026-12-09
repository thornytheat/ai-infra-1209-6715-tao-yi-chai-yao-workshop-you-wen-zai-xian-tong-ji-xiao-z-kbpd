> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# ceramic_studio_rank — 陶艺柴窑工坊精排与釉色打散开窑时效重排

面向陶艺体验预约场景的精排、流派多样性打散与开窑倒计时重排引擎，采用 **Python 3.11 纯标准库**实现（零第三方依赖），内置 SQLite WAL 乐观锁策略台账与 `http.server.ThreadingHTTPServer` HTTP API。

## 核心能力

- **访客上下文解析与候选隔离 (`potter_ctx_in`)**：校验拉坯/柴烧/青瓷/手捏等技法偏好、体验客等级、带时区的半开 UTC 会话时间窗 `[start, end)` 与 `Decimal` 席位预算上限，自动隔离超预算、零空位与异常格式记录。
- **Welford 稳健特征归约 (`glaze_welford`)**：对烧成成品率、窑温稳定性、工坊评分执行单趟 Welford 在线均值与方差归约（`eps` 置于 `sqrt(var + eps)` 内），避免大基线偏移相消与零方差除零。
- **校准精排与自由能拒识 (`studio_fine_score`)**：采用最大平移 LogSumExp / Softmax 与 `Decimal` 最大余额概率守恒，结合温度缩放校准与 Helmholtz 自由能拒识异常场次，严格保证带掩码批推理的批不变性。`score_in_chunks` 支持流式分批：在全队列冻结唯一 Welford 基线、对全部入选候选执行一次全局 softmax，使候选乱序、分批或补空位下的得分与顺位与整批逐位一致。
- **两阶段幂等排单台账 (`pottery_rank_log`)**：以 `idempotency_key` 登记 `PENDING → POSTED / WITHHOLD_STALE_POLICY / REJECTED` 状态机。提交前用生效 `config_hash` 做策略围栏，撤下规则算出的非临期结果只扣留不出单；临期开窑窗口（`IMMINENT_UNSEAL`）豁免围栏赶在窗口关闭前出单；回执丢失后同键重试只重放已存终排单，绝不重复排单。
- **流派滑动窗口打散与配额守恒 (`craft_div_mixer`)**：在滑动窗口内抑制连续同技法/同釉色工坊连屏，并用最大余额（Hamilton）法按 `Decimal` 比例分配体验席位，确保分配总和精确等于目标槽位数。
- **开窑倒计时临期重排 (`firing_win_rerank`)**：以严格半开区间 `[unseal_start_utc, unseal_end_utc)` 判定开窑窗口重叠与失效，基于指数半衰期计算临期加权并安全兜底空池场景。
- **策略版本仓与审计台账 (`studio_pol_vault` / `pottery_rank_log`)**：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁实现权重与窑口策略发布/回滚，`config_hash` 变更自动失效精排、重排与日志缓存，支持 `tempfile` + `os.replace` 原子 JSON 导出。

## 快速启动

### 本地 CLI 运行

```bash
cd projects/6715
PYTHONPATH=src python3 -m ceramic_studio_rank.cli demo
PYTHONPATH=src python3 -m ceramic_studio_rank.cli degraded
PYTHONPATH=src python3 -m ceramic_studio_rank.cli logs --limit 10
# 幂等 + 流式分批排单（重试同一 --idempotency-key 不重复出单）
PYTHONPATH=src python3 -m ceramic_studio_rank.cli rank \
  --input-json request.json --idempotency-key IDEM-001 --chunk-size 512
# 万单回放性能基准（打分耗时降幅与峰值内存对照）
PYTHONPATH=src python3 scripts/bench_replay.py
```

### 运行测试套件

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 启动 HTTP 服务与 Docker Compose

```bash
PYTHONPATH=src CSR_HOST=127.0.0.1 CSR_PORT=19215 python3 -m ceramic_studio_rank.server
# 编排默认按请求锁定策略快照重算（关闭阶段缓存）；如需启用配置哈希缓存可设置
CSR_ENABLE_STAGE_CACHE=1
# 或使用 Docker Compose
docker compose up --build -d
curl -s http://127.0.0.1:19215/healthz
```

## HTTP 接口清单

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 健康检查、SQLite WAL 模式与当前生效策略版本/哈希 |
| `GET` | `/routes` | 可用路由清单 |
| `POST` | `/api/pottery/rank` | 执行访客工坊精排、釉色打散与开窑临期重排；支持 `idempotency_key`（两阶段幂等台账）、`chunk_size`（流式分批）与 `reference_utc` |
| `POST` | `/api/pottery/policy/publish` | 乐观锁发布新版本策略并广播失效下游缓存 |
| `POST` | `/api/pottery/policy/rollback` | 乐观锁回滚至历史策略版本 |
| `GET` | `/api/pottery/logs` | 查询绑定 `config_hash` 的终排单审计记录 |
