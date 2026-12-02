# ICASSP 2027 Author Response 代码与实验补强实现计划

- **论文编号**：2044 (*Real-Time Speech Watermarking for Live Voice Communication: Synthetic Speech Provenance and Post-Hoc Recording Attribution*)
- **当前审稿状态**：`3FA1`（Marginal Accept，Substantial novelty）、`3102`（Marginal Accept，Substantial novelty & contribution）、`6152`（Marginal Reject，Moderate concerns）
- **截止日期**：2026-12-09（剩余 7 天）
- **核心目标**：在 12 月 9 日前补齐最关键的实测数据（流式延迟 + 物理因果/跨 RIR 电话信道泛化 + 可选消融），将新结果回填至 **≤ 400 词的 Author Response**，打消 Area Chair（AC）对 `6152`、`3FA1`、`3102` 核心质疑的顾虑。

---

## 0. 当前基线代码状态与审稿核心问题对照

当前已发布模型 `watermarking_model/checkpoints/rtsw_ep20.pth.tar` 及论文 Table 1 / Table 2 的实际实现情况如下：

1. **电话信道与 RIR 实现现状**（论文 Sec. 4.3.1 / 5.1 中未展开写出细节，但代码与所有 Telephony 结果均已包含 RIR）：
   - 训练阶段（`watermarking_model/model/conv2_mel_modules.py` L30–52, L301–319）：加载单条 VOiCES RIR（`Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo-8000hz.wav`，截取 `1.01–1.30 s` 共 4,640 samples），使用 `fftconvolve(y, rir, mode="same")` + 20–25 dB 高斯白噪声 + 300–3400 Hz 带通滤波。
   - 评测阶段（`watermarking_model/distortions/dl.py` L591–604, `detect_eval.py` L39）：使用与训练一致的 `benign_phone_distortion_trainmatch`（attack 34，单条 VOiCES RIR + `mode="same"`）。
   - **导致的问题（`6152` #4 & `3102`）**：
     - `mode="same"` 会造成约 `L/2 = 2320` samples（`145 ms` = `14.5` 个 STFT 帧移，刚好半帧移 `80` samples）的非因果平移；
     - 当 `6152` 仅在推理时换成物理因果的 `benign_phone_distortion`（`dl.py` L547–566, attack 30, `mode="full"[..., :T]`），复数 STFT 相位分布错位，bit recovery 从 90.6% 降至 54%；
     - 训练与测试使用了同一条固定 RIR，缺乏跨未见 RIR 的泛化证明，且论文未写明 RIR/SNR/带通细节。
2. **Silero VAD 门控现状**（`conv2_mel_modules.py` L71–72, L242–262）：
   - 训练与全部评测均在 `Encoder.forward()` 中启用了因果 32 ms（512 samples）Silero VAD 门控（阈值 0.50），但论文 Sec. 4.1 漏写了该组件（`6152` #3）。
3. **推理延迟与消融实验现状**（`3FA1`, `3102`）：
   - 论文中未报告流式预测单步延迟与在线路径耗时，也缺少核心模块的消融实验。

---

## 1. 优先级总览

| 优先级 | 模块 | 预计耗时 | 直接回应的审稿意见 |
|---|---|---|---|
| **P0-1** | 流式推理延迟基准脚本（`benchmark_latency.py`） | 写 15 分钟 + 跑 2 分钟 | `3FA1`、`3102`（缺延迟）；`6152` #1（实时可行性） |
| **P0-2** | 物理因果卷积 + 多 RIR 训练 & 严格分离未见 RIR 评测 | 改 1 小时 + 训 ~10 小时（单卡） + 评 ~1–2 小时 | `6152` #4（**最致命：causal 卷积 54%**）；`3FA1`（过拟合质疑）；`3102`（telephony 细节） |
| **P1（可选）** | 3 组最小消融实验 | 改 20 分钟 + 训 1 晚（多卡并行） | `3102` #2（缺消融） |
| **P0-3** | Rebuttal 数据回填 + 终稿文档修正清单 | 30 分钟 | `3102`（PESQ 措辞）；`6152`（VAD 说明）；全体细节对齐 |

> **安全原则**：所有新权重与评测输出写入独立目录（如 `results/ckpt_causal_rir/`、`results/detect_causal/`），**不覆盖**原 `checkpoints/rtsw_ep20.pth.tar` 及 `results/detect/`、`results/imp/`。

---

## 2. 模块一（P0-1）：实测流式推理延迟脚本

### 目标
量化证明 RT-SW 预测式水印满足实时语音通信延迟约束：
- 后台异步预测 0.5 s 水印的耗时远小于 `δ = 0.5 s`（500 ms）预算；
- 真正位于实时音频传输路径上的“32 ms VAD 门控 + 样本加法”几乎零开销（`< 1 ms`）。

### 新建文件
- `watermarking_model/benchmark_latency.py`

### 实现规格
1. 加载 `config/process.yaml`、`config/model.yaml`、`config/train.yaml` 与 `checkpoints/rtsw_ep20.pth.tar`，设为 `.eval()` + `torch.inference_mode()`。
2. 统计并打印 Encoder 可训练参数量（排除固定 STFT 与 Silero VAD：486,958 params ≈ 0.49M）。
3. **模拟真实单步流式调用**（不要直接调用整句循环 `Encoder.forward`）：
   - **测试 A（异步水印生成耗时，每 0.5 s 触发一次）**：
     - 输入：单条 `2.05 s` 历史语音窗口 `[1, 32800]`（对应 `voice_prefilling = 204` STFT frames）+ `[1, 1, 10]` bitstring；
     - 执行路径：`stft.transform` -> `ENc` -> `msg_linear_in` + `repeat` -> `concat` -> `EM` -> 幅相计算 -> `stft.inverse`，输出 0.5 s（`8000` samples）水印；
     - 统计：20 次 warmup + 200 次迭代，输出 Mean / Std / P95 / P99（ms）与 RTF（`mean_ms / 500.0`）。
   - **测试 B（在线发送路径逐包耗时，每 32 ms 触发一次）**：
     - 输入：单包 `512` samples（32 ms @ 16 kHz）语音 + 预生成的 `512` samples 水印；
     - 执行路径：Silero VAD 单帧推理 + `x_chunk + wm_chunk * mask`；
     - 统计：50 次 warmup + 500 次迭代，输出 Mean / P95（ms）。
4. 分别在 **CUDA GPU**（每次前后 `torch.cuda.synchronize()`）与 **CPU**（单线程 `torch.set_num_threads(1)` 及默认多线程）各跑一遍。

### 预期运行命令
```bash
cd watermarking_model
python benchmark_latency.py --ckpt checkpoints/rtsw_ep20.pth.tar --devices cuda cpu
```

---

## 3. 模块二（P0-2）：物理因果卷积 + 多 RIR 训练与跨 RIR 公平评测

### 目标
彻底解决 `6152` #4（也是唯一 Marginal Reject 的核心杀伤点）：
1. 训练与评测全部采用**物理因果卷积** `fftconvolve(x, rir, mode="full")[..., :T]`；
2. 训练 RIR 池与测试 RIR 池**严格不重叠（Disjoint）**；
3. 证明新模型在 **`6152` 测试的 VOiCES 因果 RIR（attack 30）** 以及 **全新未见的多条真实因果 RIR（attack 35）** 上均保持高准确率，并继续大幅领先 4 个离线 baseline，同时不牺牲 Clean/常规失真性能和 SNR/PESQ。

### 步骤 2.1：RIR 数据准备与严格划分
- **首选方案（开源真实 + 仿真 RIR，最权威）**：
  - 下载 OpenSLR SLR28：
    ```bash
    mkdir -p data/rirs && cd data/rirs
    wget https://www.openslr.org/resources/28/rirs_noises.zip
    unzip -q rirs_noises.zip
    ```
  - 按房间严格划分（保证 **Train ∩ Test = ∅**）：
    - **Train RIR 目录**（`data/rirs/train_rirs/`）：取 `RIRS_NOISES/simulated_rirs/smallroom` + `mediumroom`（随机抽 1000–2000 条）或 `real_rirs_isotropic_noises` 前 80% 房间；
    - **Held-out Test RIR 目录**（`data/rirs/test_rirs/`）：取 `real_rirs_isotropic_noises` 后 20% 完全未见过的真实房间 RIR（约 20–50 条）；
    - **独立 Held-out VOiCES Causal RIR**：保留原 torchaudio VOiCES RIR（**严禁放入 Train RIR 目录**！），使其成为 100% 未见过的真实因果测试 RIR，同时直接复现 `6152` 测出 54% 的评测场景。
- **备选快速方案（若服务器不便下载大文件）**：
  - 用 Python 合成 1000 条不同混响时间 $T_{60} \in [0.08, 0.45]\text{ s}$ 的因果指数衰减 RIR 放入 `data/rirs/train_rirs/` 用于训练；
  - 测试时全部采用真实录制的 VOiCES RIR（causal `mode="full"[:T]`）作为完全未见过的真实因果 RIR。

### 步骤 2.2：新建统一 RIR 管理模块
- **新建文件**：`watermarking_model/distortions/rir_bank.py`
- **关键逻辑**：
  1. 扫描目录内所有 `.wav`，重采样至 `target_sr`（单声道）；
  2. **因果对齐预处理**（防止不同 RIR 文件开头静音长度不一）：
     - 找到直达声主峰 `peak = int(torch.argmax(torch.abs(wav)))`；
     - 从 `peak` 向后截取最多 `int(0.30 * target_sr)` samples（保证 `rir[0]` 即直达声，无前导静音，物理严格因果）；
     - 执行 L2 归一化：`rir = rir / (torch.linalg.vector_norm(rir, ord=2) + 1e-8)`。
  3. 缓存在内存中，提供接口：
     - `load_rir_bank(rir_dir, target_sr) -> List[Tensor]`
     - `sample_rir(bank, rng=None) -> Tensor`（支持固定 RNG 种子，保证评测可复现）。

### 步骤 2.3：修改训练失真层（`conv2_mel_modules.py`）
- **修改文件**：`watermarking_model/model/conv2_mel_modules.py`（`Decoder.__init__` 与 `Decoder.forward`，约 L268–322）
- **具体改动**：
  1. 从 `train_config["optimize"]` 读取可选参数（默认值保持与旧 checkpoint 完全兼容）：
     - `rir_mode`: 默认 `"same"`；新配置设为 `"causal"`；
     - `rir_train_dir`: 训练 RIR 目录路径（若为 `None` 则回退旧单条 VOiCES RIR）；
     - `random_shift_max`: 默认 `0`；新配置设为 `160`（即 1 个 `hop_length` = 10 ms）；
     - `phone_snr_min` / `phone_snr_max`: 默认 `20` / `26`（可按需测试 `15`–`26` 以增强噪声抗性，首版建议先用 `20`–`26` 保持 SNR/PESQ 稳定）。
  2. 在 `Decoder.forward` 的 `if self.distortion:` 分支中：
     - 当 `self.rir_mode == "causal"`：
       - 从训练 RIR 池为当前 batch 随机采样 RIR（若支持 batch 内不同 RIR，可逐样本卷积或每个 step 抽一条 RIR，前者泛化更强、后者几乎零速度开销）；
       - 执行物理因果卷积：
         ```python
         rir_applied = fftconvolve(y, rir, mode="full")[..., : y.shape[-1]]
         ```
       - **亚帧相位平移不变性增强**（关键 DSP 改进）：
         - 当 `self.random_shift_max > 0` 时，随机采样 `s = torch.randint(0, self.random_shift_max, (1,)).item()`，将 `rir_applied` 右移 `s` 个采样点（左侧补零并截断至原长 `y.shape[-1]`）；
         - 原因：消除复数 STFT 解码器对特定半帧相位偏移的依赖，确保对任意未见 RIR、任意 VoIP 编解码器帧偏移都稳健。
       - 接着正常执行 `add_noise(rir_applied, torch.randn_like(y), snr_db)` 和 `julius.bandpass_filter(..., 300 / sr, 3400 / sr)`。
- **重要避坑提示**：
  - `train.py` L332 中 `lambda_a = lambda_m = train_config["optimize"]["lambda_a"]` 是原模型有效 `lambda_m = 0.01` 的既定行为（见 `train.yaml` L15–16 注释），**不要改动 `train.py` 的损失权重逻辑**，以免音质 SNR/PESQ 发生意外偏移。

### 步骤 2.4：新建因果多 RIR 训练配置与启动训练
- **新建文件**：`watermarking_model/config/train_causal_rir.yaml`
  - 基于 `config/train.yaml` 复制修改：
    ```yaml
    path:
      raw_path: "/data/yizwen/LibriSpeech_wav"
      ckpt: "results/ckpt_causal_rir/"
      log_path: "results/log_causal_rir/"

    optimize:
      # 其余保持与 train.yaml 一致
      distortion: true
      rir_mode: "causal"
      rir_train_dir: "/data/yizwen/rirs/train_rirs"
      random_shift_max: 160
      phone_snr_min: 20
      phone_snr_max: 26

    wandb:
      enabled: true
      project: "real-time-voice-watermark"
      name: "plainVAD_20ep_causal_multiRIR_shift160"
    ```
- **训练策略**：
  - **正式版（主推）**：从头训练 20 epochs（约 10 小时，单卡过夜完成，完全干净无历史 `mode="same"` 残留）：
    ```bash
    TRAIN_CFG=config/train_causal_rir.yaml bash watermarking_model/shs/train_and_eval.sh
    ```
  - **快速验证（可选，若有多卡并行）**：同时用 `--restore_ckpt checkpoints/rtsw_ep20.pth.tar` 微调 5–8 epochs（将 `iter.epoch` 设为 25–28），2–3 小时即可先看到因果泛化趋势。

### 步骤 2.5：扩展评测失真与跨方法公平对比
- **修改文件 1**：`watermarking_model/distortions/dl.py`
  - 保留 **attack 30**（`benign_phone_distortion`：VOiCES 因果 `mode="full"[:T]` + 20–25 dB 噪声 + 300–3400 Hz 带通——直接对应 `6152` 测出的 54%）；
  - 新增 **attack 35**（`benign_phone_distortion_unseen_causal`：从 `RTSW_TEST_RIR_DIR` 环境变量指定的 Held-out Test RIR 目录随机抽取真实 RIR + `mode="full"[:T]` + 20–25 dB 噪声 + 300–3400 Hz 带通）；
  - *(可选加分)* 新增 **attack 36**（真实 VoIP 编解码器：`ffmpeg` `libopus` 12 kbps 窄带/全带往返 + 因果未见 RIR）。
- **修改文件 2**：`watermarking_model/evaluate.py` & `watermarking_model/detect_eval.py`
  - `evaluate.py` 的 `DISTORTIONS` 加入 `("phone_call_causal_voices", 30, 0)` 与 `("phone_call_causal_unseen", 35, 0)`；
  - `detect_eval.py` 支持新增 `--suite causal_phone`（或直接扩展 `DISTORTIONS`）输出至 `results/detect_causal/`。
- **两步验收流程**：
  1. **5 分钟快检**（训完立即跑）：
     ```bash
     cd watermarking_model
     RTSW_TEST_RIR_DIR=/data/yizwen/rirs/test_rirs \
     python evaluate.py \
       --ckpt results/ckpt_causal_rir/pth/none-conv2_20.pth.tar \
       -t config/train_causal_rir.yaml \
       --n_items 200
     ```
     **验收门槛**：
     - `none`（Clean）≥ 95–97%，SNR ≈ 38–40+ dB；
     - `phone_call_causal_voices`（attack 30）≥ 85%（从原来的 54% 大幅修复）；
     - `phone_call_causal_unseen`（attack 35）≥ 85%（证明真正泛化到未见过的因果 RIR）；
     - `low_pass_4k` / `high_pass_500` / `compression` / `median_filter` / `noise_suppression` 等常规未见失真不明显退化。
  2. **全方法公平对比（RT-SW 新权重 + 4 个 Baseline）**：
     - 在完全相同的因果未见 RIR（attack 30 & attack 35）以及 `imperceptibility.py`（SNR / PESQ）上评测 `RTSW`、`AudioSeal`、`WavMark`、`Timbre`、`SilentCipher`（优先跑完整 `LibriSpeech-dev` ~2300 条，时间充裕再跑全四库）；
     - 用 `detect_report.py` 汇总精确的 **Acc、TPR@1%FPR、AUC、SNR、PESQ**。

---

## 4. 模块三（P1，可选加分）：极简消融实验（回应 `3102`）

仅在 P0-1 和 P0-2 全部顺利完成后、且有空闲 GPU 时执行。通过配置开关控制，改动极小：

| 消融变体 | 代码/配置改动 | 验证目标 |
|---|---|---|
| **w/o Telephony Layer** | 新建 `train_abl_nodist.yaml`，仅改 `optimize.distortion: false`（零代码改动） | 量化电话失真层对 causal unseen telephony 的增益 |
| **w/o Frequency Repetition** | 在 `conv2_mel_modules.py` L106–109, L201, L294–297, L326–336 增加 `freq_repeat: bool` 开关（代码内原注释已保留单频段实现），设为 `false` | 量化频率冗余在低通/带通/电话信道下的增益 |
| **w/o Predictive Offset** | 新建 `train_abl_nopred.yaml`，将 `watermark.future_amt_second: 0.0`（或对比 `0.25 s` vs `0.5 s`） | 量化预测提前量带来的精度/延迟权衡 |

评测只需在 `LibriSpeech-dev` 上跑 `evaluate.py --n_items 500`（Clean / Low-pass 4k / Causal Unseen Telephony / SNR）。

---

## 5. 模块四（P0-3）：Rebuttal 回填与终稿修改清单

跑出 P0-1 和 P0-2 实测数字后，立即替换至 ≤ 400 词 Author Response 中的对应数据槽：

1. **延迟槽（回应 `3FA1`, `3102`, `6152` #1）**：
   - 将 `(our 0.49M-param encoder fits within 0.5s)` 替换为实测值，例如：
     `predicting a 0.5s watermark takes [X.X]ms on GPU ([Y.Y]ms on CPU, <<500ms budget), while 32ms VAD gating + addition adds [Z.Z]ms.`
2. **因果 & 未见 RIR 槽（核心反转 `6152` #4）**：
   - 将原本的“承诺重训”替换为硬实测结果，例如：
     `Retraining with causal mode="full" across disjoint training RIRs (+sub-hop shift augmentation), RT-SW recovers [AA.A]% Acc ([0.AAA] AUC) on the held-out causal VOiCES RIR (up from 54%) and [BB.B]% ([0.BBB] AUC) across held-out real causal RIRs, still far outperforming offline AudioSeal ([C]%), WavMark ([D]%), SilentCipher ([E]%), and Timbre ([F]%), while keeping [SS.S] dB SNR / [P.PPP] PESQ.`
3. **可选消融槽（回应 `3102` #2）**：
   - 如有时间跑完 P1，加 1 句：
     `Ablations on LibriSpeech-dev confirm telephony training (+[X]%), frequency repetition (+[Y]%), and predictive offset each contribute as claimed.`
4. **终稿（Camera-Ready）必须同步修订项**：
   - Sec. 4.1：补充说明 32 ms 因果 Silero VAD 门控（`6152` #3）；
   - Sec. 4.3.1 & 5.1：完整写明电话信道参数（因果 RIR 来源与 Train/Test 划分、SNR 范围、300–3400 Hz 带通）以及 Table 1 中 RT-SW 为连续滑动窗口流式、baseline 为离线（`3FA1`, `3102`, `6152`）；
   - Sec. 5.2：修正 PESQ 措辞以严格匹配 Table 2（AudioSeal PESQ 4.426 > RT-SW 4.163，RT-SW 在 SNR 上领先 3 个 baseline）（`3102` #3）；
   - Sec. 5.2：统一正文与 Table 1 的小数位（如 `97.6%` / `0.959` / `73.4%`，消除 `97.4%` vs `97.6%` 的细微排版不一致）。

---

## 6. 7 天执行排期（2026-12-02 → 2026-12-09）

- **Day 1（12 月 2 日）**：
  - 实现并运行 **P0-1（`benchmark_latency.py`）**，记录 GPU/CPU 延迟；
  - 下载并划分 SLR28 RIR（确保 VOiCES RIR 与 test RIRs 不在训练集）；
  - 实现 **P0-2**（`rir_bank.py` + `conv2_mel_modules.py` + `train_causal_rir.yaml`），启动 20 epochs 因果多 RIR 过夜训练。
- **Day 2（12 月 3 日）**：
  - 训练结束后立即跑 `evaluate.py --n_items 200` 快检（确认 attack 30 & 35 均 ≥ 85%，Clean & SNR 达标）；
  - 修改 `dl.py` & `detect_eval.py`，跑新 RT-SW + 4 个 baseline 在 causal VOiCES RIR + unseen causal RIR 上的完整对比评测和 `imperceptibility.py`。
- **Day 3–4（12 月 4–5 日）**：
  - 若首版 causal 模型某项指标偏低（如 SNR 或常规失真微降），留作调参（例如调整 `random_shift_max` 或 `snr_range`）再训一版；
  - 若首版直接达标且有空闲 GPU，跑 **P1 消融实验**。
- **Day 5–6（12 月 6–7 日）**：
  - 将全部新实测数据整合进 **≤ 400 词 Author Response**，用脚本严格校验词数（确保空格分词与连字符分词均 < 400 词）并逐一核对原始日志数字。
- **Day 7（12 月 8 日，截止前一天）**：
  - 最终通读校对并提交至 ICASSP 2027 系统。
