#!/usr/bin/env bash
# Qwen3.5-35B-A3B MoE GRPO RL with Megatron, SWE uniagent rollout, colocate_async.
# Single-node 16 NPUs by default. Uses pd1225/verl + pd1225/uni-agent.
#
# Requirements on Ascend (source install per the MindSpeed-Bridge install guide:
# https://gitcode.com/Ascend/MindSpeed-Bridge/blob/master/docs/zh/install_guide.md):
#   - 16 NPUs (2*64GB each, e.g. a single A3 node)
#   - The NPU path uses MindSpeed-Bridge by default, with ascend GDN enabled:
#       +actor_rollout_ref.actor.megatron.override_transformer_config.use_triton_gdn=False
#       +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=True
#     GDN models with use_ascend_gdn=True also need the AscendC op package `fla_npu`:
#     https://gitcode.com/Ascend/MindSpeed-Bridge/blob/master/docs/zh/feature/ascend_gdn.md
#
# NPU path notes (default targets a single-node 16-NPU Atlas A3):
#   - rl_config.enabled=True (set in the npu ROLLOUT below) is required for
#     RL weight sync with vllm-ascend >= v0.27.1rc1: those builds default to
#     the NZ weight layout (weight_nz_mode=1), which breaks the in-place
#     ND-format weight updates Megatron pushes to vLLM each training step.
#   - SWE trajectories are long (prompt 8k + response 128k). NPU default CP=4
#     so per-rank token length stays within Megatron / vLLM budgets.
#
# Launch:
#   bash swe_2p2d_async_pool.sh
#   DRY_RUN=1 bash swe_2p2d_async_pool.sh
#   HYDRA_CHECK=1 bash swe_2p2d_async_pool.sh

# Fail before delay, cache cleanup, or Ray start if SWE runtime packages are missing.
if ! python3 - <<'PY'
import importlib.util
import sys
from importlib.metadata import PackageNotFoundError, distribution

missing = []
for dist, module, hint in (
    ("openyuanrong-sandbox", "yr_sandbox", "pip install openyuanrong-sandbox==0.10.2rc9"),
    ("swebench", "swebench", "pip install swebench==4.1.0"),
):
    if importlib.util.find_spec(module) is None:
        missing.append(f"{dist} (import {module}); install with: {hint}")
try:
    distribution("mooncake-transfer-engine-npu")
except PackageNotFoundError:
    missing.append("mooncake-transfer-engine-npu")
if missing:
    print("缺少 SWE 依赖，退出:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)
PY
then
    exit 1
fi

DELAY_HOURS=${DELAY_HOURS:-0}
if awk "BEGIN {exit !(${DELAY_HOURS} > 0)}"; then
    delay_secs=$(awk "BEGIN {printf \"%d\", ${DELAY_HOURS} * 3600}")
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] DELAY_HOURS=${DELAY_HOURS}, will start at $(date -d "+${delay_secs} seconds" '+%Y-%m-%d %H:%M:%S')"
    sleep "${delay_secs}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] delay finished, launching"
fi

# ===============================KV Cache Pool Configuration===============================
source "$(dirname "${BASH_SOURCE[0]}")/../resolve_roce_nic.sh" || exit 1

rm -rf /root/ascend/log/*
rm -rf ./connector.log

NR_HUGEPAGES="${NR_HUGEPAGES:-160000}"
echo "${NR_HUGEPAGES}" > /proc/sys/vm/nr_hugepages
trap 'echo 0 > /proc/sys/vm/nr_hugepages || true' EXIT
export MC_STORE_USE_HUGEPAGE=1
export HCCL_IF_IP=$LOCAL_IP
export GLOO_SOCKET_IFNAME=$NIC_NAME
export TP_SOCKET_IFNAME=$NIC_NAME
export HCCL_SOCKET_IFNAME=$NIC_NAME
export HCCL_INTRA_ROCE_ENABLE=1

export PYTHONHASHSEED=0
export HCCL_RDMA_TIMEOUT=20
export ASCEND_CONNECT_TIMEOUT=20000
export ASCEND_TRANSFER_TIMEOUT=20000
export MC_TRANSFER_TIMEOUT=60
export MC_STORE_CLIENT_METRIC=0
export MC_STORE_CLIENT_METRIC_INTERVAL=20
CACHE_POOL_SEGMENT_SIZE="${CACHE_POOL_SEGMENT_SIZE:-16GB}"
# ==========================================================================================

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VERL_SRC=${VERL_SRC:-"/home/lzc/pd1225/verl"}
UNIAGENT_ROOT=${UNIAGENT_ROOT:-"/home/lzc/pd1225/uni-agent"}
CANN_SET_ENV=${CANN_SET_ENV:-"/usr/local/Ascend/ascend-toolkit/set_env.sh"}
ATB_SET_ENV=${ATB_SET_ENV:-"/usr/local/Ascend/nnal/atb/set_env.sh"}
TASK_CONFIG=${TASK_CONFIG:-"${SCRIPT_DIR}/task_config.yaml"}
RUNTIME_ENV=${RUNTIME_ENV:-"${SCRIPT_DIR}/runtime_env.yaml"}
RAY_WORKDIR=${RAY_WORKDIR:-"${SCRIPT_DIR}/ray_workdir"}

if [[ ! -d "${VERL_SRC}/verl" ]]; then
    echo "找不到 verl: ${VERL_SRC}" >&2
    exit 1
fi
if [[ ! -d "${UNIAGENT_ROOT}/uni_agent" ]]; then
    echo "找不到 uni-agent: ${UNIAGENT_ROOT}" >&2
    exit 1
fi
if [[ ! -f "${CANN_SET_ENV}" ]]; then
    echo "找不到环境默认 CANN: ${CANN_SET_ENV}" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${CANN_SET_ENV}"
if [[ -f "${ATB_SET_ENV}" ]]; then
    # shellcheck disable=SC1090
    source "${ATB_SET_ENV}"
fi

rm -rf  /tmp/torchinductor_root/*
rm -rf ~/.triton/dump
rm -rf ~/.triton/cache

export VLLM_LOGGING_LEVEL=INFO
export PYTHONPATH="${UNIAGENT_ROOT}:${VERL_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
# export RAY_DEDUP_LOGS=0
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export WANDB_MODE=disabled

export VLLM_USE_V1=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
set -euo pipefail

echo "verl: ${VERL_SRC}"
echo "uni-agent: ${UNIAGENT_ROOT}"
echo "CANN: ${ASCEND_HOME_PATH}"

########################### Quick Config ###########################

# ---- user-adjustable ----
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
case "${DEVICE}" in
    gpu)
        TP=${TP:-2}
        PP=${PP:-1}
        CP=${CP:-1}
        EP=${EP:-8}
        ETP=${ETP:-1}
        GEN_TP=${GEN_TP:-8}
        n_devices_per_node=${NDEVICES_PER_NODE:-8}
        ;;
    npu)
        # Defaults target a single 16-NPU Atlas A3 node. SWE uses CP=4 because
        # max_prompt_length + max_response_length = 136k.
        TP=${TP:-2}
        PP=${PP:-2}
        CP=${CP:-4}
        EP=${EP:-8}
        ETP=${ETP:-1}
        GEN_TP=${GEN_TP:-4}
        n_devices_per_node=${NDEVICES_PER_NODE:-16}
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

# ── V1 trainer ───────────────────────────────────────────────────────────
# sync: on-policy PPO.
# colocate_async shares actor and rollout on the same devices.
TRAINER_MODE="${TRAINER_MODE:-colocate_async}"
WATERMARK_BATCHES="${WATERMARK_BATCHES:-1}"

ALL_OFFLOAD=${ALL_OFFLOAD:-True}

rollout_name="vllm"
RUNTIME_DIR="${RUNTIME_DIR:-${SCRIPT_DIR}/logs/swe}"
project_name="${PROJECT_NAME:-2p2d_pool_min}"
exp_name="${EXP_NAME:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${RUNTIME_DIR}/${project_name}/${exp_name}}"
CKPTS_DIR="${CKPTS_DIR:-${RUN_DIR}/checkpoints}"
AGENT_LOG_DIR="${AGENT_LOG_DIR:-${RUN_DIR}/agents}"
LOG_FILE="${LOG_FILE:-${RUN_DIR}/train.log}"
export VERL_FILE_LOGGER_ROOT="${RUNTIME_DIR}"
export TENSORBOARD_DIR="${RUN_DIR}/tensorboard"
adv_estimator=grpo

HF_MODEL_PATH=${HF_MODEL_PATH:-"/home/lzc/weights/Qwen3.5-35B-A3B"}
train_path=${train_path:-/home/lzc/datasets/swe/train.parquet}
test_path=${test_path:-/home/lzc/datasets/swe/validation.parquet}

TRAIN_PROMPT_BSZ=${TRAIN_PROMPT_BSZ:-4}
N_RESP_PER_PROMPT=${N_RESP_PER_PROMPT:-2}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8000}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-128000}
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-$(((MAX_MODEL_LEN + CP - 1) / CP))}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-8}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-2}

PD_PREFILL_REPLICAS=${PD_PREFILL_REPLICAS:-2}
PD_DECODE_REPLICAS=${PD_DECODE_REPLICAS:-2}
PD_DECODE_TP=${PD_DECODE_TP:-${GEN_TP}}
PREFILL_GPU_MEMORY_UTILIZATION=${PREFILL_GPU_MEMORY_UTILIZATION:-${ROLLOUT_GPU_MEMORY_UTILIZATION}}
DECODE_GPU_MEMORY_UTILIZATION=${DECODE_GPU_MEMORY_UTILIZATION:-${ROLLOUT_GPU_MEMORY_UTILIZATION}}
PD_PREFILL_MAX_NUM_SEQS=${PD_PREFILL_MAX_NUM_SEQS:-${ROLLOUT_MAX_NUM_SEQS}}
PD_DECODE_MAX_NUM_SEQS=${PD_DECODE_MAX_NUM_SEQS:-${ROLLOUT_MAX_NUM_SEQS}}
PD_PREFILL_MAX_NUM_BATCHED_TOKENS=${PD_PREFILL_MAX_NUM_BATCHED_TOKENS:-131072}
PD_DECODE_MAX_NUM_BATCHED_TOKENS=${PD_DECODE_MAX_NUM_BATCHED_TOKENS:-8192}
PD_TRANSFER_BACKEND=${PD_TRANSFER_BACKEND:-mooncake}

GATEWAY_COUNT=${GATEWAY_COUNT:-2}
CONCURRENCY=${CONCURRENCY:-8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-$(basename "${HF_MODEL_PATH}")}
TOOL_PARSER=${TOOL_PARSER:-qwen3_coder}
TRAJECTORY_SELECTION=${TRAJECTORY_SELECTION:-longest}
MASK_UNFINISHED_EPISODE=${MASK_UNFINISHED_EPISODE:-False}
SANDBOX_NAME_PREFIX=${SANDBOX_NAME_PREFIX:-swe-$exp_name-}
# ---- end user-adjustable ----

for path in "${HF_MODEL_PATH}/config.json" "${train_path}" "${test_path}" "${TASK_CONFIG}" "${RUNTIME_ENV}"; do
    [[ -r "${path}" ]] || { echo "无法读取 ${path}" >&2; exit 2; }
done
if (( TRAIN_PROMPT_BSZ % PPO_MINI_BATCH_SIZE != 0 )); then
    echo "TRAIN_PROMPT_BSZ (${TRAIN_PROMPT_BSZ}) must be divisible by PPO_MINI_BATCH_SIZE (${PPO_MINI_BATCH_SIZE})" >&2
    exit 1
fi

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export SANDBOX_NAME_PREFIX
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy

# ---- no user adjustment needed below ----
########################### Parameter Arrays ###########################

DATA=(
    data.train_files=${train_path}
    data.val_files=${test_path}
    data.train_batch_size=${TRAIN_PROMPT_BSZ}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.truncation='error'
    data.filter_overlong_prompts=True
    data.return_raw_chat=True
    data.trust_remote_code=True
)

MODEL=(
    actor_rollout_ref.model.path=${HF_MODEL_PATH}
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=False
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN}
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=0.0
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.28
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.use_remove_padding=False
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${TP}
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${PP}
    actor_rollout_ref.actor.megatron.context_parallel_size=${CP}
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${EP}
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${ETP}
    actor_rollout_ref.actor.megatron.param_offload=${ALL_OFFLOAD}
    actor_rollout_ref.actor.megatron.optimizer_offload=${ALL_OFFLOAD}
    actor_rollout_ref.actor.megatron.dtype=bfloat16
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_aux_loss_coeff=0.01
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_z_loss_coeff=0.001
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${rollout_name}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=${N_RESP_PER_PROMPT}
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN}
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.disable_log_stats=False
    # uniagent 通过自定义 AgentLoopManager 接管多轮 agent rollout。
    actor_rollout_ref.rollout.multi_turn.enable=True
    ++actor_rollout_ref.rollout.multi_turn.format=${TOOL_PARSER}
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=${GATEWAY_COUNT}
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir=${AGENT_LOG_DIR}
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions=${CONCURRENCY}
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=${TRAJECTORY_SELECTION}
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=${TASK_CONFIG}
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name=${SERVED_MODEL_NAME}
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=${MASK_UNFINISHED_EPISODE}
    actor_rollout_ref.rollout.disaggregation.enabled=True
    actor_rollout_ref.rollout.disaggregation.prefill_replicas=${PD_PREFILL_REPLICAS}
    actor_rollout_ref.rollout.disaggregation.decode_replicas=${PD_DECODE_REPLICAS}
    actor_rollout_ref.rollout.disaggregation.decode_tensor_model_parallel_size=${PD_DECODE_TP}
    actor_rollout_ref.rollout.disaggregation.transfer_backend=${PD_TRANSFER_BACKEND}
    actor_rollout_ref.rollout.disaggregation.prefill_gpu_memory_utilization=${PREFILL_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.disaggregation.decode_gpu_memory_utilization=${DECODE_GPU_MEMORY_UTILIZATION}
    +actor_rollout_ref.rollout.disaggregation.prefill_engine_kwargs.max_num_seqs=${PD_PREFILL_MAX_NUM_SEQS}
    +actor_rollout_ref.rollout.disaggregation.decode_engine_kwargs.max_num_seqs=${PD_DECODE_MAX_NUM_SEQS}
    +actor_rollout_ref.rollout.disaggregation.prefill_engine_kwargs.max_num_batched_tokens=${PD_PREFILL_MAX_NUM_BATCHED_TOKENS}
    +actor_rollout_ref.rollout.disaggregation.decode_engine_kwargs.max_num_batched_tokens=${PD_DECODE_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.kv_cache_pool.enabled=True
    actor_rollout_ref.rollout.kv_cache_pool.mooncake_master.log_output=False
    actor_rollout_ref.rollout.kv_cache_pool.mooncake_store.global_segment_size=${CACHE_POOL_SEGMENT_SIZE}
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN}
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${TP}
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${PP}
    actor_rollout_ref.ref.megatron.context_parallel_size=${CP}
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=${EP}
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=${ETP}
    actor_rollout_ref.ref.megatron.param_offload=${ALL_OFFLOAD}
)

ALGORITHM=(
    algorithm.adv_estimator=${adv_estimator}
    algorithm.use_kl_in_reward=False
    algorithm.rollout_correction.bypass_mode=True
    algorithm.rollout_correction.loss_type=ppo_clip
)

REWARD=(
    reward.reward_manager.name=dapo
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner
    reward.custom_reward_function.name=score_from_runner_result
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger='["console","file"]'
    trainer.project_name=${project_name}
    trainer.experiment_name=${exp_name}
    trainer.n_gpus_per_node=${n_devices_per_node}
    trainer.nnodes=1
    trainer.save_freq=-1
    trainer.val_before_train=False
    trainer.test_freq=-1
    trainer.total_epochs=15
    trainer.v1.trainer_mode=${TRAINER_MODE}
    trainer.v1.colocate_async.watermark_batches=${WATERMARK_BATCHES}
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
    trainer.resume_mode=disable
    trainer.default_local_dir=${CKPTS_DIR}
    hydra.run.dir=${RUN_DIR}/hydra
)

EXTRA=(
    model_engine=megatron
    ++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${PYTHONPATH}
    ++ray_kwargs.ray_init.runtime_env.env_vars.SANDBOX_NAME_PREFIX=${SANDBOX_NAME_PREFIX}
)

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        export CPU_AFFINITY_CONF=1
        export MULTI_STREAM_MEMORY_REUSE=1
        export TASK_QUEUE_ENABLE=1
        export HCCL_OP_EXPANSION_MODE="AIV"
        export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
        export VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE=1
        export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
        ACTOR+=(
            actor_rollout_ref.actor.use_dynamic_bsz=True
            actor_rollout_ref.actor.checkpoint.strict=False
            actor_rollout_ref.actor.megatron.use_remove_padding=True
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_triton_gdn=False
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=True
            +actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=alltoall
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_naive_l2norm=True
            +actor_rollout_ref.actor.megatron.override_transformer_config.context_parallel_algo=megatron_cp_algo
        )
        ROLLOUT+=(
            ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True
            # vllm-ascend >= v0.27.1rc1 defaults to the NZ weight layout
            # (weight_nz_mode=1); RL weight sync from Megatron is in-place
            # ND-format, so force weight_nz_mode=0 via rl_config.enabled=True.
            +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True
            +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
        )
        MODEL+=(
            actor_rollout_ref.model.use_remove_padding=True
        )
        REF+=(
            # Keep ref weights resident; offloading them costs ~14s per step
            # on the validated single-node recipes.
            actor_rollout_ref.ref.megatron.param_offload=False
        )
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

########################### Launch ###########################

echo "Trainer:     ${TRAINER_MODE}"
if [[ "${TRAINER_MODE}" == "colocate_async" ]]; then
    echo "Watermark:   ${WATERMARK_BATCHES}"
fi

mkdir -p "${RUN_DIR}" "${CKPTS_DIR}" "${AGENT_LOG_DIR}" "${RAY_WORKDIR}"

train_cmd=(
    python3 -m verl.trainer.main_ppo
    "${DATA[@]}"
    "${ALGORITHM[@]}"
    "${MODEL[@]}"
    "${ROLLOUT[@]}"
    "${ACTOR[@]}"
    "${REF[@]}"
    "${REWARD[@]}"
    "${TRAINER[@]}"
    "${EXTRA[@]}"
    "$@"
)

LOG_WRAPPER="${RUN_DIR}/run_with_log.sh"
cat > "${LOG_WRAPPER}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
log="$1"
shift
"$@" 2>&1 \
    | grep --line-buffered -v -E 'Accessing `[^`]*` from `|Call range_end failed' \
    | tee -a "${log}"
EOF
chmod +x "${LOG_WRAPPER}"

ray_tmpdir="${RAY_TMPDIR:-/tmp/ray-swe}"
mkdir -p "${ray_tmpdir}"
head_port="${RAY_HEAD_PORT:-6380}"
dashboard_port="${RAY_DASHBOARD_PORT:-8266}"
dashboard_agent_port="${RAY_DASHBOARD_AGENT_PORT:-52366}"
RAY_JOB_ADDRESS="${RAY_JOB_ADDRESS:-http://127.0.0.1:${dashboard_port}}"
submit_cmd=(
    ray job submit
    --address "${RAY_JOB_ADDRESS}"
    --runtime-env "${RUNTIME_ENV}"
    --working-dir "${RAY_WORKDIR}"
    --no-wait
    --
    env
    "PYTHONPATH=${PYTHONPATH}"
    "SANDBOX_NAME_PREFIX=${SANDBOX_NAME_PREFIX}"
    RAY_OVERRIDE_JOB_RUNTIME_ENV=1
    "${LOG_WRAPPER}"
    "${LOG_FILE}"
    "${train_cmd[@]}"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${submit_cmd[@]}"
    printf '\n'
    exit 0
fi
if [[ "${HYDRA_CHECK:-0}" == 1 ]]; then
    "${train_cmd[@]}" --cfg job > "${RUN_DIR}/config.yaml"
    echo "Hydra config: ${RUN_DIR}/config.yaml"
    exit 0
fi

export RAY_AUTH_MODE=disabled
ray stop --force
# grep 无匹配时退出码为 1；脚本开了 pipefail，空结果不能当成启动失败。
ps -aux | grep "[V]LLM" | awk '{print $2}' | xargs -r kill -9 || true
pkill -9 python || true
# mooncake_master 不是 python 进程。上一轮 actor 被 ray.kill 后它会被 init 收养，并继续占着默认 metrics 端口 9003。
if pgrep -x mooncake_master >/dev/null 2>&1; then
    echo "停止残留 mooncake_master: $(pgrep -ax mooncake_master)"
    pkill -x mooncake_master || true
    sleep 1
    pkill -9 -x mooncake_master || true
fi

if [[ "${RAY_START_HEAD:-1}" == 1 ]] && ! timeout 15 ray status --address="127.0.0.1:${head_port}" >/dev/null 2>&1; then
    ray_resource_key=NPU
    if [[ "${DEVICE}" == "gpu" ]]; then
        ray_resource_key=GPU
    fi
    ray start --head --port="${head_port}" --dashboard-port="${dashboard_port}" \
        --dashboard-agent-listen-port="${dashboard_agent_port}" \
        --resources="{\"${ray_resource_key}\":${n_devices_per_node}}" --disable-usage-stats --temp-dir="${ray_tmpdir}"
fi
echo "Trajectory directory: ${AGENT_LOG_DIR}"
echo "Train log: ${LOG_FILE}"
exec "${submit_cmd[@]}"
