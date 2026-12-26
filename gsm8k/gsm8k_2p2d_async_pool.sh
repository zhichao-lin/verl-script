#!/usr/bin/env bash
# Qwen3.5-35B-A3B MoE GRPO RL with Megatron (single node, 8 GPUs, geo3k dataset)
# Using verlai/verl:uv.cu130.dev3 docker image
# Requirements:
#   - 8 GPUs (80GB each, e.g. 1x8 H100/H200)
#   - Image dependency cache: Megatron-Core 0.18.0 / Megatron-Bridge 0.5.2.
#   - flash-linear-attention is installed by the launcher's megatron extra.
#     The launcher uses dependencies from the current uv.lock.
#
# CUDA dependencies from the current uv.lock (Python 3.12):
#   Megatron-Core 0.19.2 / Megatron-Bridge 0.6.2; flash-linear-attention 0.5.2.
#
# Requirements on Ascend (source install per the MindSpeed-Bridge install guide:
# https://gitcode.com/Ascend/MindSpeed-Bridge/blob/master/docs/zh/install_guide.md):
#   - 16 NPUs (2*64GB each, e.g. a single A3 node)
#   - vllm==0.30.0, vllm-ascend@<g15ec56012>, transformers==5.21.0
#   - flash-linear-attention-npu==v26.9.1 (version pinned to match vllm-ascend)
#   - Megatron-LM==core_v0.18.0
#   - Megatron-Bridge==v0.5.0
#   - MindSpeed==core_r0.18.0
#   - MegatronAdaptor==core_r0.18.0
#   - TransformerEngineNPU==main
#   - MindSpeed-Ops==master
#   - MindSpeed-Bridge==master
#   - The NPU path uses MindSpeed-Bridge by default, with ascend GDN enabled:
#       +actor_rollout_ref.actor.megatron.override_transformer_config.use_triton_gdn=False
#       +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=True
#     GDN models with use_ascend_gdn=True also need the AscendC op package `fla_npu`:
#     https://gitcode.com/Ascend/MindSpeed-Bridge/blob/master/docs/zh/feature/ascend_gdn.md
#
# NPU path notes (default targets a single-node 16-NPU Atlas A3):
#   - MTP speculative decoding (opt-in, MTP_ENABLE=True) requires
#     vllm-ascend >= v0.27.1rc1 (the earliest tag containing commit 40348c31,
#     on main since 2026-08-07, the first build with usable Qwen3.5-family
#     MTP spec decode) and a checkpoint with MTP layers
#     (mtp_num_hidden_layers > 0, e.g. Qwen3.5-35B-A3B-40L)
#   - rl_config.enabled=True (set in the npu ROLLOUT below) is required for
#     RL weight sync with vllm-ascend >= v0.27.1rc1: those builds default to
#     the NZ weight layout (weight_nz_mode=1), which breaks the in-place
#     ND-format weight updates Megatron pushes to vLLM each training step.
#
# Qwen3.5 architecture notes:
#   This example uses BSHD compute format on CUDA:
#     - model.use_remove_padding=False
#     - actor.megatron.use_remove_padding=False
#     - actor.use_dynamic_bsz=False
#   Megatron-Core 0.18.0 and 0.19.2 also support THD for GDN.
#   The settings above retain BSHD for this example's CUDA path.
#   Ascend overrides below enable packing with MindSpeed-Bridge.
#
# Tested parallelism config (8 GPUs / 1 node):
#   TP=2 PP=1 CP=1 EP=8 ETP=1 GEN_TP=8
#

# Fail before delay, process cleanup, or Ray start if the KV pool package is missing.
if ! python3 - <<'PY'
from importlib.metadata import PackageNotFoundError, distribution
import sys

name = "mooncake-transfer-engine-npu"
try:
    dist = distribution(name)
except PackageNotFoundError:
    print(f"当前环境没有安装 {name}", file=sys.stderr)
    sys.exit(1)
print(f"{dist.metadata['Name']} {dist.version}")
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

ray stop --force
ps -aux | grep "VLLM" | grep -v grep| awk '{print $2}' | xargs kill -9
pkill -9 python
# mooncake_master 不是 python 进程。上一轮 actor 被 ray.kill 后它会被 init 收养，并继续占着默认 metrics 端口 9003。
if pgrep -x mooncake_master >/dev/null 2>&1; then
    echo "停止残留 mooncake_master: $(pgrep -ax mooncake_master)"
    pkill -x mooncake_master || true
    sleep 1
    pkill -9 -x mooncake_master || true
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
CANN_SET_ENV=${CANN_SET_ENV:-"/usr/local/Ascend/ascend-toolkit/set_env.sh"}
ATB_SET_ENV=${ATB_SET_ENV:-"/usr/local/Ascend/nnal/atb/set_env.sh"}

if [[ ! -d "${VERL_SRC}/verl" ]]; then
    echo "找不到 verl: ${VERL_SRC}" >&2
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
export PYTHONPATH="${VERL_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_FILE_LOGGER_ROOT="${SCRIPT_DIR}/logs"

export VLLM_USE_V1=1

export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
set -xeuo pipefail

echo "verl: ${VERL_SRC}"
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
        # Defaults target a single 16-NPU Atlas A3 node. On a 1x8-NPU (A5)
        # node set NDEVICES_PER_NODE=8 PP=1; see the A5 notes in the npu
        # branch below for the remaining validated differences.
        TP=${TP:-2}
        PP=${PP:-2}
        CP=${CP:-1}
        # Add hyperparameters to enable CP when CP != 1
        # +actor_rollout_ref.actor.megatron.override_transformer_config.context_parallel_algo=megatron_cp_algo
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
# MTP speculative decoding (opt-in): requires vllm-ascend >= v0.27.1rc1
# (see NPU path notes above) and a checkpoint with MTP layers.
MTP_ENABLE=${MTP_ENABLE:-False}

rollout_name="vllm"
project_name='gsm8k'
exp_name="2p2d_async_pool_$(date +%Y%m%d_%H%M%S)"
adv_estimator=grpo

HF_MODEL_PATH=${HF_MODEL_PATH:-"/home/lzc/weights/Qwen3.5-35B-A3B"}
train_path=${train_path:-/home/lzc/datasets/gsm8k_new/train.parquet}
test_path=${test_path:-/home/lzc/datasets/gsm8k_new/test.parquet}
# ---- end user-adjustable ----

# ---- no user adjustment needed below ----
########################### Parameter Arrays ###########################

DATA=(
    data.train_files=${train_path}
    data.val_files=${test_path}
    data.train_batch_size=32
    data.val_batch_size=256
    data.max_prompt_length=1024
    data.max_response_length=2048
    data.truncation='error'
    data.filter_overlong_prompts=True
)

MODEL=(
    actor_rollout_ref.model.path=${HF_MODEL_PATH}
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=False
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=32
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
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
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    actor_rollout_ref.rollout.n=5
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.disable_log_stats=False
    actor_rollout_ref.rollout.disaggregation.enabled=True
    actor_rollout_ref.rollout.disaggregation.prefill_replicas=2
    actor_rollout_ref.rollout.disaggregation.decode_replicas=2
    actor_rollout_ref.rollout.disaggregation.decode_tensor_model_parallel_size=4
    actor_rollout_ref.rollout.disaggregation.transfer_backend=mooncake
    actor_rollout_ref.rollout.kv_cache_pool.enabled=True
    actor_rollout_ref.rollout.kv_cache_pool.mooncake_master.log_output=False
    actor_rollout_ref.rollout.kv_cache_pool.mooncake_store.global_segment_size=${CACHE_POOL_SEGMENT_SIZE}
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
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
    trainer.test_freq=5
    trainer.total_epochs=15
    trainer.v1.trainer_mode=${TRAINER_MODE}
    trainer.v1.colocate_async.watermark_batches=${WATERMARK_BATCHES}
    trainer.total_training_steps=5
)

EXTRA=(
    model_engine=megatron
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
        # Remaining validated differences of the 1x8-NPU (A5) variant
        # (NDEVICES_PER_NODE=8 and PP=1 are set in the quick-config section):
        #   - MTP_ENABLE=True with rollout dp/tp/ep = 4/2/8 (A3 MTP uses
        #     2/4/8; edit the three parallelism lines in the MTP block below)
        #   - gpu_memory_utilization=0.55 (A3 default: 0.6)
        #   - vLLM sleep mode: additional_config.rl_config.sleep_mode_extra_cleanup=True
        ACTOR+=(
            actor_rollout_ref.actor.use_dynamic_bsz=True
            actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
            actor_rollout_ref.actor.checkpoint.strict=False
            actor_rollout_ref.actor.megatron.use_remove_padding=True
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_triton_gdn=False
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=True
            +actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=alltoall
            +actor_rollout_ref.actor.megatron.override_transformer_config.use_naive_l2norm=True
        )
        ROLLOUT+=(
            ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True
            # vllm-ascend >= v0.27.1rc1 defaults to the NZ weight layout
            # (weight_nz_mode=1); RL weight sync from Megatron is in-place
            # ND-format, so force weight_nz_mode=0 via rl_config.enabled=True.
            +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True
        )
        MODEL+=(
            actor_rollout_ref.model.use_remove_padding=True
        )
        REF+=(
            # Keep ref weights resident; offloading them costs ~14s per step
            # on the validated single-node recipes.
            actor_rollout_ref.ref.megatron.param_offload=False
        )
        # MTP speculative decoding (opt-in); needs vllm-ascend >= v0.27.1rc1
        # and a checkpoint with MTP layers.
        if [ "${MTP_ENABLE}" = "True" ]; then
            # MTP decode graph capture needs a larger MoE alltoall HCCL window buffer.
            export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-512}
            # MTP decode emits (1 + 3 speculative) * num_reqs tokens per step; capture
            # sizes must cover that in multiples of 4, else decode falls back to eager.
            ROLLOUT+=(
                # Tuned rollout parallelism from the A3 MTP graph-mode validation;
                # the no-MTP default keeps the original GEN_TP=8 rollout layout.
                actor_rollout_ref.rollout.data_parallel_size=2
                actor_rollout_ref.rollout.tensor_model_parallel_size=4
                actor_rollout_ref.rollout.expert_parallel_size=8
                actor_rollout_ref.rollout.max_num_seqs=160
                +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[4,16,64,128,256,512,640]"
                +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=640
            )
            MODEL+=(
                actor_rollout_ref.model.mtp.enable=True
                actor_rollout_ref.model.mtp.enable_train=True
                actor_rollout_ref.model.mtp.enable_rollout=True
                actor_rollout_ref.model.mtp.detach_encoder=True
                actor_rollout_ref.model.mtp.num_speculative_tokens=3
            )
        fi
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

mkdir -p "${VERL_FILE_LOGGER_ROOT}/${project_name}"
log_file="${VERL_FILE_LOGGER_ROOT}/${project_name}/${exp_name}.log"
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${ALGORITHM[@]}" \
    "${MODEL[@]}" \
    "${ROLLOUT[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "$@" 2>&1 \
    | grep --line-buffered -v -E 'Accessing `[^`]*` from `|Call range_end failed' \
    | tee "${log_file}"
