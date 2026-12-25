#!/usr/bin/env bash
# 为 LINK_TYPE=ROCE 确定 HCCL 控制面网卡，并导出 LOCAL_IP、NIC_NAME。
#
# 这两个值写入 HCCL_IF_IP、HCCL_SOCKET_IFNAME、GLOO_SOCKET_IFNAME、TP_SOCKET_IFNAME。
# 选用当前网络命名空间中同时满足以下条件的宿主机网卡：
#   - 出现在默认路由上（/proc/net/route 目的地址为 00000000，多条时取 Metric 最小的）
#   - operstate 为 up
#   - 配置了 IPv4
# 排除 lo、docker0、docker*、veth*、br-*。
# 不读取 hccn 参数面地址。那些地址（例如 64.133.0.0/16 和 eth0）不在本命名空间的
# /sys/class/net 中，HCCL 按网卡名找不到设备。
#
# 已导出且不是占位符 <local_ip> / <nic_name> 时，保留现有值。
#
#   source resolve_roce_nic.sh
#   bash resolve_roce_nic.sh

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
fi

_resolve_roce_fail() {
    echo "resolve_roce_nic: $*" >&2
    if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
        exit 1
    fi
    return 1
}

_resolve_roce_ipv4() {
    local iface=$1
    python3 - "$iface" <<'PY'
import fcntl
import socket
import struct
import sys

name = sys.argv[1]
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    res = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
except OSError:
    raise SystemExit(1)
sys.stdout.write(socket.inet_ntoa(res[20:24]))
PY
}

_resolve_roce_excluded() {
    local iface=$1
    [[ "$iface" == "lo" || "$iface" == "docker0" || "$iface" == docker* || "$iface" == veth* || "$iface" == br-* ]]
}

_resolve_roce_nic() {
    local route_line iface destination metric best_iface="" best_metric=""
    local operstate ipv4

    if [[ ! -r /proc/net/route ]]; then
        _resolve_roce_fail "cannot read /proc/net/route"
        return 1
    fi

    # 跳过表头。字段：Iface Destination Gateway Flags RefCnt Use Metric Mask ...
    while read -r route_line; do
        set -- $route_line
        iface=$1
        destination=$2
        metric=$7
        if [[ "$destination" != "00000000" ]]; then
            continue
        fi
        if _resolve_roce_excluded "$iface"; then
            continue
        fi
        if [[ -z "$best_iface" || "$metric" -lt "$best_metric" ]]; then
            best_iface=$iface
            best_metric=$metric
        fi
    done < /proc/net/route

    if [[ -z "$best_iface" ]]; then
        _resolve_roce_fail "no host NIC on the default route"
        return 1
    fi

    if [[ ! -r "/sys/class/net/${best_iface}/operstate" ]]; then
        _resolve_roce_fail "interface ${best_iface} is not in /sys/class/net"
        return 1
    fi
    operstate=$(cat "/sys/class/net/${best_iface}/operstate")
    if [[ "$operstate" != "up" ]]; then
        _resolve_roce_fail "default-route interface ${best_iface} operstate=${operstate}"
        return 1
    fi

    if ! ipv4=$(_resolve_roce_ipv4 "$best_iface"); then
        _resolve_roce_fail "default-route interface ${best_iface} has no IPv4 address"
        return 1
    fi

    LOCAL_IP=$ipv4
    NIC_NAME=$best_iface
    export LOCAL_IP NIC_NAME
    echo "resolve_roce_nic: LOCAL_IP=${LOCAL_IP} NIC_NAME=${NIC_NAME}" >&2
    printf 'LOCAL_IP=%q\nNIC_NAME=%q\n' "$LOCAL_IP" "$NIC_NAME"
}

if [[ -n "${LOCAL_IP:-}" && "${LOCAL_IP}" != "<local_ip>" && -n "${NIC_NAME:-}" && "${NIC_NAME}" != "<nic_name>" ]]; then
    export LOCAL_IP NIC_NAME
    echo "resolve_roce_nic: keep LOCAL_IP=${LOCAL_IP} NIC_NAME=${NIC_NAME}" >&2
    printf 'LOCAL_IP=%q\nNIC_NAME=%q\n' "$LOCAL_IP" "$NIC_NAME"
else
    _resolve_roce_nic
fi

unset -f _resolve_roce_fail _resolve_roce_ipv4 _resolve_roce_excluded _resolve_roce_nic
