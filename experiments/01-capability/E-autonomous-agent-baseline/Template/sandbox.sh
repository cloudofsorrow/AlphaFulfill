#!/usr/bin/env bash
# Mount only this workspace and selected read-only runtimes into a fresh root.
set -eu
if [ "${1:-}" = "--inside" ]; then
    shift
    task_root="$1"; task_workspace="$2"; task_env="$3"; task_codex="$4"; task_kimi="$5"
    shift 5
    mount --make-rprivate /
    mount -t tmpfs -o mode=755 tmpfs "$task_root"
    cleanup() { umount -R "$task_root" 2>/dev/null || true; }
    trap cleanup EXIT
    mkdir -p "$task_root"/{work,opt/fulfill,usr,lib,lib64,bin,etc,dev,proc,tmp,root,run,usr/local/bin}
    chmod 1777 "$task_root/tmp"
    for task_path in /usr /lib /lib64 /bin; do
        if [ -e "$task_path" ]; then
            mount --rbind "$task_path" "$task_root$task_path"
            mount -o remount,bind,ro "$task_root$task_path"
        fi
    done
    mount --bind "$task_env" "$task_root/opt/fulfill"
    mount -o remount,bind,ro "$task_root/opt/fulfill"
    mount --bind "$task_workspace" "$task_root/work"
    for task_path in /etc/resolv.conf /etc/hosts /etc/nsswitch.conf /etc/ssl /etc/pki /etc/alternatives; do
        if [ -e "$task_path" ]; then
            if [ -d "$task_path" ]; then mkdir -p "$task_root$task_path"; else mkdir -p "$task_root$(dirname "$task_path")"; touch "$task_root$task_path"; fi
            mount --bind "$task_path" "$task_root$task_path"
            mount -o remount,bind,ro "$task_root$task_path"
        fi
    done
    for task_dev in null zero random urandom tty; do
        if [ -e "/dev/$task_dev" ]; then touch "$task_root/dev/$task_dev"; mount --bind "/dev/$task_dev" "$task_root/dev/$task_dev"; fi
    done
    # /usr is read-only: put selected agent executables in a separate directory.
    mkdir -p "$task_root/opt/agent-bin"
    if [ -n "$task_codex" ]; then touch "$task_root/opt/agent-bin/codex"; mount --bind "$task_codex" "$task_root/opt/agent-bin/codex"; mount -o remount,bind,ro "$task_root/opt/agent-bin/codex"; fi
    if [ -n "$task_kimi" ]; then touch "$task_root/opt/agent-bin/kimi"; mount --bind "$task_kimi" "$task_root/opt/agent-bin/kimi"; mount -o remount,bind,ro "$task_root/opt/agent-bin/kimi"; fi
    mount -t proc proc "$task_root/proc"
    # Keep only explicit proxy settings so the agent can reach model services.
    # Proxy URLs, including any embedded credentials, become visible to the agent.
    task_proxy_env=()
    for task_proxy_name in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy; do
        if [ -n "${!task_proxy_name:-}" ]; then
            task_proxy_env+=("$task_proxy_name=${!task_proxy_name}")
        fi
    done
    chroot "$task_root" /usr/bin/env -i HOME=/root USER=agent TERM="${TERM:-xterm}" \
        PATH=/opt/agent-bin:/opt/fulfill/bin:/usr/bin:/bin \
        NODE_USE_ENV_PROXY=1 "${task_proxy_env[@]}" \
        /usr/bin/setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all \
        /bin/sh -c 'cd /work && exec "$@"' sandbox "$@"
    exit $?
fi
task_workspace=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
task_env=${FULFILL_PYTHON_ENV:-/DATA/disk0/xutianyi/conda_envs/fulfill}
if [ ! -x "$task_env/bin/python" ]; then echo 'Set FULFILL_PYTHON_ENV to the Python environment directory.' >&2; exit 1; fi
if [ "${1:-}" = "--" ]; then shift; fi
if [ "$#" -eq 0 ]; then set -- /bin/bash; fi
task_codex=$(command -v codex || true)
task_kimi=$(command -v kimi || true)
if [ -n "$task_codex" ]; then task_codex=$(readlink -f "$task_codex"); fi
if [ -n "$task_kimi" ]; then task_kimi=$(readlink -f "$task_kimi"); fi
task_root=$(mktemp -d /tmp/fulfillment-sandbox-XXXXXX)
trap 'rmdir "$task_root" 2>/dev/null || true' EXIT
unshare --user --map-root-user --mount --pid --fork --kill-child \
    /bin/bash "$0" --inside "$task_root" "$task_workspace" "$task_env" "$task_codex" "$task_kimi" "$@"
