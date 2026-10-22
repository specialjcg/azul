# Sourced by the workflows: access to the VPS as root with the key in
# ~/.ssh/id_deploy, through the vps1euro gateway on port 9999 or, when
# SSH_TUNNEL_HOST is set, through the Cloudflare tunnel (cloudflared needed).
#   vps <command>            runs <command> on the VPS
#   vps_copy <files> <dir>   copies <files> into <dir> on the VPS
#   retry <command>          reruns <command> until it succeeds, 15 times at most

VPS_HOST=${VPS_HOST:-VPS-779132.ssh.vps1euro.fr}
# The default sntrup761 key exchange never completes on the way to the VPS:
# its bigger packet is lost, and the server closes the connection.
SSH_OPTS=(-i ~/.ssh/id_deploy -o ConnectTimeout=15 -o ServerAliveInterval=5
  -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new
  -o KexAlgorithms=curve25519-sha256)
if [[ -n ${SSH_TUNNEL_HOST:-} ]]; then
  VPS_HOST=$SSH_TUNNEL_HOST
  SSH_OPTS+=(-o "ProxyCommand=cloudflared access ssh --hostname %h")
else
  SSH_OPTS+=(-o Port=9999)
fi

# The gateway drops connections now and then, and sometimes blocks runners
# for minutes: hence a window of about 7 minutes.
retry() {
  local n=0
  until "$@"; do
    n=$((n + 1))
    if ((n >= 15)); then
      echo "::error::failed 15 times: $*"
      return 1
    fi
    echo "::warning::try $n/15 failed, retrying in 30s"
    sleep 30
  done
}

vps() {
  ssh "${SSH_OPTS[@]}" "root@$VPS_HOST" "$@"
}

vps_copy() {
  scp "${SSH_OPTS[@]}" "${@:1:$#-1}" "root@$VPS_HOST:${!#}"
}
