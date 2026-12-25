# Sourced by the workflows: access to the VPS as root with the key in
# ~/.ssh/id_deploy, through the Cloudflare tunnel only (cloudflared needed),
# at the hostname in SSH_TUNNEL_HOST.
#   vps <command>            runs <command> on the VPS
#   vps_copy <files> <dir>   copies <files> into <dir> on the VPS
#   retry <command>          reruns <command> until it succeeds, 15 times at most

VPS_HOST=${SSH_TUNNEL_HOST:?SSH_TUNNEL_HOST must name the tunnel hostname of the VPS}
# The default sntrup761 key exchange never completes on the way to the VPS:
# its bigger packet is lost, and the server closes the connection.
SSH_OPTS=(-i ~/.ssh/id_deploy -o ConnectTimeout=15 -o ServerAliveInterval=5
  -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new
  -o KexAlgorithms=curve25519-sha256
  -o "ProxyCommand=cloudflared access ssh --hostname %h")

# Connections to the VPS drop now and then: hence a window of about 7 minutes.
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
