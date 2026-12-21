#!/usr/bin/env bash
# install.sh, run as root on the VPS from the directory holding azul.service
# and nginx-azul.conf: prepares pavage.eigenplay.com. Rerunning it changes
# nothing already done.
#   1. system user azul, /opt/azul/{data,static};
#   2. systemd unit, enabled (deploy.yml starts it with the binary), and
#      the JWT secret of the eigenplay login (Take It Easy), copied alone;
#   3. nginx site;
#   4. route pavage.eigenplay.com -> nginx in the locally managed cloudflared
#      config, and its DNS record. With SSH_ROUTE=<hostname>, also routes
#      <hostname> to the local sshd, for deploys through the tunnel. Drops
#      the routes of the hostnames the game no longer answers on.
set -euo pipefail

HOSTNAME=pavage.eigenplay.com
RETIRED_HOSTNAMES=(azul.eigenplay.com)
TUNNEL=${TUNNEL:-takeitasy}
SSH_ROUTE=${SSH_ROUTE:-}
cd "$(dirname "$0")"

log() { echo "== $*"; }

log "user and directories"
id azul > /dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin azul
mkdir -p /opt/azul/data /opt/azul/static
chown -R azul:azul /opt/azul
chmod 755 /opt/azul /opt/azul/static

log "systemd unit"
if [ ! -f /etc/azul/secrets.env ] && [ -f /etc/takeitasy/secrets.env ]; then
  install -d -m 700 /etc/azul
  (umask 077 && grep '^JWT_SECRET=' /etc/takeitasy/secrets.env > /etc/azul/secrets.env)
fi
install -m 644 azul.service /etc/systemd/system/azul.service
systemctl daemon-reload
systemctl enable azul

log "nginx site"
install -m 644 nginx-azul.conf /etc/nginx/sites-available/azul
ln -sf /etc/nginx/sites-available/azul /etc/nginx/sites-enabled/azul
nginx -t
systemctl reload nginx

log "sshd hardening"
# Read before the other drop-ins: sshd keeps the first value of each option.
hardening=/etc/ssh/sshd_config.d/00-hardening.conf
install -d -m 755 /etc/ssh/sshd_config.d
cat > "$hardening" << 'EOF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
MaxAuthTries 3
LoginGraceTime 20
MaxStartups 10:30:60
EOF
chmod 644 "$hardening"
if ! sshd -t; then
  rm -f "$hardening"
  echo "sshd rejected $hardening, removed" >&2
  exit 1
fi
# With socket activation (ssh.socket), each connection starts a fresh sshd
# that reads the new config: there is no daemon to reload.
for unit in ssh sshd; do
  if systemctl is-active --quiet "$unit.service"; then
    systemctl reload "$unit.service"
    break
  fi
done
sshd -T | grep -E '^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin|maxauthtries|logingracetime|maxstartups) '

log "cloudflared route"
config=$(systemctl cat cloudflared 2> /dev/null | grep -o -- '--config [^ ]*' | head -1 | cut -d' ' -f2 || true)
for candidate in "$config" /etc/cloudflared/config.yml /root/.cloudflared/config.yml; do
  [[ -n $candidate && -f $candidate ]] && config=$candidate && break
done
[[ -f $config ]] || { echo "no cloudflared config found" >&2; exit 1; }
grep -q 'service: *http_status:404' "$config" ||
  { echo "no catch-all rule in $config" >&2; exit 1; }

# Adds <hostname> -> <service> before the catch-all rule, unless present.
add_route() {
  local hostname=$1 service=$2
  grep -q "hostname: *$hostname\$" "$config" && return
  awk -v hostname="$hostname" -v service="$service" '
    /service: *http_status:404/ && !done {
      match($0, /^ */)
      pad = substr($0, 1, RLENGTH)
      print pad "- hostname: " hostname
      print pad "  service: " service
      done = 1
    }
    { print }' "$config" > "$config.new"
  mv "$config.new" "$config"
  routes_changed=1
}

# Removes the rule of <hostname> and its service line, if present.
remove_route() {
  local hostname=$1
  grep -q "hostname: *$hostname\$" "$config" || return 0
  awk -v hostname="$hostname" '
    $0 ~ "hostname: *" hostname "$" { skip = 1; next }
    skip && /^ *service:/ { skip = 0; next }
    { skip = 0; print }' "$config" > "$config.new"
  mv "$config.new" "$config"
  routes_changed=1
}

routes_changed=
cp "$config" "$config.bak"
add_route "$HOSTNAME" http://127.0.0.1:80
[[ -z $SSH_ROUTE ]] || add_route "$SSH_ROUTE" ssh://localhost:22
for retired in "${RETIRED_HOSTNAMES[@]}"; do
  remove_route "$retired"
done
if [[ -n $routes_changed ]]; then
  if ! cloudflared tunnel --config "$config" ingress validate; then
    cp "$config.bak" "$config"
    echo "invalid cloudflared config, restored" >&2
    exit 1
  fi
  # Every site of the tunnel blinks for a few seconds. Delayed and detached:
  # this script may itself be running over the tunnel.
  systemd-run --on-active=5 --unit="cloudflared-restart-$(date +%s)" \
    systemctl restart cloudflared
fi

log "DNS records"
for hostname in "$HOSTNAME" $SSH_ROUTE; do
  cloudflared tunnel route dns "$TUNNEL" "$hostname" ||
    echo "add a proxied CNAME $hostname -> <tunnel id>.cfargotunnel.com in Cloudflare" >&2
done

log "done; deploy.yml installs the binary, the model and the front"
