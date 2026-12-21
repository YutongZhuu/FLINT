# shellcheck shell=bash
# Sent over SSH by make hls-deploy-setup. Only the administrator runs this.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
umask 077

install_deployer() {
  local helper=/usr/local/sbin/flint-hls-deploy rule=/etc/sudoers.d/flint-hls-deploy
  local parent
  [[ $EUID == 0 && ${SUDO_UID:-} =~ ^[1-9][0-9]*$ ]] ||
    { echo "FLINT_ERROR stage=hls-deploy-setup Run setup using sudo from the board deployment account." >&2; exit 1; }
  for parent in /usr/local /usr/local/sbin /etc/sudoers.d; do
    if [[ ! -d $parent || -L $parent || $(stat -c %u "$parent") != 0 ]] ||
        (( (8#$(stat -c %a "$parent") & 022) != 0 )); then
      echo "FLINT_ERROR stage=hls-deploy-setup Expected a root-owned directory without group or other write access at $parent" >&2
      exit 1
    fi
  done
  command -v xmutil >/dev/null
  visudo -c
  work=$(mktemp -d /etc/sudoers.d/.flint.XXXXXXXX)
  trap 'rm -rf -- "$work"' EXIT
  cat > "$work/helper"
  test -s "$work/helper"
  /usr/bin/python3 -I -m py_compile "$work/helper"
  # A numeric UID avoids interpreting account names as sudoers syntax.
  printf '#%s ALL=(root) NOPASSWD: %s ""\n' "$SUDO_UID" "$helper" > "$work/rule"
  chmod 0440 "$work/rule"
  visudo -cf "$work/rule"
  if [[ -e $rule ]] && ! cmp -s "$work/rule" "$rule"; then
    echo "FLINT_ERROR stage=hls-deploy-setup Refusing to replace an existing deployment rule for another account." >&2
    exit 1
  fi
  install -T -o root -g root -m 0755 "$work/helper" "$helper"
  mv -fT "$work/rule" "$rule"
  if ! visudo -c; then
    rm -f -- "$rule"
    exit 1
  fi
  echo "FLINT_INFO stage=hls-deploy-setup Passwordless deployment configured for UID $SUDO_UID."
}
