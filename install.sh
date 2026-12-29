#!/usr/bin/env bash
# acai installer: installs acai and runs it as a user service, kept up to date.
#
#   curl -LsSf https://raw.githubusercontent.com/kiwi-lang/acai/main/install.sh | bash
#   curl -LsSf https://raw.githubusercontent.com/kiwi-lang/acai/main/install.sh | bash -s -- --host 0.0.0.0 --port 5050
#
# What it does (as you, no sudo):
#   1. installs uv when missing (https://astral.sh/uv)
#   2. `uv tool install acai-swarm` (Python 3.12, its own environment, `acai` in ~/.local/bin)
#      (--source DIR: an editable install of a checkout instead)
#   3. `acai service serve`: ~/.config/systemd/user/acai.service, enabled and started
#   4. `acai service auto-update`: a daily timer running `acai service update`
#      (an update restarts the server only once its ticket runs are done)
#   5. `loginctl enable-linger`, so the service keeps running after you log out
#
# Safe to re-run: upgrades acai, rewrites the units, keeps the workspace.
# Remove everything: install.sh --uninstall (the workspace stays).
set -euo pipefail

PYTHON_VERSION="3.12"
HOST="127.0.0.1"
PORT="${ACAI_PORT:-5050}"
WORKSPACE="${ACAI_WORKSPACE:-$HOME/acai/workspace}"
EXTRAS=""
VERSION=""
SOURCE=""
INTERNAL_LLM=false
AUTO_UPDATE=true
ON_CALENDAR="daily"
LINGER=true
UNINSTALL=false

info() { printf '\033[1;34m=> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m✓  %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!  %s\033[0m\n' "$*"; }
fail() { printf '\033[1;31m✗  %s\033[0m\n' "$*"; exit 1; }

usage() {
    cat <<USAGE
usage: install.sh [options]

  --extras LIST        acai-swarm extras, comma separated (models, memory)
  --version X.Y.Z      install this version (default: the latest)
  --source DIR         editable install of the checkout DIR (updates: git pull of DIR)
  --python X.Y         Python of the acai environment ($PYTHON_VERSION)
  --host HOST          interface the server listens on ($HOST; 0.0.0.0 for every interface)
  --port PORT          port of the server ($PORT)
  --workspace PATH     workspace folder ($WORKSPACE)
  --internal-llm       let acai start its own LLM server (default: an external one)
  --on-calendar WHEN   when to check for updates, systemd OnCalendar= ($ON_CALENDAR)
  --no-auto-update     no update timer (remove an existing one)
  --no-linger          do not enable lingering (the service stops at logout)
  --uninstall          stop and remove the units and the acai tool
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --extras) EXTRAS="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --source) SOURCE="$(cd "$2" && pwd)"; shift 2 ;;
        --python) PYTHON_VERSION="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --workspace) WORKSPACE="$2"; shift 2 ;;
        --internal-llm) INTERNAL_LLM=true; shift ;;
        --on-calendar) ON_CALENDAR="$2"; shift 2 ;;
        --no-auto-update) AUTO_UPDATE=false; shift ;;
        --no-linger) LINGER=false; shift ;;
        --uninstall) UNINSTALL=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; fail "unknown option: $1" ;;
    esac
done

# ── Pre-flight ────────────────────────────────────────────

[ "$(id -u)" -ne 0 ] || fail "run it as the user acai runs as, not root: it installs a user service"
[ "$(uname -s)" = Linux ] || fail "acai runs as a systemd user service: Linux only (run \`acai uber\` by hand elsewhere)"
command -v systemctl >/dev/null || fail "systemctl not found (run \`acai uber\` by hand instead)"
systemctl --user show-environment >/dev/null 2>&1 \
    || fail "no systemd user manager for $(id -un) (an ssh session without one? try: loginctl enable-linger $(id -un))"

USER_PATH="$PATH"
export PATH="$HOME/.local/bin:$PATH"

# ── uv ────────────────────────────────────────────────────

if ! command -v uv >/dev/null; then
    info "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    command -v uv >/dev/null || fail "uv was installed but is not on PATH"
fi
ok "$(uv --version)"

BIN_DIR="$(uv tool dir --bin)"
export PATH="$BIN_DIR:$PATH"
ACAI="$BIN_DIR/acai"

# ── Uninstall ─────────────────────────────────────────────

if $UNINSTALL; then
    if [ -x "$ACAI" ]; then
        "$ACAI" service auto-update --uninstall || true
        "$ACAI" service serve --uninstall || true
    fi
    uv tool uninstall acai-swarm || true
    ok "acai removed (the workspace is kept)"
    exit 0
fi

# The former installer ran a system-wide unit as root's systemd: two servers would fight for the port
if [ -f /etc/systemd/system/acai.service ] && systemctl is-active --quiet acai.service; then
    fail "the system-wide acai.service (the former sudo installer) is running: stop it first
   sudo systemctl disable --now acai.service    (its workspace can be kept: --workspace /opt/acai/workspace)"
fi

# ── Install / upgrade acai ────────────────────────────────

if [ -n "$SOURCE" ]; then
    [ -f "$SOURCE/pyproject.toml" ] || fail "$SOURCE has no pyproject.toml"
    SPEC="$SOURCE"
    [ -z "$EXTRAS" ] || SPEC="$SOURCE[$EXTRAS]"
    if [ ! -f "$SOURCE/acai/ui/dist/index.html" ]; then
        command -v npm >/dev/null || fail "npm is needed to build the UI of a checkout (Node.js 18+)"
        info "Building the web UI..."
        (cd "$SOURCE/acai/ui" && npm ci --no-audit --no-fund && npx vite build)
    fi
    info "Installing acai from $SOURCE (editable, Python $PYTHON_VERSION)..."
    uv tool install --python "$PYTHON_VERSION" --force --editable "$SPEC"
else
    SPEC="acai-swarm"
    [ -z "$EXTRAS" ] || SPEC="acai-swarm[$EXTRAS]"
    [ -z "$VERSION" ] || SPEC="$SPEC==$VERSION"
    info "Installing $SPEC (Python $PYTHON_VERSION)..."
    # --upgrade: a re-run takes the latest; a different spec or Python reinstalls the environment
    uv tool install --python "$PYTHON_VERSION" --upgrade "$SPEC"
fi
[ -x "$ACAI" ] || fail "acai not found in $BIN_DIR after the install"
ok "acai-swarm $(uv tool list | awk '$1 == "acai-swarm" {print $2; exit}')"

# ── Services ──────────────────────────────────────────────

info "Installing the acai service..."
SERVE_ARGS=(service serve --host "$HOST" --port "$PORT" --workspace "$WORKSPACE")
! $INTERNAL_LLM || SERVE_ARGS+=(--internal_llm)
"$ACAI" "${SERVE_ARGS[@]}"

if $AUTO_UPDATE; then
    info "Installing the auto-update timer ($ON_CALENDAR)..."
    "$ACAI" service auto-update --on-calendar "$ON_CALENDAR" --port "$PORT"
else
    "$ACAI" service auto-update --uninstall >/dev/null 2>&1 || true
    warn "No auto-update: update with \`acai service update\`"
fi

if $LINGER; then
    if loginctl enable-linger "$(id -un)" 2>/dev/null; then
        ok "Lingering on: acai keeps running after you log out"
    else
        warn "Could not enable lingering: acai stops when you log out (ask an admin: loginctl enable-linger $(id -un))"
    fi
fi

# ── Done ──────────────────────────────────────────────────

URL_HOST="$HOST"
case "$HOST" in 0.0.0.0|::) URL_HOST=127.0.0.1 ;; esac
echo ""
"$ACAI" service status || true
echo ""
ok "acai is running at http://$URL_HOST:$PORT"
echo ""
echo "  Useful commands:"
echo "    acai service status                  # versions, units, next update"
echo "    acai service update                  # update now (restarts once ticket runs are done)"
echo "    systemctl --user restart acai        # restart now"
echo "    journalctl --user -u acai -f         # server logs"
echo "    journalctl --user -u acai-update     # update logs"
case ":$USER_PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "    ($BIN_DIR is not on your PATH: uv tool update-shell)" ;;
esac
echo ""
