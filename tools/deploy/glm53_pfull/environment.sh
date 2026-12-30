#!/usr/bin/env bash
# Restore missing container variables for systemd services. The loader's
# current exported variables (especially allocated ports) take precedence.
restore_container_environment() {
    local environment_file=${GLM_CONTAINER_ENV_FILE:-/var/docker_environment}
    local current_environment
    if [[ -f $environment_file ]]; then
        current_environment=$(export -p)
        # export -p emits declare -x; inside a function, declare would create
        # temporary locals instead of restoring the loader's global values.
        current_environment=${current_environment//declare -x /export }
        set -a
        source "$environment_file"
        set +a
        eval "$current_environment"
    fi
}
