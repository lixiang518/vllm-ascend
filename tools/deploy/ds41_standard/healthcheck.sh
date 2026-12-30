#!/usr/bin/env bash
set -eu

: "${PORT0:?Merlin must set PORT0}"
# Match the ingress listener; wildcard binds must be probed via loopback.
case "${PD_BIND_HOST-::}" in
    ::) host='[::1]' ;;
    0.0.0.0) host=127.0.0.1 ;;
    *:*) host="[$PD_BIND_HOST]" ;;
    *) host=$PD_BIND_HOST ;;
esac
code=$(curl --globoff --noproxy '*' --silent --max-time 5 --output /dev/null \
    --write-out '%{http_code}' "http://$host:$PORT0/health")
[[ $code == 200 ]]
