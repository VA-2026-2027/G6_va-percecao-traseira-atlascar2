#!/bin/bash
# Configura a interface SocketCAN do adaptador USB2CAN (8devices, driver usb_8dev).
# Só mexe na interface se ela estiver em baixo (não interrompe outro contentor que já a use).
# Se a CAN_IF não existir, usa a primeira interface CAN que houver; o nome fica em /tmp/can_if.
#   CAN_IF (can0)  CAN_BITRATE (500000)  CAN_LISTEN_ONLY (1 = nunca transmite nem dá ACK no barramento do carro)
IF="${CAN_IF:-can0}"
BITRATE="${1:-${CAN_BITRATE:-500000}}"
LISTEN="${CAN_LISTEN_ONLY:-1}"

SYS="${SYS:-/sys}"        # só muda nos testes

# a CAN_IF ou, se não existir, a primeira interface do tipo CAN (280 = ARPHRD_CAN)
encontrar() {
    [ -e "$SYS/class/net/$IF" ] && echo "$IF" && return
    local d
    for d in "$SYS"/class/net/*; do
        [ "$(cat "$d/type" 2>/dev/null)" = 280 ] && basename "$d" && return
    done
}

# porque é que não há interface: o adaptador não está no USB ou falta o módulo do kernel
motivo() {
    local d
    for d in "$SYS"/bus/usb/devices/*; do
        if [ "$(cat "$d/idVendor" 2>/dev/null):$(cat "$d/idProduct" 2>/dev/null)" = 0483:1234 ]; then
            echo "o USB2CAN está ligado, mas o Ubuntu não tem o módulo carregado. No portátil: sudo modprobe usb_8dev"
            echo "      (se der erro: sudo apt install linux-modules-extra-\$(uname -r) e repetir)"
            return
        fi
    done
    echo "o USB2CAN não aparece no USB. Ver o cabo e, no portátil: lsusb (deve ter 0483:1234)"
}

for i in $(seq 1 600); do
    ACHADA="$(encontrar)"
    [ -n "$ACHADA" ] && break
    [ $((i % 10)) -eq 1 ] && echo "[can] Sem interface CAN: $(motivo)"
    sleep 1
done
if [ -z "$ACHADA" ]; then
    echo "[can] ERRO: nenhuma interface CAN."
    exit 1
fi
[ "$ACHADA" != "$IF" ] && echo "[can] $IF não existe; a usar $ACHADA"
IF="$ACHADA"
echo "$IF" > /tmp/can_if

if [ "${2:-}" != "forcar" ] && ip link show "$IF" | grep -q '[<,]UP[,>]'; then
    echo "[can] $IF já está ativa: $(ip -details link show "$IF" | grep -oE 'bitrate [0-9]+' | head -n1)"
    exit 0
fi

ip link set "$IF" down 2>/dev/null
MODO=off; [ "$LISTEN" = "1" ] && MODO=on
if ! ip link set "$IF" type can bitrate "$BITRATE" listen-only "$MODO" restart-ms 100 \
     || ! ip link set "$IF" up; then
    echo "[can] ERRO ao configurar $IF (o contentor precisa de cap_add: NET_ADMIN e network_mode: host)."
    exit 1
fi
echo "[can] $IF ativa a $BITRATE bit/s (listen-only: $MODO)"
