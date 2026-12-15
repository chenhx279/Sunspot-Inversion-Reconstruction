# Source this before running anything in this folder:
#   source env.sh
# Everything is resolved relative to this file, so the folder can be moved.
if [ -n "${BASH_SOURCE[0]:-}" ]; then _unet_self="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then _unet_self="${(%):-%x}"
else _unet_self="$0"; fi
SUNSPOT_ROOT="$(cd "$(dirname "$_unet_self")" && pwd)"
export SUNSPOT_ROOT; unset _unet_self

if [ -z "${SUNSPOT_DATA_ROOT:-}" ]; then
    export SUNSPOT_DATA_ROOT="$SUNSPOT_ROOT/dataset_report_v2"
    [ -d "$SUNSPOT_DATA_ROOT/validation" ] || echo "WARNING: dataset not found at $SUNSPOT_DATA_ROOT"
fi
export SUNSPOT_SPOT_CSV="$SUNSPOT_ROOT/spot_params/spot_params_tokens.csv"
export SUNSPOT_UNET_CKPT="$SUNSPOT_ROOT/evaluation/out/spot_unet.pt"

echo "U-Net delivery env ready:"
echo "  ROOT       $SUNSPOT_ROOT"
echo "  DATA_ROOT  $SUNSPOT_DATA_ROOT"
echo "  SPOT_CSV   $SUNSPOT_SPOT_CSV"
echo "  UNET_CKPT  $SUNSPOT_UNET_CKPT"
