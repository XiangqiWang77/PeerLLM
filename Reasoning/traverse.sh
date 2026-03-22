#!/bin/bash


set -e

CALIBRATE_SCRIPT="./calibrate_irt.py"




find . -type f -name "judgedrrr.jsonl" | while read -r filepath; do

    dirpath=$(dirname "$filepath")
    outdir="$dirpath/calibrated_output"
    


    python "$CALIBRATE_SCRIPT" \
        --in_jsonl "$filepath" \
        --out_dir "$outdir" \
        --dims "A T E C" \
        --prefer_raw

done

