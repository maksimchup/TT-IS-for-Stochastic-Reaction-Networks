#!/bin/bash

# add your python path (if needed)
#export PATH="/usr/local/bin:$PATH" 


# install the package and its dependencies 
python3 -m pip install -e .

# set number of threads (for MC and IS simulations)
export NUMBA_NUM_THREADS=10

# wrapper for running python scripts
run_script() {
    script="$1"
    shift

    echo "----------------------------------------"
    echo "Executing: python3 $script $*"
    echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')"

    python3 "$script" "$@"

    status=$?

    echo "Finished: python3 $script $*"
    echo "Finished at: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Exit status: $status"
    echo "----------------------------------------"
    echo ""

    return $status
}

# --- Run all python scripts
# Main (plots (a)-(c))
run_script main.py || exit 1
run_script main.py --model goutsias_transcription || exit 1
run_script main.py --model sirs || exit 1

# CPU time tests (plots (d))
run_script cpu_time_test.py || exit 1
run_script cpu_time_test.py --model goutsias_transcription || exit 1
run_script cpu_time_test.py --model sirs || exit 1

# Variance tests (plots (e)-(f))
run_script var_test.py || exit 1
run_script var_test.py --model goutsias_transcription || exit 1
run_script var_test.py --model sirs || exit 1

echo "========================================"
echo "ALL SCRIPTS COMPLETED SUCCESSFULLY!"
echo "Finished at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"