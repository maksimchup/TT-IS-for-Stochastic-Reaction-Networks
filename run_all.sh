#!/bin/bash

export NUMBA_NUM_THREADS=10

# Main (plots (a)-(c))
python3 main.py
python3 main.py --model goutsias_transcription  
python3 main.py --model sirs

# CPU time tests (plots (d))
python3 cpu_time_test.py 
python3 cpu_time_test.py --model goutsias_transcription  
python3 cpu_time_test.py --model sirs  

# Variance tests (plots (e)-(f))
python3 var_test.py 
python3 var_test.py --model goutsias_transcription  
python3 var_test.py --model sirs  
