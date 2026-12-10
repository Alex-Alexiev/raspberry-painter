#!/bin/bash
# fails unless every teacher output for style $1 exists
miss=0; for f in slurm/$1_teach.txt slurm/$1_teach2.txt; do [ -f $f ] || continue
  for o in $(cut -d" " -f2 $f); do [ -f "$o" ] || { echo "MISSING $o"; miss=1; }; done; done; exit $miss
