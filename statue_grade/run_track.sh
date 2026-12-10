#!/bin/bash
cd /home/user/base_app/statue_grade; source /tmp/claude-0/s/596377166730/scratchpad/venv/bin/activate
L=/tmp/claude-0/s/596377166730/scratchpad/work/track.log
for i in $(seq 1 12); do python s2_track.py >> $L 2>&1; grep -q "ALL CHUNKS DONE" $L && break; done
