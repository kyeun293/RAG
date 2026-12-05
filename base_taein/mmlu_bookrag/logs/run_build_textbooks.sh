#!/bin/bash
# Textbook tree index (12/05). Run: setsid nohup logs/run_build_textbooks.sh > logs/build_textbooks.out 2>&1 &
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
$P build_tree_index.py --kb textbooks --workers 2
