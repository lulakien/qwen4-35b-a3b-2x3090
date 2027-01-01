#!/usr/bin/env python3
"""decode_ab.py with the sampling a coding agent really gets (temperature 0.7, top_p 0.95, top_k 20, no penalty); decode_ab's own
sampled mode sends presence_penalty 1.5, which the screened lm_head does not cover. Same arguments as decode_ab.py."""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
C.SAMPLED = {"temperature": 0.7, "top_p": 0.95, "top_k": 20}
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decode_ab.py"), run_name="__main__")
