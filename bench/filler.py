#!/usr/bin/env python3
"""one traced 2,400-token request so the recorder flushes its last buffer"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
C.post_json("/v1/completions", {"model": C.MODEL, "prompt": [100] * 32, "max_tokens": 2400, "temperature": 0, "ignore_eos": True,
            "vllm_xargs": {"trace": [1000 + i % 50 for i in range(2400)]}})
