#!/usr/bin/env python3
"""CPU만 사용하는 외부 평가 자료 고정. GPU 평가를 시작하지 않는다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaim.external_medical_eval import main

if __name__ == "__main__":
    sys.argv.insert(1, "prepare")
    main()
