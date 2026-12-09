"""命令行入口：读取 JSON 问题声明并输出核算结果。"""
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from reinspection.io_json import main
else:
    from .io_json import main

if __name__ == '__main__':
    main()
