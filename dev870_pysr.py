"""PySR only on the development laws 870,000-870,119: the new-law driver (synthesis 37ad88a) unchanged, with METHODS = pysr.  usage: $NL/py/bin/python dev870_pysr.py $NL/drv BLOCK.npz OUT.jsonl"""
import sys; sys.path.insert(0, sys.argv[1]); import new_law_drive as D
D.METHODS = ("pysr",); D.run(sys.argv[2], "0/1", sys.argv[3])
