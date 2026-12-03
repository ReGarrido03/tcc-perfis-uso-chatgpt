"""Roda, na ordem, todas as análises da revisão pós-banca (cerca de 7 minutos no total).
Uso: python rodar_tudo.py   (ou passe os números das etapas, por exemplo: python rodar_tudo.py 01 07)"""
import sys, os, subprocess, time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
etapas = sorted(p for p in AQUI.glob('[0-9][0-9]_*.py'))
if len(sys.argv) > 1: etapas = [p for p in etapas if p.name[:2] in sys.argv[1:]]
for p in etapas:
    print(f'\n===== {p.name} =====', flush=True); t = time.time()
    subprocess.run([sys.executable, str(p)], check=True)
    print(f'({time.time() - t:.0f}s)', flush=True)
