"""Garante que `import sigma` resolva ao rodar pytest de qualquer cwd."""
import sys
from pathlib import Path

_TCC_ROOT = Path(__file__).resolve().parent.parent
if str(_TCC_ROOT) not in sys.path:
    sys.path.insert(0, str(_TCC_ROOT))
