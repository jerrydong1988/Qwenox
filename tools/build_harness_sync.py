"""Package the local sync helper without requiring Python on deployed machines."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent.parent
subprocess.run([sys.executable,'-m','PyInstaller','--noconfirm','--clean','--onefile','--name','qwenox-harness-sync','--distpath',str(root/'build'),'--workpath',str(root/'build/harness-sync-package'),'--specpath',str(root/'build/harness-sync-package'),'--collect-all','ruamel.yaml',str(root/'tools/harness_sync.py')],cwd=root,check=True)
