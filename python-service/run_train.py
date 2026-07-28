import sys
import os

venv_site_packages = os.path.join(os.path.dirname(__file__), 'venv', 'Lib', 'site-packages')

anaconda_site_packages = os.path.join(os.environ.get('CONDA_PREFIX', ''), 'Lib', 'site-packages')
if anaconda_site_packages in sys.path:
    sys.path.remove(anaconda_site_packages)

anaconda_paths_to_remove = [p for p in sys.path if 'anaconda3\\lib\\site-packages' in p.lower()]
for p in anaconda_paths_to_remove:
    sys.path.remove(p)

if venv_site_packages in sys.path:
    sys.path.remove(venv_site_packages)
sys.path.insert(0, venv_site_packages)

import torch
import torchvision
print(f"torch: {torch.__version__}")
print(f"torchvision: {torchvision.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

from train import main

if __name__ == '__main__':
    import torch.multiprocessing
    torch.multiprocessing.freeze_support()
    main()