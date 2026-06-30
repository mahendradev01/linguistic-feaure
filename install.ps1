#Requires -Version 5.1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== Step 1/3: Core dependencies ===" -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "`n=== Step 2/3: OpenCV cleanup (avoid broken cv2) ===" -ForegroundColor Cyan
python -m pip uninstall -y opencv-python-headless opencv-contrib-python 2>$null
python -m pip install --force-reinstall "opencv-python>=4.10.0,<4.11"

Write-Host "`n=== Step 3/3: ONNX + Qdrant ===" -ForegroundColor Cyan
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-qdrant.txt

Write-Host "`n=== Verify ===" -ForegroundColor Green
python -c @"
import cv2, onnxruntime
assert hasattr(cv2, 'imdecode'), 'cv2 is broken — run: pip install --force-reinstall opencv-python'
print('OK: opencv', cv2.__version__, '| imdecode', hasattr(cv2, 'imdecode'), '| onnxruntime', onnxruntime.__version__)
"@
python -m pytest tests/test_cpide.py -q
Write-Host "`nDone. Run: python run_discovery.py seed" -ForegroundColor Green
